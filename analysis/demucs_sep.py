"""HTDemucs4_6stems audio separation service.

This module wires the vendored MSST ``HTDemucs`` model + ZLUDA shim into a
BandSync-friendly entry point:

* :class:`DemucsSeparator` encapsulates model loading, device auto-detection
  and the 6-stem (drums / bass / other / vocals / guitar / piano) separation.
* :func:`enable_zluda` is a small wrapper that imports the vendored ZLUDA
  shim exactly the way the upstream ``zluda/__init__.py`` does: only when
  the environment does not disable it.
* :func:`separate_file` is the primary CLI/API entry point: given a single
  audio file and an output folder, it writes one WAV per instrument and
  returns ``{instrument: absolute_path}``.

Python / runtime notes
======================

The vendored ``torch``/``demucs`` stack was shipped by MSST with CPython 3.10
binaries. BandSync is free to use newer CPython versions for its analysis and
web stack, so importing the vendored extension modules directly is not
portable. Instead, this module performs the heavy work in a **subprocess**
that re-execs against the MSST interpreter at ``MSST_PYTHON``. The public
APIs still behave like normal Python calls: subprocess I/O is hidden
internally via JSON + temporary files, and the caller keeps the same
synchronous / dataclass contract.

This design keeps BandSync's main virtualenv **torch-free** so the rest of
the codebase can continue to use CPython 3.13. Only the separation path pays
the subprocess-launch cost.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

VENDOR_MSST_ROOT = Path(__file__).resolve().parents[1] / "vendor" / "msst"
DEFAULT_CONFIG_PATH = VENDOR_MSST_ROOT / "configs" / "HTDemucs4_6stems.th.yaml"
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "pretrain"
    / "multi_stem_models"
    / "HTDemucs4_6stems.th"
)
HTDemucs6Instruments = ("drums", "bass", "other", "vocals", "guitar", "piano")

# If the user has explicitly provided an interpreter (e.g. pointing at the
# original MSST venv), use it. Otherwise search:
#   1. workenv sibling next to MSST-WebUI root (common placement)
#   2. current sys.executable -- works when the user aligns the venv version
_DEFAULT_MSST_PYTHON = (
    Path(__file__).resolve().parents[2] / "MSST-WebUI-1.7.0-AMD" / "workenv" / "python.exe"
)


@dataclass
class SeparationArtifacts:
    """Returned by :meth:`DemucsSeparator.separate_file`."""

    paths: dict[str, Path]
    device: str
    zluda_running: bool
    zluda_gfx: str
    zluda_rocm: str
    sample_rate: int
    num_samples: int
    warnings: list[str] = field(default_factory=list)


def _resolve_msst_python(override: str | os.PathLike[str] | None) -> Path:
    if override:
        return Path(override).resolve()
    env = os.environ.get("BANDSYNC_MSSS_PYTHON") or os.environ.get("MSST_PYTHON")
    if env:
        return Path(env).expanduser().resolve()
    if _DEFAULT_MSST_PYTHON.is_file():
        return _DEFAULT_MSST_PYTHON.resolve()
    return Path(sys.executable).resolve()


def enable_zluda() -> tuple[bool, str, str]:
    """Best-effort ZLUDA status probe.

    For in-process imports (CPython 3.10 case), this calls the vendored shim.
    When the main interpreter cannot load the CP310 extension modules, the
    subprocess runner performs the initialization inside the MSST interpreter
    instead, so this function only reports what we can know statically.
    """

    if (
        os.environ.get("nv") == "1"
        or os.environ.get("upzluda") == "1"
        or os.environ.get("special_start") == "1"
    ):
        return (False, "no", "1")
    zluda_dir = VENDOR_MSST_ROOT / "zluda"
    if not (zluda_dir / "zludainit.cp310-win_amd64.pyd").is_file():
        return (False, "no", "1")
    # Skip actually importing zluda here: on CP != 3.10 the .pyd cannot be
    # loaded anyway. Defer the real injection to the subprocess.
    return (True, "deferred", "deferred")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class DemucsSeparator:
    """6-stem HTDemucs4 separator backed by the vendored MSST runtime."""

    MODEL_TYPE = "htdemucs"

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        config_path: str | os.PathLike[str] | None = None,
        device: str = "auto",
        enable_zluda_support: bool = True,
        batch_size: int | None = None,
        num_overlap: int | None = None,
        use_tta: bool = False,
        logger=None,
        msst_python: str | os.PathLike[str] | None = None,
    ) -> None:
        self.config_path = Path(config_path or DEFAULT_CONFIG_PATH).resolve()
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH).resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(f"HTDemucs4 config not found: {self.config_path}")
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"HTDemucs4_6stems model checkpoint not found: {self.model_path}. "
                "Download from HuggingFace via link in MSST-WebUI data/models_info.json "
                "and place it at data/pretrain/multi_stem_models/HTDemucs4_6stems.th."
            )

        self.device = device if device and device not in {"auto", "None", "none", ""} else "auto"
        self.enable_zluda_support = bool(enable_zluda_support)
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.num_overlap = int(num_overlap) if num_overlap is not None else None
        self.use_tta = bool(use_tta)
        self.msst_python = _resolve_msst_python(msst_python)
        self.logger = logger

        self.zluda_running = False
        self.zluda_gfx = "no"
        self.zluda_rocm = "1"
        if self.enable_zluda_support:
            self.zluda_running, self.zluda_gfx, self.zluda_rocm = enable_zluda()

    @property
    def instruments(self) -> tuple[str, ...]:
        return tuple(HTDemucs6Instruments)

    def _run_subprocess(self, payload: dict) -> dict:
        script = _SUBPROCESS_SCRIPT
        env = os.environ.copy()
        if self.enable_zluda_support:
            env.setdefault("AMD_SERIALIZE_KERNEL", "3")
        cmd = [str(self.msst_python), "-", json.dumps(payload)]
        completed = subprocess.run(
            cmd,
            input=script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=24 * 3600,  # separation can take a while on CPU
        )
        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip()[-4000:]
            stdout = (completed.stdout or "").strip()[-1000:]
            raise RuntimeError(
                f"Demucs subprocess failed (code {completed.returncode}).\n"
                f"-- STDOUT --\n{stdout}\n-- STDERR --\n{stderr}"
            )
        # Parse the LAST line of stdout to ignore any stray lib prints.
        stdout_lines = [ln for ln in (completed.stdout or "").splitlines() if ln.strip()]
        if not stdout_lines:
            raise RuntimeError("Demucs subprocess produced no JSON output.")
        return json.loads(stdout_lines[-1])

    # ------------------------------------------------------------------
    def separate_array(self, mix: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        """Run separation on an already-loaded ``[channels, samples]`` array."""

        # HTDemucs4_6stems.th was trained at a fixed sample rate. Accepting
        # arbitrary rates here would force an expensive resample of every
        # output stem (in an environment that may not even have librosa), so
        # we raise ValueError with the exact rate we need. Callers that have
        # a differently-sampled source should pre-resample or use the FastAPI
        # separation endpoint which validates this against the config.
        import yaml

        try:
            with open(self.config_path, encoding="utf-8") as fh:
                cfg_raw = yaml.safe_load(fh) or {}
            cfg_sr = int((cfg_raw.get("training") or {}).get("samplerate", 44100))
        except Exception:
            cfg_sr = 44100
        if int(sample_rate) != cfg_sr:
            raise ValueError(
                f"DemucsSeparator.separate_array requires sample_rate={cfg_sr} Hz "
                f"(this model's training rate); got sample_rate={sample_rate} Hz. "
                "Pre-resample your input or use separate_file()/the /sessions/separate "
                "endpoint, which handle input-rate normalization for you."
            )

        if mix.ndim == 1:
            array_2d = np.stack([mix, mix], axis=0)  # always stereo for the model
        else:
            array_2d = np.asarray(mix)

        # SoundFile writes float32 wav and preserves [channels, samples] via our
        # contract (samples first on disk, then we transpose back after reading).
        # Use an in-memory BytesIO to serialize to bytes to avoid temp dirs.
        buffer = io.BytesIO()
        sf.write(
            buffer,
            array_2d.T.astype(np.float32, copy=False),
            int(sample_rate),
            format="WAV",
            subtype="FLOAT",
        )
        wav_bytes = buffer.getvalue()

        # Need a temp file the child can read: use a named temp in current data dir.
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(suffix=".wav", delete=False) as in_file:
            in_path = Path(in_file.name).resolve()
            in_file.write(wav_bytes)
        out_dir = in_path.with_suffix("")
        out_dir.mkdir(exist_ok=True)
        try:
            payload = {
                "cmd": "separate_file",
                "input_audio": str(in_path),
                "output_dir": str(out_dir),
                "model_path": str(self.model_path),
                "config_path": str(self.config_path),
                "device": self.device,
                "enable_zluda": bool(self.enable_zluda_support),
                "batch_size": self.batch_size,
                "num_overlap": self.num_overlap,
                "use_tta": bool(self.use_tta),
                "output_format": "wav",
                "stem_prefix": "stem",
                "expected_sr": int(sample_rate),
            }
            result = self._run_subprocess(payload)
            paths = {k: Path(v) for k, v in result.get("paths", {}).items()}
            out: dict[str, np.ndarray] = {}
            for instr in HTDemucs6Instruments:
                p = paths.get(instr)
                if p is None or not p.is_file():
                    raise RuntimeError(f"Subprocess did not produce stem for instrument={instr}")
                data, sr_read = sf.read(str(p), always_2d=True, dtype="float32")
                if sr_read != int(sample_rate):
                    raise RuntimeError(
                        f"Stem {instr} sample rate mismatch: {sr_read} != {sample_rate}"
                    )
                # Return shape [channels, samples] to mirror the input contract.
                out[instr] = np.ascontiguousarray(data.T, dtype=np.float32)
            return out
        finally:
            in_path.unlink(missing_ok=True)
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)

    def separate_file(
        self,
        input_audio: str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        *,
        output_format: str = "wav",
        stem_prefix: str | None = None,
    ) -> SeparationArtifacts:
        in_path = Path(input_audio).resolve()
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        if not in_path.is_file():
            raise FileNotFoundError(in_path)

        payload = {
            "cmd": "separate_file",
            "input_audio": str(in_path),
            "output_dir": str(out_dir),
            "model_path": str(self.model_path),
            "config_path": str(self.config_path),
            "device": self.device,
            "enable_zluda": bool(self.enable_zluda_support),
            "batch_size": self.batch_size,
            "num_overlap": self.num_overlap,
            "use_tta": bool(self.use_tta),
            "output_format": str(output_format).lower(),
            "stem_prefix": stem_prefix or in_path.stem,
        }
        result = self._run_subprocess(payload)
        paths = {k: Path(v).resolve() for k, v in result.get("paths", {}).items()}
        return SeparationArtifacts(
            paths=paths,
            device=str(result.get("device", self.device)),
            zluda_running=bool(result.get("zluda_running", self.zluda_running)),
            zluda_gfx=str(result.get("zluda_gfx", self.zluda_gfx)),
            zluda_rocm=str(result.get("zluda_rocm", self.zluda_rocm)),
            sample_rate=int(result.get("sample_rate", 0)),
            num_samples=int(result.get("num_samples", 0)),
            warnings=[str(w) for w in result.get("warnings", [])],
        )


def separate_file(
    input_audio: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    model_path: str | os.PathLike[str] | None = None,
    config_path: str | os.PathLike[str] | None = None,
    device: str = "auto",
    enable_zluda_support: bool = True,
    batch_size: int | None = None,
    num_overlap: int | None = None,
    output_format: str = "wav",
    stem_prefix: str | None = None,
    use_tta: bool = False,
    msst_python: str | os.PathLike[str] | None = None,
) -> SeparationArtifacts:
    """One-shot convenience wrapper around :class:`DemucsSeparator`."""

    sep = DemucsSeparator(
        model_path=model_path,
        config_path=config_path,
        device=device,
        enable_zluda_support=enable_zluda_support,
        batch_size=batch_size,
        num_overlap=num_overlap,
        use_tta=use_tta,
        msst_python=msst_python,
    )
    return sep.separate_file(
        input_audio,
        output_dir,
        output_format=output_format,
        stem_prefix=stem_prefix,
    )


# ---------------------------------------------------------------------------
# Subprocess entry point
# ---------------------------------------------------------------------------
# This is deliberately kept as a triple-quoted string so the same module file
# can be the public API (loaded by BandSync's interpreter) AND the worker
# implementation (piped via stdin into the MSST interpreter). The JSON argv
# pattern keeps Windows argument quoting pain-free.
_SUBPROCESS_SCRIPT = r"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# ---- Bootstrap the vendored MSST runtime inside the child process ----------
VENDOR_MSST_ROOT = Path(sys.argv[1]).resolve().parent.parent / "vendor" / "msst"
# sys.argv[1] is usually the absolute JSON payload string; derive BandSync root
# by walking up the caller's CWD, which the parent guarantees is BandSync root.
ROOT_HINT = Path.cwd().resolve()
if (ROOT_HINT / "vendor" / "msst").is_dir():
    VENDOR_MSST_ROOT = ROOT_HINT / "vendor" / "msst"

LIB = VENDOR_MSST_ROOT / "lib"
for p in (str(LIB), str(VENDOR_MSST_ROOT), str(VENDOR_MSST_ROOT / "zluda")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Make torch.dll / vendor DLLs discoverable on Windows before torch import.
RUNTIME_DLL_DIRS = [VENDOR_MSST_ROOT / "DLLs", LIB / "torch" / "lib", LIB / "torch" / "bin"]
for d in RUNTIME_DLL_DIRS:
    if d.is_dir():
        try:
            os.add_dll_directory(str(d))
        except (AttributeError, OSError):
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def run(payload: dict) -> dict:
    warnings: list[str] = []
    input_audio = Path(payload["input_audio"])
    output_dir = Path(payload["output_dir"])
    model_path = Path(payload["model_path"])
    config_path = Path(payload["config_path"])
    batch_size = payload.get("batch_size")
    num_overlap = payload.get("num_overlap")
    use_tta = bool(payload.get("use_tta", False))
    output_format = payload.get("output_format", "wav")
    stem_prefix = payload.get("stem_prefix", input_audio.stem)
    enable_zluda_support = bool(payload.get("enable_zluda", True))
    requested = payload.get("device", "auto")
    force_cpu = str(requested).lower().startswith("cpu") or str(requested).lower() == "cpu"
    expected_sr = payload.get("expected_sr")

    zluda_state = (False, "no", "1")
    # When the caller has explicitly forced CPU separation we must NOT load
    # the ZLUDA shim: once injected, it silently causes torch to create
    # intermediate tensors on the (virtual) cuda:0 device and HTDemucs'
    # CrossTransformer then produces a "cuda:0 and cpu!" mismatch on the
    # final `xt + x` merge.
    if enable_zluda_support and not force_cpu:
        if os.environ.get("nv") != "1" and os.environ.get("upzluda") != "1" and os.environ.get("special_start") != "1":
            try:
                import zludainit  # type: ignore[import-not-found]
                zluda_state = tuple(zludainit.init())  # type: ignore[attr-defined]
                os.environ.setdefault("AMD_SERIALIZE_KERNEL", "3")
            except Exception as exc:  # pragma: no cover - depends on GPU stack
                warnings.append(f"zluda init skipped: {exc}")

    # Resolve device *after* zluda shim has run so torch sees AMD as cuda.
    import torch
    # HTDemucs4 (CrossTransformer positional embeddings specifically) often
    # allocates helpers on the current device without respecting the
    # positional index; to keep buffers, params, and input batch consistent
    # we force CPU whenever the caller asked for CPU explicitly.
    if force_cpu:
        device = "cpu"
    elif requested in ("auto", "", None, "None", "none"):
        if torch.cuda.is_available():
            device = "cuda:0"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        requested_str = str(requested)
        base, _, index = requested_str.partition(":")
        if base == "cpu":
            device = "cpu"
        elif index and index.isdigit():
            device = f"{base}:{int(index)}"
        else:
            device = requested_str

    import numpy as np
    import soundfile as sf
    from omegaconf import OmegaConf
    from modules.demucs4ht import get_model  # type: ignore[import-not-found]
    from utils.utils import demix  # type: ignore[import-not-found]

    with open(config_path, "r", encoding="utf-8") as fh:
        config = OmegaConf.load(fh)
    if batch_size is not None:
        config.inference.batch_size = int(batch_size)
    if num_overlap is not None:
        config.inference.num_overlap = int(num_overlap)

    model = get_model(config)
    state = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(state, dict):
        if "state" in state and isinstance(state["state"], dict):
            state = state["state"]
        if "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
    # HTDemucs4 checkpoints commonly wrap the actual weights envelope under
    # klass/args/kwargs/state, so fall back to any top-level dict value whose
    # keys match the model.
    expected_keys = {name for name, _ in model.state_dict().items()}
    if isinstance(state, dict) and expected_keys.isdisjoint(state.keys()):
        candidates = [v for v in state.values() if isinstance(v, dict) and expected_keys.issubset(v.keys())]
        if candidates:
            state = candidates[0]
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    # Re-write all parameter/module buffers onto the resolved device. HTDemucs
    # registers positional-embedding weights via ScaledEmbedding buffers that
    # can otherwise stay on CPU when `weights_only=False` interacts badly with
    # the map_location=device path, which would cause the CrossTransformer to
    # see mixed cuda/cpu storage.
    for module in model.modules():
        for buf_name, buf in list(module.named_buffers(recurse=False)):
            if buf is not None and str(buf.device) != str(device):
                setattr(module, buf_name, buf.to(device))
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    config_sr = int(config.training.samplerate)
    audio, sr_read = sf.read(str(input_audio), always_2d=True, dtype="float32")
    audio = audio.T  # [samples, ch] -> [ch, samples]
    if sr_read != config_sr:
        try:
            import librosa
        except Exception as exc:
            raise RuntimeError(f"sample_rate mismatch and librosa unavailable: {exc}") from exc
        channels = audio.shape[0]
        audio = np.stack(
            [librosa.resample(audio[c], orig_sr=sr_read, target_sr=config_sr) for c in range(channels)],
            axis=0,
        ).astype(np.float32, copy=False)
        warnings.append(f"Resampled input from {sr_read} Hz to {config_sr} Hz")
    num_samples = int(audio.shape[-1])

    # Stereo normalization
    if audio.shape[0] == 1:
        audio = np.concatenate([audio, audio], axis=0)
    elif audio.shape[0] > 2:
        audio = np.mean(audio, axis=0, keepdims=True)
        audio = np.concatenate([audio, audio], axis=0)

    mean = std = 0.0
    if bool(config.inference.get("normalize", True)):
        mono = audio.mean(0)
        mean = float(mono.mean())
        std = float(mono.std()) + 1e-8
        audio = (audio - mean) / std

    if use_tta:
        variants = [audio.copy(), audio[::-1].copy(), -1.0 * audio.copy()]
    else:
        variants = [audio.copy()]

    stacked = []
    for variant in variants:
        stacked.append(demix(config, model, variant, device, pbar=False, model_type="htdemucs"))

    merged = dict(stacked[0])
    for idx in range(1, len(stacked)):
        for instr, arr in stacked[idx].items():
            if idx == 1:
                merged[instr] = merged[instr] + arr[::-1].copy()
            elif idx == 2:
                merged[instr] = merged[instr] + (-1.0 * arr)
            else:
                merged[instr] = merged[instr] + arr
    scale = 1.0 / len(stacked)
    for instr in merged:
        merged[instr] = merged[instr] * scale

    output_dir.mkdir(parents=True, exist_ok=True)
    ext = f".{output_format.lower().lstrip('.')}"
    sf_kwargs = {"format": output_format.upper()}
    if output_format.lower() == "flac":
        sf_kwargs["subtype"] = "PCM_24"

    paths = {}
    for instr in list(config.training.instruments):
        estimates = merged[instr].T
        if bool(config.inference.get("normalize", True)):
            estimates = estimates * std + mean
        out_sr = int(config_sr)
        # Re-sync declared output sample rate: we already resampled the INPUT to
        # config_sr earlier. When the caller asked us to honour a different
        # input sample_rate, we map outputs back to that rate so the round-trip
        # shape contract (samples == input samples, sr == input sr) holds.
        if expected_sr is not None and int(expected_sr) != int(config_sr):
            expected_sr_i = int(expected_sr)
            try:
                import librosa
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    f"sample_rate mismatch output resample: librosa unavailable: {exc}"
                ) from exc
            channels = estimates.shape[1] if estimates.ndim >= 2 else 1
            resampled = np.stack(
                [
                    librosa.resample(
                        estimates[:, c].astype(np.float32, copy=False),
                        orig_sr=int(config_sr),
                        target_sr=expected_sr_i,
                    )
                    for c in range(channels)
                ],
                axis=1,
            )
            estimates = np.ascontiguousarray(resampled, dtype=np.float32)
            out_sr = expected_sr_i
        out_path = output_dir / f"{stem_prefix}_{instr}{ext}"
        sf.write(str(out_path), np.ascontiguousarray(estimates, dtype=np.float32), out_sr, **sf_kwargs)
        paths[instr] = str(out_path.resolve())

    return {
        "paths": paths,
        "device": device,
        "zluda_running": bool(zluda_state[0]),
        "zluda_gfx": str(zluda_state[1]),
        "zluda_rocm": str(zluda_state[2]),
        "sample_rate": int(config_sr),
        "num_samples": int(num_samples),
        "warnings": warnings,
    }


if __name__ == "__main__":
    try:
        payload = json.loads(sys.argv[1])
        print(json.dumps(run(payload), ensure_ascii=False))
    except Exception as exc:  # pragma: no cover - propagate through stderr
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
"""


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_MODEL_PATH",
    "DemucsSeparator",
    "HTDemucs6Instruments",
    "SeparationArtifacts",
    "enable_zluda",
    "separate_file",
]
