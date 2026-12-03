"""WAV inspection and deterministic mono/resampling utilities."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from analysis.errors import AnalysisError
from analysis.models import AudioTrackInfo


def inspect_tracks(track_paths: Mapping[str, str | Path]) -> dict[str, AudioTrackInfo]:
    if "drums" not in track_paths:
        raise AnalysisError("A drums track is required as the dynamic timing reference.")
    if "bass" not in track_paths:
        raise AnalysisError(
            "A bass track is required for the first-stage synchronization analysis."
        )

    inspected: dict[str, AudioTrackInfo] = {}
    for instrument, raw_path in track_paths.items():
        path = Path(raw_path)
        if path.suffix.lower() != ".wav":
            raise AnalysisError(f"{instrument} must be uploaded as a WAV file.")
        if not path.is_file():
            raise AnalysisError(f"The {instrument} track does not exist.")
        try:
            info = sf.info(path)
        except (RuntimeError, TypeError) as exc:
            raise AnalysisError(f"The {instrument} track is not a readable WAV file.") from exc
        if info.frames <= 0 or info.samplerate <= 0:
            raise AnalysisError(f"The {instrument} track is empty.")
        inspected[instrument] = AudioTrackInfo(
            instrument=instrument,
            path=str(path),
            sample_rate=info.samplerate,
            channels=info.channels,
            frames=info.frames,
            duration=float(info.duration),
            subtype=info.subtype,
        )
    return inspected


def load_mono(path: str | Path, target_sample_rate: int) -> tuple[np.ndarray, int]:
    try:
        audio, source_sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except (RuntimeError, TypeError) as exc:
        raise AnalysisError(f"Unable to decode WAV audio: {Path(path).name}") from exc

    mono = np.mean(audio, axis=1, dtype=np.float32)
    if not np.all(np.isfinite(mono)):
        raise AnalysisError(f"Audio contains non-finite samples: {Path(path).name}")
    if not np.any(np.abs(mono) > 1e-7):
        raise AnalysisError(f"Audio is effectively silent: {Path(path).name}")

    if source_sample_rate != target_sample_rate:
        divisor = math.gcd(source_sample_rate, target_sample_rate)
        mono = resample_poly(
            mono,
            target_sample_rate // divisor,
            source_sample_rate // divisor,
        ).astype(np.float32, copy=False)
    return mono, target_sample_rate
