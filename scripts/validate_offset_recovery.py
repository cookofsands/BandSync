"""Offset-recovery validation for the multi-track path.

The system's core claim is that it can tell "the whole band sped up" apart
from "the bass player drifted relative to the drums".  Testing that claim
needs material where the true offset is *known exactly* — which is why this
script does not rely on any human annotation.  It takes real, sample-aligned
multi-track recordings, shifts one stem by a known number of milliseconds,
and measures how close the pipeline gets to that number.

    truth is injected, error is measured.

Dataset
-------
MUSDB18-HQ (uncompressed WAV, 150 tracks, Zenodo record 3338373).
Only ``test/`` is needed.  Do **not** use the compressed MUSDB18: it is AAC
in an .mp4 container, band-limited to 16 kHz, and the mixture is encoded
separately from the stems — decoder delay alone would swamp millisecond-scale
measurement.

MUSDB18 has no separate guitar stem (``other`` holds guitar plus everything
else), so validation runs on drums + bass, which is exactly the minimum
configuration the pipeline documents.

Usage
-----
    python scripts/validate_offset_recovery.py --dataset D:/datasets/MUSDB18-HQ
    python scripts/validate_offset_recovery.py --synthetic        # no dataset needed
    python scripts/validate_offset_recovery.py --dataset ... --levels 20 60 120

Two things this script deliberately reports separately:

* **raw error** (``estimate - injected``) — what a real user experiences,
  since deployed systems have no ground truth to subtract.
* **baseline bias** — the estimate obtained with *zero* injection.  A
  non-zero baseline points at resampling or algorithm bias and is useful
  diagnostics, but it must not be quietly subtracted from raw error.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import AnalysisConfig, analyze_session  # noqa: E402

# Errata from the official MUSDB18 page (sigsep.github.io/datasets/musdb.html).
# These two genuinely contaminate the drums stem, so the reference itself is
# dirty and every offset measured against it inherits the error.
ERRATA_BLOCKING = {
    "Leaf - Wicked",
    "Detsky Sad - Walkie Talkie",
}

# Tracked as known issues but they affect vocals/other, not the drums+bass
# pair this validation uses.  Kept in the report as a caution rather than
# silently dropped.
ERRATA_CAUTION = {
    "Al James - Schoolboy Facination",
    "Chris Durban - Celebrate",
    "Enda Reilly - Cur An Long Ag Seol",
    "Hop Along - Sister Cities",
    "PR - Oh No",
}

LEVELS_MS = (20, 40, 60, 80, 100)


def shift_signal(audio: np.ndarray, offset_ms: float, sr: int) -> np.ndarray:
    """Delay or advance a whole signal by ``offset_ms``, zero-filling the gap.

    Shifting every channel by the same amount keeps inter-channel phase
    intact.  ``np.roll`` is deliberately avoided: it wraps the tail back to
    the head and manufactures a full-length-scale spurious event.
    """
    n = int(round(offset_ms * sr / 1000.0))
    if n == 0:
        return audio.copy()
    shifted = np.zeros_like(audio)
    if n > 0:
        shifted[n:] = audio[:-n]
    else:
        shifted[:n] = audio[-n:]
    return shifted


def _write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    sf.write(path, audio, sr, subtype="PCM_16")


def _read_pair(track_dir: Path) -> tuple[np.ndarray, np.ndarray, int] | None:
    drums_path = track_dir / "drums.wav"
    bass_path = track_dir / "bass.wav"
    if not (drums_path.is_file() and bass_path.is_file()):
        return None
    drums, sr_d = sf.read(str(drums_path), dtype="float32", always_2d=True)
    bass, sr_b = sf.read(str(bass_path), dtype="float32", always_2d=True)
    if sr_d != sr_b:
        return None
    n = min(len(drums), len(bass))
    return drums[:n], bass[:n], sr_d


def _measure(
    drum_path: Path,
    bass: np.ndarray,
    sr: int,
    config: AnalysisConfig,
    workdir: Path,
) -> dict[str, float | None]:
    """Run the real pipeline on one (drums, bass) pair and return its metrics.

    The drums file is written once per track by the caller and reused across
    every injection level — rewriting a 4-minute stem eleven times per song
    is pure I/O tax.
    """
    bass_path = workdir / "bass.wav"
    _write_wav(bass_path, bass, sr)

    result = analyze_session({"drums": str(drum_path), "bass": str(bass_path)}, config)
    # Metrics live under global_metrics["tracks"]; result["tracks"] only holds
    # per-file sample rate / duration metadata.
    metrics = result.get("global_metrics", {}).get("tracks", {}).get("bass", {}) or {}
    return {
        "median_offset_ms": metrics.get("median_offset_ms"),
        "median_abs_offset_ms": metrics.get("median_abs_offset_ms"),
        "p95_abs_offset_ms": metrics.get("p95_abs_offset_ms"),
        "coverage_pct": metrics.get("coverage_pct"),
        "reference_coverage_pct": metrics.get("reference_coverage_pct"),
        "data_confidence": metrics.get("data_confidence"),
        "matched_count": metrics.get("matched_count"),
    }


def _synthetic_pair(seconds: float = 30.0, sr: int = 44_100) -> tuple[np.ndarray, np.ndarray, int]:
    """Build a clean drums+bass pair for smoke-testing the harness itself.

    Click on every beat, bass note on every beat — perfectly aligned, so the
    zero-injection baseline should read ~0 ms if the harness is honest.
    """
    n = int(seconds * sr)
    t = np.arange(n) / sr
    bpm = 96.0
    beat = 60.0 / bpm

    drums = np.zeros(n, dtype=np.float32)
    bass = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(7)

    click_len = int(0.05 * sr)
    env = np.exp(-np.linspace(0, 8, click_len)).astype(np.float32)
    for k in range(int(seconds / beat)):
        start = int(round(k * beat * sr))
        if start + click_len >= n:
            break
        # Kick-ish body plus a little noise so onset detection has something
        # broadband to latch onto.
        body = np.sin(2 * np.pi * 60 * np.linspace(0, 0.05, click_len)) * env
        noise = rng.standard_normal(click_len).astype(np.float32) * 0.15 * env
        drums[start : start + click_len] += (body + noise).astype(np.float32)

        # Bass: 100 Hz note with a short broadband pluck transient, 300 ms
        # long.  The transient matters — a pure sine has a slow low-frequency
        # energy rise, so onset detection latches onto it a full hop late and
        # the zero-injection baseline comes out at ~11.6 ms even though the
        # note is perfectly aligned.
        note_len = int(0.3 * sr)
        if start + note_len < n:
            bass_env = np.exp(-np.linspace(0, 6, note_len)).astype(np.float32)
            tone = np.sin(2 * np.pi * 100 * np.linspace(0, 0.3, note_len)) * bass_env
            pluck_len = int(0.012 * sr)
            pluck = (
                rng.standard_normal(pluck_len).astype(np.float32)
                * np.exp(-np.linspace(0, 10, pluck_len)).astype(np.float32)
                * 0.35
            )
            tone[:pluck_len] += pluck
            bass[start : start + note_len] += (0.5 * tone).astype(np.float32)

    return drums[:, None], bass[:, None], sr


def _discover(dataset: Path) -> list[Path]:
    root = dataset / "test" if (dataset / "test").is_dir() else dataset
    return sorted(p for p in root.iterdir() if p.is_dir())


def _summarize(rows: list[dict]) -> dict[str, list[dict]]:
    by_level: dict[str, list[dict]] = {}
    for row in rows:
        if not row["valid"]:
            continue
        key = f"{row['injected_ms']:+.0f}"
        by_level.setdefault(key, []).append(row)
    return by_level


def _print_report(rows: list[dict], baseline: list[dict], out_dir: Path) -> None:
    print()
    print("=" * 78)
    print("零注入基线（系统固有偏置，不注入任何偏移时的估计值）")
    print("=" * 78)
    valid_base = [r for r in baseline if r["valid"]]
    if valid_base:
        biases = np.array([r["estimate_ms"] for r in valid_base], dtype=float)
        print(
            f"  样本 {len(valid_base):3d} 首   中位偏置 {np.median(biases):+7.2f} ms   "
            f"平均绝对偏置 {np.mean(np.abs(biases)):6.2f} ms"
        )
    else:
        print("  无有效样本")

    print()
    print("=" * 78)
    print("注入偏移的恢复误差（raw error = 估计 − 真值，未扣除基线）")
    print("=" * 78)
    print(f"{'注入':>8} {'样本':>5} {'中位误差':>10} {'中位绝对':>10} {'P95绝对':>10} {'最大绝对':>10}")

    by_level = _summarize(rows)
    ordered = sorted(by_level.items(), key=lambda kv: float(kv[0]))
    for key, group in ordered:
        errors = np.array([r["error_ms"] for r in group], dtype=float)
        abs_err = np.abs(errors)
        print(
            f"{key:>8} {len(group):>5d} {np.median(errors):>10.2f} "
            f"{np.median(abs_err):>10.2f} {np.percentile(abs_err, 95):>10.2f} "
            f"{abs_err.max():>10.2f}"
        )

    invalid = sum(1 for r in rows if not r["valid"])
    if invalid:
        print()
        print(f"  另外 {invalid} 个样本因目标覆盖率或匹配数不足被排除，未计入上表")

    print()
    print("=" * 78)
    print("扣除该曲自身基线后的误差（衡量对偏移“变化”的追踪能力）")
    print("=" * 78)
    print(f"{'注入':>8} {'样本':>5} {'中位误差':>10} {'中位绝对':>10} {'P95绝对':>10} {'最大绝对':>10}")
    for key, group in ordered:
        deltas = np.array([r["delta_error_ms"] for r in group], dtype=float)
        abs_delta = np.abs(deltas)
        print(
            f"{key:>8} {len(group):>5d} {np.median(deltas):>10.2f} "
            f"{np.median(abs_delta):>10.2f} {np.percentile(abs_delta, 95):>10.2f} "
            f"{abs_delta.max():>10.2f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "offset_recovery.csv"
    fieldnames = [
        "track", "injected_ms", "estimate_ms", "error_ms", "abs_error_ms",
        "baseline_ms", "delta_error_ms", "abs_delta_error_ms",
        "coverage_pct", "reference_coverage_pct", "matched_count",
        "data_confidence", "valid", "note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "baseline": {
                    "n": len(valid_base),
                    "median_bias_ms": float(np.median([r["estimate_ms"] for r in valid_base]))
                    if valid_base else None,
                    "iqr_bias_ms": [
                        float(np.percentile([r["estimate_ms"] for r in valid_base], 25)),
                        float(np.percentile([r["estimate_ms"] for r in valid_base], 75)),
                    ]
                    if valid_base else None,
                },
                "by_level": {
                    key: {
                        "n": len(group),
                        "median_error_ms": float(np.median([r["error_ms"] for r in group])),
                        "median_abs_error_ms": float(
                            np.median([abs(r["error_ms"]) for r in group])
                        ),
                        "p95_abs_error_ms": float(
                            np.percentile([abs(r["error_ms"]) for r in group], 95)
                        ),
                        "median_abs_delta_error_ms": float(
                            np.median([r["abs_delta_error_ms"] for r in group])
                        ),
                        "p95_abs_delta_error_ms": float(
                            np.percentile([r["abs_delta_error_ms"] for r in group], 95)
                        ),
                    }
                    for key, group in ordered
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(f"明细已写入 {csv_path}")
    print(f"汇总已写入 {summary_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="MUSDB18-HQ 根目录或其中的 test/")
    parser.add_argument("--synthetic", action="store_true", help="用合成素材自测脚本本身")
    parser.add_argument("--levels", type=float, nargs="+", default=list(LEVELS_MS),
                        help="注入档位（毫秒），正负方向都会测")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少首（0 表示全部）")
    parser.add_argument("--out", type=Path, default=Path("results"), help="输出目录")
    args = parser.parse_args()

    if not args.synthetic and args.dataset is None:
        parser.error("需要 --dataset 或 --synthetic 之一")

    config = AnalysisConfig()
    if Path("configs/analysis.json").is_file():
        config = AnalysisConfig.from_json(Path("configs/analysis.json"))

    print(f"分析采样率 {config.analysis_sample_rate} Hz，hop {config.hop_length} "
          f"（约 {config.hop_length / config.analysis_sample_rate * 1000:.1f} ms/帧），"
          f"匹配窗 ±{config.match_window_ms:.0f} ms")

    if args.synthetic:
        drums, bass, sr = _synthetic_pair()
        tracks: list[tuple[str, np.ndarray, np.ndarray, int]] = [
            ("synthetic", drums, bass, sr)
        ]
    else:
        dirs = _discover(args.dataset)
        if args.limit:
            dirs = dirs[: args.limit]
        print(f"发现 {len(dirs)} 个曲目目录")
        tracks = []
        for track_dir in dirs:
            if track_dir.name in ERRATA_BLOCKING:
                print(f"  [跳过] {track_dir.name} — 官方 errata 记录 drums 轨被污染")
                continue
            pair = _read_pair(track_dir)
            if pair is None:
                print(f"  [跳过] {track_dir.name} — 缺少 drums.wav 或 bass.wav")
                continue
            drums, bass, sr = pair
            tracks.append((track_dir.name, drums, bass, sr))
        print(f"实际参与验证 {len(tracks)} 首")

    rows: list[dict] = []
    baseline: list[dict] = []
    started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="bandsynt_validate_") as tmp:
        workdir = Path(tmp)
        for index, (name, drums, bass, sr) in enumerate(tracks, start=1):
            note = "errata_caution" if name in ERRATA_CAUTION else ""
            elapsed = time.perf_counter() - started
            print(f"[{index}/{len(tracks)}] {name}  ({elapsed:.0f}s)", flush=True)

            # Baseline first: whatever the pipeline reports with no injection
            # is systematic bias, not measurement skill.
            drum_path = workdir / "drums.wav"
            _write_wav(drum_path, drums, sr)
            base = _measure(drum_path, bass, sr, config, workdir)
            base_estimate = float(base["median_offset_ms"] or 0.0)
            base_row = {
                "track": name,
                "injected_ms": 0.0,
                "estimate_ms": base["median_offset_ms"] or 0.0,
                "error_ms": 0.0,
                "abs_error_ms": 0.0,
                "coverage_pct": base["coverage_pct"],
                "reference_coverage_pct": base["reference_coverage_pct"],
                "matched_count": base["matched_count"],
                "data_confidence": base["data_confidence"],
                "valid": self_check(base, config),
                "note": note or "baseline",
            }
            baseline.append(base_row)

            for level in args.levels:
                for direction in (1, -1):
                    injected = direction * level
                    shifted = shift_signal(bass, injected, sr)
                    measured = _measure(drum_path, shifted, sr, config, workdir)
                    estimate = measured["median_offset_ms"]
                    if estimate is None:
                        estimate = 0.0
                    # Two different questions, reported separately:
                    #   error_ms          absolute accuracy, detector bias included
                    #   delta_error_ms    does the estimate track *changes* in
                    #                     offset, with this track's own bias removed
                    delta = float(estimate - injected) - base_estimate
                    rows.append(
                        {
                            "track": name,
                            "injected_ms": float(injected),
                            "estimate_ms": float(estimate),
                            "error_ms": float(estimate - injected),
                            "abs_error_ms": float(abs(estimate - injected)),
                            "baseline_ms": base_estimate,
                            "delta_error_ms": delta,
                            "abs_delta_error_ms": abs(delta),
                            "coverage_pct": measured["coverage_pct"],
                            "reference_coverage_pct": measured["reference_coverage_pct"],
                            "matched_count": measured["matched_count"],
                            "data_confidence": measured["data_confidence"],
                            "valid": self_check(measured, config),
                            "note": note,
                        }
                    )

    _print_report(rows, baseline, args.out)
    return 0


def self_check(metrics: dict, config: AnalysisConfig) -> bool:
    """Reject samples the pipeline itself would flag as low-confidence.

    Note the gate is on *target* coverage and match count only.  Reference
    coverage is deliberately not gated: it is ``matched / drum_onsets``, and a
    real drum stem exposes kick, snare and hi-hat separately, so roughly three
    times as many onsets as the bass line has notes.  Its ceiling is therefore
    structural (often ~35%), not a quality signal, and gating on it threw away
    perfectly good tracks during the first real-data run.
    """
    target = metrics.get("coverage_pct") or 0.0
    matched = metrics.get("matched_count") or 0
    if target < config.minimum_coverage_pct:
        return False
    return matched >= config.minimum_matches


if __name__ == "__main__":
    raise SystemExit(main())
