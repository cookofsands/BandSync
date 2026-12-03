"""Multi-band mono rehearsal stability analysis.

Applies the same ``mono_pipeline`` logic across several frequency bands so
that a single mixed recording can be decomposed into virtual "instrument
groups" (drums+bass / guitars+keys / vocals+high end / full) and each group
is scored independently for drift/jitter.

Band plan (overlapping, intentionally loose — this is not source separation):
    full  : 20–8000 Hz     (reference, original mono)
    low   : 20–250 Hz      (bass + kick drum + low tom)
    mid   : 250–3000 Hz    (guitar / keys / snare)
    high  : 3000–8000 Hz   (vocals + cymbals + string harmonics)
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from analysis.audio import load_mono
from analysis.config import AnalysisConfig
from analysis.errors import AnalysisError
from analysis.mono_features import (
    beat_interval_series,
    compute_window_metrics,
    detect_band_beats,
    select_problem_windows,
)

# Canonical band presets for multi-band analysis. The labels are
# instrument-group descriptors, not strict source-separation claims.
# Rationale: most rehearsal videos on Bilibili are mono-remixed and heavily
# compressed, so the "low" band is widened (20-400 Hz) to still capture
# kick/snare body + bass fundamentals; otherwise the low band routinely
# yields 0 detectable beats on real-world recordings.
BAND_PRESETS: tuple[tuple[str, float | None, float | None, str], ...] = (
    ("full", None, None, "全频段混音（参考）"),
    ("low", 20.0, 400.0, "低频（底鼓 / 贝斯 / 军鼓基频）"),
    ("mid", 400.0, 3000.0, "中频（吉他 / 键盘 / 军鼓高频）"),
    ("high", 3000.0, 8000.0, "高频（人声 / 镲片 / 泛音）"),
)


def _band_summary(
    audio: np.ndarray,
    config: AnalysisConfig,
    low_hz: float | None,
    high_hz: float | None,
    window_beats: int = 8,
    step_beats: int = 2,
    max_problems: int = 5,
) -> dict[str, Any]:
    """Analyze one band and return a compact summary dict (never raises)."""
    try:
        global_bpm, beat_times = detect_band_beats(audio, config, low_hz=low_hz, high_hz=high_hz)
    except AnalysisError as exc:
        return {
            "beat_count": 0,
            "estimated_tempo_bpm": 0.0,
            "median_bpm": 0.0,
            "tempo_cv_pct": 0.0,
            "tempo_range_bpm": 0.0,
            "problem_count": 0,
            "drift_count": 0,
            "jitter_count": 0,
            "design_jump_count": 0,
            "problems": [],
            "error": str(exc),
        }
    if beat_times.size < 2:
        return {
            "beat_count": int(beat_times.size),
            "estimated_tempo_bpm": float(global_bpm),
            "median_bpm": float(global_bpm),
            "tempo_cv_pct": 0.0,
            "tempo_range_bpm": 0.0,
            "problem_count": 0,
            "drift_count": 0,
            "jitter_count": 0,
            "design_jump_count": 0,
            "problems": [],
            "error": "beat_count<2，无法计算节奏稳定性",
        }
    interval_times, interval_sec = beat_interval_series(beat_times)
    windows = compute_window_metrics(
        interval_times, interval_sec, window_beats=window_beats, step_beats=step_beats
    )
    problems = select_problem_windows(windows, maximum_problem_windows=max_problems)
    bpm_series = 60.0 / np.clip(interval_sec, 0.05, 5.0)
    bpm_median = float(np.median(bpm_series)) if bpm_series.size else float(global_bpm)
    bpm_std = float(np.std(bpm_series)) if bpm_series.size else 0.0
    cv_pct = (bpm_std / max(bpm_median, 1.0)) * 100.0
    rng = float(np.max(bpm_series) - np.min(bpm_series)) if bpm_series.size else 0.0
    # Band problem breakdown
    drift = sum(1 for p in problems if p.get("kind") == "drift")
    jitter = sum(1 for p in problems if p.get("kind") == "jitter")
    jumps = sum(1 for p in problems if p.get("kind") == "design_jump")
    return {
        "beat_count": int(beat_times.size),
        "estimated_tempo_bpm": round(float(global_bpm), 2),
        "median_bpm": round(bpm_median, 2),
        "tempo_cv_pct": round(cv_pct, 2),
        "tempo_range_bpm": round(rng, 2),
        "problem_count": len(problems),
        "drift_count": drift,
        "jitter_count": jitter,
        "design_jump_count": jumps,
        "problems": [
            {
                "kind": p.get("kind"),
                "severity": p.get("severity"),
                "score": p.get("score"),
                "start": round(float(p.get("start", 0.0)), 2),
                "end": round(float(p.get("end", 0.0)), 2),
                "reasons": list(p.get("reasons", [])),
            }
            for p in problems
        ],
        "error": "",
    }


def analyze_multiband_session(
    audio_path: str | Path,
    config: AnalysisConfig | None = None,
    presets: Iterable[tuple[str, float | None, float | None, str]] = BAND_PRESETS,
) -> dict[str, Any]:
    """Analyze one track across multiple frequency bands."""
    config = config or AnalysisConfig()
    audio_path = Path(audio_path)
    audio, _ = load_mono(audio_path, config.analysis_sample_rate)
    duration = float(audio.size) / float(config.analysis_sample_rate)

    bands: list[dict[str, Any]] = []
    for label, low, high, desc in presets:
        summary = _band_summary(audio, config, low, high)
        bands.append(
            {
                "label": label,
                "low_hz": low,
                "high_hz": high,
                "description": desc,
                **summary,
            }
        )

    # --- Overall health rating -------------------------------------------------
    # Score bands by problem_count + tempo_cv. Each band contributes up to 100.
    # The final score is the WORST band (conservative — a single unstable group
    # should not be masked by the rest being fine).
    band_scores: list[tuple[str, float]] = []
    for b in bands:
        cv = float(b.get("tempo_cv_pct", 0.0))
        pc = int(b.get("problem_count", 0))
        # High CV and many problems are both bad. Use their sum, clamp at 100.
        score = min(100.0, cv * 2.0 + pc * 3.0)
        band_scores.append((b["label"], score))
    band_scores.sort(key=lambda kv: kv[1], reverse=True)
    worst_label, worst_score = band_scores[0] if band_scores else ("full", 0.0)

    # --- Report lines ---------------------------------------------------------
    lines: list[str] = []
    lines.append(f"多频段排练节奏报告 · 时长 {duration:.1f}s · 音轨 {audio_path.name}")
    lines.append("")
    lines.append("各频段检测结果：")
    lines.append("")
    header = f"{'频段':<6} {'说明':<22} {'节拍':>5} {'BPM':>6} {'CV%':>5} {'Range':>5} {'问题':>5} {'drift':>6} {'jitter':>7}"  # noqa: E501
    lines.append(header)
    lines.append("-" * len(header))
    for b in bands:
        lines.append(
            f"{b['label']:<6} {b['description'][:20]:<22} "
            f"{b['beat_count']:>5} {b['median_bpm']:>6.1f} "
            f"{b['tempo_cv_pct']:>5.1f} {b['tempo_range_bpm']:>5.1f} "
            f"{b['problem_count']:>5} "
            f"{b.get('drift_count', 0):>6} {b.get('jitter_count', 0):>7}"
        )
    lines.append("")
    lines.append(f"综合健康度（取最差频段）：{worst_score:.0f}/100，最不稳定频段：{worst_label}")
    lines.append("")
    for b in bands:
        if b["problem_count"] == 0 or b.get("error"):
            continue
        lines.append(f"—— {b['label']} 频段问题明细 ——")
        for idx, p in enumerate(b["problems"], start=1):
            lines.append(
                f"  {idx}. {p['start']:.1f}s–{p['end']:.1f}s "
                f"[{p['kind']}] score={p['score']:.2f}  "
                f"{p['reasons'][0] if p['reasons'] else ''}"
            )
        lines.append("")
    lines.append(
        "说明：频段 =/= 声部分离，仅用于定位问题集中在哪类频段。"
        "真正的声部级判断需结合听感或 Demucs 等分离工具。"
    )
    report = "\n".join(lines)

    return {
        "analysis_version": "0.3.0",
        "analysis_mode": "multiband",
        "generated_at": datetime.now(UTC).isoformat(),
        "duration": round(duration, 4),
        "audio_file": str(audio_path),
        "bands": bands,
        "overall": {
            "worst_band": worst_label,
            "worst_score": round(worst_score, 1),
            "band_scores": {k: round(v, 1) for k, v in band_scores},
        },
        "report_markdown": report,
    }
