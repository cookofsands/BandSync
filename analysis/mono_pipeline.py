"""End-to-end mono-track rehearsal stability analysis.

Pipeline
--------
1. Load mono audio and resample to the analysis sample rate.
2. Detect beat track; every beat is an independent observation.
3. Build the beat-interval series (seconds between consecutive beats).
4. Slide an 8-beat window across the interval series and classify each
   window as stable / design_jump / drift / jitter.
5. Select the strongest drift/jitter windows as problem windows.

The output dictionary keeps the same top-level keys as the multi-track
pipeline (`AnalysisResult`) so the frontend can render both paths with
the same components. We add an explicit ``analysis_mode: "mono"`` flag
so downstream consumers can tell the two apart.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from analysis.audio import load_mono
from analysis.config import AnalysisConfig
from analysis.mono_features import (
    beat_interval_series,
    compute_window_metrics,
    detect_mono_beats,
    select_problem_windows,
)
from analysis.mono_report import build_mono_report
from analysis.pitch_accuracy import (
    analyze_pitch,
)
from analysis.preprocess import assess_and_trim


def _build_activity_timeline(
    y: np.ndarray, sr: int, bucket_s: float = 2.0, frame_len: int = 2048
) -> list[dict[str, float]]:
    """Short-term RMS time-line aggregated into ``bucket_s`` seconds.

    Each bucket is ``{"time": <bucket_start_s>, "rms_db": <median_db>}``.
    Used for stem-activity visualisation ("which stems are active
    when") and for cross-stem scheduling checks (silent sections where
    one stem drops out completely).
    """
    import librosa

    # Short-term RMS per frame
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=frame_len // 2)[0]
    rms_db = 20.0 * np.log10(rms + 1e-12)
    # Absolute time of each frame (sec)
    frame_times = np.arange(rms.size) * (frame_len // 2) / float(sr)

    if rms_db.size == 0:
        return []

    # Normalise by global median so that timeline visualisation is
    # consistent across stems of different loudness.  We store both the
    # raw dB and the level relative to the stem's own median.
    global_med = float(np.median(rms_db))

    # Bucketise
    buckets: list[dict[str, float]] = []
    t0 = 0.0
    dur = float(len(y)) / float(sr)
    while t0 < dur:
        t1 = t0 + bucket_s
        mask = (frame_times >= t0) & (frame_times < t1)
        if mask.any():
            med = float(np.median(rms_db[mask]))
            p95 = float(np.percentile(rms_db[mask], 95))
            # fraction of frames whose RMS is below 30dB of the bucket max
            peak = float(np.max(rms_db[mask]))
            silent_frac = float(np.mean(rms_db[mask] < peak - 30.0)) if np.isfinite(peak) else 1.0
        else:
            med = global_med - 30.0
            p95 = global_med - 20.0
            silent_frac = 1.0
        buckets.append(
            {
                "time": round(t0, 2),
                "rms_db": round(med, 1),
                "rms_db_p95": round(p95, 1),
                "relative_db": round(med - global_med, 1),  # 相对本 stem 中位
                "silent_fraction": round(silent_frac, 3),  # 该桶里安静帧占比
            }
        )
        t0 = t1
    return buckets


def analyze_mono_session(
    audio_path: str | Path,
    config: AnalysisConfig | None = None,
    *,
    stem_kind: str | None = None,
    global_key: tuple[int, str] | None = None,
) -> dict[str, Any]:
    """Analyse a single mixed-rehearsal audio track.

    Parameters
    ----------
    audio_path:
        Path to a single WAV/MP3/M4A file. The backend is responsible for
        converting non-WAV uploads to a 22050 Hz mono WAV before this
        function is invoked.
    config:
        Optional analysis configuration. Defaults to ``AnalysisConfig()``.
    stem_kind:
        Optional.  When set to a melody instrument
        (``"vocals"``, ``"guitar"``, ``"bass"``, ``"piano"``), the
        pipeline also runs pitch/intonation analysis and includes a
        ``"pitch"`` sub-dict in the result.  Omit for full-mix tracks
        where pitch detection would be meaningless.
    global_key:
        Optional ``(root_pc, mode)`` tuple.  When provided, pitch
        accuracy is judged against this GROUP-level tonality instead
        of per-stem KS detection.  See :func:`pitch_accuracy.detect_virtual_mix_key`.
    """
    config = config or AnalysisConfig()
    audio_path = Path(audio_path)
    audio, _ = load_mono(audio_path, config.analysis_sample_rate)

    # --- 预处理：开头/结尾 trim + 录音质量评估 -----------------------------
    audio, quality = assess_and_trim(
        audio,
        config.analysis_sample_rate,
        stem_kind=stem_kind,
    )
    duration = float(audio.size) / float(config.analysis_sample_rate)

    global_tempo_bpm, beat_times = detect_mono_beats(audio, config)
    interval_times, interval_sec = beat_interval_series(beat_times)

    # --- ① Stem activity timeline (2s buckets, post-trim) ------------------
    activity = _build_activity_timeline(audio, config.analysis_sample_rate, bucket_s=2.0)

    windows = compute_window_metrics(
        interval_times,
        interval_sec,
        window_beats=8,
        step_beats=2,
    )
    problems = select_problem_windows(
        windows, maximum_problem_windows=config.maximum_problem_windows
    )

    # --- Aggregate global tempo statistics for display only ----------------
    bpm_series = 60.0 / np.clip(interval_sec, 0.05, 5.0)
    bpm_median = float(np.median(bpm_series)) if bpm_series.size else global_tempo_bpm
    bpm_std = float(np.std(bpm_series)) if bpm_series.size else 0.0

    quality_warnings: list[str] = []
    if duration < 30.0:
        quality_warnings.append("录音较短（< 30 秒），粗粒度趋势判断的证据有限。")
    if bpm_std / max(bpm_median, 1.0) > 0.15:
        quality_warnings.append("整体节奏变异较大，提示录音中可能包含速度设计变化或演奏不稳定。")
    if bpm_series.size < 20:
        quality_warnings.append("有效 beat 数量较少（< 20），结论仅供参考。")

    result: dict[str, Any] = {
        "analysis_version": "0.2.0",
        "analysis_mode": "mono",
        "generated_at": datetime.now(UTC).isoformat(),
        "duration": round(duration, 4),
        "reference": {
            "instrument": "mix",
            "method": "beat-track stability on mixed mono",
            "estimated_tempo_bpm": round(global_tempo_bpm, 2),
            "beat_count": int(beat_times.size),
            "onset_count": 0,
        },
        "global_metrics": {
            "tempo": {
                "average_bpm": round(bpm_median, 2),
                "median_bpm": round(bpm_median, 2),
                "tempo_cv_pct": round(bpm_std / max(bpm_median, 1.0) * 100.0, 2),
                "tempo_range_bpm": round(
                    float(np.max(bpm_series) - np.min(bpm_series)) if bpm_series.size else 0.0,
                    2,
                ),
                "sample_count": int(bpm_series.size),
            },
            "tracks": {},
            "onset_counts": {},
        },
        "tempo_curve": [
            {"time": float(interval_times[i]), "bpm": float(bpm_series[i])}
            for i in range(interval_times.size)
        ],
        # ① stem 活跃度时间线（2s 桶）。Roselia / Invent / Queen 锐评反复
        # 问"哪个 stem 什么时候进/出"，这个字段就是答案。
        "activity_timeline": activity,
        "match_series": {},
        "windows": [
            {
                "start": float(w["start"]),
                "end": float(w["end"]),
                "tempo": {
                    "average_bpm": None,
                    "median_bpm": None,
                    "tempo_cv_pct": float(w["interval_cv_pct"]),
                    "tempo_range_bpm": None,
                    "sample_count": int(w["window_beats"]),
                },
                "tracks": {},
                "score": float(w["score"]),
                "reasons": list(w["reasons"]),
                "confidence": 0.8,
                "severity": w["severity"],
                "drift_pct": float(w["drift_pct"]),
                "jitter_mad_ms": float(w["jitter_mad_ms"]),
                "max_jump_ratio": float(w["max_jump_ratio"]),
            }
            for w in windows
        ],
        "problem_windows": problems,
        "quality": {
            "warnings": quality_warnings,
            "recording": {
                "grade": quality.grade,
                "env_type": quality.env_type,
                "env_label": quality.env_label,
                "env_confidence": round(quality.env_confidence, 2),
                "rms_db_median": round(quality.rms_db_median, 1),
                "dyn_range_db": round(quality.dyn_range_db, 1),
                "low_energy_ratio": round(quality.low_energy_ratio, 3),
                "spectral_centroid_hz": round(quality.spectral_centroid_hz, 0),
                "headroom_db": round(quality.headroom_db, 1),
                "speech_ratio": round(quality.speech_ratio, 3),
                "trimmed_head_s": round(quality.trimmed_head_s, 1),
                "trimmed_tail_s": round(quality.trimmed_tail_s, 1),
                "kept_s": round(quality.kept_s, 1),
            },
            "scope": (
                "Mixed mono-track analysis. Reports drift (tempo "
                "systematically growing/shrinking) and jitter (beat "
                "interval instability) at a ±2–5 s window granularity. "
                "Does not judge wrong notes, musical intent, or responsibility."
            ),
        },
        "config": config.to_dict(),
    }
    result["template_report"] = build_mono_report(result)

    # --- Optional pitch/intonation analysis ---------------------------------
    if stem_kind is not None:
        try:
            pitch_result = analyze_pitch(
                audio_y_sr=(audio, config.analysis_sample_rate),
                stem_kind=stem_kind,
                global_key=global_key,
            )
            result["pitch"] = pitch_result
        except Exception as exc:  # pragma: no cover — defensive
            result["pitch"] = {"error": str(exc)}

    return result
