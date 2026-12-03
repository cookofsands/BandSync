"""End-to-end drum-referenced multitrack analysis pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from analysis.audio import inspect_tracks, load_mono
from analysis.config import AnalysisConfig
from analysis.features import build_tempo_curve, detect_drum_beats, detect_onsets
from analysis.matching import match_events
from analysis.metrics import synchronization_metrics, tempo_metrics
from analysis.models import DetectedEvent, EventMatch
from analysis.report import build_template_report


def _slice_matches(matches: Sequence[EventMatch], start: float, end: float) -> list[EventMatch]:
    return [match for match in matches if start <= match.reference_time < end]


def _window_analysis(
    beat_times: np.ndarray,
    tempo_curve: list[dict[str, float]],
    reference_events: Sequence[DetectedEvent],
    matches_by_track: Mapping[str, list[EventMatch]],
    target_events_by_track: Mapping[str, list[DetectedEvent]],
    config: AnalysisConfig,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    if beat_times.size < 2:
        return windows

    for beat_index in range(0, beat_times.size - 1, config.window_beats):
        end_index = min(beat_index + config.window_beats, beat_times.size - 1)
        start = float(beat_times[beat_index])
        end = float(beat_times[end_index])
        if end <= start:
            continue

        local_tempo = [point for point in tempo_curve if start <= point["time"] < end]
        local_tempo_metrics = tempo_metrics(local_tempo)
        track_metrics: dict[str, dict[str, int | float | None]] = {}
        reasons: list[str] = []
        evidence_confidences: list[float] = []
        score = 0.0

        tempo_cv = local_tempo_metrics.get("tempo_cv_pct")
        if isinstance(tempo_cv, (int, float)):
            tempo_score = float(tempo_cv) / config.tempo_cv_warning_pct
            score = max(score, tempo_score)
            if tempo_cv >= config.tempo_cv_warning_pct:
                reasons.append(f"鼓轨局部速度波动 {tempo_cv:.1f}%")
                tempo_samples = int(local_tempo_metrics.get("sample_count") or 0)
                evidence_confidences.append(min(1.0, tempo_samples / config.window_beats))

        local_reference_count = sum(1 for event in reference_events if start <= event.time < end)
        for instrument, all_matches in matches_by_track.items():
            local_matches = _slice_matches(all_matches, start, end)
            local_target_count = sum(
                1 for event in target_events_by_track[instrument] if start <= event.time < end
            )
            metrics = synchronization_metrics(
                local_matches,
                local_target_count,
                config,
                reference_event_count=local_reference_count,
            )
            track_metrics[instrument] = metrics
            median_abs = metrics.get("median_abs_offset_ms")
            matched_count = int(metrics["matched_count"] or 0)
            if isinstance(median_abs, (int, float)) and matched_count >= config.minimum_matches:
                sync_score = float(median_abs) / config.warning_offset_ms
                score = max(score, sync_score)
                if median_abs >= config.warning_offset_ms:
                    reasons.append(f"{instrument} 与鼓轨中位绝对偏移 {median_abs:.1f}ms")
                    evidence_confidences.append(float(metrics["data_confidence"] or 0.0))

        windows.append(
            {
                "start": round(start, 4),
                "end": round(end, 4),
                "tempo": local_tempo_metrics,
                "tracks": track_metrics,
                "score": round(score, 4),
                "reasons": reasons,
                "confidence": round(min(evidence_confidences), 4) if evidence_confidences else 0.0,
                # P1-3: evidence quality — how much of each track's onsets
                # were *actually matched* inside this window, and how many
                # onsets were there in the first place?  Low values mean the
                # score is a statistical fluke (e.g. only 2 onsets inside an
                # empty-guitar 1s stretch that happens to have a 150ms offset).
                # Downstream `_problem_windows` uses this factor to re-tier
                # severity: severity = "high" only when `score × evidence ≳ 1.5`.
                "_matched_counts": {
                    k: int(v.get("matched_count", 0) or 0) for k, v in track_metrics.items()
                },
                "_coverage_pcts": {
                    k: float(v.get("coverage_pct", 0.0) or 0.0) for k, v in track_metrics.items()
                },
            }
        )
    return windows


def _evidence_factor(window: dict[str, Any]) -> float:
    """P1-3: scalar down-weight applied to ``score`` before severity tiering.

    Rationale: ``score`` alone is purely a magnitude-of-offset / drift
    number.  If that 150 ms offset is observed over only **2 matched onsets**
    inside an otherwise-empty 1 s stretch, it is a fluke, not a "problem
    window".  ``_evidence_factor`` rewards:

    - enough matched onsets per instrument (quantity floor: ≥6),
    - and a reasonable coverage (% of target onsets in the window matched).

    Design choice — conservative, no over-penalty:

        coverage_term   = min(1.0, coverage_pct / 50)
        quantity_term   = min(1.0, matched_count / 6)
        per_instr_factor = min(coverage_term, quantity_term)      ← conservative min
        evidence_factor  = mean(per_instr_factor across instruments)

    Minimum possible factor ≈ 0.27 (only one instrument, 2 matched, 30% coverage)
    — a score of 1.8 would still tier "medium" (not "low"), so this never
    flat-out hides real problems, it only prevents empty-stretch false alarms
    from jumping straight to "high".
    """
    matched = window.get("_matched_counts", {}) or {}
    covs = window.get("_coverage_pcts", {}) or {}
    if not matched:
        return 0.5  # neutral fallback
    instr_factors: list[float] = []
    for instr, n in matched.items():
        cov_pct = float(covs.get(instr, 0.0) or 0.0)
        cov_term = min(1.0, cov_pct / 50.0)
        quant_term = min(1.0, n / 6.0)
        instr_factors.append(min(cov_term, quant_term))
    if not instr_factors:
        return 0.5
    return float(np.mean(instr_factors))


def _problem_windows(
    windows: Sequence[dict[str, Any]],
    config: AnalysisConfig,
) -> list[dict[str, Any]]:
    candidates = [window for window in windows if window["reasons"]]
    strongest = sorted(candidates, key=lambda item: item["score"], reverse=True)[
        : config.maximum_problem_windows
    ]
    output: list[dict[str, Any]] = []
    for index, window in enumerate(sorted(strongest, key=lambda item: item["start"]), start=1):
        score = float(window["score"])
        # P1-3: apply evidence factor before severity tiering.
        evidence = _evidence_factor(window)
        effective = score * evidence
        if effective >= 1.5:
            severity = "high"
        elif effective >= 1.0:
            severity = "medium"
        else:
            severity = "low"
        output.append(
            {
                "id": f"problem-{index}",
                "start": window["start"],
                "end": window["end"],
                "severity": severity,
                "score": round(score, 4),
                # Effective (score × evidence) — what *actually* drives tiering.
                "effective_score": round(effective, 4),
                "evidence_confidence": round(evidence, 4),
                "reasons": window["reasons"],
                "confidence": window["confidence"],
            }
        )
    return output


def analyze_session(
    track_paths: Mapping[str, str | Path],
    config: AnalysisConfig | None = None,
) -> dict[str, Any]:
    config = config or AnalysisConfig()
    track_info = inspect_tracks(track_paths)
    durations = [info.duration for info in track_info.values()]
    duration = min(durations)
    warnings: list[str] = []
    if max(durations) - min(durations) > 0.25:
        warnings.append("轨道时长相差超过 250ms，请确认它们从同一 DAW 时间点导出")

    drum_audio, _ = load_mono(track_paths["drums"], config.analysis_sample_rate)
    estimated_tempo, beat_times, _ = detect_drum_beats(drum_audio, config)
    drum_events = detect_onsets(drum_audio, config)
    del drum_audio

    tempo_curve = build_tempo_curve(beat_times)
    matches_by_track: dict[str, list[EventMatch]] = {}
    target_events_by_track: dict[str, list[DetectedEvent]] = {}
    global_track_metrics: dict[str, dict[str, int | float | None]] = {}
    onset_counts: dict[str, int] = {"drums": len(drum_events)}

    for instrument in ("bass", "guitar"):
        if instrument not in track_paths:
            continue
        audio, _ = load_mono(track_paths[instrument], config.analysis_sample_rate)
        target_events = detect_onsets(audio, config)
        del audio
        matches = match_events(drum_events, target_events, config.match_window_ms)
        matches_by_track[instrument] = matches
        target_events_by_track[instrument] = target_events
        onset_counts[instrument] = len(target_events)
        metrics = synchronization_metrics(
            matches,
            len(target_events),
            config,
            reference_event_count=len(drum_events),
        )
        global_track_metrics[instrument] = metrics
        target_coverage = float(metrics["coverage_pct"] or 0.0)
        reference_coverage = float(metrics["reference_coverage_pct"] or 0.0)
        if min(target_coverage, reference_coverage) < config.minimum_coverage_pct:
            warnings.append(
                f"{instrument} 与鼓轨的双向匹配覆盖率低于 "
                f"{config.minimum_coverage_pct:.0f}%，同步结论可信度有限"
            )

    global_tempo_metrics = tempo_metrics(tempo_curve)
    windows = _window_analysis(
        beat_times,
        tempo_curve,
        drum_events,
        matches_by_track,
        target_events_by_track,
        config,
    )
    problems = _problem_windows(windows, config)

    result: dict[str, Any] = {
        "analysis_version": "0.1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "duration": round(duration, 4),
        "reference": {
            "instrument": "drums",
            "method": "dynamic drum beat grid and shared transient matching",
            "estimated_tempo_bpm": round(estimated_tempo, 2),
            "beat_count": int(beat_times.size),
            "onset_count": len(drum_events),
        },
        "tracks": {name: info.to_dict() for name, info in track_info.items()},
        "global_metrics": {
            "tempo": global_tempo_metrics,
            "tracks": global_track_metrics,
            "onset_counts": onset_counts,
        },
        "tempo_curve": tempo_curve,
        "match_series": {
            instrument: [match.to_dict() for match in matches]
            for instrument, matches in matches_by_track.items()
        },
        "windows": windows,
        "problem_windows": problems,
        "quality": {
            "warnings": warnings,
            "scope": (
                "The analysis measures drum tempo stability and temporal proximity of shared "
                "transients. It does not determine wrong notes, musical intent, or responsibility."
            ),
        },
        "config": config.to_dict(),
    }
    result["template_report"] = build_template_report(result)
    return result
