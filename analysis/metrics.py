"""Transparent statistical metrics; no opaque musical-ability scores."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from analysis.config import AnalysisConfig
from analysis.models import EventMatch


def synchronization_metrics(
    matches: Sequence[EventMatch],
    target_event_count: int,
    config: AnalysisConfig,
    reference_event_count: int | None = None,
) -> dict[str, int | float | None]:
    matched_count = len(matches)
    target_coverage = matched_count / target_event_count if target_event_count else 0.0
    reference_count = reference_event_count if reference_event_count is not None else matched_count
    reference_coverage = matched_count / reference_count if reference_count else 0.0
    conservative_coverage = min(target_coverage, reference_coverage)
    quantity_confidence = min(1.0, matched_count / max(config.minimum_matches * 3, 1))
    data_confidence = float(round(quantity_confidence * min(1.0, conservative_coverage / 0.5), 4))
    base: dict[str, int | float | None] = {
        "matched_count": matched_count,
        "target_event_count": target_event_count,
        "reference_event_count": reference_count,
        "coverage_pct": round(target_coverage * 100.0, 2),
        "reference_coverage_pct": round(reference_coverage * 100.0, 2),
        "data_confidence": data_confidence,
        "median_offset_ms": None,
        "mean_abs_offset_ms": None,
        "median_abs_offset_ms": None,
        "p95_abs_offset_ms": None,
        "offset_std_ms": None,
        "within_good_pct": None,
        "within_warning_pct": None,
    }
    if not matches:
        return base

    offsets = np.asarray([match.offset_ms for match in matches], dtype=float)
    absolute = np.abs(offsets)
    base.update(
        {
            "median_offset_ms": round(float(np.median(offsets)), 2),
            "mean_abs_offset_ms": round(float(np.mean(absolute)), 2),
            "median_abs_offset_ms": round(float(np.median(absolute)), 2),
            "p95_abs_offset_ms": round(float(np.percentile(absolute, 95)), 2),
            "offset_std_ms": round(float(np.std(offsets)), 2),
            "within_good_pct": round(float(np.mean(absolute <= config.good_offset_ms) * 100.0), 2),
            "within_warning_pct": round(
                float(np.mean(absolute <= config.warning_offset_ms) * 100.0), 2
            ),
        }
    )
    return base


def tempo_metrics(tempo_curve: Sequence[dict[str, float]]) -> dict[str, float | int | None]:
    if not tempo_curve:
        return {
            "average_bpm": None,
            "median_bpm": None,
            "tempo_cv_pct": None,
            "tempo_range_bpm": None,
            "sample_count": 0,
        }
    bpm = np.asarray([point["bpm"] for point in tempo_curve], dtype=float)
    average = float(np.mean(bpm))
    return {
        "average_bpm": round(average, 2),
        "median_bpm": round(float(np.median(bpm)), 2),
        "tempo_cv_pct": round(float(np.std(bpm) / average * 100.0), 2) if average else None,
        "tempo_range_bpm": round(float(np.max(bpm) - np.min(bpm)), 2),
        "sample_count": int(bpm.size),
    }
