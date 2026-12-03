from analysis.config import AnalysisConfig
from analysis.metrics import synchronization_metrics, tempo_metrics
from analysis.models import EventMatch


def match(offset_ms: float, index: int) -> EventMatch:
    return EventMatch(
        reference_index=index,
        target_index=index,
        reference_time=float(index),
        target_time=float(index) + offset_ms / 1_000,
        offset_ms=offset_ms,
    )


def test_synchronization_metrics_preserve_direction_and_coverage() -> None:
    metrics = synchronization_metrics(
        [match(10, 0), match(20, 1), match(30, 2), match(40, 3)],
        target_event_count=8,
        config=AnalysisConfig(),
        reference_event_count=16,
    )

    assert metrics["matched_count"] == 4
    assert metrics["coverage_pct"] == 50.0
    assert metrics["reference_coverage_pct"] == 25.0
    assert metrics["median_offset_ms"] == 25.0
    assert metrics["median_abs_offset_ms"] == 25.0
    assert metrics["within_warning_pct"] == 100.0


def test_empty_metrics_do_not_invent_offsets() -> None:
    metrics = synchronization_metrics([], target_event_count=4, config=AnalysisConfig())

    assert metrics["median_offset_ms"] is None
    assert metrics["matched_count"] == 0
    assert metrics["data_confidence"] == 0.0


def test_tempo_metrics_report_variation() -> None:
    metrics = tempo_metrics([
        {"time": 1.0, "bpm": 120.0},
        {"time": 2.0, "bpm": 120.0},
        {"time": 3.0, "bpm": 126.0},
    ])

    assert metrics["average_bpm"] == 122.0
    assert metrics["tempo_range_bpm"] == 6.0
    assert metrics["tempo_cv_pct"] is not None
