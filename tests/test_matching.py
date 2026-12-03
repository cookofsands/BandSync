from analysis.matching import match_events
from analysis.models import DetectedEvent


def events(*times: float) -> list[DetectedEvent]:
    return [DetectedEvent(time=time, strength=1.0) for time in times]


def test_matches_known_offsets_in_milliseconds() -> None:
    matches = match_events(
        events(0.0, 0.5, 1.0),
        events(0.02, 0.52, 1.08),
        max_distance_ms=100,
    )

    assert len(matches) == 3
    assert [round(match.offset_ms) for match in matches] == [20, 20, 80]


def test_matching_is_one_to_one() -> None:
    matches = match_events(
        events(1.0),
        events(0.98, 1.01),
        max_distance_ms=50,
    )

    assert len(matches) == 1
    assert matches[0].target_index == 1
    assert round(matches[0].offset_ms) == 10


def test_events_outside_window_are_not_forced_to_match() -> None:
    matches = match_events(events(0.0, 1.0), events(0.2, 1.2), max_distance_ms=100)

    assert matches == []


def test_dense_events_preserve_temporal_order() -> None:
    matches = match_events(
        events(0.0, 0.11),
        events(0.09, 0.2),
        max_distance_ms=220,
    )

    assert [match.reference_index for match in matches] == [0, 1]
    assert [match.target_index for match in matches] == [0, 1]
