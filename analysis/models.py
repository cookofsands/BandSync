"""Small immutable domain models used by the analysis pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class DetectedEvent:
    time: float
    strength: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EventMatch:
    reference_index: int
    target_index: int
    reference_time: float
    target_time: float
    offset_ms: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AudioTrackInfo:
    instrument: str
    path: str
    sample_rate: int
    channels: int
    frames: int
    duration: float
    subtype: str

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)
