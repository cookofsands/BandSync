"""Centralized, serializable analysis configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    analysis_sample_rate: int = 22_050
    hop_length: int = 256
    onset_delta: float = 0.07
    onset_wait_frames: int = 2
    match_window_ms: float = 120.0
    window_beats: int = 16
    minimum_matches: int = 4
    good_offset_ms: float = 25.0
    warning_offset_ms: float = 45.0
    bad_offset_ms: float = 75.0
    minimum_coverage_pct: float = 20.0
    tempo_cv_warning_pct: float = 3.5
    maximum_problem_windows: int = 8

    def __post_init__(self) -> None:
        if self.analysis_sample_rate < 8_000:
            raise ValueError("analysis_sample_rate must be at least 8000 Hz")
        if self.hop_length <= 0 or self.window_beats < 4:
            raise ValueError("hop_length must be positive and window_beats must be at least 4")
        if not 0 < self.good_offset_ms <= self.warning_offset_ms <= self.bad_offset_ms:
            raise ValueError("timing thresholds must be positive and ordered")
        if self.match_window_ms <= 0 or self.minimum_matches < 1:
            raise ValueError("matching settings are invalid")
        if not 0 <= self.minimum_coverage_pct <= 100:
            raise ValueError("minimum_coverage_pct must be between 0 and 100")

    @classmethod
    def from_json(cls, path: str | Path) -> AnalysisConfig:
        with Path(path).open(encoding="utf-8") as file:
            return cls(**json.load(file))

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)
