"""Beat, onset, and local-tempo feature extraction."""

from __future__ import annotations

import librosa
import numpy as np

from analysis.config import AnalysisConfig
from analysis.errors import AnalysisError
from analysis.models import DetectedEvent


def onset_envelope(audio: np.ndarray, config: AnalysisConfig) -> np.ndarray:
    envelope = librosa.onset.onset_strength(
        y=audio,
        sr=config.analysis_sample_rate,
        hop_length=config.hop_length,
        aggregate=np.median,
    )
    peak = float(np.max(envelope)) if envelope.size else 0.0
    return envelope / peak if peak > 0 else envelope


def detect_onsets(audio: np.ndarray, config: AnalysisConfig) -> list[DetectedEvent]:
    envelope = onset_envelope(audio, config)
    frames = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=config.analysis_sample_rate,
        hop_length=config.hop_length,
        backtrack=True,
        units="frames",
        normalize=False,
        delta=config.onset_delta,
        wait=config.onset_wait_frames,
    )
    times = librosa.frames_to_time(
        frames,
        sr=config.analysis_sample_rate,
        hop_length=config.hop_length,
    )
    events = [
        DetectedEvent(time=float(time), strength=float(envelope[int(frame)]))
        for frame, time in zip(frames, times, strict=True)
    ]
    return events


def detect_drum_beats(
    audio: np.ndarray,
    config: AnalysisConfig,
) -> tuple[float, np.ndarray, np.ndarray]:
    envelope = onset_envelope(audio, config)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=envelope,
        sr=config.analysis_sample_rate,
        hop_length=config.hop_length,
        trim=False,
        units="frames",
    )
    beat_times = librosa.frames_to_time(
        beat_frames,
        sr=config.analysis_sample_rate,
        hop_length=config.hop_length,
    ).astype(float)
    if beat_times.size < 4:
        raise AnalysisError(
            "The drums track did not yield enough reliable beats. Try a clearer drum stem."
        )
    tempo_value = float(np.atleast_1d(tempo)[0])
    return tempo_value, beat_times, envelope


def build_tempo_curve(beat_times: np.ndarray) -> list[dict[str, float]]:
    if beat_times.size < 2:
        return []
    intervals = np.diff(beat_times)
    valid = (intervals >= 0.15) & (intervals <= 3.0)
    raw_bpm = np.divide(
        60.0,
        intervals,
        out=np.full_like(intervals, np.nan, dtype=float),
        where=valid,
    )
    curve: list[dict[str, float]] = []
    for index, bpm in enumerate(raw_bpm):
        if not np.isfinite(bpm):
            continue
        start = max(0, index - 2)
        end = min(raw_bpm.size, index + 3)
        smooth_bpm = float(np.nanmedian(raw_bpm[start:end]))
        curve.append({"time": float(beat_times[index + 1]), "bpm": smooth_bpm})
    return curve
