"""Deterministic tests for the mono-track rehearsal stability pipeline.

We construct synthetic beat-interval series directly (bypassing beat
detection, which is stochastic in onset-envelope details) and exercise
the window-classification logic. This keeps tests deterministic and
focuses on the part that actually decides what the user sees.
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.config import AnalysisConfig
from analysis.mono_features import (
    beat_interval_series,
    compute_window_metrics,
    running_median,
    select_problem_windows,
)
from analysis.mono_pipeline import analyze_mono_session

# Reusable synthetic beat-time generators.


def _constant_beats(n: int, interval: float = 0.5) -> np.ndarray:
    return np.arange(n, dtype=float) * interval


def _drifting_beats(
    n: int,
    base_interval: float = 0.5,
    drift_per_beat: float = 0.005,
) -> np.ndarray:
    intervals = base_interval + drift_per_beat * np.arange(n - 1, dtype=float)
    return np.concatenate([[0.0], np.cumsum(intervals)])


def _jitter_beats(
    n: int,
    interval: float = 0.5,
    bad_indices: tuple[int, ...] = (12, 13),
    bad_offset: float = 0.15,
) -> np.ndarray:
    """Regular beats with a short *single-beat* jitter burst.

    Only the specified beats are offset; their neighbours stay at the
    baseline interval. This creates genuine peak-vs-median deviation
    without the sustained half-window shift that would look like drift.
    """
    rng = np.random.default_rng(0)
    intervals = np.full(n - 1, interval, dtype=float)
    for i in bad_indices:
        if 0 <= i < intervals.size:
            intervals[i] += bad_offset
    # tiny background jitter (human feel) — only 2 ms scale so it does
    # not dominate the peak deviation.
    intervals += rng.normal(scale=0.002, size=intervals.size)
    return np.concatenate([[0.0], np.cumsum(intervals)])


def _design_jump_beats(
    n: int,
    first_interval: float = 0.5,
    jump_index: int = 15,
    second_interval: float = 0.4,
) -> np.ndarray:
    intervals = np.empty(n - 1, dtype=float)
    intervals[:jump_index] = first_interval
    intervals[jump_index:] = second_interval
    return np.concatenate([[0.0], np.cumsum(intervals)])


# ----- Low-level feature tests --------------------------------------------


def test_running_median_matches_pandas_convention() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = running_median(x, 3)
    assert out.size == 5
    # centred 3-median on the interior is {2, 3, 4}.
    assert np.isclose(out[2], 3.0)


def test_constant_intervals_are_classified_stable() -> None:
    beats = _constant_beats(40, interval=0.5)
    interval_times, interval_sec = beat_interval_series(beats)
    windows = compute_window_metrics(interval_times, interval_sec, window_beats=8, step_beats=2)
    assert windows
    # All windows should be stable (or at least not drift/jitter).
    severities = {w["severity"] for w in windows}
    assert "drift" not in severities
    assert "jitter" not in severities


def test_drifting_intervals_trigger_drift_classification() -> None:
    # 40 beats with a 6 ms/beat drift on a 500 ms base.
    # The drift adds up to ~180 ms across 30 intervals, so later windows
    # should see a clear first-half vs second-half median split.
    beats = _drifting_beats(40, base_interval=0.5, drift_per_beat=0.008)
    interval_times, interval_sec = beat_interval_series(beats)
    windows = compute_window_metrics(
        interval_times,
        interval_sec,
        window_beats=8,
        step_beats=2,
        drift_pct_threshold=3.0,
    )
    # At least one window (typically the later ones where drift accumulates)
    # should be flagged as drift.
    drift_count = sum(1 for w in windows if w["severity"] == "drift")
    assert drift_count >= 1, "expected at least one drift window"


def test_jitter_burst_is_classified_jitter() -> None:
    # Two isolated beats are badly offset (150 ms) while their neighbours
    # remain at baseline — this produces peak-vs-median deviation inside
    # the containing window but no sustained drift.
    beats = _jitter_beats(40, interval=0.5, bad_indices=(12, 13), bad_offset=0.20)
    interval_times, interval_sec = beat_interval_series(beats)
    windows = compute_window_metrics(
        interval_times,
        interval_sec,
        window_beats=8,
        step_beats=2,
        jitter_ms_threshold=45.0,
    )
    jitter_count = sum(1 for w in windows if w["severity"] == "jitter")
    assert jitter_count >= 1, "expected at least one jitter window"


def test_design_jump_is_not_reported_as_problem() -> None:
    beats = _design_jump_beats(40, first_interval=0.5, jump_index=15, second_interval=0.4)
    interval_times, interval_sec = beat_interval_series(beats)
    windows = compute_window_metrics(
        interval_times,
        interval_sec,
        window_beats=8,
        step_beats=2,
        jump_ratio=0.15,
    )
    design_windows = [w for w in windows if w["severity"] == "design_jump"]
    # The jump window should be flagged as design_jump, not drift/jitter.
    assert design_windows, "design_jump windows should be emitted"
    problem = select_problem_windows(windows, maximum_problem_windows=4)
    severities = {p["kind"] for p in problem}
    assert "drift" not in severities or all(
        w["drift_pct"] < 3.0 for w in windows if w["severity"] == "drift"
    )


def test_problem_windows_are_sorted_by_start_time() -> None:
    rng = np.random.default_rng(42)
    # A mix of drift and jitter.
    intervals = np.full(60, 0.5, dtype=float)
    intervals[10:18] += np.linspace(0, 0.15, 8)   # drift near beat 10
    intervals[30:34] += 0.12                       # jitter burst
    intervals += rng.normal(scale=0.002, size=intervals.size)
    beat_times = np.concatenate([[0.0], np.cumsum(intervals)])
    interval_times, interval_sec = beat_interval_series(beat_times)
    windows = compute_window_metrics(
        interval_times,
        interval_sec,
        window_beats=8,
        step_beats=2,
    )
    problems = select_problem_windows(windows, maximum_problem_windows=8)
    assert problems == sorted(problems, key=lambda p: p["start"])


# ----- End-to-end pipeline test (uses synthetic audio) --------------------


def test_pipeline_with_synthetic_audio(tmp_path) -> None:
    """Generate a tiny synthetic WAV with a tempo drift and run the full
    pipeline end-to-end. We use a pure-tone kick pattern constructed
    from numpy so the test has no external audio dependency."""
    sr = 22050
    duration_sec = 30.0
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr

    # Build a kick-like pulse every 0.5 s (120 BPM), with a stronger drift
    # from beat 24 onwards so the second half is clearly accelerating.
    beat_interval = 0.5
    audio = np.zeros_like(t)
    beat_index = 0
    time_cursor = 0.0
    while time_cursor < duration_sec - 0.2:
        interval = beat_interval
        if beat_index >= 24:
            interval = beat_interval * (1.0 - 0.012 * (beat_index - 24))
        sample_idx = int(time_cursor * sr)
        if sample_idx < audio.size:
            local = np.arange(min(int(0.15 * sr), audio.size - sample_idx), dtype=np.float32) / sr
            burst = np.sin(2 * np.pi * 80 * local) * np.exp(-local * 40)
            audio[sample_idx : sample_idx + burst.size] += burst * 0.9
        time_cursor += interval
        beat_index += 1

    wav_path = tmp_path / "drift_demo.wav"
    import soundfile as sf
    sf.write(str(wav_path), audio, sr)

    config = AnalysisConfig()
    result = analyze_mono_session(wav_path, config)

    assert result["analysis_mode"] == "mono"
    assert result["duration"] >= duration_sec - 1.0
    assert result["global_metrics"]["tempo"]["sample_count"] > 0
    drift_problems = [p for p in result["problem_windows"] if p.get("kind") == "drift"]
    assert drift_problems, "expected at least one drift problem window"


def test_pipeline_requires_minimum_duration(tmp_path) -> None:
    """Extremely short audio should still raise AnalysisError, not crash."""
    sr = 22050
    audio = np.zeros(int(5 * sr), dtype=np.float32)
    # sprinkle very weak pulses
    for i in range(5):
        idx = int(i * 0.5 * sr)
        audio[idx] = 0.5
    wav_path = tmp_path / "too_short.wav"
    import soundfile as sf
    sf.write(str(wav_path), audio, sr)

    from analysis.errors import AnalysisError
    with pytest.raises(AnalysisError):
        analyze_mono_session(wav_path)


# ----- Pitch integration tests ---------------------------------------------


def test_pipeline_with_stem_kind_includes_pitch(tmp_path) -> None:
    """When ``stem_kind`` is set to a melody instrument, the result dict
    must include a ``pitch`` sub-dict with key detection and
    vocal_pitch_accuracy results."""
    sr = 22050
    duration_sec = 60.0

    # Build a C-major scale + arpeggio as a clean electric-guitar-like tone
    # (A4=440Hz reference).  Frequencies for C major notes (MIDI 60..72):
    # C4=261.6, D4=293.7, E4=329.6, F4=349.2, G4=392.0, A4=440.0, B4=493.9, C5=523.2

    notes = [261.6, 293.7, 329.6, 349.2, 392.0, 440.0, 493.9, 523.2]
    # 16-bar loop: each note = 0.375s, with a small gap
    audio = np.zeros(int(duration_sec * sr), dtype=np.float32)
    note_dur = 0.4  # seconds
    cursor = 0.0
    bar = 0
    while cursor + note_dur < duration_sec:
        f = notes[bar % len(notes)]
        n_samples = int(note_dur * sr)
        local = np.arange(n_samples, dtype=np.float32) / sr
        # Additive synthesis: fundamental + soft 2nd harmonic (simulates guitar)
        tone = 0.7 * np.sin(2 * np.pi * f * local) + 0.3 * np.sin(2 * np.pi * 2 * f * local)
        # ADSR-ish envelope
        env = np.exp(-local * 5.0) * (1 - np.exp(-local * 50.0))
        segment = tone * env
        start_sample = int(cursor * sr)
        audio[start_sample : start_sample + n_samples] += segment.astype(np.float32) * 0.4
        cursor += note_dur
        bar += 1

    wav_path = tmp_path / "c_major_guitar.wav"
    import soundfile as sf
    sf.write(str(wav_path), audio, sr)

    result = analyze_mono_session(wav_path, stem_kind="guitar")

    # Must have pitch block
    assert "pitch" in result, "pipeline should include 'pitch' block for stem_kind=guitar"
    pitch = result["pitch"]
    assert "key" in pitch
    assert "chroma_pitch" in pitch  # guitar → chroma, not pyin
    assert "chord_roots" in pitch

    # The detected key should be C major (pc 0, mode major)
    key = pitch["key"]
    assert key["root_pc"] == 0, f"expected C major root=0, got {key['root_pc']}"
    assert key["mode"] == "major"
    assert key["confidence"] > 0.3

    # In-key melody → very low wrong% via chroma argmax
    cp = pitch["chroma_pitch"]
    assert cp["valid_frames"] > 100
    assert cp["wrong_ratio"] < 0.25, (
        f"in-key C major melody should have <25% wrong, "
        f"got {cp['wrong_ratio']:.1%}"
    )


def test_pipeline_without_stem_kind_skips_pitch(tmp_path) -> None:
    """Default (mix, no stem_kind) — pipeline should NOT run pitch analysis,
    because a polyphonic mix gives garbage f0 data."""
    sr = 22050
    duration_sec = 15.0
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr

    # Simple kick drum pattern
    audio = np.zeros_like(t)
    beat_interval = 0.5
    time_cursor = 0.0
    while time_cursor < duration_sec - 0.15:
        sample_idx = int(time_cursor * sr)
        local = np.arange(min(int(0.15 * sr), audio.size - sample_idx), dtype=np.float32) / sr
        burst = np.sin(2 * np.pi * 80 * local) * np.exp(-local * 40)
        audio[sample_idx : sample_idx + burst.size] += burst * 0.9
        time_cursor += beat_interval

    wav_path = tmp_path / "mix_demo.wav"
    import soundfile as sf
    sf.write(str(wav_path), audio, sr)

    result = analyze_mono_session(wav_path)

    # No pitch block for default mono mix
    assert "pitch" not in result, (
        "pitch analysis should be skipped for default mix (no stem_kind)"
    )
