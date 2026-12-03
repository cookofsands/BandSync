"""Tests for uncapped window scoring and drift_ratio metric.

These tests exercise the fixes for three bugs discovered after comparing
the algorithm's ranking against a user's ground-truth self-ranking of
guitar tracks:

  Mas_uerade > 春日影 > 猛独侵袭 > 我的爱是订书机 >
  START_DASH!! > 空之箱 > 打上花火 > Lemon

Bug 1 -- score capped at 3.0:
    ``compute_window_metrics`` caps both drift and jitter scores at 3.0
    (min(3.0, ...)). Real-world values like 20% drift → score 6.7 should
    be able to separate "barely drifting" from "clearly drifting".

Bug 2 -- drift_ratio missing from summary:
    A track with many *small* drift windows (like 猛独侵袭) should get
    flagged differently from a track with few *large* windows (春日影).
    ``drift_ratio`` is the fraction of problem windows that are drift,
    vs jitter.

Bug 3 -- systematic tempo offset not measured:
    A single instrument that is *globally* too fast vs other instruments
    (Mas_uerade) is currently invisible because drift detection only
    looks at local 8-beat windows. We need a global comparison function.
"""

from __future__ import annotations

import numpy as np

from analysis.mono_features import (
    compute_window_metrics,
    select_problem_windows,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_drift_intervals(n: int, start_bpm: float, end_bpm: float) -> np.ndarray:
    """Produce an interval_seconds array that linearly drifts from
    ``start_bpm`` to ``end_bpm`` over ``n`` beats."""
    bpm = np.linspace(start_bpm, end_bpm, n)
    return 60.0 / bpm


def _make_jitter_intervals(n: int, base_bpm: float, jitter_ms: float) -> np.ndarray:
    """Produce intervals at ``base_bpm`` with Gaussian jitter of stddev
    ``jitter_ms``."""
    rng = np.random.default_rng(42)
    base = 60.0 / base_bpm
    return base + rng.normal(0, jitter_ms / 1000.0, size=n)


# ---------------------------------------------------------------------------
# Bug 1: score cap removed
# ---------------------------------------------------------------------------


class TestUncappedScores:
    """Scores should float freely instead of being clipped at 3.0."""

    def test_strong_drift_scores_above_three(self):
        """A window with > 12% drift must return score > 3.0."""
        # 30 beats that linearly go from 60 BPM to 120 BPM over a 20-beat span.
        # The middle 8-beat window covers roughly 74→106 BPM (~32% drift).
        intervals = _make_drift_intervals(30, 60, 120)
        times = np.arange(intervals.size) * 0.5
        windows = compute_window_metrics(times, intervals, window_beats=8, step_beats=1)

        drift_windows = [w for w in windows if w["severity"] == "drift"]
        assert drift_windows, "at least one drift window expected"
        worst = max(drift_windows, key=lambda w: w["score"])
        # Expect uncapped score > 3.0 (drift_pct / 3% threshold)
        assert worst["score"] > 3.0, (
            f"Expected uncapped score > 3.0, got {worst['score']:.2f} "
            f"(drift_pct={worst['drift_pct']:.1f}%)"
        )

    def test_stronger_drift_scores_higher(self):
        """More drift → strictly higher score (no tie at 3.0)."""
        # mild: 60→90 BPM over 30 beats (~50% range change, but spread out)
        mild = _make_drift_intervals(30, 60, 90)
        # strong: 60→150 BPM over 30 beats (much steeper)
        strong = _make_drift_intervals(30, 60, 150)
        t_mild = np.arange(mild.size) * 0.5
        t_strong = np.arange(strong.size) * 0.5

        w_mild = max(
            (w for w in compute_window_metrics(t_mild, mild, window_beats=8, step_beats=1)
             if w["severity"] == "drift"),
            key=lambda w: w["score"],
            default=None,
        )
        w_strong = max(
            (w for w in compute_window_metrics(t_strong, strong, window_beats=8, step_beats=1)
             if w["severity"] == "drift"),
            key=lambda w: w["score"],
            default=None,
        )
        assert w_mild is not None, "mild drift should produce at least one drift window"
        assert w_strong is not None, "strong drift should produce at least one drift window"
        assert w_strong["score"] > w_mild["score"], (
            f"strong drift ({w_strong['score']:.2f}) should beat mild ({w_mild['score']:.2f})"
        )


# ---------------------------------------------------------------------------
# Bug 2: drift_ratio + per_beat summary
# ---------------------------------------------------------------------------


class TestDriftRatio:
    """select_problem_windows should expose per-track aggregate stats."""

    def _make_analysis(self, intervals: np.ndarray):
        """Run the full window→selection path and return problem windows
        plus a small summary dict."""
        times = np.arange(intervals.size) * 0.5
        windows = compute_window_metrics(times, intervals)
        problems = select_problem_windows(windows, maximum_problem_windows=100)
        return problems, windows

    def test_aggregate_summary_has_drift_ratio(self):
        """The summary returned alongside problems must include drift_ratio
        and per_beat_problem_score for track-level ranking."""
        intervals = _make_drift_intervals(60, 100, 110)
        problems, _ = self._make_analysis(intervals)
        # We don't care about exact values; just that a summary callable
        # exists and returns the right keys.
        from analysis.mono_features import summarise_windows
        summary = summarise_windows(problems, total_beats=60)
        assert "drift_ratio" in summary
        assert "per_beat_problem_score" in summary
        assert summary["drift_ratio"] >= 0.0
        assert summary["per_beat_problem_score"] >= 0.0


# ---------------------------------------------------------------------------
# Bug 3: global tempo offset between stems
# ---------------------------------------------------------------------------


class TestStemOffset:
    """Detect when one instrument is systematically offset from the others."""

    def test_two_stems_global_offset(self):
        """If one stem has median BPM 120 and another 135 (+12.5% offset),
        the detector must flag this as a systematic mismatch."""
        from analysis.mono_features import detect_global_tempo_offset

        # fast stem: 135 BPM stable = interval 0.444s
        fast_intervals = np.full(20, 60.0 / 135.0)
        # base stem: 120 BPM stable = interval 0.5s
        base_intervals = np.full(20, 0.5)

        offset = detect_global_tempo_offset(fast_intervals, base_intervals)
        assert offset is not None
        assert abs(offset["relative_pct"]) > 8.0, (
            f"Expected > 8% offset, got {offset['relative_pct']:.1f}%"
        )
        # a has shorter intervals → a is faster
        assert offset["direction"] == "faster"

    def test_two_stems_in_sync(self):
        """Same median BPM → offset is None (no mismatch)."""
        from analysis.mono_features import detect_global_tempo_offset

        a = np.full(20, 0.5)   # 120 BPM
        b = np.full(20, 0.5)   # 120 BPM
        offset = detect_global_tempo_offset(a, b)
        assert offset is None
