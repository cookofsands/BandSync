"""Mono-track rehearsal stability features.

Design principles
-----------------
We deliberately avoid a single "global BPM truth". Instead we treat every
detected beat as an independent observation and compare each beat interval
against two sliding baselines (short / long) to separate four distinct
signal shapes:

1. Natural micro-jitter  (random noise around a stable baseline)
2. Local jitter burst    (1-3 beats depart from baseline)
3. Drift                 (beat intervals systematically grow or shrink)
4. Intentional tempo change  (a jump that stabilises at a new level)

We only emit problem windows for (2) and (3). (1) is treated as normal
"human" playing, and (4) is flagged as informational only so that the
user is not wrongly advised to audition a passage that was written this way.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from analysis.config import AnalysisConfig
from analysis.errors import AnalysisError

# --- Band-pass helper ------------------------------------------------------


def bandpass_filter(
    audio: np.ndarray,
    sr: int,
    low_hz: float | None = None,
    high_hz: float | None = None,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass (or lowpass/highpass) to audio.

    Pass ``low_hz`` and ``high_hz`` for bandpass, only one for low/high-pass.
    Designed to be safe for short buffers (returns the same length).
    """
    from scipy.signal import butter, sosfiltfilt

    if audio.size < 16 or (low_hz is None and high_hz is None):
        return audio.astype(float, copy=False)
    nyq = sr / 2.0
    freqs: list[float] = []
    btype = "bandpass"
    if low_hz is not None and high_hz is not None:
        if low_hz <= 0 or high_hz >= nyq or low_hz >= high_hz:
            return audio.astype(float, copy=False)
        freqs = [low_hz / nyq, high_hz / nyq]
    elif low_hz is not None:
        if low_hz <= 0 or low_hz >= nyq:
            return audio.astype(float, copy=False)
        freqs = [low_hz / nyq]
        btype = "highpass"
    elif high_hz is not None:
        if high_hz >= nyq:
            return audio.astype(float, copy=False)
        freqs = [high_hz / nyq]
        btype = "lowpass"
    sos = butter(order, freqs, btype=btype, output="sos")
    # sosfiltfilt requires signal length > padlen (= 3*order for SOS);
    # fall back to plain pass on very short buffers.
    if audio.size <= 3 * order * 2:
        return audio.astype(float, copy=False)
    return sosfiltfilt(sos, audio.astype(float))


# --- Beat detection --------------------------------------------------------


def detect_mono_beats(
    audio: np.ndarray,
    config: AnalysisConfig,
) -> tuple[float, np.ndarray]:
    """Detect beats on a mixed mono track.

    Returns
    -------
    global_tempo_bpm : float
        A single global tempo estimate for display only. Never used in
        threshold calculations.
    beat_times : np.ndarray
        Beat timestamps in seconds, shape (n_beats,).
    """
    import librosa

    envelope = librosa.onset.onset_strength(
        y=audio,
        sr=config.analysis_sample_rate,
        hop_length=config.hop_length,
        aggregate=np.median,
    )
    if envelope.size == 0:
        raise AnalysisError("Mixed track did not yield an onset envelope.")
    tempo_value, beat_frames = librosa.beat.beat_track(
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
    if beat_times.size < 8:
        raise AnalysisError(
            "Mixed track did not yield enough reliable beats (need >= 8). "
            "The recording may be too short or not have a detectable drum pulse."
        )
    return float(np.atleast_1d(tempo_value)[0]), beat_times


def detect_band_beats(
    audio: np.ndarray,
    config: AnalysisConfig,
    low_hz: float | None = None,
    high_hz: float | None = None,
) -> tuple[float, np.ndarray]:
    """Detect beats on a specific frequency band (e.g. drum range / guitar range).

    For broadband audio we delegate to the standard mel-based ``detect_mono_beats``.
    For narrow bands (low / mid / high) we use a local-energy onset envelope
    instead of the mel-spectrogram one, because librosa's mel bins below
    ~800 Hz collapse to a single bin on 22050 Hz audio and produce all-zero
    envelopes for low-frequency bands on real Bilibili rehearsal recordings.

    Falls back gracefully to full-band detection if the band would be invalid
    (bad edges or empty).
    """
    import librosa

    narrow = low_hz is not None or high_hz is not None
    if not narrow:
        return detect_mono_beats(audio, config)

    audio_band = bandpass_filter(
        audio,
        sr=config.analysis_sample_rate,
        low_hz=low_hz,
        high_hz=high_hz,
    )
    # Fallback if filtering produced a near-silent signal.
    rms = float(np.sqrt(np.mean(audio_band**2))) if audio_band.size else 0.0
    if rms < 1e-5:
        audio_band = audio

    # --- Band-specific onset envelope: short-time energy + spectral flux ---
    sr = config.analysis_sample_rate
    hop = config.hop_length
    frame = hop * 2  # ~23ms frame at 22050 Hz
    if audio_band.size < frame * 4:
        # Signal too short even for band detection; try plain beat track.
        return detect_mono_beats(audio, config)
    # Short-time energy on the filtered signal, scaled to match the
    # magnitude of librosa's onset_strength so the default beat_track
    # thresholds remain stable.
    n_frames = 1 + (audio_band.size - frame) // hop
    energy = np.zeros(n_frames, dtype=float)
    for i in range(n_frames):
        seg = audio_band[i * hop : i * hop + frame]
        energy[i] = float(np.sqrt(np.mean(seg**2)))
    # Square-root of energy emphasizes transients.
    envelope = np.sqrt(energy + 1e-8)
    # Robust local-max boost: subtract running minimum to kill slow drift.
    half_w = max(2, frame // hop)
    for i in range(n_frames):
        lo = max(0, i - half_w)
        hi = min(n_frames, i + half_w + 1)
        envelope[i] -= float(np.min(envelope[lo:hi]))
    if envelope.max() <= 0:
        # Nothing useful in this band — fall back to full-band detection.
        return detect_mono_beats(audio, config)

    tempo_value, beat_frames = librosa.beat.beat_track(
        onset_envelope=envelope,
        sr=sr,
        hop_length=hop,
        trim=False,
        units="frames",
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop).astype(float)
    if beat_times.size < 4:
        # Very sparse signal — try again on full band rather than fail hard.
        return detect_mono_beats(audio, config)
    return float(np.atleast_1d(tempo_value)[0]), beat_times


# --- Beat interval derived signals ---------------------------------------


def beat_interval_series(
    beat_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert beat times to interval seconds and per-interval BPM.

    Returns
    -------
    interval_times : np.ndarray
        Timestamp at which each interval is centred (midpoint of two beats).
    interval_sec : np.ndarray
        Length of each interval, shape (n_beats - 1,).
    """
    if beat_times.size < 2:
        return np.array([]), np.array([])
    interval_sec = np.diff(beat_times).astype(float)
    interval_times = (beat_times[:-1] + beat_times[1:]) / 2.0
    return interval_times, interval_sec


def running_median(x: np.ndarray, window: int) -> np.ndarray:
    """Centred running median with same-length output (nan-padded edges)."""
    if x.size == 0:
        return x
    half = window // 2
    out = np.full(x.shape, np.nan, dtype=float)
    for idx in range(x.size):
        start = max(0, idx - half)
        end = min(x.size, idx + half + 1)
        out[idx] = float(np.median(x[start:end]))
    return out


# --- Window metrics -------------------------------------------------------


def compute_window_metrics(
    interval_times: np.ndarray,
    interval_sec: np.ndarray,
    window_beats: int = 8,
    step_beats: int = 2,
    jitter_ms_threshold: float = 45.0,
    drift_pct_threshold: float = 3.0,
    jump_ratio: float = 0.20,
    post_jump_stabilise_beats: int = 4,
    jitter_min_samples: int = 4,
) -> list[dict[str, float | int | str]]:
    """Compute per-window stability metrics.

    Each window is classified as one of:
      - "stable"            : no meaningful anomaly
      - "design_jump"       : tempo jumped but stabilised (informational only)
      - "drift"             : window halves have significantly different medians
                              (accelerating / decelerating)
      - "jitter"            : beat interval range inside the window is much
                              larger than what the window median explains
    """
    results: list[dict[str, float | int | str]] = []
    n = interval_sec.size
    if n == 0:
        return results

    for start in range(0, max(0, n - window_beats + 1), step_beats):
        end = start + window_beats
        seg = interval_sec[start:end]
        seg_times = interval_times[start:end]

        seg_median = float(np.median(seg))
        if seg_median <= 0:
            continue

        # --- Drift detection --------------------------------------------------
        # Split the window in halves and compare their medians. If the halves
        # disagree substantially, the window is systematically accelerating
        # or decelerating (i.e. the drummer is drifting away from a steady
        # pace rather than the composer changing the tempo elsewhere).
        half = window_beats // 2
        first_half_median = float(np.median(seg[:half]))
        second_half_median = float(np.median(seg[half:]))
        drift_pct = abs(second_half_median - first_half_median) / max(seg_median, 1e-9) * 100.0

        # --- Jitter detection -------------------------------------------------
        # We compare the lower 75% of the window (the "steady majority")
        # against the upper outliers. The lower quartile median is robust
        # to a couple of bad beats and gives us a trustworthy baseline.
        seg_sorted = np.sort(seg)
        cutoff = max(1, int(len(seg_sorted) * 0.75))
        lower_median = float(np.median(seg_sorted[:cutoff]))
        upper_max = float(seg_sorted[-1])
        peak_dev_ms = abs(upper_max - lower_median) * 1000.0
        mad_ms = float(np.median(np.abs(seg - seg_median))) * 1000.0

        # Jump detection (single-beat intervals only).
        # We look for exactly *one* interval that deviates sharply from its
        # predecessor. Multiple consecutive large jumps are not a design
        # tempo change — they are jitter.
        big_jump_count = 0
        max_jump = 0.0
        for i in range(max(0, start + 1), end):
            prev = interval_sec[i - 1]
            curr = interval_sec[i]
            if prev > 0:
                ratio = abs(curr - prev) / prev
                if ratio > jump_ratio:
                    big_jump_count += 1
                    max_jump = max(max_jump, ratio)
        if big_jump_count == 0:
            max_jump = 0.0

        # Stabilisation after a potential jump:
        # only consider it a design jump when exactly *one* interval jumps
        # and the region following the window stabilises.
        jump_is_design = False
        if big_jump_count == 1 and end + post_jump_stabilise_beats <= n:
            tail = interval_sec[end : end + post_jump_stabilise_beats]
            if tail.size >= 2:
                tail_cv = float(np.std(tail) / max(np.mean(tail), 1e-9))
                if tail_cv < 0.05:  # stabilised under 5% cv
                    jump_is_design = True

        # Window CV as an overall "human-ness" indicator.
        seg_mean = float(np.mean(seg))
        seg_cv = float(np.std(seg) / max(seg_mean, 1e-9))

        # --- Classification --------------------------------------------------
        severity: str
        score = 0.0
        reasons: list[str] = []

        # Count how many beats in this window are outliers (> 2 sigma from
        # the lower-quartile baseline). Few outliers = jitter; many outliers
        # = sustained drift or jump.
        baseline = lower_median
        outlier_count = int(np.sum(np.abs(seg - baseline) > 0.04))

        if jump_is_design:
            severity = "design_jump"
            score = 0.3
            prev_interval = (
                float(interval_sec[max(0, start - 1)]) * 1000.0
                if start > 0
                else seg_median * 1000.0
            )
            reasons.append(f"检测到速度设计变化，拍间隔在 {prev_interval:.0f}ms 附近跳变后稳定")
        elif peak_dev_ms >= jitter_ms_threshold and outlier_count <= max(3, window_beats // 2):
            # A small number of outlier beats dominate the peak deviation —
            # treat as local jitter even if the halves slightly disagree.
            severity = "jitter"
            # Use a MAD-weighted score: when outliers are sparse, peak_dev
            # overstates the problem; MAD captures the "typical" deviation.
            outlier_frac = outlier_count / window_beats
            effective_ms = mad_ms + (peak_dev_ms - mad_ms) * outlier_frac
            score = effective_ms / max(jitter_ms_threshold, 1e-6)
            reasons.append(f"此窗口拍间隔极值偏离中位数 {peak_dev_ms:.1f}ms，节奏稳定性下降")
        elif drift_pct >= drift_pct_threshold:
            severity = "drift"
            score = drift_pct / max(drift_pct_threshold, 1e-6)
            direction = "渐慢" if second_half_median > first_half_median else "渐快"
            reasons.append(
                f"此窗口后半段拍间隔较前半段{'更短' if direction == '渐快' else '更长'}，"
                f"偏离 {drift_pct:.1f}%，存在持续{direction}"
            )
        elif peak_dev_ms >= jitter_ms_threshold:
            severity = "jitter"
            # Same MAD-weighted formula for consistency
            outlier_frac = outlier_count / window_beats
            effective_ms = mad_ms + (peak_dev_ms - mad_ms) * outlier_frac
            score = effective_ms / max(jitter_ms_threshold, 1e-6)
            reasons.append(f"此窗口拍间隔极值偏离中位数 {peak_dev_ms:.1f}ms，节奏稳定性下降")
        else:
            severity = "stable"
            score = 0.0

        results.append(
            {
                "start": float(seg_times[0]),
                "end": float(seg_times[-1]),
                "start_index": int(start),
                "end_index": int(end - 1),
                "window_beats": int(end - start),
                "median_interval_ms": seg_median * 1000.0,
                "drift_pct": drift_pct,
                "jitter_peak_dev_ms": peak_dev_ms,
                "jitter_mad_ms": mad_ms,
                "max_jump_ratio": max_jump,
                "interval_cv_pct": seg_cv * 100.0,
                "severity": severity,
                "score": float(score),
                "reasons": reasons,
            }
        )
    return results


def select_problem_windows(
    windows: Sequence[dict[str, float | int | str]],
    maximum_problem_windows: int = 8,
) -> list[dict[str, float | int | str]]:
    """Pick the most informative windows while keeping them time-ordered.

    Design-jump windows never appear in the problem list (they are
    informational only). Drift and jitter windows are ranked by score.
    """
    candidates = [
        w for w in windows if w.get("severity") in {"drift", "jitter"} and w.get("score", 0.0) > 0.5
    ]
    if not candidates:
        return []
    strongest = sorted(candidates, key=lambda item: float(item["score"]), reverse=True)[
        :maximum_problem_windows
    ]
    output: list[dict[str, float | int | str]] = []
    ordered = sorted(strongest, key=lambda item: float(item["start"]))
    for index, window in enumerate(ordered, start=1):
        score = float(window["score"])
        # Uncapped scores reach 6-8 for serious issues; recalibrate levels
        if window["severity"] == "drift":
            level = "high" if score >= 4.0 else "medium" if score >= 2.0 else "low"
        else:
            level = "high" if score >= 4.0 else "medium" if score >= 2.0 else "low"
        output.append(
            {
                "id": f"problem-{index}",
                "start": float(window["start"]),
                "end": float(window["end"]),
                "severity": level,
                "kind": window["severity"],
                "score": score,
                "reasons": list(window["reasons"]),
                "drift_pct": float(window["drift_pct"]),
                "jitter_mad_ms": float(window["jitter_mad_ms"]),
            }
        )
    return output


# ---------------------------------------------------------------------------
# Track-level summary
# ---------------------------------------------------------------------------


def summarise_windows(
    problem_windows: Sequence[dict],
    total_beats: int,
) -> dict[str, float | int]:
    """Aggregate track-level stability metrics from a list of problem windows.

    Produces the following summary fields used for ranking tracks
    against each other (important after removing the score cap):

    - ``problem_count``:        number of problem windows kept
    - ``drift_count`` / ``jitter_count``
    - ``drift_ratio``:          fraction of problem windows that are drift
    - ``top8_avg_score``:       mean of the 8 highest raw (uncapped) scores
    - ``max_score``:            single worst window score
    - ``sum_score``:            total accumulated badness across all windows
    - ``per_beat_problem_score``:
        ``sum_score / total_beats`` — normalised score; comparable across
        tracks of different length
    """
    if not problem_windows:
        return {
            "problem_count": 0,
            "drift_count": 0,
            "jitter_count": 0,
            "drift_ratio": 0.0,
            "top8_avg_score": 0.0,
            "max_score": 0.0,
            "sum_score": 0.0,
            "per_beat_problem_score": 0.0,
        }

    all_scores = [float(w["score"]) for w in problem_windows]
    drift_count = sum(1 for w in problem_windows if w["kind"] == "drift")
    jitter_count = sum(1 for w in problem_windows if w["kind"] == "jitter")
    total = len(problem_windows)

    sorted_scores = sorted(all_scores, reverse=True)
    top_n = sorted_scores[:8]
    top8_avg = float(np.mean(top_n)) if top_n else 0.0

    return {
        "problem_count": total,
        "drift_count": drift_count,
        "jitter_count": jitter_count,
        "drift_ratio": drift_count / max(total, 1),
        "top8_avg_score": top8_avg,
        "max_score": float(max(all_scores)),
        "sum_score": float(sum(all_scores)),
        "per_beat_problem_score": float(sum(all_scores)) / max(total_beats, 1),
    }


# ---------------------------------------------------------------------------
# Cross-stem tempo offset detection
# ---------------------------------------------------------------------------


def detect_global_tempo_offset(
    intervals_a: np.ndarray,
    intervals_b: np.ndarray,
    offset_threshold_pct: float = 5.0,
    min_beats: int = 20,
) -> dict | None:
    """Detect whether one instrument is systematically faster/slower than
    another across the whole track, not just in a local window.

    This catches cases like "Mas_uerade's guitar was consistently too
    fast compared to the drums" — a global offset that local drift
    windows can never see.

    Parameters
    ----------
    intervals_a, intervals_b:
        Per-beat interval seconds for each stem. They don't need to have
        the same length (different beat densities are fine), but both
        must have >= ``min_beats`` observations.
    offset_threshold_pct:
        Minimum relative median-interval difference to flag as a
        systematic offset. Default 5%.
    min_beats:
        Ignore tracks with fewer than this many beats.

    Returns
    -------
    dict or None
        ``None`` when the medians are within tolerance. Otherwise a dict
        with the two medians, the relative offset, and which side is
        faster.
    """
    if intervals_a.size < min_beats or intervals_b.size < min_beats:
        return None

    median_a = float(np.median(intervals_a))
    median_b = float(np.median(intervals_b))
    if median_a <= 0 or median_b <= 0:
        return None

    # Relative offset based on the smaller (faster) interval
    relative_pct = abs(median_a - median_b) / min(median_a, median_b) * 100.0

    if relative_pct < offset_threshold_pct:
        return None

    # "a is faster" = a has shorter intervals
    if median_a < median_b:
        direction = "faster"
    else:
        direction = "slower"

    bpm_a = 60.0 / median_a
    bpm_b = 60.0 / median_b

    return {
        "interval_median_a": median_a,
        "interval_median_b": median_b,
        "bpm_a": float(bpm_a),
        "bpm_b": float(bpm_b),
        "relative_pct": float(relative_pct),
        "direction": direction,
    }
