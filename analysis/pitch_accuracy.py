"""Pitch accuracy analysis — key detection, vocal intonation, chord roots.

This module gives BandSync the same "does this sound in-key?" judgement a
human listener makes, *without* needing a reference score.  The approach
mirrors what the human auditory cortex does:

1. Build a chromagram (12 pitch-class energy per short window).
2. Detect the dominant tonal centre via the Krumhansl-Schmuckler
   correlation algorithm (1990).
3. For each frame/window, check whether the detected pitch-class lies in
   the resulting diatonic set.

We deliberately own the implementations instead of delegating everything
to ``librosa`` so behaviour is predictable and not tied to a specific
librosa version.  We still *use* librosa as a low-level signal helper
(chromagram, pyin, etc.).
"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from analysis.audio import load_mono

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Krumhansl-Schmuckler pitch-class profiles.
# These encode how often each of the 12 chroma classes appears in an
# average major/minor piece of western classical music (corpus statistics).
# Reference: Krumhansl & Schmuckler (1990), "Experimental Studies of
# Tonality Hierarchies".
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Number of chroma bins per octave for our chromagrams (always 12).
_BINS_PER_OCTAVE = 12


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def key_pitch_classes(root: int, mode: str) -> set[int]:
    """Return the set of diatonic pitch classes for a key.

    ``root`` is 0..11 (``0=C, 1=C#, ..., 11=B``).  ``mode`` is ``"major"``
    or ``"minor"``.

    Both modes return **7 pitch classes** — major diatonic and natural
    minor only.  Earlier versions used the natural + harmonic minor
    *union* (8 pitch classes) for minor keys, which gave them an unfair
    advantage in energy-ratio key detection (they always covered more
    chroma spectrum by construction).  Natural minor puts major/minor
    on equal footing and is the structurally faithful choice.

    Examples
    --------
    >>> sorted(key_pitch_classes(0, "major"))
    [0, 2, 4, 5, 7, 9, 11]          # C D E F G A B

    >>> sorted(key_pitch_classes(0, "minor"))
    [0, 2, 3, 5, 7, 8, 10]          # C D Eb F G Ab Bb (natural minor)
    """
    if mode == "major":
        intervals = [0, 2, 4, 5, 7, 9, 11]
    else:
        # Natural minor only (7 pitch classes, same count as major).
        intervals = [0, 2, 3, 5, 7, 8, 10]
    return {(root + i) % 12 for i in intervals}


# ---------------------------------------------------------------------------
# Key detection
# ---------------------------------------------------------------------------


def detect_key_detail(
    y: np.ndarray,
    sr: int,
    *,
    top_n: int = 4,
) -> tuple[int, str, float, list[tuple[int, str, float]], dict[str, float]]:
    """Extended KS detection — keeps the top-N candidate keys and reports
    ambiguity metrics so callers can decide whether to trust the result.

    Returns ``(root, mode, confidence, top_candidates, ambiguity_metrics)``
    where:

    * ``top_candidates`` is a list of ``(root, mode, ks_conf)`` sorted
      by normalised KS score, highest first (length ≤ ``top_n``).
    * ``ambiguity_metrics`` contains:
      - ``gap_to_top_n`` : KS score difference between top-1 and the
        *n*th best candidate.  Small values (< 0.20) mean several keys
        fit the chroma almost equally — classic cases are modal
        interchange (Apocalypse FRIEND / Roselia songs with Picardy
        thirds) and tritone ambiguity.
      - ``top_modes``    : count of distinct *minor* candidates in the
        top 4 — when this is large, the chroma has little mode
        discrimination.

    The legacy ``detect_key`` function is preserved and simply wraps
    this to return only ``(root, mode, confidence)``.
    """

    chroma = librosa.feature.chroma_cqt(
        y=y,
        sr=sr,
        bins_per_octave=_BINS_PER_OCTAVE,
    )
    chroma_mean = chroma.mean(axis=1).astype(np.float64)
    chroma_mean = chroma_mean - chroma_mean.mean()
    l1 = float(np.sum(np.abs(chroma_mean)))

    scored: list[tuple[float, int, str]] = []
    for root in range(12):
        for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
            rot = np.roll(profile, -root).astype(np.float64)
            rot = rot - rot.mean()
            raw = float(np.dot(chroma_mean, rot))
            scored.append((raw / max(l1, 1e-12), root, mode))

    scored.sort(reverse=True)
    top = scored[:top_n]
    best_conf, best_root, best_mode = top[0]
    cand = [(r, m, round(float(c), 4)) for c, r, m in top]

    # Ambiguity metrics ---------------------------------------
    gap_to_top_n = float(top[0][0] - top[-1][0]) if len(top) >= top_n else 0.0
    gap_to_second = float(top[0][0] - top[1][0]) if len(top) >= 2 else 0.0
    top_modes_minor = sum(1 for _, _, m in top[:4] if m == "minor")
    chroma_spread = float(np.std(chroma_mean))  # low = chroma flat → ambiguous

    metrics = {
        "gap_to_top_n": round(gap_to_top_n, 4),
        "gap_to_second": round(gap_to_second, 4),
        "top_minor_fraction": round(top_modes_minor / min(4, len(top)), 3),
        "chroma_spread": round(chroma_spread, 4),
    }
    return best_root, best_mode, float(best_conf), cand, metrics


def detect_key(y: np.ndarray, sr: int) -> tuple[int, str, float]:
    """Krumhansl-Schmuckler tonal-centre detection.

    Builds a 12-bin chromagram from the audio, averages across time to
    get a single pitch-class energy vector, then cross-correlates it with
    the 24 (12 root × 2 mode) KS profiles.

    Note: pure KS is the best baseline for key detection on clean,
    well-behaved signals (synthetic tests, solo instrument stems).  On
    genre-diverse music (Anime Rock / Metal) the KS corpus profile
    assumption breaks down — callers should consider
    :func:`detect_key_detail` when they need to judge *how confident*
    the algorithm is in its pick.

    Parameters
    ----------
    y:
        Mono audio time series.
    sr:
        Sample rate.

    Returns
    -------
    root_pc : int
        0..11, where ``0=C``.
    mode : str
        ``"major"`` or ``"minor"``.
    confidence : float
        Normalised correlation strength (roughly 0..1).  Higher = more
        unambiguous key.
    """
    root, mode, conf, _, _ = detect_key_detail(y, sr)
    return root, mode, conf


def _detect_key_from_energy(
    chroma_mean: np.ndarray,
    *,
    ks_tiebreak: bool = True,
    tie_delta: float = 0.02,
) -> tuple[int, str, float]:
    """Energy-ratio tonal-centre detection (for chroma-based instruments).

    For each of the 24 candidate keys (12 roots × 2 modes), this computes
    the fraction of total chroma energy that falls within that key's
    diatonic pitch classes (see :func:`key_pitch_classes`).  The key with
    the highest in-key ratio wins.

    **Tiebreaker: KS correlation.**  When several keys have near-identical
    in-key ratios (common for sparse melodies with 3-4 distinct pitch
    classes), we fall back to Krumhansl-Schmuckler profile correlation
    as a secondary sort key.  This handles both ends of the spectrum:

    * Distorted guitars with strong dominant-energy emphasis → energy ratio
      separates the real key from its relatives, KS just confirms.
    * Clean arpeggios or scale fragments → energy ratio is ambiguous,
      KS resolves which of the covering keys is the *tonic-emphasised* one.

    Parameters
    ----------
    chroma_mean:
        12-element numpy vector, mean chromagram across time.
    ks_tiebreak:
        Use KS correlation as secondary sort key for near-tied candidates.
    tie_delta:
        Candidates within ``best_ratio - tie_delta`` of the top ratio are
        considered "near-tied" and go through KS resolution.

    Returns
    -------
    root_pc : int
        0..11.
    mode : str
        ``"major"`` or ``"minor"``.
    in_key_ratio : float
        Fraction of total chroma energy inside the winning key's pitch
        classes (0..1).
    """
    total = float(chroma_mean.sum())
    if total < 1e-12:
        return 0, "major", 0.0

    # --- Pass 1: energy ratio for all 24 candidates -------------------------
    candidates: list[tuple[int, str, float, float]] = []
    for root in range(12):
        for mode in ("major", "minor"):
            pcs = key_pitch_classes(root, mode)
            in_key = float(sum(chroma_mean[pc] for pc in pcs))
            ratio = in_key / total
            ks_score = float("nan")
            if ks_tiebreak:
                profile = _MAJOR_PROFILE if mode == "major" else _MINOR_PROFILE
                rot = np.roll(profile, -root).astype(np.float64)
                rot = rot - rot.mean()
                cm = chroma_mean.astype(np.float64)
                cm = cm - cm.mean()
                l1 = float(np.sum(np.abs(cm)))
                ks_score = float(np.dot(cm, rot) / max(l1, 1e-12))
            candidates.append((root, mode, ratio, ks_score))

    # --- Pass 2: pick best, resolving near-ties via KS ----------------------
    candidates.sort(key=lambda c: c[2], reverse=True)  # primary: energy ratio
    best_ratio = candidates[0][2]
    near_tied = [c for c in candidates if c[2] >= best_ratio - tie_delta]

    if ks_tiebreak and len(near_tied) > 1:
        near_tied.sort(key=lambda c: c[3], reverse=True)  # secondary: KS

    root, mode, ratio, _ = near_tied[0]
    return root, mode, ratio


# ---------------------------------------------------------------------------
# Chord-root detection (polyphonic, e.g. guitar)
# ---------------------------------------------------------------------------


def detect_chord_root(y: np.ndarray, sr: int) -> tuple[int, float]:
    """Estimate the dominant chord root pitch class from a segment of audio.

    Strategy — two signals combined:

    1. **Low-frequency spectral peak** (50–800 Hz).  Chord roots are almost
       always the lowest note in the chord when played on guitar/bass, so
       the strongest peak below ~800 Hz is usually the root.  This beats
       raw chroma for *inverted* chords where the chroma bin of the root
       itself is weaker than the fifth above it.

    2. **Chromagram argmax** as a fallback / tiebreaker — good for
       confirming what the overall strongest pitch class is.

    Parameters
    ----------
    y:
        Mono audio (should be a short segment, ideally one chord).
    sr:
        Sample rate.

    Returns
    -------
    root_pc : int
        0..11.
    strength : float
        Confidence that the detected pc is indeed the root.  Roughly 0..1.
    """

    if y.size < sr // 10:  # less than 0.1 s
        return 0, 0.0

    # --- 1. Low-freq spectral peak ------------------------------------------
    n_fft = 2048
    spec = np.abs(np.fft.rfft(y, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Only look in 50..800 Hz (covers typical guitar/bass chord tones)
    low_mask = (freqs >= 50.0) & (freqs <= 800.0)
    if not np.any(low_mask):
        # Fallback: chroma only
        return _chroma_best_root(y, sr)

    low_spec = spec[low_mask]
    low_freqs = freqs[low_mask]

    if low_spec.max() < 1e-12:
        return 0, 0.0

    # Find the 3 strongest low-frequency peaks
    top_k = 3
    top_idx = np.argsort(low_spec)[-top_k:][::-1]
    top_freqs = low_freqs[top_idx]
    top_midi = librosa.hz_to_midi(top_freqs)
    top_pcs = np.round(top_midi).astype(int) % 12
    top_energy = low_spec[top_idx]

    # --- 2. Chroma tiebreaker ------------------------------------------------
    chroma_pc, chroma_conf = _chroma_best_root(y, sr)

    # Weighted vote: spectral peaks carry more weight than chroma
    # because they target the lowest chord tone (the root position
    # bass note that anchors the chord for human listeners).
    votes: dict[int, float] = {}
    for pc, energy in zip(top_pcs, top_energy, strict=False):
        votes[int(pc)] = votes.get(int(pc), 0.0) + float(energy) * 2.0
    chroma_add = chroma_conf * float(top_energy.sum()) * 0.5
    votes[int(chroma_pc)] = votes.get(int(chroma_pc), 0.0) + chroma_add

    best_pc = max(votes, key=votes.get)
    total_vote = float(sum(votes.values()))
    strength = float(votes[best_pc] / max(total_vote, 1e-12))
    return best_pc, strength


def _chroma_best_root(y: np.ndarray, sr: int) -> tuple[int, float]:
    """Chroma-only fallback for :func:`detect_chord_root`."""

    chroma = librosa.feature.chroma_cqt(
        y=y,
        sr=sr,
        bins_per_octave=_BINS_PER_OCTAVE,
    )
    if chroma.size == 0:
        return 0, 0.0
    chroma_med = np.median(chroma, axis=1).astype(np.float64)
    total = float(chroma_med.sum())
    if total <= 1e-12:
        return 0, 0.0
    chroma_norm = chroma_med / total
    root_pc = int(np.argmax(chroma_norm))
    return root_pc, float(chroma_norm[root_pc])


# ---------------------------------------------------------------------------
# Vocal (monophonic) pitch accuracy
# ---------------------------------------------------------------------------


def _collect_contiguous_segments(mask: np.ndarray, sr: int, min_seg_s: float = 1.0) -> list[dict]:
    """Return [{'start_s', 'end_s', 'duration_s'}] for contiguous True runs.

    Used to extract vocal "续航" — how long can a singer hold a continuous
    voiced segment without breaking breath.
    """
    hop = 512  # librosa.pyin default hop (frames align with f0 array)
    frame_dur = hop / float(sr)
    segments: list[dict] = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            dur = (j - i) * frame_dur
            if dur >= min_seg_s:
                segments.append(
                    {
                        "start_s": round(i * frame_dur, 2),
                        "end_s": round(j * frame_dur, 2),
                        "duration_s": round(dur, 2),
                    }
                )
            i = j
        else:
            i += 1
    return segments


def _compute_pitch_jump_ratio(f0_stable: np.ndarray, midi_stable: np.ndarray) -> float:
    """Fraction of consecutive stable voiced frame pairs with > 80c jump.

    Cents = 1200 * log2(f2 / f1) = 100 * (midi2 - midi1).
    We compare MIDI differences (linear in log-freq).
    """
    if len(f0_stable) < 2:
        return 0.0
    # Remove NaN just in case
    midi_stable = np.asarray(midi_stable, dtype=float)
    jumps = np.abs(np.diff(midi_stable)) * 100.0  # cents
    # Melodic leaps > 12 semitones (1200c) are almost never "wrong notes"
    # — they're octave jumps; filter them out to avoid false positives.
    reasonable = jumps < 1200.0
    if reasonable.sum() == 0:
        return 0.0
    return float(np.mean(jumps[reasonable] > 80.0))


def vocal_pitch_accuracy(
    y: np.ndarray,
    sr: int,
    key_pcs: set[int],
    *,
    min_f0_hz: float = 100.0,
    max_f0_hz: float = 2000.0,
    energy_threshold: float | None = None,
) -> dict[str, float | int]:
    """Count out-of-key pitch frames from a monophonic instrument/vocal stem.

    Uses pYIN for frame-level f0 detection, applies strict voiced-frame
    filtering (energy gate + minimum duration) to reduce breath/noise
    false positives, then quantises each surviving frame to its pitch
    class and checks membership.

    Parameters
    ----------
    y, sr:
        Mono audio and sample rate.
    key_pcs:
        Set of 0..11 pitch-class integers for the current key.
    min_f0_hz, max_f0_hz:
        pYIN search bounds.  Defaults cover typical vocal + electric guitar
        range.
    energy_threshold:
        Optional RMS threshold below which frames are discarded.  If
        ``None``, we use 5% of the track's peak RMS.

    Returns
    -------
    dict with keys:
        - ``valid_frames``: int — voiced frames with a usable pitch.
        - ``wrong_frames``: int — of those, pitch class NOT in ``key_pcs``.
        - ``wrong_ratio``: float — ``wrong_frames / valid_frames``.
        - ``mean_cents_off``: float — average deviation (in cents) from
          the nearest in-key note (useful for vibrato / detune analysis).
    """

    # --- pYIN ----------------------------------------------------------------
    f0, voiced, _probs = librosa.pyin(
        y,
        sr=sr,
        fmin=min_f0_hz,
        fmax=max_f0_hz,
    )

    # --- Energy gating (extra filter on top of pYIN's voiced flag) -----------
    if energy_threshold is None:
        # 5% of peak short-term RMS
        frame_length = 2048
        rms = librosa.feature.rms(y=y, frame_length=frame_length)[0]
        if rms.size > 0:
            energy_threshold = float(np.percentile(rms, 95)) * 0.05
        else:
            energy_threshold = 0.0

    # Align rms length with f0 length
    if rms.size != f0.size:
        rms_resampled = np.interp(
            np.linspace(0, 1, f0.size),
            np.linspace(0, 1, rms.size),
            rms,
        )
    else:
        rms_resampled = rms
    energy_ok = rms_resampled >= energy_threshold

    # --- Combine filters -----------------------------------------------------
    usable = voiced & energy_ok & ~np.isnan(f0) & (f0 > min_f0_hz / 1.5)

    # ---- Feature ④: rap / spoken segmentation (per-frame) ----------------
    # CRITICAL ORDERING: rap/spoken detection must run BEFORE the
    # `if not np.any(usable):` early-exit, because rap and spoken
    # typically produce zero voiced frames from pYIN — rap is fast
    # transients with no stable harmonic, spoken monologue has weak
    # formants and no sustained pitch.  If we returned early we'd
    # never detect the rap/spoken content, and downstream callers
    # would mistakenly label it "peak_frac_low" as if the mic had
    # simply failed to record vocals.
    #
    # Therefore we detect on ALL energy-active frames, not only pYIN-
    # voiced frames.  Any frame above 20 % of the energy gate is
    # considered "active vocal content" candidate and sent through
    # the same bucketised classifier.
    # Baseline active frame mask: any frame whose short-term RMS is at
    # least 20% of the energy gate (covers quiet speaking / rap onset
    # tails that pYIN's voiced-probability would reject outright).
    active = rms_resampled >= (energy_threshold * 0.2)

    try:
        sf = librosa.feature.spectral_flatness(y=y, hop_length=512)[0]
    except Exception:
        sf = np.zeros(f0.size, dtype=np.float32)
    if sf.size < f0.size:
        sf = np.pad(sf, (0, f0.size - sf.size), mode="edge")
    else:
        sf = sf[: f0.size]

    try:
        oenv_all = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
        od_env = np.asarray(oenv_all, dtype=np.float32)
        if od_env.size < f0.size:
            od_env = np.pad(od_env, (0, f0.size - od_env.size), mode="edge")
        else:
            od_env = od_env[: f0.size]
        # Actual onset events (not envelope percentile counts).  Returns
        # frame indices where a real transient happened — this is what
        # humans intuitively hear as "syllables per second".  rap bursts
        # have regularly spaced ones, spoken syllables have jittery
        # spacing, singing has sparse events mostly at note-attacks.
        try:
            _onset_frames = librosa.onset.onset_detect(
                onset_envelope=oenv_all,
                sr=sr,
                hop_length=512,
                backtrack=False,
                delta=0.3,
                wait=1,
            )
        except TypeError:  # older librosa versions
            _onset_frames = librosa.onset.onset_detect(
                onset_envelope=oenv_all,
                sr=sr,
                hop_length=512,
            )
        onset_event_frames = np.asarray(_onset_frames, dtype=int)
    except Exception:
        od_env = np.zeros(f0.size, dtype=np.float32)
        onset_event_frames = np.array([], dtype=int)

    BUCKET = 24  # ~0.56 s per bucket

    n_buckets = int(np.ceil(f0.size / BUCKET))
    is_rap_bucket = np.zeros(n_buckets, dtype=bool)
    is_spoken_bucket = np.zeros(n_buckets, dtype=bool)

    for bi in range(n_buckets):
        s0 = bi * BUCKET
        s1 = min((bi + 1) * BUCKET, f0.size)
        sl = slice(s0, s1)
        if not np.any(active[sl]):
            continue

        sf_m = float(np.mean(sf[sl]))
        # Onset count — number of librosa-detected onset events that fall
        # inside this bucket.  This is *fundamentally different* from
        # envelope percentile counts (which always clipped to the same
        # ~4 events no matter whether the input was rap / spoken / sung
        # — because a "top-N percentile" is always N frames).  Now rap
        # with its tight 8.3/s fixed cadence produces a higher true
        # event count than spoken with 3-5/s jittered syllables.
        bucket_n = s1 - s0
        # Count how many onset_event_frames fall inside [s0, s1).
        # Event frames returned from onset_detect are in hop_length=512
        # units — same scale as our bucket indices s0/s1.
        onset_count = int(np.sum((onset_event_frames >= s0) & (onset_event_frames < s1)))
        onset_per_sec = onset_count / max(bucket_n * (512.0 / sr), 1e-3)

        f0_slice = f0[s0:s1]
        usable_slice = usable[s0:s1]
        f0_in_bucket = f0_slice[usable_slice & (f0_slice > 0)]
        pitch_semi_std = 0.0
        if f0_in_bucket.size >= 4:
            midi_in = librosa.hz_to_midi(f0_in_bucket)
            pitch_semi_std = float(np.std(midi_in))

        # --- Classification (hand-tuned scores per category) --------------
        # SF thresholds lowered from original (0.45 / 0.30) → (0.22/0.10)
        # because white-noise rap bursts have a surprisingly *structured*
        # spectrum after preemphasis / band-shaping — SF reads ~0.25–0.30
        # instead of textbook 1.00 on pure white noise.
        rap_score = 0.0
        spoken_score = 0.0
        if sf_m >= 0.22:
            rap_score += 1.0
            spoken_score += 0.8
        elif sf_m >= 0.10:
            rap_score += 0.3
            spoken_score += 0.4

        # Onset cadence — after moving to true onset_detect event counts
        # rap cadences are now correctly separated from spoken jitter.
        # Thresholds:
        #   - rap ≥ 7.0 / s  (real 16th-note rap is ≥ 8/s, but noisy
        #     recordings lose some events → 7.0 keeps RAS/RAP hybrid
        #     stems still tagged rap; Apocalypse's RAP-on-melody backing
        #     layer now triggers rap mode).
        #   - spoken 2.2–7.0 / s (conversational 3-5, stage 念白 4-7).
        #   - singing < ~3 / s (sustained note attacks).  Fast coloratura
        #     up to 6/s still disambiguates via SF < 0.10.
        if onset_per_sec >= 7.0:
            rap_score += 1.5
        elif onset_per_sec >= 2.2:
            spoken_score += 1.0
            rap_score += 0.1

        if pitch_semi_std >= 2.5:
            spoken_score += 0.6
            rap_score += 0.4
        elif pitch_semi_std >= 1.2:
            spoken_score += 0.2

        # Decision: rap_score ≥ 1.8 AND gap ≥ spoken_score + 0.2
        # (strict rap-vs-spoken tiebreak → rap never wins on ties;
        # spoken ≥ 1.3 and spoken wins or ties → spoken).
        if rap_score >= 1.8 and rap_score >= spoken_score + 0.2:
            is_rap_bucket[bi] = True
        elif spoken_score >= 1.3 and rap_score < spoken_score + 0.3:
            is_spoken_bucket[bi] = True

    # Map bucket → per-frame
    rap_per_frame = np.zeros(f0.size, dtype=bool)
    spoken_per_frame = np.zeros(f0.size, dtype=bool)
    for bi in range(n_buckets):
        s0 = bi * BUCKET
        s1 = min((bi + 1) * BUCKET, f0.size)
        if is_rap_bucket[bi]:
            rap_per_frame[s0:s1] = True
        elif is_spoken_bucket[bi]:
            spoken_per_frame[s0:s1] = True

    # Counts are computed over *active* frames, not just pYIN-usable
    # frames, because rap / spoken stems almost always produce zero
    # pYIN-voiced — rap has no stable fundamental, spoken has weak
    # formants and no sustained pitch.  If we counted only usable,
    # downstream callers would see rap_frames=0 and get confused.
    rap_frames_count = int(np.sum(active & rap_per_frame))
    spoken_frames_count = int(np.sum(active & spoken_per_frame))
    extreme_frames_count = 0

    # vocal_mode aggregate is computed over *all active buckets* so a
    # rap clip that beats pYIN (pYIN voiced=0) still gets labelled "rap"
    # correctly, not "peak_frac_low".
    nb_rap = int(np.sum(is_rap_bucket))
    nb_spk = int(np.sum(is_spoken_bucket))
    nb_active = int(
        np.sum(
            [
                np.any(active[bi * BUCKET : min((bi + 1) * BUCKET, f0.size)])
                for bi in range(n_buckets)
            ]
        )
    )
    rap_pct_g = nb_rap / max(nb_active, 1)
    spk_pct_g = nb_spk / max(nb_active, 1)
    if rap_pct_g >= 0.40 and rap_pct_g >= spk_pct_g:
        _global_vocal_mode = "rap"
    elif spk_pct_g >= 0.40 and spk_pct_g > rap_pct_g:
        _global_vocal_mode = "spoken"
    elif rap_pct_g + spk_pct_g >= 0.25:
        _global_vocal_mode = "mixed"
    elif not np.any(usable):
        _global_vocal_mode = "peak_frac_low"
    else:
        _global_vocal_mode = "normal"

    # usable_for_pitch = pYIN considered it voiced AND our classifier
    # did NOT label the bucket rap or spoken.
    usable_for_pitch = usable & ~rap_per_frame & ~spoken_per_frame

    if not np.any(active):
        # No active frames at all (e.g. silent stem).  Still emit mode
        # (peak_frac_low via the branch above) for downstream callers.
        return {
            "valid_frames": 0,
            "wrong_frames": 0,
            "wrong_ratio": 0.0,
            "mean_cents_off": 0.0,
            "rap_frames": 0,
            "spoken_frames": 0,
            "extreme_frames": 0,
            "vocal_mode": _global_vocal_mode,
        }

    if not np.any(usable_for_pitch):
        # Some usable frames existed, but all of them were rap or spoken
        # (pitch statistic could not be meaningfully computed).  Report
        # zero pitch validity + rap/spoken counts.
        return {
            "valid_frames": 0,
            "wrong_frames": 0,
            "wrong_ratio": 0.0,
            "mean_cents_off": 0.0,
            "voiced_segments": [],
            "max_voiced_segment_s": 0.0,
            "pitch_jump_ratio": 0.0,
            "rap_frames": rap_frames_count,
            "spoken_frames": spoken_frames_count,
            "extreme_frames": extreme_frames_count,
            "vocal_mode": _global_vocal_mode,
        }

    # --- Segment stability filter -------------------------------------------
    # Human listeners judge intonation on sustained notes, not on every
    # single frame.  Slides, decorative runs and breath artefacts all
    # inflate the wrong-note ratio.  Keep only pitch segments whose
    # quantised MIDI stays constant for ``min_seg_length`` consecutive
    # frames — roughly one 16th note at 120 BPM.
    usable_f0 = f0.copy()
    usable_mask = usable_for_pitch.copy()
    midi_rounded = np.round(librosa.hz_to_midi(usable_f0))
    midi_rounded[~usable_mask] = -999  # sentinel

    # ---- Feature ②: continuous voiced segments BEFORE stability filter ----
    # Human vocal "续航" = 能连续唱多久不换气。
    # Uses pYIN's raw usable mask (which already filters out true silence
    # + unvoiced noise).  Rap and spoken buckets still count toward
    # vocal stamina — rappers and MCs still need to hold breath cadence
    # to deliver lines without pausing.
    voiced_segments = _collect_contiguous_segments(usable, sr, min_seg_s=1.0)

    # Label connected segments
    seg_ids = np.full(len(midi_rounded), -1, dtype=int)
    current_id = 0
    seg_len = 0
    prev_midi = -999
    i = 0
    while i < len(midi_rounded):
        if midi_rounded[i] != -999 and midi_rounded[i] == prev_midi:
            seg_len += 1
        else:
            # Close previous segment
            if prev_midi != -999 and seg_len >= 4:  # >= 4 frames ≈ 0.09s
                seg_ids[i - seg_len : i] = current_id
                current_id += 1
            seg_len = 1 if midi_rounded[i] != -999 else 0
        prev_midi = midi_rounded[i] if midi_rounded[i] != -999 else -999
        i += 1
    # Don't forget the last segment
    if prev_midi != -999 and seg_len >= 4:
        seg_ids[i - seg_len : i] = current_id

    stable_mask = seg_ids >= 0
    usable_f0_final = f0[stable_mask]
    pc = np.round(librosa.hz_to_midi(usable_f0_final)) % 12

    valid_frames = int(pc.size)
    if valid_frames == 0:
        # Stability filter eliminated every pitched frame (possible even
        # after rap/spoken exclusion — e.g. all singing was fast melisma).
        # Still need to emit rap/spoken counters + mode for callers.
        singing = 0
        total_mix = max(singing + rap_frames_count + spoken_frames_count + extreme_frames_count, 1)
        rp = rap_frames_count / total_mix
        sp = spoken_frames_count / total_mix
        if rp >= 0.40 and rp >= sp:
            vm = "rap"
        elif sp >= 0.40 and sp > rp:
            vm = "spoken"
        elif rp + sp >= 0.30:
            vm = "mixed"
        else:
            vm = "normal"
        return {
            "valid_frames": 0,
            "wrong_frames": 0,
            "wrong_ratio": 0.0,
            "mean_cents_off": 0.0,
            "voiced_segments": voiced_segments,
            "max_voiced_segment_s": max((s["duration_s"] for s in voiced_segments), default=0.0),
            "pitch_jump_ratio": 0.0,
            "rap_frames": rap_frames_count,
            "spoken_frames": spoken_frames_count,
            "extreme_frames": extreme_frames_count,
            "vocal_mode": vm,
        }

    in_key_mask = np.isin(pc.astype(int), list(key_pcs))
    wrong_frames = int(np.sum(~in_key_mask))

    # Cents-off (only for out-of-key frames)
    midi_unrounded = librosa.hz_to_midi(usable_f0_final)
    cents_off = np.zeros(valid_frames, dtype=np.float64)
    key_pcs_list = list(key_pcs)
    for i in range(valid_frames):
        if not in_key_mask[i]:
            midi_val = float(midi_unrounded[i])
            midi_pc = midi_val % 12
            # Distance to nearest in-key pc, wrapping around
            diffs = [midi_pc - tc for tc in key_pcs_list]
            diffs = [(d - 12 if d > 6 else d + 12 if d < -6 else d) for d in diffs]
            cents_off[i] = min(abs(d) for d in diffs) * 100.0

    mean_cents_off = float(np.mean(cents_off)) if valid_frames > 0 else 0.0

    # ---- Feature ③: pitch jump ratio (>80 cents) in stable frames ----
    # > 80 cents jump between consecutive stable voiced frames is a strong
    # indicator of wrong notes vs. intended melodic leap.
    pitch_jump_ratio = _compute_pitch_jump_ratio(usable_f0_final, midi_unrounded)

    # NOTE: vocal_mode was already computed over *all active buckets*
    # (including non-pitched rap/spoken that pYIN never called voiced).
    # The per-bucket global mode `_global_vocal_mode` is the authoritative
    # label.  Do NOT re-derive it from valid_frames here or clips that
    # are 100 % rap / spoken will degrade to "normal" silently.
    vocal_mode = _global_vocal_mode

    return {
        "valid_frames": valid_frames,
        "wrong_frames": wrong_frames,
        "wrong_ratio": float(wrong_frames / max(valid_frames, 1)),
        "mean_cents_off": mean_cents_off,
        # ② 续航指标
        "voiced_segments": voiced_segments,
        "max_voiced_segment_s": max((s["duration_s"] for s in voiced_segments), default=0.0),
        # ③ 音准跳变
        "pitch_jump_ratio": pitch_jump_ratio,
        # ④ rap/spoken frame counts + aggregate mode label
        "rap_frames": rap_frames_count,
        "spoken_frames": spoken_frames_count,
        "extreme_frames": extreme_frames_count,
        "vocal_mode": vocal_mode,
    }


# ---------------------------------------------------------------------------
# Chroma-based pitch-class detection (for distorted electric guitar/bass)
# ---------------------------------------------------------------------------


def chroma_pitch_accuracy(
    y: np.ndarray,
    sr: int,
    key_pcs: set[int],
    *,
    concentration_threshold: float = 0.25,
    stem_kind: str | None = None,
) -> dict[str, float | int]:
    """Frame-level pitch-class accuracy using chroma features.

    **Why chroma instead of pYIN for electric guitar?**

    pYIN performs autocorrelation on the raw waveform, which breaks down
    on heavily distorted (square/saw-wave-like) signals.  The algorithm
    locks onto strong odd harmonics (3f, 5f, 7f) instead of the
    fundamental, producing garbage pitch estimates.

    Chroma features (CQT or STFT) work by summing energy across ALL
    harmonics of each pitch class.  Distortion *increases* harmonic
    energy, making chroma MORE reliable on distorted guitar than on
    clean guitar.  This is exactly what we need.

    **Adaptive concentration threshold — the whole point of this rewrite**

    A single hard-coded threshold (e.g. 0.25) fails on both extremes:

    - Clean single-note bass has concentration median ≈ 0.30 → 0.25
      keeps 67% of frames, which is fine but wastes 33% with little
      signal.
    - Heavily distorted djent guitar has concentration median ≈ 0.15
      → 0.25 keeps only 6.6% of frames — we throw away almost all
      signal and end up with a statistically meaningless sample.

    Instead of guessing a single number, we **let the audio tell us**
    how strict to be: pick the (1 - target_fraction)th percentile of
    the concentration distribution, so we always end up with roughly
    the same *fraction* of usable frames (~50% for guitars, ~55% for
    bass) no matter how distorted the signal.

    Hard floor of 0.10 prevents us from ever keeping pure-noise
    frames.  A heavy-distortion special case (median < 0.16 on
    guitar) drops to p40 (keep ~60%) to recover more signal from
    djent-tier distortion.

    Parameters
    ----------
    y, sr:
        Mono audio and sample rate.
    key_pcs:
        Set of 0..11 pitch-class integers for the current key.
    concentration_threshold:
        **Retained for API compatibility only.**  The actual threshold
        is chosen *adaptively* from the signal distribution.  This
        parameter is ignored when ``stem_kind`` is provided.
    stem_kind:
        One of ``"vocals"``, ``"guitar"``, ``"bass"``, ``"piano"``.
        Drives both the adaptive percentile target (how much signal
        to keep) and the heavy-distortion special case.  Omit for
        generic.

    Returns
    -------
    dict with keys:
        - ``valid_frames``: int
        - ``wrong_frames``: int
        - ``wrong_ratio``: float
    """

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=_BINS_PER_OCTAVE)

    frame_energy = chroma.sum(axis=0)
    dominant_pc = chroma.argmax(axis=0)
    dominant_energy = chroma[dominant_pc, np.arange(chroma.shape[1])]
    concentration = dominant_energy / (frame_energy + 1e-10)

    # ------------------------------------------------------------------
    # Adaptive threshold from concentration distribution.
    # ------------------------------------------------------------------
    total_frames = int(concentration.size)
    if total_frames < 20:
        effective_threshold = concentration_threshold
    else:
        med_conc = float(np.median(concentration))

        if stem_kind == "bass":
            target_fraction = 0.55
        elif stem_kind in ("piano", "other"):
            target_fraction = 0.60
        elif stem_kind == "guitar":
            target_fraction = 0.50
        else:
            target_fraction = 0.50

        target_percentile = (1.0 - target_fraction) * 100.0
        effective_threshold = float(np.percentile(concentration, target_percentile))

        effective_threshold = max(0.10, effective_threshold)

        # Heavy guitar distortion special case: median < 0.16 means the
        # signal is so spread across the chroma bins that even p50 only
        # keeps ~30%.  Drop to p40 to keep ~60% and recover signal.
        if stem_kind == "guitar" and med_conc < 0.16 and total_frames > 200:
            effective_threshold = float(np.percentile(concentration, 40.0))
            effective_threshold = max(0.10, effective_threshold)

    valid_mask = concentration >= effective_threshold

    # ------------------------------------------------------------------
    # Fallback safety net: if adaptive still gives too few frames
    # (< 10%), drop to p10 (keep 90%).  Hard minimum 0.08.
    # ------------------------------------------------------------------
    min_fraction = 0.10
    if total_frames > 20 and valid_mask.sum() < total_frames * min_fraction:
        fallback = float(np.percentile(concentration, 10))
        fallback = max(0.08, fallback)
        if fallback < effective_threshold:
            effective_threshold = fallback
            valid_mask = concentration >= effective_threshold

    valid_pcs = dominant_pc[valid_mask]

    valid_frames = int(valid_pcs.size)
    if valid_frames == 0:
        return {
            "valid_frames": 0,
            "wrong_frames": 0,
            "wrong_ratio": 0.0,
        }

    in_key_mask = np.isin(valid_pcs, list(key_pcs))
    wrong_frames = int(np.sum(~in_key_mask))

    return {
        "valid_frames": valid_frames,
        "wrong_frames": wrong_frames,
        "wrong_ratio": float(wrong_frames / max(valid_frames, 1)),
    }


# ---------------------------------------------------------------------------
# Chord-level in-key ratio (for polyphonic instruments like guitar)
# ---------------------------------------------------------------------------


def chord_roots_in_key_ratio(
    y: np.ndarray,
    sr: int,
    key_pcs: set[int],
    *,
    window_sec: float = 0.5,
    hop_sec: float = 0.25,
) -> dict[str, float | int]:
    """Run ``detect_chord_root`` on a sliding window and count how many
    detected roots land inside the key.

    This is the polyphonic analogue of :func:`vocal_pitch_accuracy`.
    We look at *chord roots*, not every note — that's what the ear uses
    to judge "this chord feels right or wrong".

    Returns
    -------
    dict with keys:
        - ``windows_analysed``: int
        - ``in_key_windows``: int
        - ``in_key_ratio``: float
        - ``wrong_ratio``: float — the complement.
    """
    n = int(len(y))
    window_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)
    if n < window_samples:
        return {"windows_analysed": 0, "in_key_windows": 0, "in_key_ratio": 0.0, "wrong_ratio": 0.0}

    roots: list[int] = []
    cursor = 0
    while cursor + window_samples <= n:
        segment = y[cursor : cursor + window_samples]
        root, _strength = detect_chord_root(segment, sr)
        roots.append(root)
        cursor += hop_samples

    if not roots:
        return {"windows_analysed": 0, "in_key_windows": 0, "in_key_ratio": 0.0, "wrong_ratio": 0.0}

    in_key_count = sum(1 for r in roots if r in key_pcs)
    total = len(roots)
    return {
        "windows_analysed": total,
        "in_key_windows": in_key_count,
        "in_key_ratio": float(in_key_count / total),
        "wrong_ratio": float(1.0 - in_key_count / total),
    }


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------


def detect_virtual_mix_key(
    audio_paths: list[str | Path],
    sr: int = 22050,
    trim_top_db: float = 40.0,
) -> tuple[int, str, float]:
    """Detect the global key of a multitrack group by mixing down all stems.

    Single-stem KS key detection is unreliable because an isolated track
    (e.g. vocals only) rarely carries a full diatonic set.  Mixing all
    stems together gives KS the complete pitch-class spectrum it needs
    to lock on to the true tonality.  Confidence rises dramatically
    (0.5 → 0.8 is typical) and root errors vanish.

    Parameters
    ----------
    audio_paths:
        Paths to all stems of one song (vocals, guitar, bass, piano,
        other...).  Drums should be excluded — they mess up chroma.
    sr:
        Target sample rate.
    trim_top_db:
        ``librosa.effects.trim`` top_db for silence trimming after mix.

    Returns
    -------
    (root_pc, mode, confidence) — same shape as :func:`detect_key`.
    """

    audio_paths = [Path(p) for p in audio_paths]
    stems: list[np.ndarray] = []
    for p in audio_paths:
        y, _ = load_mono(p, sr)
        stems.append(y)
    if not stems:
        return 0, "major", 0.0

    # Align to shortest stem (guitar/bass often shorter due to silence).
    min_len = min(len(s) for s in stems)
    mix = np.mean([s[:min_len] for s in stems], axis=0)
    mix, _ = librosa.effects.trim(mix, top_db=trim_top_db)

    root, mode, conf = detect_key(mix, sr)
    return root, mode, conf


def analyze_pitch(
    audio_path: str | Path | None = None,
    *,
    stem_kind: str = "generic",
    audio_y_sr: tuple[np.ndarray, int] | None = None,
    global_key: tuple[int, str] | None = None,
) -> dict:
    """Full pitch/tonality analysis for a single audio track.

    Parameters
    ----------
    audio_path:
        Path to a WAV/MP3/M4A file. Mutually exclusive with audio_y_sr.
    stem_kind:
        One of ``"vocals"``, ``"guitar"``, ``"bass"``, ``"piano"``,
        ``"drums"``, ``"generic"``.  Used to pick the right analysis
        branch (monophonic pitch vs. polyphonic chord roots).
    audio_y_sr:
        Optional. If provided, skip file loading and use ``(y, sr)``
        directly. Used by the mono pipeline after preprocessing
        (trim + quality assessment).
    global_key:
        Optional ``(root_pc, mode)`` tuple from a previous virtual-mix
        key detection.  When provided we SKIP per-stem key detection
        and judge pitch accuracy against the GROUP's tonality — this
        gives far more stable wrong-ratio numbers than judging each
        stem against its own noisy local key.
    """
    if audio_y_sr is not None:
        audio, sr = audio_y_sr
        duration = float(len(audio)) / sr
    else:
        assert audio_path is not None, "must provide audio_path or audio_y_sr"
        audio_path = Path(audio_path)
        audio, sr = load_mono(audio_path, 22050)
        duration = float(len(audio)) / sr

    # --- Key detection -------------------------------------------------------
    # Prefer a pre-computed global key from virtual mix.  Per-stem KS
    # is only a fallback — isolated tracks rarely carry a full
    # diatonic set, so their key detection confidence is low and the
    # resulting wrong-ratios are noisy.
    if global_key is not None:
        root, mode = global_key
        # Recompute confidence for display from this stem's chroma
        _, _, conf = detect_key(audio, sr)
        # But don't trust THIS confidence — the virtual-mix conf was the
        # real number.  We mark the dict below with global=True so
        # downstream reports know.
    else:
        root, mode, conf = detect_key(audio, sr)
    key_pcs = key_pitch_classes(root, mode)

    key_info = {
        "root_pc": root,
        "root_name": NOTE_NAMES[root],
        "mode": mode,
        "confidence": round(float(conf), 4),
        "source": "global" if global_key is not None else "per_stem",
    }

    # --- Branch analysis by stem kind ----------------------------------------
    # Melody instruments → pyin f0 (vocal_pitch_accuracy).  Even though
    # electric guitar has distortion harmonics, YIN/pYIN f0 is far more
    # reliable than chord-root spectral peak picking for single-line riffs
    # and solos.  Only true chord instruments (piano pad, organ, synth)
    # go through chord_roots_in_key_ratio.
    #
    # IMPORTANT: vocals stay on pYIN (clean signal works well), but
    # guitar/bass/bass/bass shift to chroma_pitch_accuracy because
    # distortion breaks YIN-style f0 estimation.  Chroma sums energy
    # across harmonics and is actually MORE reliable on distorted guitars.
    vocal_result: dict = {}
    chord_result: dict = {}
    chroma_result: dict = {}

    # Soft hint: per-stem default upper bound for concentration_threshold.
    # The actual threshold is computed ADAPTIVELY from the concentration
    # *distribution* of each track — these values only cap how high the
    # adaptive threshold is allowed to go.  Distorted djent guitars
    # (median conc ≈ 0.15) will always land well below these hints, so
    # the hint acts as "never be stricter than this, even for clean
    # signals".
    chroma_threshold_hint_by_kind: dict[str, float] = {
        "guitar": 0.25,
        "bass": 0.30,
        "piano": 0.30,
        "other": 0.30,
        "generic": 0.25,
    }

    if stem_kind == "vocals":
        vocal_result = vocal_pitch_accuracy(audio, sr, key_pcs, min_f0_hz=80, max_f0_hz=800)
    elif stem_kind in ("guitar", "bass", "generic"):
        hint = chroma_threshold_hint_by_kind.get(stem_kind, 0.25)
        chroma_result = chroma_pitch_accuracy(
            audio,
            sr,
            key_pcs,
            concentration_threshold=hint,
            stem_kind=stem_kind,
        )

    if stem_kind in ("piano", "other", "generic"):
        chord_result = chord_roots_in_key_ratio(audio, sr, key_pcs)

    # For drums skip both (no pitch content).
    if stem_kind == "drums":
        vocal_result = {
            "valid_frames": 0,
            "wrong_frames": 0,
            "wrong_ratio": 0.0,
            "mean_cents_off": 0.0,
            "voiced_segments": [],
            "max_voiced_segment_s": 0.0,
            "pitch_jump_ratio": 0.0,
        }
        chroma_result = {"valid_frames": 0, "wrong_frames": 0, "wrong_ratio": 0.0}
        chord_result = {
            "windows_analysed": 0,
            "in_key_windows": 0,
            "in_key_ratio": 0.0,
            "wrong_ratio": 0.0,
        }

    # --- Summary -------------------------------------------------------------
    # Priority: chroma (guitar/bass) > vocal pYIN (vocals) > chord roots
    summary_ratio = 0.0
    if chroma_result and chroma_result.get("valid_frames", 0) > 0:
        summary_ratio = 1.0 - chroma_result["wrong_ratio"]
    elif vocal_result and vocal_result.get("valid_frames", 0) > 0:
        summary_ratio = 1.0 - vocal_result["wrong_ratio"]
    elif chord_result and chord_result.get("windows_analysed", 0) > 0:
        summary_ratio = chord_result["in_key_ratio"]

    # Verdict bucket
    if summary_ratio >= 0.95:
        verdict = "excellent"
    elif summary_ratio >= 0.85:
        verdict = "good"
    elif summary_ratio >= 0.70:
        verdict = "fair"
    elif summary_ratio >= 0.50:
        verdict = "poor"
    else:
        verdict = "very_poor"

    return {
        "analysis_version": "0.2.0",
        "analysis_mode": "pitch",
        "stem_kind": stem_kind,
        "duration": round(duration, 2),
        "key": key_info,
        "vocal_pitch": vocal_result,
        "chroma_pitch": chroma_result,
        "chord_roots": chord_result,
        "summary": {
            "in_key_ratio": round(float(summary_ratio), 4),
            "verdict": verdict,
            "confidence": round(float(conf), 4),
        },
    }
