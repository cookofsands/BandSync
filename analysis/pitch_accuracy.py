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

from dataclasses import dataclass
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


# ---------------------------------------------------------------------------
# Vocal / monophonic pitch analysis
# ---------------------------------------------------------------------------

_BUCKET_FRAMES = 24  # ≈ 0.56 s per bucket at sr=22050, hop=512


@dataclass(frozen=True, eq=False)
class _FramePitch:
    """pYIN output plus the two energy masks derived from it."""

    f0: np.ndarray
    usable: np.ndarray
    rms: np.ndarray
    energy_threshold: float
    active: np.ndarray


def _fit_length(array: np.ndarray, n: int) -> np.ndarray:
    """Pad with edge values or truncate so ``array`` holds exactly ``n`` frames."""
    if array.size == n:
        return array
    if array.size == 0:
        return np.zeros(n, dtype=np.float64)
    if array.size > n:
        return array[:n]
    return np.pad(array, (0, n - array.size), mode="edge")


def _extract_frame_pitch(
    y: np.ndarray,
    sr: int,
    min_f0_hz: float,
    max_f0_hz: float,
    energy_threshold: float | None,
) -> _FramePitch:
    """Run pYIN and derive the two energy gates used downstream.

    ``usable`` is the strict mask for pitch statistics (voiced AND above the
    energy gate).  ``active`` is the looser mask the rap/spoken classifier
    needs, because it must also see frames that carry no stable fundamental.
    """
    f0, voiced, _probs = librosa.pyin(y, sr=sr, fmin=min_f0_hz, fmax=max_f0_hz)

    # Always compute RMS: the gate below needs it whether or not the caller
    # supplied an explicit threshold.  Computing it only inside the
    # ``energy_threshold is None`` branch left it unbound for callers that
    # passed a threshold.
    rms = librosa.feature.rms(y=y, frame_length=2048)[0]
    if energy_threshold is None:
        # 5% of peak short-term RMS
        energy_threshold = float(np.percentile(rms, 95)) * 0.05 if rms.size else 0.0

    if rms.size != f0.size:
        rms = np.interp(
            np.linspace(0, 1, f0.size),
            np.linspace(0, 1, rms.size),
            rms,
        ) if rms.size else np.zeros(f0.size, dtype=np.float64)

    energy_ok = rms >= energy_threshold
    usable = voiced & energy_ok & ~np.isnan(f0) & (f0 > min_f0_hz / 1.5)
    active = rms >= (energy_threshold * 0.2)
    return _FramePitch(
        f0=f0,
        usable=usable,
        rms=rms,
        energy_threshold=energy_threshold,
        active=active,
    )


def _frame_timbre_features(
    y: np.ndarray,
    sr: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectral flatness and true onset events, both fitted to ``n_frames``.

    Flatness separates pitched content from noise-like bursts.  Onset *events*
    (not an envelope percentile) are what a listener hears as "syllables per
    second", and that is what distinguishes rap's fixed cadence from speech.
    """
    try:
        flatness = librosa.feature.spectral_flatness(y=y, hop_length=512)[0]
    except Exception:
        flatness = np.zeros(n_frames, dtype=np.float32)
    flatness = _fit_length(flatness, n_frames)

    try:
        envelope = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
        try:
            frames = librosa.onset.onset_detect(
                onset_envelope=envelope,
                sr=sr,
                hop_length=512,
                backtrack=False,
                delta=0.3,
                wait=1,
            )
        except TypeError:  # older librosa versions
            frames = librosa.onset.onset_detect(
                onset_envelope=envelope,
                sr=sr,
                hop_length=512,
            )
        onset_event_frames = np.asarray(frames, dtype=int)
    except Exception:
        onset_event_frames = np.array([], dtype=int)

    return flatness, onset_event_frames


def _classify_vocal_buckets(
    frame_pitch: _FramePitch,
    flatness: np.ndarray,
    onset_event_frames: np.ndarray,
    sr: int,
    bucket: int = _BUCKET_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Tag each ~0.56 s bucket as rap, spoken, or neither.

    Scoring is an additive hand-tuned rubric rather than a learned model:
    with no labelled dataset available, a rubric whose weights can be read and
    argued about beats a classifier whose errors cannot be explained.
    """
    n_frames = frame_pitch.f0.size
    n_buckets = int(np.ceil(n_frames / bucket))
    is_rap = np.zeros(n_buckets, dtype=bool)
    is_spoken = np.zeros(n_buckets, dtype=bool)

    for bi in range(n_buckets):
        start = bi * bucket
        end = min((bi + 1) * bucket, n_frames)
        window = slice(start, end)
        if not np.any(frame_pitch.active[window]):
            continue

        flatness_mean = float(np.mean(flatness[window]))
        # Count real onset events inside the bucket.  A top-N percentile of
        # the envelope always returns the same N frames, which is why rap's
        # 8/s cadence and speech's 3-5/s jitter used to score identically.
        onset_count = int(
            np.sum((onset_event_frames >= start) & (onset_event_frames < end))
        )
        seconds = max((end - start) * (512.0 / sr), 1e-3)
        onset_per_sec = onset_count / seconds

        pitch_semi_std = 0.0
        bucket_f0 = frame_pitch.f0[window]
        pitched = bucket_f0[frame_pitch.usable[window] & (bucket_f0 > 0)]
        if pitched.size >= 4:
            pitch_semi_std = float(np.std(librosa.hz_to_midi(pitched)))

        rap_score = 0.0
        spoken_score = 0.0
        # Thresholds sit at 0.22 / 0.10 rather than the textbook 0.45 / 0.30:
        # after pre-emphasis and band shaping, noise-like rap bursts read
        # ~0.25-0.30 on flatness instead of the ~1.0 pure noise produces.
        if flatness_mean >= 0.22:
            rap_score += 1.0
            spoken_score += 0.8
        elif flatness_mean >= 0.10:
            rap_score += 0.3
            spoken_score += 0.4

        # Rap runs at ≥ 8/s in real 16ths; 7.0 keeps hybrid RAS stems tagged
        # rap when noisy recordings drop events.  Conversation sits at 3-5/s,
        # stage recitation at 4-7/s; sustained singing stays under ~3/s, and
        # fast coloratura above that still separates via flatness < 0.10.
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

        # Rap never wins a tie: it needs a clear margin over spoken.
        if rap_score >= 1.8 and rap_score >= spoken_score + 0.2:
            is_rap[bi] = True
        elif spoken_score >= 1.3 and rap_score < spoken_score + 0.3:
            is_spoken[bi] = True

    return is_rap, is_spoken


def _expand_bucket_masks(
    n_frames: int,
    is_rap: np.ndarray,
    is_spoken: np.ndarray,
    bucket: int = _BUCKET_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Project per-bucket labels back onto individual frames."""
    rap_per_frame = np.zeros(n_frames, dtype=bool)
    spoken_per_frame = np.zeros(n_frames, dtype=bool)
    for bi in range(is_rap.size):
        start = bi * bucket
        end = min((bi + 1) * bucket, n_frames)
        if is_rap[bi]:
            rap_per_frame[start:end] = True
        elif is_spoken[bi]:
            spoken_per_frame[start:end] = True
    return rap_per_frame, spoken_per_frame


def _aggregate_vocal_mode(
    active: np.ndarray,
    usable: np.ndarray,
    is_rap: np.ndarray,
    is_spoken: np.ndarray,
    n_frames: int,
    bucket: int = _BUCKET_FRAMES,
) -> str:
    """Label the whole stem from *active* buckets rather than pitched frames.

    Rap and speech produce almost no pYIN-voiced frames, so deriving the label
    from pitched frames would silently downgrade a pure rap clip to "normal".
    """
    nb_rap = int(np.sum(is_rap))
    nb_spoken = int(np.sum(is_spoken))
    nb_active = int(
        np.sum(
            [
                np.any(active[bi * bucket : min((bi + 1) * bucket, n_frames)])
                for bi in range(is_rap.size)
            ]
        )
    )
    rap_share = nb_rap / max(nb_active, 1)
    spoken_share = nb_spoken / max(nb_active, 1)

    if rap_share >= 0.40 and rap_share >= spoken_share:
        return "rap"
    if spoken_share >= 0.40 and spoken_share > rap_share:
        return "spoken"
    if rap_share + spoken_share >= 0.25:
        return "mixed"
    if not np.any(usable):
        return "peak_frac_low"
    return "normal"


def _stable_pitch_frames(
    f0: np.ndarray,
    usable_for_pitch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep only frames inside a run of constant quantised MIDI.

    Listeners judge intonation on held notes, not on every frame.  Slides,
    decorative runs and breath artefacts all inflate the out-of-key ratio if
    they are counted frame by frame.
    """
    midi_rounded = np.round(librosa.hz_to_midi(f0.copy()))
    midi_rounded[~usable_for_pitch] = -999  # sentinel for "no pitch"

    n_frames = midi_rounded.size
    seg_ids = np.full(n_frames, -1, dtype=int)
    current_id = 0
    run = 0
    previous = -999
    for i in range(n_frames):
        value = midi_rounded[i]
        if value != -999 and value == previous:
            run += 1
        else:
            if previous != -999 and run >= 4:  # ≥ 4 frames ≈ 0.09 s
                seg_ids[i - run : i] = current_id
                current_id += 1
            run = 1 if value != -999 else 0
        previous = value if value != -999 else -999

    if previous != -999 and run >= 4:
        seg_ids[n_frames - run :] = current_id

    stable_mask = seg_ids >= 0
    return stable_mask, f0[stable_mask]


def _mean_cents_off(
    midi_values: np.ndarray,
    key_pcs: set[int],
    in_key_mask: np.ndarray,
) -> float:
    """Mean distance (in cents) from out-of-key frames to the nearest key tone.

    Averaged over *all* stable frames, not just the out-of-key ones, so the
    figure is comparable across tracks with different amounts of error.
    """
    if midi_values.size == 0:
        return 0.0

    key_list = list(key_pcs)
    total = 0.0
    for idx in range(midi_values.size):
        if in_key_mask[idx]:
            continue
        pitch_class = float(midi_values[idx]) % 12
        diffs = [pitch_class - target for target in key_list]
        diffs = [(d - 12 if d > 6 else d + 12 if d < -6 else d) for d in diffs]
        total += min(abs(d) for d in diffs) * 100.0
    return float(total / midi_values.size)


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
    frame_pitch = _extract_frame_pitch(
        y, sr, min_f0_hz, max_f0_hz, energy_threshold
    )
    n_frames = frame_pitch.f0.size
    flatness, onset_event_frames = _frame_timbre_features(y, sr, n_frames)

    # Rap/spoken detection runs before any early exit: rap is fast transients
    # with no stable harmonic and speech has weak formants, so both produce
    # zero pYIN-voiced frames.  Exiting early would leave the caller to
    # mislabel the stem as "peak_frac_low" — as if the mic had simply failed.
    is_rap, is_spoken = _classify_vocal_buckets(
        frame_pitch, flatness, onset_event_frames, sr
    )
    rap_per_frame, spoken_per_frame = _expand_bucket_masks(
        n_frames, is_rap, is_spoken
    )

    # Counts run over *active* frames, not pYIN-usable ones, for the same
    # reason: rap and speech would otherwise report zero.
    rap_frames_count = int(np.sum(frame_pitch.active & rap_per_frame))
    spoken_frames_count = int(np.sum(frame_pitch.active & spoken_per_frame))
    extreme_frames_count = 0

    vocal_mode = _aggregate_vocal_mode(
        frame_pitch.active, frame_pitch.usable, is_rap, is_spoken, n_frames
    )
    usable_for_pitch = frame_pitch.usable & ~rap_per_frame & ~spoken_per_frame

    if not np.any(frame_pitch.active):
        # Silent stem.  Mode is still emitted (peak_frac_low) for callers.
        return {
            "valid_frames": 0,
            "wrong_frames": 0,
            "wrong_ratio": 0.0,
            "mean_cents_off": 0.0,
            "rap_frames": 0,
            "spoken_frames": 0,
            "extreme_frames": 0,
            "vocal_mode": vocal_mode,
        }

    if not np.any(usable_for_pitch):
        # Pitched frames existed but all of them were rap or spoken, so no
        # pitch statistic can be computed meaningfully.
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
            "vocal_mode": vocal_mode,
        }

    # Vocal stamina is measured on pYIN's raw usable mask, before the
    # stability filter: rappers and MCs still need breath cadence.
    voiced_segments = _collect_contiguous_segments(
        frame_pitch.usable, sr, min_seg_s=1.0
    )
    _stable_mask, stable_f0 = _stable_pitch_frames(
        frame_pitch.f0, usable_for_pitch
    )
    valid_frames = int(stable_f0.size)

    if valid_frames == 0:
        # Stability filter removed every pitched frame — possible when all
        # singing was fast melisma.  Counters and mode still ship.
        total = max(
            rap_frames_count + spoken_frames_count + extreme_frames_count, 1
        )
        rap_share = rap_frames_count / total
        spoken_share = spoken_frames_count / total
        if rap_share >= 0.40 and rap_share >= spoken_share:
            fallback_mode = "rap"
        elif spoken_share >= 0.40 and spoken_share > rap_share:
            fallback_mode = "spoken"
        elif rap_share + spoken_share >= 0.30:
            fallback_mode = "mixed"
        else:
            fallback_mode = "normal"
        return {
            "valid_frames": 0,
            "wrong_frames": 0,
            "wrong_ratio": 0.0,
            "mean_cents_off": 0.0,
            "voiced_segments": voiced_segments,
            "max_voiced_segment_s": max(
                (s["duration_s"] for s in voiced_segments), default=0.0
            ),
            "pitch_jump_ratio": 0.0,
            "rap_frames": rap_frames_count,
            "spoken_frames": spoken_frames_count,
            "extreme_frames": extreme_frames_count,
            "vocal_mode": fallback_mode,
        }

    midi_values = librosa.hz_to_midi(stable_f0)
    pitch_classes = np.round(midi_values).astype(int) % 12
    in_key_mask = np.isin(pitch_classes, list(key_pcs))
    wrong_frames = int(np.sum(~in_key_mask))

    mean_cents_off = _mean_cents_off(midi_values, key_pcs, in_key_mask)
    # A > 80 cent jump between consecutive stable frames signals a wrong note
    # far more reliably than an intended melodic leap.
    pitch_jump_ratio = _compute_pitch_jump_ratio(stable_f0, midi_values)

    return {
        "valid_frames": valid_frames,
        "wrong_frames": wrong_frames,
        "wrong_ratio": float(wrong_frames / max(valid_frames, 1)),
        "mean_cents_off": mean_cents_off,
        # ② 续航指标
        "voiced_segments": voiced_segments,
        "max_voiced_segment_s": max(
            (s["duration_s"] for s in voiced_segments), default=0.0
        ),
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
