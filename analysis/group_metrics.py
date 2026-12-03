"""Group-level metrics — computed on the full song (virtual mix).

These are metrics that require cross-stem information — they cannot be
computed on a single stem in isolation.  The batch layer calls
:func:`compute_group_metrics` after all stems are loaded but before
per-stem analysis, and merges the result into the per-stem summary.

Aligns with the human review targets from 2026-09-02:
- virtual-mix spectral centroid ↔ "频段性格" (命运安魂曲 低频主导 / 前进吧 明亮均衡)
- virtual-mix breakdown windows ↔ "120-125s, 170-180s 能量归零"
- drums 8th-note rate ↔ "4.5 / 5.1 次/秒鼓点密度"
- vocals extreme-check ↔ "极端嗓八度噪声"
- vocals long-notes ↔ "3 处长音 72s/179s/186s"
- vocals/background ratio per segment ↔ "主唱被裹住" / "副歌点不着火"
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class GroupMetrics:
    """All cross-stem metrics for one song group."""

    # --- Quality / reliability flags ------------------------------------
    # These tell the consumer which metrics can be trusted and which are
    # computed on Demucs-failed / garbage-source recordings.  Thresholds
    # are deliberately loose — they only flag outright failures, not
    # borderline cases.
    stem_quality_rms_db: dict[str, float]  # per-kind RMS (dB) of loaded stems
    drums_reliable: bool  # drums RMS >= -50 dB & >=10 onsets/s
    mix_reliable: bool  # full_mix median RMS >= -45 dB

    # Mix-level (no bass, no drums — melody band profile for human "频段性格")
    mix_spectral_centroid_hz: float
    mix_band_low_pct: float  # 31.5–250 Hz
    mix_band_mid_pct: float  # 250–2000 Hz
    mix_band_high_pct: float  # 2000–8000 Hz
    mix_breakdown_windows: list[tuple[float, float, float]]  # (start_s, end_s, plunge_db)
    mix_duration_s: float

    # Drums
    drums_bpm: float
    drums_8ths_per_sec: float  # BPM * 2 / 60 — main density metric (aligns with 命运5.1/前进4.5)
    drums_onsets_per_sec: float  # raw onset count as cross-check

    # Vocals
    vocals_peak_frac: float  # fraction of pyin frames with usable f0
    vocals_pitch_stdev_semitones: float
    vocals_extreme_label: str  # "normal" | "extreme_growl" | "octave_noise" | "rap" | "spoken" | "mixed" | "peak_frac_low"
    vocals_long_notes: list[tuple[float, float]]  # (start_s, duration_s) stable-pitch notes
    vocals_long_voiced: list[
        tuple[float, float]
    ]  # (start_s, duration_s) sustained voiced segments (pitch may vary)
    vocals_max_long_note_s: float
    vocals_rap_frames: int  # rap-tagged frames from vocal_pitch_accuracy
    vocals_spoken_frames: int  # spoken-tagged frames from vocal_pitch_accuracy
    vocals_vocal_mode: str  # high-level vocal_mode: normal/rap/spoken/mixed

    # Vocals / background ratio — 12 段, 和锐评对齐的 "副歌点不着火"
    vbg_ratio_per_seg_db: list[float]
    vbg_ratio_overall_db: float


def compute_group_metrics(
    stems: list[tuple[str, Path]],
    sr: int = 22050,
) -> GroupMetrics | None:
    """Compute all cross-stem metrics.

    Parameters
    ----------
    stems:
        List of ``(stem_kind, path)`` tuples for one song.
    sr:
        Analysis sample rate (librosa 22050 Hz matches the pipeline).

    Returns
    -------
    GroupMetrics or None if no stems could be loaded.
    """
    import warnings

    import librosa

    warnings.filterwarnings("ignore", category=UserWarning)

    loaded: dict[str, np.ndarray] = {}
    for kind, path in stems:
        try:
            y, _ = librosa.load(str(path), sr=sr, mono=True)
            loaded[kind] = y
        except Exception:
            continue

    if not loaded:
        return None

    # Align to shortest
    min_len = min(len(y) for y in loaded.values())
    aligned = {k: y[:min_len] for k, y in loaded.items()}

    # --- stem-level quality (P0: reliability flags for downstream) ------
    def _rms_db(y: np.ndarray) -> float:
        r = float(np.sqrt(np.mean(y**2))) if y.size else 1e-12
        return 20.0 * np.log10(max(r, 1e-12))

    stem_quality_rms_db = {k: round(_rms_db(y), 1) for k, y in aligned.items()}
    # drums_reliable: raw drums stem >= -50 dB (actual Demucs separation,
    # not silence / near-zero artefact).  Uses pre-aligned-raw RMS so
    # that a stem with a few loud transients doesn't look louder than
    # it actually is; overall RMS captures "continuously present drum
    # hits throughout the recording".
    drums_pre = loaded.get("drums")
    if drums_pre is not None:
        pre_db = _rms_db(drums_pre)
        drums_reliable = pre_db >= -50.0
    else:
        drums_reliable = False

    # --- mix: melody-only (exclude bass + drums) for centroid ----------
    # breakdown + drums density use FULL RAW mix because they describe
    # the whole-song soundstage the way a human reviewer hears it.
    # Band-% also uses FULL RAW mix (no per-stem unity-RMS normalize),
    # otherwise bass always dominates every band by construction (1:1
    # RMS with a kick drum means ~80 % low-band % regardless of how
    # the human-perceived mix actually sounds).  Centroid remains
    # melody-only — its semantic job is to describe melodic-layer
    # brightness ("bright keyboard texture during breakdown").
    melody_keys = [k for k in aligned if k not in ("bass", "drums")]
    melody_ys = [aligned[k] for k in melody_keys]
    melody_mix = np.mean(melody_ys, axis=0) if melody_ys else list(aligned.values())[0]

    # Normalized full mix: all stems unity-RMS first.
    #   Used for: breakdown detection (energy plunge shape), density
    #   calculations when the dedicated drums stem is unavailable.
    # Raw full mix: stems summed as-is (Demucs separation preserves
    #   relative loudness between instruments).
    #   Used for: 3-band ratios, centroid → these require the true
    #   "how loud is the vocal compared to the cymbals" information
    #   that per-stem normalization erases.
    def _norm(y: np.ndarray) -> np.ndarray:
        r = float(np.sqrt(np.mean(y**2))) if y.size else 1e-8
        return y / max(r, 1e-8)

    norm_full_mix = np.mean([_norm(y) for y in aligned.values()], axis=0)
    raw_full_mix = np.mean(list(aligned.values()), axis=0)
    dur = min_len / float(sr)

    # --- mix centroid (melody only) -------------------------------------
    centroid = float(librosa.feature.spectral_centroid(y=melody_mix, sr=sr)[0].mean())

    # --- mix 3-band ratio (REAL-SPECTRUM) -------------------------------
    #
    # 2026-09-04 revision — replaced the prior "bass stem = LOW only /
    # melody filter / drums filter" construction with a REAL 3-band
    # filter applied to the UNITY-RMS FULL MIX.  Rationale:
    #
    #   - The old construction only produced sensible numbers when ALL
    #     three stem kinds (bass / drums / melody) were present.  When
    #     the user uploaded only a mix track (mono analysis path was
    #     actually fine because it never touched this function, but any
    #     batch that called compute_group_metrics with incomplete stems
    #     got LOW=0, HIGH=0.1, MID=99 — completely wrong band balance).
    #   - Even with all stems present, the old "LOW = bass only" rule
    #     under-counted kick-drum low energy (a human reviewer hears
    #     the combined bass + kick as the LOW band, not bass alone).
    #   - "HIGH = melody 2500-8k + drums 2500-8k RMS sos" was conflating
    #     guitar harmonics with cymbals; the two are perceptually
    #     different but mathematically inseparable on a single stem.
    #
    # Real 3-band on unity-RMS full mix fixes all three failure modes
    # with zero branching logic:
    #
    #   LOW  = 31.5 Hz – 250 Hz     (bass + kick fundamentals)
    #   MID  = 250 Hz – 2000 Hz     (melody fundamentals + low formants)
    #   HIGH = 2000 Hz – 8000 Hz    (cymbals, bright harmonics, sibilance)
    #
    # Edge cases this handles correctly:
    #   - only "mix" stem present → mono full-mix 3-band balance
    #   - missing bass → kick low energy stays inside LOW (good!)
    #   - missing drums → cymbal energy inside HIGH via full-mix bandpass
    #   - all stems present → same answer as a human would hear
    #
    # We keep melody_mix / raw_full_mix / norm_full_mix above for
    # centroid, breakdown, and drums-density respectively — those
    # subsystems have their own semantic requirements and don't change.
    def _band_rms(signal: np.ndarray, freq_lo: float, freq_hi: float | None) -> float:
        if signal.size == 0:
            return 0.0
        nyq = sr * 0.5
        freqs = []
        if freq_lo > 0:
            freqs.append(freq_lo / nyq)
        if freq_hi is not None:
            freqs.append(freq_hi / nyq)
        if not freqs:
            return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)) + 1e-12)
        btype = "bandpass" if len(freqs) == 2 else ("highpass" if freq_lo > 0 else "lowpass")
        Wn = freqs[0] if len(freqs) == 1 else freqs
        try:
            import scipy.signal as _sps  # scipy is std via librosa

            b_ord = min(4, 2 if len(freqs) == 2 else 3)
            bb, ab = _sps.butter(b_ord, Wn, btype=btype)
            yf = _sps.lfilter(bb, ab, signal.astype(np.float64))
            return float(np.sqrt(np.mean(yf**2)) + 1e-12)
        except Exception:
            return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)) + 1e-12)

    # Unity-RMS full mix — every stem equally loud, so relative band
    # percentages reflect how a human listener perceives the mix.
    norm_full_mix = np.mean([_norm(y) for y in aligned.values()], axis=0)
    low_band_rms = _band_rms(norm_full_mix, 31.5, 250.0)
    mid_band_rms = _band_rms(norm_full_mix, 250.0, 2000.0)
    high_band_rms = _band_rms(norm_full_mix, 2000.0, 8000.0)

    # Convert RMS balance → band percentages.  Using raw RMS without
    # log-weighting matches reviewer ordinality; equal-loudness log dB
    # scaling would underweight bass's physical dominance too much.
    btot = low_band_rms + mid_band_rms + high_band_rms + 1e-12
    band_low_pct = round(low_band_rms / btot * 100, 1)
    band_mid_pct = round(mid_band_rms / btot * 100, 1)
    band_high_pct = round(high_band_rms / btot * 100, 1)

    # --- mix breakdowns (norm mix, not raw) ----------------------------
    # breakdowns are whole-song energy plunge shape.  The RAW mix can
    # be uneven (e.g. just vocals + quiet guitar recorded with much
    # lower loudness), whereas norm mix has a stable 0 dB median that
    # makes the -8 dB plunge rule work uniformly.
    _fm_rms = librosa.feature.rms(y=norm_full_mix, frame_length=2048, hop_length=1024)[0]
    _fm_med_db = float(np.median(20.0 * np.log10(_fm_rms + 1e-12))) if _fm_rms.size else -999.0
    mix_reliable = _fm_med_db >= -45.0
    if mix_reliable:
        breakdowns = _detect_breakdowns(
            norm_full_mix, sr, bucket_s=2.0, plunge_db=7.0, min_consec=1
        )
    else:
        breakdowns = []

    # --- drums density (hybrid beat-track + onset-rate) ----------------
    # First check if the DRUMS stem is actually usable.  A lot of these
    # songs (帝国理工春日影, Somebody to Love, Invent Animate...) have
    # drums stems with median RMS < -50 dB — Demucs basically failed
    # to separate them from the lock-phone / noise / lo-fi recording.
    # Running beat_track / onset on near-silence gives garbage "density".
    # In that case we fall back to the full mix — less ideal (guitar/
    # vocals clutter the transient count) but far better than noise.
    def _rms_db(y: np.ndarray) -> float:
        r = float(np.sqrt(np.mean(y**2))) if y.size else 1e-12
        return 20.0 * np.log10(max(r, 1e-12))

    drums_reliable = False
    if "drums" in aligned:
        drums_rms_db = _rms_db(aligned["drums"])
        if drums_rms_db >= -50.0:
            drums_source = aligned["drums"]
        else:
            drums_source = norm_full_mix
    else:
        drums_source = norm_full_mix

    drums_bpm = _resolve_bpm(drums_source, sr, dur)
    drums_8ths = drums_bpm * 2.0 / 60.0 if drums_bpm > 0 else 0.0
    drums_onsets = 0.0
    try:
        oenv = librosa.onset.onset_strength(y=drums_source, sr=sr)
        onsets = librosa.onset.onset_detect(
            y=drums_source, sr=sr, onset_envelope=oenv, backtrack=False, delta=0.02, wait=1
        )
        drums_onsets = float(len(onsets)) / max(dur, 1.0)
    except Exception:
        drums_onsets = 0.0

    # --- Second-pass drums_reliable filter (plausibility gate) ------------
    # RMS ≥-50 alone catches Demucs separation failures, but it does NOT
    # catch the *lock-phone overdub* failure mode where drums stem
    # contains some bass bleed and therefore passes -50 dB — but all the
    # rhythmic content is actually a commenter's voice on top of a
    # lo-fi recording (e.g. 帝国理工春日影皮套人锐评).
    #
    # Plausibility rules (a real band's drum track, even in a bad
    # recording, should satisfy all of them):
    #   - BPM in the 70-210 corridor (covers almost every popular genre
    #     from slow reggae 70 to thrash metal 210).
    #   - Sufficient transient density: drums_onsets ≥ 2.2 / s (a 4/4
    #     kick-only at 70 BPM still gives ≥ 2.3 onsets / s just from
    #     kick+snare).
    # If the primary stem (drums) fails these, drums_reliable→False and
    # we switch drums_source to full_mix, RE-RUN bpm/onsets, then check
    # plausibility again; if the full_mix still fails plausibility,
    # drums_reliable stays False (all density reports are unreliable).
    def _plausible(bpm: float, onsets_p_s: float) -> bool:
        return (70.0 <= bpm <= 210.0) and (onsets_p_s >= 2.2)

    primary_plausible = _plausible(drums_bpm, drums_onsets)
    # Did we use the dedicated drums stem?
    used_drums_stem = "drums" in aligned and _rms_db(aligned["drums"]) >= -50.0

    if used_drums_stem and not primary_plausible:
        # The dedicated drums stem *claimed* to have content but its
        # rhythm is implausible.  Fall back to the norm mix for a
        # second opinion.
        drums_source = norm_full_mix
        drums_bpm = _resolve_bpm(drums_source, sr, dur)
        drums_8ths = drums_bpm * 2.0 / 60.0 if drums_bpm > 0 else 0.0
        try:
            oenv2 = librosa.onset.onset_strength(y=drums_source, sr=sr)
            ons2 = librosa.onset.onset_detect(
                y=drums_source, sr=sr, onset_envelope=oenv2, backtrack=False, delta=0.02, wait=1
            )
            drums_onsets = float(len(ons2)) / max(dur, 1.0)
        except Exception:
            drums_onsets = 0.0

    drums_reliable = _plausible(drums_bpm, drums_onsets)

    # --- vocals extreme + long notes -----------------------------------
    peak_frac = 0.0
    pitch_sd_semis = 0.0
    extreme_label = "no_vocals"
    long_notes: list[tuple[float, float]] = []
    long_voiced: list[tuple[float, float]] = []  # sustained voiced segments, pitch may vary (P3)
    max_ln_s = 0.0
    # --- rap/spoken counters (defaults filled when vocals absent) ---
    _v_rap_frames = 0
    _v_spoken_frames = 0
    _v_vocal_mode = "no_vocals"
    if "vocals" in aligned:
        vy = aligned["vocals"]
        f0, vf, _ = librosa.pyin(vy, sr=sr, fmin=70.0, fmax=1200.0, fill_na=0.0)
        peak_frac = float(np.mean(vf))
        vf0 = f0[vf]
        if len(vf0) >= 100:
            mean_f0 = float(np.mean(vf0))
            stdev = float(np.std(vf0))
            pitch_sd_semis = abs(12.0 * np.log2((mean_f0 + stdev) / max(mean_f0, 1.0)))
            if peak_frac < 0.12 or pitch_sd_semis > 7.0:
                extreme_label = "extreme_growl"
            elif pitch_sd_semis > 5.5:
                extreme_label = "octave_noise"
            else:
                extreme_label = "normal"
        else:
            extreme_label = "peak_frac_low"

        # ---- Override extreme_label with vocal_pitch_accuracy mode ----------------
        try:
            from analysis.pitch_accuracy import key_pitch_classes, vocal_pitch_accuracy

            _dummy_pcs = key_pitch_classes(0, "major")
            _vp = vocal_pitch_accuracy(vy, sr, _dummy_pcs)
            _vm = _vp.get("vocal_mode", "normal")
            # Expose counters regardless of override branch (callers
            # want to see the rap/spoken breakdown for diag use).
            _v_rap_frames = int(_vp.get("rap_frames", 0))
            _v_spoken_frames = int(_vp.get("spoken_frames", 0))
            _v_vocal_mode = _vm

            if _vm in ("rap", "spoken", "mixed"):
                extreme_label = _vm
            elif _vm == "peak_frac_low":
                extreme_label = "peak_frac_low"
        except Exception:
            _v_vocal_mode = extreme_label  # fallback to legacy pyin label
            pass

        # Two flavours of "long vocal moments":
        #   1) vocals_long_notes  — sustained notes with STABLE pitch
        #      (classic "long-note" skill check, pitch SD < 1 semitone)
        #   2) vocals_long_voiced — sustained voiced segments where the
        #      pitch can freely move.  Matches the human-review phrase
        #      "副歌顶起" / "整段主唱骑在伴奏上" where the singer carries
        #      a full section without dropping out.
        # Both use the same voiced-flag (pyin's voiced_prob) — the only
        # difference is the pitch-stability check.
        fd = 512.0 / sr
        cur_start: int | None = None

        def _flush(i: int) -> None:
            """Emits a pending voiced segment [cur_start, i) if long enough."""
            nonlocal cur_start, max_ln_s
            if cur_start is None:
                return
            seg_frames = i - cur_start
            seg_dur = seg_frames * fd
            # --- long_voiced (any pitch, continuous voiced) ---
            if seg_dur >= 3.0:
                long_voiced.append((round(cur_start * fd, 1), round(seg_dur, 1)))
            # --- long_notes (stable pitch) ---
            seg = f0[cur_start:i]
            seg = seg[seg > 0]
            if len(seg) >= 10 and seg_dur >= 3.0:
                seg_mean = float(np.mean(seg))
                seg_sd = float(np.std(seg))
                # stable if relative stdev < 10% (≈ 1 semitone)
                if seg_mean > 0 and seg_sd / seg_mean < 0.10:
                    long_notes.append((round(cur_start * fd, 1), round(seg_dur, 1)))
                    if seg_dur > max_ln_s:
                        max_ln_s = seg_dur
            cur_start = None

        for i, v in enumerate(vf):
            if v and cur_start is None:
                cur_start = i
            elif not v and cur_start is not None:
                _flush(i)
        # Fix off-by-one: if the stem ends while still voiced, the last
        # hanging segment was never flushed (e.g. a 12 s continuous held
        # note, or a real clip whose last section is a long sustained
        # vowel like 前进吧副歌 ending).
        _flush(len(vf))

        # Don't emit more than 20 of either (they are summaries).
        long_notes = long_notes[:20]
        long_voiced = long_voiced[:20]

    # --- vocals / background ratio per segment --------------------------
    bg_keys = [k for k in ("guitar", "bass", "other", "piano") if k in aligned]
    bg_ratio_seg: list[float] = []
    bg_ratio_overall = 0.0
    if "vocals" in aligned and bg_keys:
        vy = aligned["vocals"]
        bg = np.mean([aligned[k] for k in bg_keys], axis=0)
        n_segs = 12
        seg_len = len(vy) // n_segs
        if seg_len > 0:
            # "silent background" floor (~-66 dBFS).  When a segment has
            # literally zero background energy (synthetic test, a
            # breakdown section with all instruments dropped), the raw
            # rv/rb ratio blows up to 200+ dB — meaningless for the
            # human "vocals-vs-band" interpretation.  Floor rb to the
            # quietest "audible tail" level, keeping max readable vbg
            # around +40 dB.
            bg_floor = 1e-5
            for i in range(n_segs):
                seg_v = vy[i * seg_len : (i + 1) * seg_len]
                seg_bg = bg[i * seg_len : (i + 1) * seg_len]
                rv = max(float(np.sqrt(np.mean(seg_v**2))), 1e-12)
                rb = max(float(np.sqrt(np.mean(seg_bg**2))), bg_floor)
                bg_ratio_seg.append(round(float(20.0 * np.log10(rv / rb)), 1))
            rv_all = max(float(np.sqrt(np.mean(vy**2))), 1e-12)
            rb_all = max(float(np.sqrt(np.mean(bg**2))), bg_floor)
            bg_ratio_overall = round(float(20.0 * np.log10(rv_all / rb_all)), 1)

    return GroupMetrics(
        stem_quality_rms_db=stem_quality_rms_db,
        drums_reliable=drums_reliable,
        mix_reliable=mix_reliable,
        mix_spectral_centroid_hz=round(centroid, 0),
        mix_band_low_pct=band_low_pct,
        mix_band_mid_pct=band_mid_pct,
        mix_band_high_pct=band_high_pct,
        mix_breakdown_windows=breakdowns,
        mix_duration_s=round(dur, 1),
        drums_bpm=round(drums_bpm, 1),
        drums_8ths_per_sec=round(drums_8ths, 2),
        drums_onsets_per_sec=round(drums_onsets, 2),
        vocals_peak_frac=round(peak_frac, 3),
        vocals_pitch_stdev_semitones=round(pitch_sd_semis, 2),
        vocals_extreme_label=extreme_label,
        vocals_long_notes=long_notes[:20],
        vocals_long_voiced=long_voiced,
        vocals_max_long_note_s=round(max_ln_s, 1),
        vocals_rap_frames=_v_rap_frames,
        vocals_spoken_frames=_v_spoken_frames,
        vocals_vocal_mode=_v_vocal_mode,
        vbg_ratio_per_seg_db=bg_ratio_seg,
        vbg_ratio_overall_db=bg_ratio_overall,
    )


def _detect_breakdowns(
    y: np.ndarray,
    sr: int,
    *,
    bucket_s: float = 2.0,
    plunge_db: float = 8.0,
    min_consec: int = 2,
) -> list[tuple[float, float, float]]:
    """Find RMS-plunge windows (breakdowns) in a mix."""
    import librosa

    n_fft = 2048
    hop = n_fft // 2
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0]
    if rms.size == 0:
        return []
    rms_db = 20.0 * np.log10(rms + 1e-12)
    ft = np.arange(rms.size) * hop / float(sr)

    dur = len(y) / float(sr)
    buckets: list[tuple[float, float]] = []
    t = 0.0
    while t < dur:
        t1 = t + bucket_s
        m = (ft >= t) & (ft < t1)
        if m.any():
            buckets.append((round(t, 1), float(np.median(rms_db[m]))))
        t = t1
    if not buckets:
        return []
    vals = np.array([b[1] for b in buckets])
    med = float(np.median(vals))
    plunges = [(t, v) for t, v in buckets if v < med - plunge_db]

    windows: list[tuple[float, float, float]] = []
    cur: list[tuple[float, float]] = []
    for t, v in plunges:
        if cur and abs(t - cur[-1][0] - bucket_s) >= 0.1:
            if len(cur) >= min_consec:
                windows.append(
                    (
                        cur[0][0],
                        cur[-1][0] + bucket_s,
                        round(float(np.mean([cv - med for _, cv in cur])), 1),
                    )
                )
            cur = []
        cur.append((t, v))
    if cur and len(cur) >= min_consec:
        windows.append(
            (
                cur[0][0],
                cur[-1][0] + bucket_s,
                round(float(np.mean([cv - med for _, cv in cur])), 1),
            )
        )
    return windows


def _resolve_bpm(y: np.ndarray, sr: int, dur: float | None = None) -> float:
    """Hybrid beat-track + onset-rate BPM resolver.

    librosa.beat.beat_track often locks to sub- or super-harmonics on
    real-world drum stems.  We run it with multiple start_bpm guesses
    and pick the candidate whose beat intervals have the lowest CV.
    Then we compare its implied 8th-note rate against a raw-onset
    rate (delta=0.02) on the same stem.

    Decision tree:
    - If onset_rate is implausible (< 2 or > 10 /s), trust beat_track.
    - If beat_track x 2/60 agrees with onset_rate within 20 %, trust
      beat_track's clean integer BPM.
    - Otherwise onset_rate wins — it directly counts audible hits per
      second, matching the human evaluator's "次/秒" metric.  The
      returned BPM is then derived from onset_rate (onset_rate * 30).
    """
    import librosa

    if dur is None:
        dur = len(y) / float(sr)

    candidates: set[float] = set()
    for sb in (90, 120, 140, 160):
        for mult in (0.67, 1.0, 1.5, 2.0):
            candidates.add(round(sb * mult, 1))

    best_cv: tuple[float, float] | None = None
    for sb in sorted(candidates):
        try:
            t, f = librosa.beat.beat_track(y=y, sr=sr, trim=False, start_bpm=sb)
            tempo = float(np.atleast_1d(t)[0])
            beat_times = librosa.frames_to_time(f, sr=sr)
            if len(beat_times) < 10:
                continue
            ivl = np.diff(beat_times)
            cv = float(np.std(ivl) / np.mean(ivl) * 100.0)
            if best_cv is None or cv < best_cv[0]:
                best_cv = (cv, tempo)
        except Exception:
            continue

    bt_bpm = best_cv[1] if best_cv is not None else 0.0

    try:
        oenv = librosa.onset.onset_strength(y=y, sr=sr)
        onsets = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            onset_envelope=oenv,
            backtrack=False,
            delta=0.02,
            wait=1,
        )
        onset_rate = float(len(onsets)) / max(dur, 1.0)
    except Exception:
        onset_rate = 0.0

    bt_8ths = bt_bpm * 2.0 / 60.0 if bt_bpm > 0 else 0.0

    if onset_rate < 2.0 or onset_rate > 10.0:
        return bt_bpm
    if bt_8ths <= 0:
        return onset_rate * 60.0 / 2.0

    if abs(bt_8ths - onset_rate) / max(bt_8ths, onset_rate) <= 0.20:
        # beat_track and onset_rate agree — trust beat_track's integer BPM
        return bt_bpm

    # Diverged — onset_rate is the direct measurement of drum hits per
    # second (matching the human evaluator's density metric).
    return onset_rate * 60.0 / 2.0
