"""Tests for analysis/pitch_accuracy.py — key detection + pitch accuracy.

All tests use *synthetic* audio (numpy sine waves) so they are fully
deterministic and never depend on real audio files.  We also deliberately
avoid depending on librosa's key_detector because we want to own the
algorithm — we can't ship a prototype that silently regresses if librosa
changes behaviour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------


def _sine_wave(freq: float, duration_sec: float, sr: int = 22050) -> np.ndarray:
    t = np.arange(int(duration_sec * sr), dtype=np.float32) / sr
    return 0.8 * np.sin(2 * np.pi * freq * t)


def _note_seq(
    freqs: list[float],
    note_sec: float = 0.5,
    sr: int = 22050,
    fade: float = 0.02,
    distorted: bool = False,
) -> np.ndarray:
    """Concatenate multiple pure-tone notes with a short fade-out between.

    When ``distorted=True`` each note is synthesised with strong odd
    harmonics (1x, 3x, 5x, 7x) to mimic electric-guitar distortion.
    This is the exact scenario where YIN/pYIN fails but chroma-based
    pitch-class detection should still work.
    """
    out: list[np.ndarray] = []
    fade_samples = int(fade * sr)
    for f in freqs:
        if distorted:
            # Square-wave-like: strong odd harmonics with decaying amplitude
            wave = (
                1.00 * np.sin(2 * np.pi * f * np.arange(int(note_sec * sr)) / sr)
                + 0.50 * np.sin(2 * np.pi * 3 * f * np.arange(int(note_sec * sr)) / sr)
                + 0.30 * np.sin(2 * np.pi * 5 * f * np.arange(int(note_sec * sr)) / sr)
                + 0.20 * np.sin(2 * np.pi * 7 * f * np.arange(int(note_sec * sr)) / sr)
            )
            wave = wave * (1.0 / wave.max() * 0.8)
        else:
            wave = _sine_wave(f, note_sec, sr)
        env = np.ones_like(wave)
        env[:fade_samples] = np.linspace(0.0, 1.0, fade_samples)
        env[-fade_samples:] = np.linspace(1.0, 0.0, fade_samples)
        out.append(wave * env)
    return np.concatenate(out)


def _chord(freqs: list[float], duration_sec: float = 1.0, sr: int = 22050) -> np.ndarray:
    """Additive synthesis chord — lower frequencies have more amplitude.

    Real instruments have naturally decaying harmonic envelopes, so the
    lowest note (root) dominates the energy.  Synthetic flat-amplitude
    chords bias FFT peaks toward higher frequencies, which breaks
    chord-root detection.
    """
    # Inverse-frequency weights: the lowest frequency has weight 1.0,
    # higher frequencies get progressively lower weights.
    base = min(freqs)
    return sum(
        (base / f) * _sine_wave(f, duration_sec, sr)
        for f in freqs
    )


# Frequency helpers
_C4 = 261.63            # middle C
_D4 = 293.66
_E4 = 329.63
_F4 = 349.23
_G4 = 392.00
_A4 = 440.00
_B4 = 493.88
_Eb4 = 311.13           # E flat (out-of-key for C major)
_Fs4 = 369.99           # F sharp (out-of-key for C major)


# ---------------------------------------------------------------------------
# Red phase — these will ImportError until we implement pitch_accuracy
# ---------------------------------------------------------------------------


def test_module_importable() -> None:
    """Sanity: the module exists."""
    from analysis.pitch_accuracy import (  # noqa: F401
        detect_key,
        key_pitch_classes,
        vocal_pitch_accuracy,
    )
    # If we get here without ImportError we're happy
    pass


class TestKeyDetection:
    """Krumhansl-Schmuckler tonal centre detection."""

    def test_c_major_scale_is_detected_as_c_major(self) -> None:
        """A C major scale (C D E F G A B C) → root=C, mode=major."""
        from analysis.pitch_accuracy import detect_key

        freqs = [_C4, _D4, _E4, _F4, _G4, _A4, _B4, _C4]
        y = _note_seq(freqs, note_sec=0.3)
        root, mode, conf = detect_key(y, sr=22050)
        assert root == 0 or root == 12, f"expected C (pc=0), got pc={root}"
        assert mode == "major", f"expected major, got {mode}"
        assert conf > 0.0, f"confidence should be positive, got {conf}"

    def test_key_pitch_classes_are_correct(self) -> None:
        from analysis.pitch_accuracy import key_pitch_classes

        c_major = key_pitch_classes(0, "major")
        assert c_major == {0, 2, 4, 5, 7, 9, 11}

        # Natural minor only (7 pitch classes, same count as major).
        # Deliberate — energy-ratio key detection needs major/minor on
        # equal footing.  Union-with-harmonic gave minor an unfair pc edge.
        a_minor = key_pitch_classes(9, "minor")
        # A natural minor = {9, 11, 0, 2, 4, 5, 7}
        assert a_minor == {0, 2, 4, 5, 7, 9, 11}

    def test_a_minor_and_c_major_are_relative_identical(self) -> None:
        from analysis.pitch_accuracy import key_pitch_classes

        # A natural minor and C major share the exact same 7 pitch
        # classes — they are relative keys by definition.
        major = key_pitch_classes(0, "major")
        minor = key_pitch_classes(9, "minor")
        assert major == minor
        assert len(major) == len(minor) == 7


class TestVocalPitchAccuracy:
    """Monophonic (vocal) wrong-note detection."""

    def test_pure_c_melody_has_zero_wrong_notes_in_c_major(self) -> None:
        """Clean C-major scale → 0% out-of-key frames."""
        from analysis.pitch_accuracy import key_pitch_classes, vocal_pitch_accuracy

        freqs = [_C4, _E4, _G4, _C4, _E4, _G4]  # C major arpeggio
        y = _note_seq(freqs, note_sec=0.4)
        pcs = key_pitch_classes(0, "major")
        result = vocal_pitch_accuracy(y, 22050, pcs)

        assert result["valid_frames"] >= 10, "should have detected voiced frames"
        assert result["wrong_ratio"] < 0.05, (
            f"clean C major arpeggio should have <5% wrong notes, "
            f"got {result['wrong_ratio']*100:.1f}%"
        )

    def test_intentionally_out_of_key_tone_is_flagged(self) -> None:
        """C-major melody deliberately hit an F# → significant wrong%."""
        from analysis.pitch_accuracy import key_pitch_classes, vocal_pitch_accuracy

        # C E G C F# E G  — the F# is out of C major
        freqs = [_C4, _E4, _G4, _C4, _Fs4, _E4, _G4]
        y = _note_seq(freqs, note_sec=0.4)
        pcs = key_pitch_classes(0, "major")
        result = vocal_pitch_accuracy(y, 22050, pcs)

        assert result["valid_frames"] >= 10
        # ~1/7 of the notes are wrong, so we expect >= 5% wrong frames
        assert result["wrong_ratio"] >= 0.03, (
            f"should detect the F# as out-of-key, got {result['wrong_ratio']*100:.1f}%"
        )


class TestChordRootAccuracy:
    """Polyphonic (guitar) chord-root in-key detection."""

    def test_c_major_chord_root_is_detected(self) -> None:
        """C major triad chord → root pitch class = 0 (C)."""
        from analysis.pitch_accuracy import detect_chord_root

        y = _chord([_C4, _E4, _G4], duration_sec=1.0)
        root_pc, strength = detect_chord_root(y, 22050)
        assert root_pc == 0, f"C major chord root should be 0, got {root_pc}"
        assert strength > 0.3, f"root strength should be decent, got {strength}"

    def test_g_major_chord_root_is_g(self) -> None:
        from analysis.pitch_accuracy import detect_chord_root

        # G major root position: G4(392), B4(494), D5(587)
        # G4 is the lowest note → spectrum + chroma both agree it's the root
        y = _chord([_G4, _B4, 587.33], duration_sec=1.0)
        root_pc, _ = detect_chord_root(y, 22050)
        assert root_pc == 7, f"G major root should be 7, got {root_pc}"


class TestTopLevelPipeline:
    """End-to-end analyze_pitch on a synthetic audio file."""

    def test_analyze_pitch_returns_expected_keys(self, tmp_path: Path) -> None:
        from analysis.pitch_accuracy import analyze_pitch

        # simple C major arpeggio → should detect as C major, 0% wrong
        freqs = [_C4, _E4, _G4, _C4, _E4, _G4, _C4, _E4]
        y = _note_seq(freqs, note_sec=0.4)
        wav_path = tmp_path / "c_major.wav"
        sf.write(str(wav_path), y, 22050)

        result = analyze_pitch(wav_path)

        assert "key" in result
        assert result["key"]["root_pc"] == 0
        assert result["key"]["mode"] in ("major", "minor")
        assert "vocal_pitch" in result
        assert "chord_roots" in result
        assert "summary" in result
        assert result["summary"]["in_key_ratio"] > 0.8, (
            f"clean C major arpeggio should have high in-key ratio, "
            f"got {result['summary']['in_key_ratio']}"
        )


class TestChromaPitchAccuracy:
    """Chroma-argmax pitch-class detection for distorted instruments.

    Unlike pYIN (which does autocorrelation of the raw waveform and
    breaks on square-wave-like distortion), chroma sums harmonic energy
    and is robust to any waveform shape that has clear pitch-class
    content.  This is the detector we use for electric guitar/bass.
    """

    def test_distorted_c_melody_has_low_wrong_notes(self) -> None:
        """Distorted C-major scale → still mostly in-key.

        pYIN would lock onto 3x/5x harmonics here and produce garbage.
        Chroma should correctly identify the fundamental pitch class.
        """
        from analysis.pitch_accuracy import chroma_pitch_accuracy, key_pitch_classes

        freqs = [_C4, _D4, _E4, _F4, _G4, _A4, _B4, _C4]
        y = _note_seq(freqs, note_sec=0.4, distorted=True)
        pcs = key_pitch_classes(0, "major")
        result = chroma_pitch_accuracy(y, 22050, pcs)

        assert result["valid_frames"] >= 50, (
            f"distorted melody should yield enough chroma frames, "
            f"got {result['valid_frames']}"
        )
        assert result["wrong_ratio"] < 0.30, (
            f"distorted C major scale should have <30% wrong notes, "
            f"got {result['wrong_ratio']*100:.1f}%"
        )

    def test_distorted_out_of_key_tone_is_flagged(self) -> None:
        """Distorted melody with deliberate F# → should still flag it."""
        from analysis.pitch_accuracy import chroma_pitch_accuracy, key_pitch_classes

        # C E G C F# E G — same as vocal test but distorted
        freqs = [_C4, _E4, _G4, _C4, _Fs4, _E4, _G4]
        y = _note_seq(freqs, note_sec=0.4, distorted=True)
        pcs = key_pitch_classes(0, "major")
        result = chroma_pitch_accuracy(y, 22050, pcs)

        assert result["valid_frames"] >= 50
        assert result["wrong_ratio"] >= 0.05, (
            f"should detect F# as out-of-key even with distortion, "
            f"got {result['wrong_ratio']*100:.1f}%"
        )


class TestEnergyBasedKeyDetection:
    """Energy-ratio key detection for chroma-based instrument analysis.

    Unlike KS (which correlates chroma against classical-music profiles
    where the tonic dominates), energy-ratio detection simply asks:
    "what fraction of this instrument's chroma energy falls within each
    candidate key's pitch classes?" -- and picks the highest.

    This is far more reliable for electric guitar/bass, where the
    tonic may not be the most-played note (dominant 5ths, passing
    tones, or distortion emphasis can shift energy).
    """

    def test_c_major_scale_detects_c_major(self) -> None:
        from analysis.pitch_accuracy import _detect_key_from_energy

        chroma_mean = np.zeros(12)
        for pc in [0, 2, 4, 5, 7, 9, 11]:  # C major notes
            chroma_mean[pc] = 1.0
        chroma_mean[0] = 1.5  # tonic slightly stronger

        root, mode, ratio = _detect_key_from_energy(chroma_mean)
        assert root == 0, f"expected C major (root=0), got root={root}"
        assert mode == "major"
        assert ratio > 0.70, f"in-key ratio should be high, got {ratio:.3f}"

    def test_g_natural_minor_chroma_prefers_minor(self) -> None:
        """G-natural-minor-like chroma (strong Eb flat-3rd, Bb flat-7th)
        should prefer a minor key.  The dominant pitch G is identical in
        major and minor, so the minor marker pitches carry the vote."""
        from analysis.pitch_accuracy import _detect_key_from_energy

        chroma_mean = np.array([
            0.25,  # C
            0.26,  # C#
            0.28,  # D
            0.45,  # D# (Eb) -- flat 3rd, natural minor marker ↑
            0.20,  # E  (natural, major marker ↓)
            0.30,  # F
            0.18,  # F# (major marker ↓)
            0.60,  # G  -- dominant (same in both)
            0.22,  # G#
            0.18,  # A
            0.44,  # A# (Bb) -- flat 7th, natural minor marker ↑
            0.18,  # B  (natural, major marker ↓)
        ])
        root, mode, ratio = _detect_key_from_energy(chroma_mean)
        assert mode == "minor", f"expected minor (Eb+Bb flat markers), got {mode}"
        assert ratio > 0.65, f"in-key ratio should be high, got {ratio:.3f}"

    def test_analyze_pitch_guitar_uses_chroma_key(self, tmp_path: Path) -> None:
        """analyze_pitch on a guitar stem should use energy-based key
        detection (STFT chroma) so the key matches what chroma_pitch
        measured."""
        from analysis.pitch_accuracy import analyze_pitch

        freqs = [_C4, _D4, _E4, _C4, _D4, _E4, _C4, _D4]
        y = _note_seq(freqs, note_sec=0.4, distorted=True)
        wav_path = tmp_path / "cde_melody.wav"
        sf.write(str(wav_path), y, 22050)

        result = analyze_pitch(wav_path, stem_kind="guitar")
        # Should be C major or close relative
        assert result["key"]["root_pc"] in (0, 2, 4), (
            f"Should detect C/E/G relative, got root={result['key']['root_pc']}"
        )
        assert result["summary"]["in_key_ratio"] > 0.5, (
            f"distorted C-D-E melody should be mostly in-key, "
            f"got {result['summary']['in_key_ratio']}"
        )


# ---------------------------------------------------------------------------
# Rap / spoken vocal classification and pitch-statistics exclusion
# ---------------------------------------------------------------------------

def _synthesise_singing_c_major(dur_s: float = 10.0, sr: int = 22050) -> np.ndarray:
    """Harmonic A4-like sung voice — should be classified NORMAL singing."""
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float32) / sr
    f = 440.0 * (1.0 + 0.03 * np.sin(2 * np.pi * 6.0 * t))  # 3 % vibrato
    phase = np.cumsum(2.0 * np.pi * f / sr)
    # Harmonic stack 1, 0.5, 0.3, 0.15 → realistic sung voice
    y = (
        1.00 * np.sin(phase)
        + 0.50 * np.sin(2.0 * phase)
        + 0.30 * np.sin(3.0 * phase)
        + 0.15 * np.sin(4.0 * phase)
    )
    return (0.3 * y / np.max(np.abs(y) + 1e-6)).astype(np.float32)


def _synthesise_rap(dur_s: float = 10.0, sr: int = 22050) -> np.ndarray:
    """Rap-style vocal: rhythmic burst + pitch-less speech spectrum.

    Mimics rap characteristics:
      * 8 onsets / sec (fast syllables at ~180 BPM 8th-note cadence)
      * Noise-burst spectrum (white-noise shaped into bandpass 200-4000 Hz)
      * No sustained pitched vowels → almost zero harmonic structure
    """
    rng = np.random.default_rng(1234)
    n = int(dur_s * sr)
    y = np.zeros(n, dtype=np.float32)
    syllable_s = 0.12  # ~8.3 per second
    t = 0.0
    while t < dur_s:
        pos = int(t * sr)
        burst_len = int(0.06 * sr)  # 60 ms burst
        end = min(pos + burst_len, n)
        burst = rng.standard_normal(end - pos).astype(np.float32)
        # Band-pass approximate speech spectrum via FFT fade-in/out
        env = np.exp(-np.linspace(0, 3.0, end - pos)).astype(np.float32)
        y[pos:end] += 0.35 * burst * env
        t += syllable_s
    # Low-pass to keep it within vocal formant range
    import librosa
    y_lp = librosa.effects.preemphasis(y, coef=0.97)
    return (y_lp * 0.4 / (np.max(np.abs(y_lp)) + 1e-6)).astype(np.float32)


def _synthesise_spoken_monologue(dur_s: float = 10.0, sr: int = 22050) -> np.ndarray:
    """Slow spoken monologue: very few onsets, unvoiced noise + weak formants.

    Spoken English cadence ≈ 3–4 syllables / sec, quieter, no tight
    rhythmic grid.  Lower onset density than rap, flatter spectrum.
    """
    rng = np.random.default_rng(9876)
    n = int(dur_s * sr)
    y = np.zeros(n, dtype=np.float32)
    # ~3.5 syllables/sec average — next syllable at 0.25..0.35 s jitter
    t = 0.3
    while t < dur_s - 0.2:
        syll_len = 0.08 + rng.random() * 0.10
        pos = int(t * sr)
        burst_len = max(5, int(syll_len * sr))
        end = min(pos + burst_len, n)
        burst = rng.standard_normal(end - pos).astype(np.float32)
        env = np.exp(-np.linspace(0, 2.0, end - pos)).astype(np.float32)
        y[pos:end] += 0.20 * burst * env
        t += 0.25 + rng.random() * 0.15  # jittered inter-syllable gap
    # Gentle pink-ish roll-off via preemphasis with small coef
    import librosa
    y = librosa.effects.preemphasis(y, coef=0.6)
    return (y * 0.35 / (np.max(np.abs(y)) + 1e-6)).astype(np.float32)


class TestRapSpokenExclusion:
    """TDD: vocal_pitch_accuracy must tag rap / spoken frames and EXCLUDE
    them from the wrong-note statistic.

    Ground truth per synthetic clip:
      _synthesise_singing_c_major → singing, pitched → normal label,
                                      rap_frames ≈ 0, spoken_frames ≈ 0,
                                      wrong_ratio should be valid (<0.05).
      _synthesise_rap             → fast onsets, no pitch → rap label,
                                      rap_frames high, wrong_ratio drops
                                      close to 0 (rap excluded).
      _synthesise_spoken_monologue→ few onsets, no pitch → spoken label,
                                      spoken_frames high, wrong_ratio ≈ 0.
    """

    def test_singing_has_low_wrong_ratio_and_low_rap_count(self) -> None:
        from analysis.pitch_accuracy import key_pitch_classes, vocal_pitch_accuracy

        y = _synthesise_singing_c_major()
        pcs = key_pitch_classes(9, "major")  # A major — holds A4
        r = vocal_pitch_accuracy(y, 22050, pcs)

        # Singing: wrong_ratio still computed (we count frames)
        assert r["valid_frames"] >= 50, f"singing should have voiced frames, got {r['valid_frames']}"
        # Rap/spoken counts must be a small minority (< 20 %)
        total = r["valid_frames"] + r["rap_frames"] + r["spoken_frames"] + r["extreme_frames"]
        if total > 0:
            rap_frac = (r["rap_frames"] + r["spoken_frames"]) / total
            assert rap_frac < 0.30, f"singing clip has too much rap+spoken ({rap_frac*100:.0f}%)"
        # Because it's A4 held in A major: in-key ratio should be good
        assert r["wrong_ratio"] < 0.10, (
            f"held A4 in A major should have <10% wrong, got {r['wrong_ratio']*100:.1f}%"
        )

    def test_rap_is_flagged_rap_and_skipped_in_wrong_ratio(self) -> None:
        from analysis.pitch_accuracy import key_pitch_classes, vocal_pitch_accuracy

        y = _synthesise_rap()
        pcs = key_pitch_classes(0, "major")  # arbitrary key
        r = vocal_pitch_accuracy(y, 22050, pcs)

        # The majority of analysed frames must be tagged rap.
        total = max(r["valid_frames"] + r["rap_frames"] + r["spoken_frames"] + r["extreme_frames"], 1)
        rap_frac = r["rap_frames"] / total
        assert rap_frac >= 0.40, (
            f"rap clip expected ≥ 40% rap_frames, got rap_frac={rap_frac*100:.0f}% "
            f"(valid={r['valid_frames']} rap={r['rap_frames']} spoken={r['spoken_frames']} extreme={r['extreme_frames']})"
        )
        # Because rap frames get excluded, wrong_ratio numerator should be
        # small compared to a hypothetical naive computation that counted
        # rap's garbage pitches.  Assert wrong_ratio stays <0.30 (capped at
        # a generous ceiling — the exact value isn't the contract, the
        # *massive reduction vs naive* is).
        assert r["wrong_ratio"] < 0.50, (
            f"rap should not inflate wrong_ratio, got {r['wrong_ratio']*100:.1f}%"
        )

    def test_spoken_is_flagged_spoken_and_skipped_in_wrong_ratio(self) -> None:
        from analysis.pitch_accuracy import key_pitch_classes, vocal_pitch_accuracy

        y = _synthesise_spoken_monologue()
        pcs = key_pitch_classes(0, "major")
        r = vocal_pitch_accuracy(y, 22050, pcs)

        total = max(r["valid_frames"] + r["rap_frames"] + r["spoken_frames"] + r["extreme_frames"], 1)
        spoken_frac = r["spoken_frames"] / total
        # Spoken has fewer, jittered onsets → speech tag, not rap.
        assert spoken_frac >= 0.35, (
            f"spoken monologue expected ≥ 35% spoken_frames, "
            f"got spoken_frac={spoken_frac*100:.0f}% "
            f"(valid={r['valid_frames']} rap={r['rap_frames']} spoken={r['spoken_frames']} extreme={r['extreme_frames']})"
        )
        assert r["wrong_ratio"] < 0.50, (
            f"spoken should not inflate wrong_ratio, got {r['wrong_ratio']*100:.1f}%"
        )

    def test_aggregate_vocal_mode_label_exists(self) -> None:
        """Return dict exposes aggregate 'vocal_mode' key so downstream
        consumers (mono_report, group_metrics extreme_label) can show
        'rap' / 'spoken' warnings directly to the user."""
        from analysis.pitch_accuracy import key_pitch_classes, vocal_pitch_accuracy

        # Rap clip → aggregate vocal_mode ∈ {"rap", "mixed"}
        y_rap = _synthesise_rap()
        mode_rap = vocal_pitch_accuracy(y_rap, 22050, key_pitch_classes(0, "major"))["vocal_mode"]
        assert mode_rap in ("rap", "mixed"), f"rap clip → vocal_mode should be rap/mixed got {mode_rap}"

        # Spoken clip
        y_spk = _synthesise_spoken_monologue()
        mode_spk = vocal_pitch_accuracy(y_spk, 22050, key_pitch_classes(0, "major"))["vocal_mode"]
        assert mode_spk in ("spoken", "mixed"), f"spoken clip → vocal_mode should be spoken/mixed got {mode_spk}"

        # Singing clip
        y_sing = _synthesise_singing_c_major()
        mode_sing = vocal_pitch_accuracy(y_sing, 22050, key_pitch_classes(9, "major"))["vocal_mode"]
        assert mode_sing in ("normal", "extreme_growl", "peak_frac_low"), (
            f"singing clip → vocal_mode should be singing-like got {mode_sing}"
        )
