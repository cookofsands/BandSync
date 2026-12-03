"""Generate a copyright-free synchronized WAV session with a known late bass window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 44_100
DURATION = 32.0
BPM = 120.0
OUTPUT = Path("data/demo-input")


def add_tone(
    audio: np.ndarray,
    start_time: float,
    frequency: float,
    amplitude: float,
    decay_seconds: float,
) -> None:
    start = round(start_time * SAMPLE_RATE)
    length = min(round(decay_seconds * SAMPLE_RATE), audio.size - start)
    if start < 0 or length <= 0:
        return
    time = np.arange(length) / SAMPLE_RATE
    envelope = np.exp(-time * 20 / decay_seconds)
    audio[start : start + length] += amplitude * np.sin(2 * np.pi * frequency * time) * envelope


def build_tracks() -> dict[str, np.ndarray]:
    samples = round(DURATION * SAMPLE_RATE)
    tracks = {
        "drums": np.zeros(samples, dtype=np.float32),
        "bass": np.zeros(samples, dtype=np.float32),
        "guitar": np.zeros(samples, dtype=np.float32),
    }
    beat_interval = 60 / BPM
    for beat_time in np.arange(0.5, DURATION - 0.2, beat_interval):
        add_tone(tracks["drums"], float(beat_time), 70, 0.9, 0.11)

        bass_offset = 0.072 if 20 <= beat_time < 28 else 0.018
        add_tone(tracks["bass"], float(beat_time + bass_offset), 110, 0.72, 0.18)

        guitar_offset = -0.022
        add_tone(tracks["guitar"], float(beat_time + guitar_offset), 330, 0.42, 0.09)

    return {name: np.clip(audio, -1, 1) for name, audio in tracks.items()}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for instrument, audio in build_tracks().items():
        sf.write(OUTPUT / f"{instrument}.wav", audio, SAMPLE_RATE, subtype="PCM_16")
    print(f"Generated synchronized demo tracks in {OUTPUT.resolve()}")
    print("Known conditions:")
    print("  drums   : on the beat (reference)")
    print("  bass    : +18ms globally, +72ms between 20s and 28s")
    print("  guitar  : -22ms globally (deliberately early)")


if __name__ == "__main__":
    main()
