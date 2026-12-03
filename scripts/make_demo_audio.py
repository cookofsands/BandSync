# scripts/make_demo_audio.py
# 合成一段 4 轨 demo 录音，故意注入节奏偏移 + 失真 + 自然 minor 7 音阶。
# 用例：启动后端 → 这 4 轨各上传为 drums/bass/guitar/vocal → 跑分析 → 看 BandSync 能不能抓出问题
# 运行： .\.venv\Scripts\python.exe scripts\make_demo_audio.py

from pathlib import Path
import numpy as np
import soundfile as sf

SR = 44100
DUR = 30.0                   # seconds
N = int(SR * DUR)
BPM = 120.0
BEAT = 60.0 / BPM            # 0.5 s per beat
OUT_DIR = Path("data/demo-input")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def envelope(n: int, attack: float = 0.005, decay: float = 0.3) -> np.ndarray:
    """ADSR-ish envelope."""
    env = np.ones(n)
    a = int(attack * SR)
    d = int(decay * SR)
    env[:a] = np.linspace(0, 1, a)
    tail = n - d
    if tail > a:
        env[tail:] = np.linspace(1, 0, d)
    return env


def beat_pulses() -> np.ndarray:
    """Kick drum impulses at 120 BPM, stereo click + fast decay."""
    t = np.arange(N) / SR
    beat_mask = (t % BEAT) < 0.02
    # 2x faster on 8th notes for snare-ish
    snare_mask = (t % BEAT) < 0.005
    env = envelope(N, attack=0.001, decay=0.15)
    out = np.zeros(N)
    out[beat_mask] += 0.8 * (np.random.randn(N)[beat_mask] * 0.3 + 1.0)
    out[snare_mask] += 0.3 * np.random.randn(N)[snare_mask]
    out *= env
    # INTENTIONAL OFFSET: slow down 5 beats in the middle (seconds 12-16)
    mid = slice(int(12 * SR), int(16 * SR))
    out[mid] = np.roll(out[mid], int(0.12 * SR))  # 120 ms late
    return out.astype(np.float32)


def bass_track() -> np.ndarray:
    """80 Hz square wave on every beat, natural minor 7 progression: Am - Dm - E7 - Am."""
    notes = [55.0, 55.0, 73.4, 82.4, 65.4, 65.4, 87.3, 98.0]  # A1, D2, E2 chord roots simplified
    out = np.zeros(N, dtype=np.float32)
    beats_per_note = 2
    for i, f in enumerate(notes):
        start = int(i * BEAT * beats_per_note * SR)
        end = int((i + 1) * BEAT * beats_per_note * SR)
        seg_len = min(end - start, N - start)
        if seg_len <= 0:
            break
        seg_t = np.arange(seg_len) / SR
        seg = 0.5 * np.sign(np.sin(2 * np.pi * f * seg_t)) * envelope(seg_len, attack=0.01, decay=0.2)
        out[start:start + seg_len] = seg
    return out


def guitar_track() -> np.ndarray:
    """Distorted C-minor pentatonic CQT-style sweep (3s per note, 10 notes) + mild clip.
    INTENTIONAL DISTORTION: tanh(x * 4) to clip."""
    freqs = [130.8, 146.8, 164.8, 196.0, 220.0, 174.6, 196.0, 220.0, 261.6, 196.0]  # C minor pent + E flat
    out = np.zeros(N, dtype=np.float32)
    per_note = int(3.0 * SR)
    for i, f in enumerate(freqs):
        start = i * per_note
        end = start + per_note
        if start >= N:
            break
        seg_len = per_note - 1
        seg_t = np.arange(seg_len) / SR
        clean = np.sin(2 * np.pi * f * seg_t) + 0.3 * np.sin(2 * np.pi * f * 2 * seg_t)
        dist = np.tanh(clean * 4.0)   # intentional distortion — trick pYIN, good for Chroma
        env = envelope(seg_len, attack=0.01, decay=0.5)
        out[start:start + seg_len] = (0.4 * dist * env).astype(np.float32)
    return out


def vocal_track() -> np.ndarray:
    """Sawtooth-ish vocal melody over same chord progression as bass, natural minor 7.
    Slight vibrato + formant-ish filter."""
    # A minor natural 7: A3, B3, C4, D4, E4, F4, G#4, A4 — use A minor major 7 chord tones
    scale = [220.0, 246.9, 261.6, 293.7, 329.6, 349.2, 415.3, 440.0]
    out = np.zeros(N, dtype=np.float32)
    per_note = int(DUR / 8 * SR)
    for i, f in enumerate(scale):
        start = i * per_note
        end = start + per_note
        if start >= N:
            break
        seg_len = per_note - 1
        seg_t = np.arange(seg_len) / SR
        vibrato = 1.0 + 0.02 * np.sin(2 * np.pi * 6 * seg_t)
        saw = 2 * (seg_t * f - np.floor(seg_t * f + 0.5))
        env = envelope(seg_len, attack=0.05, decay=0.8)
        # formant-ish low-pass (simple): average with delay
        filt = 0.5 * saw + 0.5 * np.roll(saw, 3)
        out[start:start + seg_len] = (0.25 * filt * vibrato * env).astype(np.float32)
    return out


def save(name: str, data: np.ndarray) -> None:
    path = OUT_DIR / name
    sf.write(path, data, SR, subtype="PCM_16")
    size_kb = path.stat().st_size / 1024
    print(f"  ✔ {path}  {size_kb:.0f} KB")


if __name__ == "__main__":
    print(f"合成 demo 轨道 → {OUT_DIR}/  (SR={SR}, {DUR}s)")
    drums = beat_pulses()
    bass = bass_track()
    guitar = guitar_track()
    vocal = vocal_track()

    # 合成 mono 混音作为 bandmix（供 KS key detection + natural minor 7 分类）
    mix = drums + bass + guitar + vocal
    mix = mix / max(1e-3, np.max(np.abs(mix))) * 0.95

    save("drums.wav", drums)
    save("bass.wav", bass)
    save("guitar.wav", guitar)
    save("vocal.wav", vocal)
    save("mix_mono.wav", mix)

    print("\n合成完成。故意注入的 BandSync 测试点：")
    print("  • 12-16s 鼓轨整体慢了 120 ms → 应该触发 problem window")
    print("  • 吉他带强失真 (tanh*4)      → 应该验证 Chroma 自适应浓度 vs pYIN 失败")
    print("  • 自然 minor 7 音阶 (Am - Dm - E7 - Am) → KS 应识别为 A minor natural")
    print("  • 整体 BPM 120                  → 节奏检测 sanity")
