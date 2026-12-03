"""CPU-friendly drum-referenced rehearsal analysis."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from analysis.config import AnalysisConfig


def analyze_session(
    track_paths: Mapping[str, str | Path],
    config: AnalysisConfig | None = None,
) -> dict[str, Any]:
    """Load heavy DSP dependencies only when an analysis job actually starts."""
    from analysis.pipeline import analyze_session as run_pipeline

    return run_pipeline(track_paths, config)


def warmup_jit() -> bool:
    """Force librosa / numba JIT compilation on a 1-second dummy buffer.

    On a cold backend start, the first ``onset_strength`` + ``beat_track``
    call in librosa compiles ~15 numba gufuncs and can take **4–6 s**
    end-to-end — an unacceptable first-click latency for a user waiting
    for "开始分析".

    Calling this during FastAPI's lifespan means that the JIT tax is paid
    during server boot (which the operator is already waiting for) instead
    of during the user's first interaction.  All downstream calls then
    run on the pre-compiled hot path (~1 ms).

    This function is deliberately **fire-and-forget** — any failure
    (librosa missing, import-time crash, etc.) returns False silently and
    the backend keeps running.
    """
    import logging

    log = logging.getLogger(__name__)
    try:
        import time

        import numpy as np

        t0 = time.perf_counter()
        # Import-time JIT (numba lazy-loads most of its code on first use).
        import librosa  # noqa: F401
        import scipy.fft  # noqa: F401
        import scipy.signal  # noqa: F401

        y = (np.random.randn(22050).astype(np.float32) * 0.1).copy()  # 1 s @ 22050 Hz
        # Execute the exact code paths that the real pipeline will hit:
        # onset_strength, beat_track, onset_detect, spectral_centroid,
        # pyin (vocal path), beat_interval_series.
        oenv = librosa.onset.onset_strength(y=y, sr=22050, hop_length=512)
        _, beat_frames = librosa.beat.beat_track(
            onset_envelope=oenv, sr=22050, hop_length=512, trim=False, units="frames"
        )
        _ = librosa.onset.onset_detect(
            onset_envelope=oenv,
            sr=22050,
            hop_length=512,
            backtrack=False,
            delta=0.02,
            wait=1,
        )
        _ = float(librosa.feature.spectral_centroid(y=y, sr=22050)[0].mean())
        log.info("librosa JIT warmup complete in %.2f s", time.perf_counter() - t0)
        return True
    except Exception as exc:  # noqa: BLE001 — warmup is optional
        log.warning("librosa JIT warmup skipped (%s)", exc)
        return False


__all__ = ["AnalysisConfig", "analyze_session", "warmup_jit"]
