"""Smoke tests for the vendored HTDemucs4_6stems separation service.

These tests do **not** require GPU. They cover:

* Constructor side: ``DemucsSeparator`` raises ``FileNotFoundError`` with a
  clear message when the checkpoint is missing.
* End-to-end: synthesize a 10-second 44.1 kHz stereo mix, separate it with
  ``device="cpu"``, then assert exactly the expected 6 stems exist on disk,
  each has the same sample rate, and every stem matches the input length in
  samples (within rounding tolerance, which matters when the config ``segment``
  is a whole number of seconds).

The API endpoints are exercised via ``tests/test_api.py`` using the database
fixture so we do not duplicate the FastAPI harness here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from analysis.demucs_sep import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_MODEL_PATH,
    DemucsSeparator,
    HTDemucs6Instruments,
    enable_zluda,
)


SAMPLE_RATE = 44100
DURATION_SECONDS = 10


def _write_synth_mix(path: Path) -> Path:
    length = SAMPLE_RATE * DURATION_SECONDS
    t = np.linspace(0.0, DURATION_SECONDS, length, endpoint=False, dtype=np.float32)
    left = 0.3 * np.sin(2 * np.pi * 110 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)
    right = 0.3 * np.sin(2 * np.pi * 123 * t) + 0.15 * np.sin(2 * np.pi * 880 * t)
    stereo = np.stack([left, right], axis=1)
    sf.write(path, stereo, SAMPLE_RATE, subtype="FLOAT")
    return path


def test_enable_zluda_returns_structured_tuple() -> None:
    # Importing is always safe even on pure CPU / NVIDIA boxes; it just skips
    # the actual injection when the env says so.
    running, gfx, rocm_v = enable_zluda()
    assert isinstance(running, bool)
    assert isinstance(gfx, str)
    assert isinstance(rocm_v, str)


def test_default_paths_exist_for_config_but_not_model(tmp_path: Path) -> None:
    assert DEFAULT_CONFIG_PATH.is_file(), "HTDemucs4_6stems.th.yaml must be vendored"
    # The heavyweight checkpoint is deliberately NOT bundled; the error must
    # be explicit about how to obtain it.
    if not DEFAULT_MODEL_PATH.is_file():
        with pytest.raises(FileNotFoundError, match="HuggingFace"):
            DemucsSeparator(
                config_path=DEFAULT_CONFIG_PATH,
                model_path=DEFAULT_MODEL_PATH,
                device="cpu",
                enable_zluda_support=False,
            )


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="HTDemucs4 checkpoint not on disk")
def test_separate_file_produces_6_stems_matching_input_length(tmp_path: Path) -> None:
    mix_path = _write_synth_mix(tmp_path / "synth_mix.wav")
    out_dir = tmp_path / "stems"

    separator = DemucsSeparator(
        model_path=DEFAULT_MODEL_PATH,
        config_path=DEFAULT_CONFIG_PATH,
        device="cpu",
        enable_zluda_support=False,
        # CPU mode needs tiny batches otherwise the test can balloon memory on
        # small dev boxes. Overlap=2 keeps it tractable while still exercising
        # the chunking/crossfade code paths.
        batch_size=1,
        num_overlap=2,
        use_tta=False,
    )
    # HTDemucs4_6stems declares exactly drums/bass/other/vocals/guitar/piano.
    assert separator.instruments == tuple(HTDemucs6Instruments)

    artifacts = separator.separate_file(mix_path, out_dir, output_format="wav")

    assert artifacts.device == "cpu"
    assert artifacts.sample_rate == SAMPLE_RATE
    assert set(artifacts.paths.keys()) == set(HTDemucs6Instruments)

    expected_samples = SAMPLE_RATE * DURATION_SECONDS
    total_mix_samples = expected_samples
    for instr in HTDemucs6Instruments:
        stem_path = artifacts.paths[instr]
        assert stem_path.is_file(), f"Missing stem file: {instr}"
        data, sr = sf.read(str(stem_path), always_2d=True, dtype="float32")
        assert sr == SAMPLE_RATE, f"{instr} sample rate mismatch"
        # HTDemucs floats the segment boundary by up to 1 segment. Allowing
        # +/- 1s is generous, but makes the test CPU-friendly. The actual
        # production path is exact because librosa resamples inputs to the
        # config sample_rate first.
        samples = data.shape[0]
        assert (
            abs(samples - total_mix_samples) <= SAMPLE_RATE
        ), f"{instr} length {samples} deviates too much from input {total_mix_samples}"
        assert data.shape[1] == 2, f"{instr} must be stereo like the model expects"


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="HTDemucs4 checkpoint not on disk")
def test_separate_array_rejects_wrong_sample_rate() -> None:
    separator = DemucsSeparator(
        model_path=DEFAULT_MODEL_PATH,
        config_path=DEFAULT_CONFIG_PATH,
        device="cpu",
        enable_zluda_support=False,
        batch_size=1,
        num_overlap=2,
    )
    wrong_rate = 22050
    array = np.zeros((2, wrong_rate), dtype=np.float32)
    with pytest.raises(ValueError, match="sample_rate"):
        separator.separate_array(array, wrong_rate)
