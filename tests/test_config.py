import pytest

from analysis.config import AnalysisConfig


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError, match="ordered"):
        AnalysisConfig(good_offset_ms=50, warning_offset_ms=40, bad_offset_ms=80)


def test_default_config_is_serializable() -> None:
    values = AnalysisConfig().to_dict()

    assert values["analysis_sample_rate"] == 22_050
    assert values["window_beats"] == 16


def test_coverage_threshold_must_be_a_percentage() -> None:
    with pytest.raises(ValueError, match="minimum_coverage_pct"):
        AnalysisConfig(minimum_coverage_pct=101)
