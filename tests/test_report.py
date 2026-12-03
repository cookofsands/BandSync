from analysis.report import build_template_report


def result_fixture() -> dict:
    return {
        "global_metrics": {
            "tempo": {"average_bpm": 152.0, "tempo_cv_pct": 2.5},
            "tracks": {
                "bass": {
                    "median_offset_ms": 18.0,
                    "median_abs_offset_ms": 22.0,
                    "matched_count": 32,
                    "coverage_pct": 64.0,
                }
            },
        },
        "problem_windows": [
            {
                "start": 10.0,
                "end": 18.0,
                "score": 1.2,
                "reasons": ["bass 与鼓轨中位绝对偏移 54.0ms"],
            }
        ],
        "quality": {"warnings": []},
    }


def test_template_report_only_uses_supplied_evidence() -> None:
    report = build_template_report(result_fixture())

    assert "152.0 BPM" in report
    assert "10.0s–18.0s" in report
    assert "54.0ms" in report
    assert "错音" in report


def test_template_report_handles_insufficient_data() -> None:
    result = result_fixture()
    result["global_metrics"]["tracks"]["bass"]["median_offset_ms"] = None
    result["global_metrics"]["tracks"]["bass"]["median_abs_offset_ms"] = None

    report = build_template_report(result)

    assert "暂不作同步判断" in report
