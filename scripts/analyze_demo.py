"""Run the full pipeline against generated demo tracks and persist inspectable JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Running a file puts its own directory on sys.path, not the project root, so
# `python scripts/analyze_demo.py` fails unless the package was installed with
# `pip install -e .`.  Make the documented command work either way.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import AnalysisConfig, analyze_session  # noqa: E402

INPUT = Path("data/demo-input")
OUTPUT = Path("data/demo-output/analysis.json")


def main() -> None:
    required = [INPUT / "drums.wav", INPUT / "bass.wav"]
    if not all(path.is_file() for path in required):
        raise SystemExit("Generate demo audio first: python scripts/generate_demo_audio.py")

    tracks = {
        instrument: INPUT / f"{instrument}.wav"
        for instrument in ("drums", "bass", "guitar")
        if (INPUT / f"{instrument}.wav").is_file()
    }
    config_path = Path("configs/analysis.json")
    config = AnalysisConfig.from_json(config_path) if config_path.is_file() else AnalysisConfig()
    result = analyze_session(tracks, config)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Analysis saved to {OUTPUT.resolve()}")
    print(f"Detected beats: {result['reference']['beat_count']}")
    print(f"Problem windows: {len(result['problem_windows'])}")
    for instrument, metrics in result["global_metrics"]["tracks"].items():
        print(
            f"{instrument}: median_abs={metrics['median_abs_offset_ms']}ms, "
            f"coverage={metrics['coverage_pct']}%"
        )


if __name__ == "__main__":
    main()
