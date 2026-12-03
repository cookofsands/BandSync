"""Inspect Beat/Tempo robustness for a local drum or mixed rehearsal WAV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# See analyze_demo.py: make the script runnable without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.audio import load_mono  # noqa: E402
from analysis.config import AnalysisConfig  # noqa: E402
from analysis.features import (  # noqa: E402
    build_tempo_curve,
    detect_drum_beats,
    detect_onsets,
)
from analysis.metrics import tempo_metrics  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect beat tracking on a local WAV. Mixed audio can test reference robustness, "
            "but cannot support instrument-attributed synchronization conclusions."
        )
    )
    parser.add_argument("input", type=Path, help="Local WAV file owned or licensed by the user")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/external/reference-inspection.json"),
        help="JSON output path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path("configs/analysis.json")
    config = AnalysisConfig.from_json(config_path) if config_path.is_file() else AnalysisConfig()
    audio, _ = load_mono(args.input, config.analysis_sample_rate)
    estimated_tempo, beat_times, _ = detect_drum_beats(audio, config)
    events = detect_onsets(audio, config)
    curve = build_tempo_curve(beat_times)

    result = {
        "source": str(args.input.resolve()),
        "mode": "reference-only",
        "estimated_tempo_bpm": round(estimated_tempo, 2),
        "beat_count": int(beat_times.size),
        "onset_count": len(events),
        "tempo_metrics": tempo_metrics(curve),
        "tempo_curve": curve,
        "scope": (
            "A mixed track only tests beat/tempo extraction. It cannot identify bass or guitar "
            "offsets without synchronized stems."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reference inspection saved to {args.output.resolve()}")
    print(f"Estimated tempo: {result['estimated_tempo_bpm']} BPM")
    print(f"Detected beats: {result['beat_count']}")


if __name__ == "__main__":
    main()
