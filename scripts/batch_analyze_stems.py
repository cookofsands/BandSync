"""声部级（stem-level）批量分析。

扫描 H:\\Download 下 Demucs 分离出的 *_drums.wav / *_bass.wav /
*_guitar.wav / *_piano.wav / *_vocals.wav / *_other.wav 文件，
每轨独立跑 mono 管线，生成声部级稳定性报告。

用法：
    python scripts/batch_analyze_stems.py H:\\Download
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Make project root importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis import AnalysisConfig  # noqa: E402
from analysis.mono_pipeline import analyze_mono_session  # noqa: E402

# Known stem suffixes from Demucs 6-stem model
STEM_SUFFIXES = ("_drums", "_bass", "_guitar", "_piano", "_vocals", "_other")
STEM_LABELS = {
    "drums": "鼓组",
    "bass": "贝斯",
    "guitar": "吉他",
    "piano": "键盘",
    "vocals": "人声",
    "other": "其他",
}


def identify_stem(filename: str) -> tuple[str, str] | None:
    """Return (track_key, stem_type) from a Demucs-separated filename.

    E.g. ``...Av113978902643588P1_drums.wav`` →
         track_key = ``...Av113978902643588P1``, stem_type = ``drums``
    """
    name = Path(filename).stem  # strip .wav
    for suffix in STEM_SUFFIXES:
        if name.endswith(suffix):
            track_key = name[: -len(suffix)]
            return track_key, suffix.lstrip("_")
    return None


def safe_dirname(name: str) -> str:
    """Sanitize a track key for filesystem use."""
    sanitized = re.sub(r'[\\/:*?"<>|]+', "_", name)
    return sanitized[:120]


def score_result(result: dict) -> dict:
    """Extract a compact score dict from a mono pipeline result."""
    from analysis.mono_features import summarise_windows

    problems = result.get("problem_windows", [])
    ref = result.get("reference", {}) or {}
    tempo = result.get("global_metrics", {}).get("tempo", {}) or {}
    beat_count = ref.get("beat_count", 0)
    cv = tempo.get("tempo_cv_pct", 0.0)
    rng = tempo.get("tempo_range_bpm", 0.0)
    duration = result.get("duration", 0.0)

    summary = summarise_windows(problems, beat_count)

    # New health_score (0-100, higher = worse)
    # Combines window-level severity (top8_avg_score, uncapped) with
    # global tempo instability (CV). top8_avg is the strongest predictor
    # of user-perceived issue severity.
    top8 = summary["top8_avg_score"]
    # Map top8 (typically 1-8) to 0-100 range, with CV as a tiebreaker
    score = min(100.0, top8 * 8.0 + cv * 1.5)

    return {
        "beat_count": beat_count,
        "tempo_cv": round(float(cv), 2),
        "range_bpm": round(float(rng), 2),
        "problem_count": summary["problem_count"],
        "drift_count": summary["drift_count"],
        "jitter_count": summary["jitter_count"],
        "drift_ratio": round(summary["drift_ratio"], 2),
        "top8_avg_score": round(summary["top8_avg_score"], 2),
        "per_beat_problem_score": round(summary["per_beat_problem_score"], 4),
        "max_score": round(summary["max_score"], 2),
        "duration_s": round(float(duration), 1),
        "health_score": round(score, 1),
        "error": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="声部级批量分析")
    parser.add_argument("input_dir", help="Demucs 分离文件目录")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "stem_output"),
        help="输出目录",
    )
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 首，0=全部")
    parser.add_argument(
        "--note-apocalypse",
        action="store_true",
        default=True,
        help="标注 Apocalypse 为专业录音对照组",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Group stems by track -------------------------------------------------
    tracks: dict[str, dict[str, Path]] = defaultdict(dict)
    for f in sorted(input_dir.glob("*.*")):
        identified = identify_stem(f.name)
        if identified is None:
            continue
        track_key, stem_type = identified
        tracks[track_key][stem_type] = f

    if args.limit > 0:
        keys = sorted(tracks.keys())[: args.limit]
        tracks = {k: tracks[k] for k in keys}

    print(f"发现 {len(tracks)} 首曲目，共 {sum(len(v) for v in tracks.values())} 个 stem")
    print()

    config = AnalysisConfig()

    # --- Analyse every stem ----------------------------------------------------
    all_rows: list[dict] = []
    track_summaries: dict[str, dict] = {}

    for track_key in sorted(tracks.keys()):
        stems = tracks[track_key]
        display_name = track_key
        sanitized = safe_dirname(track_key)
        track_out = output_dir / sanitized
        track_out.mkdir(parents=True, exist_ok=True)

        is_apocalypse = "apocalypse" in track_key.lower()

        print(f"▶ {display_name[:80]}")
        if is_apocalypse:
            print("  📌 对照组：专业乐队正式演出，非排练")
        print(f"   stems: {', '.join(stems.keys())}")

        stem_scores: dict[str, dict] = {}
        for stem_type, wav_path in sorted(stems.items()):
            try:
                result = analyze_mono_session(wav_path, config, stem_kind=stem_type)
                summary = score_result(result)
                stem_scores[stem_type] = summary

                # Per-stem JSON
                stem_out = track_out / f"{stem_type}.json"
                stem_out.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                print(
                    f"   {STEM_LABELS.get(stem_type, stem_type):<6}  "
                    f"beats={summary['beat_count']:>4}  "
                    f"cv={summary['tempo_cv']:>5.1f}%  "
                    f"problems={summary['problem_count']}  "
                    f"score={summary['health_score']:.0f}"
                )
            except Exception as exc:  # noqa: BLE001
                stem_scores[stem_type] = {
                    "beat_count": 0,
                    "tempo_cv": 0.0,
                    "range_bpm": 0.0,
                    "problem_count": 0,
                    "drift_count": 0,
                    "jitter_count": 0,
                    "duration_s": 0.0,
                    "health_score": 0.0,
                    "error": str(exc)[:300],
                }
                print(f"   {STEM_LABELS.get(stem_type, stem_type):<6}  ✗ {exc}")

        # --- Per-track summary ---------------------------------------------------
        if not stem_scores:
            continue

        scores_only = {k: v["health_score"] for k, v in stem_scores.items() if not v.get("error")}
        if scores_only:
            worst_stem = max(scores_only, key=scores_only.get)
            best_stem = min(scores_only, key=scores_only.get)
        else:
            worst_stem = best_stem = "?"

        track_meta = {
            "track_key": track_key,
            "display_name": display_name,
            "is_apocalypse": is_apocalypse,
            "worst_stem": worst_stem,
            "worst_score": stem_scores.get(worst_stem, {}).get("health_score", 0.0),
            "best_stem": best_stem,
            "best_score": stem_scores.get(best_stem, {}).get("health_score", 0.0),
            "stems": stem_scores,
        }
        track_summaries[track_key] = track_meta

        for stem_type, s in stem_scores.items():
            row = {
                "track": display_name[:70],
                "stem": stem_type,
                "stem_label": STEM_LABELS.get(stem_type, stem_type),
                "is_apocalypse": is_apocalypse,
                **s,
            }
            row["worst_stem_of_track"] = worst_stem
            row["best_stem_of_track"] = best_stem
            all_rows.append(row)

        print()

    # --- Write CSV -------------------------------------------------------------
    csv_path = output_dir / "stem_summary.csv"
    fieldnames = [
        "track",
        "stem",
        "stem_label",
        "is_apocalypse",
        "beat_count",
        "tempo_cv",
        "range_bpm",
        "problem_count",
        "drift_count",
        "jitter_count",
        "duration_s",
        "health_score",
        "worst_stem_of_track",
        "best_stem_of_track",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    # --- Write track-level summary JSON ---------------------------------------
    summary_path = output_dir / "track_summary.json"
    summary_path.write_text(
        json.dumps(track_summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # --- Print final cross-track comparison -----------------------------------
    print("=" * 80)
    print("声部级分析完成 · 各曲目 × 乐器 健康分矩阵")
    print("=" * 80)
    print()

    stems_order = ["drums", "bass", "guitar", "piano", "vocals", "other"]
    header = f"{'track':<45}" + "".join(f" {STEM_LABELS[s]:>6}" for s in stems_order)
    print(header)
    print("-" * len(header))
    for _track_key, meta in sorted(track_summaries.items()):
        row_parts = [meta["display_name"][:44]]
        if meta.get("is_apocalypse"):
            row_parts[-1] = "[对照组] " + row_parts[-1]
        for s in stems_order:
            sc = meta["stems"].get(s, {}).get("health_score", -1)
            if sc < 0:
                row_parts.append(f"{'—':>6}")
            else:
                marker = " ⚠" if sc >= 30 else ""
                row_parts.append(f"{sc:>5.0f}{marker}")
        print("".join(row_parts))

    print()
    print(f"CSV 明细：{csv_path}")
    print(f"JSON 汇总：{summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
