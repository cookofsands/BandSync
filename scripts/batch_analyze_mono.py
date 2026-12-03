"""批量分析下载的单轨音频（mono 管线 + 多频段）。

用法：
    python scripts/batch_analyze_mono.py data/downloads
    python scripts/batch_analyze_mono.py data/downloads --ext mp3
    python scripts/batch_analyze_mono.py data/downloads --clear-output
    python scripts/batch_analyze_mono.py data/downloads --legacy       # 只用旧 mono 管线

默认走多频段管线：把混音分成 full/low/mid/high 四段独立跑节奏稳定性，
专门用于定位鼓/贝斯 vs 吉他/键盘 vs 人声 哪一段飘了。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

AUDIO_EXTS_DEFAULT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}
FFMPEG_CANDIDATES = [
    r"C:\Softwares\ffmpeg\bin\ffmpeg.exe",
    r"C:\Softwares\ffmpeg\bin\ffmpeg",
    "ffmpeg",
]


def find_ffmpeg() -> str:
    for candidate in FFMPEG_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return str(path)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise SystemExit("未找到 ffmpeg，请确认 C:\\Softwares\\ffmpeg\\bin\\ffmpeg.exe 已安装。")


def iter_audio_files(folder: Path, exts: Iterable[str]) -> list[Path]:
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts}
    # 仅扫描顶层文件，避免把 _bandsync_output/ 下已转码的 source.wav 也拉进来。
    # 同时把 JiJiDown 的 Log / Temp 目录产物排除掉。
    candidates = [p for p in folder.iterdir() if p.is_file()]
    files = [p for p in candidates if p.suffix.lower() in ext_set and "log" not in p.name.lower()]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def transcode_to_wav(source: Path, dest_wav: Path, ffmpeg: str) -> None:
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(source),
        "-ar",
        "22050",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dest_wav),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if completed.returncode != 0 or not dest_wav.is_file():
        raise RuntimeError(f"ffmpeg 转码失败：{completed.stderr[:400]}")


def safe_stem(path: Path) -> str:
    """把文件名里的空格/特殊字符替换成下划线，避免后续路径解析出问题。"""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in path.stem)[:80]


def summarise_result(result: dict, multiband: bool = False) -> dict:
    """Extract the CSV-row summary from either mono or multiband result."""
    if multiband:
        bands = result.get("bands", []) or []
        overall = result.get("overall", {}) or {}
        # Prefer the worst (most unstable) band for the "main" row.
        worst_label = overall.get("worst_band", "full")
        worst_band = next(
            (b for b in bands if b.get("label") == worst_label),
            bands[0] if bands else {},
        )
        full_band = next(
            (b for b in bands if b.get("label") == "full"), {}
        )
        problems = worst_band.get("problems", []) if isinstance(worst_band, dict) else []
        return {
            "problem_count": worst_band.get("problem_count", len(problems)),
            "max_severity": max(
                (str(p.get("kind", "")) for p in problems), default="none"
            ),
            "worst_window_start_s": problems[0]["start"] if problems else "",
            "worst_window_end_s": problems[0]["end"] if problems else "",
            "duration_s": result.get("duration", 0.0),
            "detected_beats": full_band.get("beat_count", 0),
            "tempo_cv": full_band.get("tempo_cv_pct", ""),
            "range_bpm": full_band.get("tempo_range_bpm", ""),
            "drift_count": worst_band.get("drift_count", 0),
            "jitter_count": worst_band.get("jitter_count", 0),
            "design_jump_count": worst_band.get("design_jump_count", 0),
            "worst_band": worst_label,
            "worst_score": overall.get("worst_score", 0.0),
            "bands_summary": " | ".join(
                f"{b.get('label')}:cv={b.get('tempo_cv_pct', 0)}%/pc={b.get('problem_count', 0)}"
                for b in bands
            ),
        }

    # mono pipeline
    problem_windows = result.get("problem_windows", [])
    reference = result.get("reference", {}) or {}
    global_tempo = result.get("global_metrics", {}).get("tempo", {}) or {}
    mono_metrics = result.get("mono_metrics", {}) or {}
    detected_beats = (
        mono_metrics.get("beat_count")
        or reference.get("beat_count")
        or 0
    )
    tempo_cv = (
        mono_metrics.get("tempo_cv")
        if mono_metrics.get("tempo_cv") is not None
        else global_tempo.get("tempo_cv_pct", "")
    )
    range_bpm = (
        mono_metrics.get("range_bpm")
        if mono_metrics.get("range_bpm") is not None
        else global_tempo.get("tempo_range_bpm", "")
    )
    worst = max(problem_windows, key=lambda w: float(w.get("score", 0.0))) if problem_windows else {}
    return {
        "problem_count": len(problem_windows),
        "max_severity": max(
            (str(w.get("kind", w.get("severity", ""))) for w in problem_windows),
            default="none",
        ),
        "worst_window_start_s": worst.get("start", "") if worst else "",
        "worst_window_end_s": worst.get("end", "") if worst else "",
        "duration_s": result.get("duration", 0.0),
        "detected_beats": detected_beats,
        "tempo_cv": tempo_cv,
        "range_bpm": range_bpm,
        "drift_count": sum(1 for w in problem_windows if w.get("kind") == "drift"),
        "jitter_count": sum(1 for w in problem_windows if w.get("kind") == "jitter"),
        "design_jump_count": sum(
            1 for w in problem_windows if w.get("kind") == "design_jump"
        ),
    }


def write_summary_csv(rows: list[dict], csv_path: Path, multiband: bool = False) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "status",
        "duration_s",
        "detected_beats",
        "tempo_cv",
        "range_bpm",
        "problem_count",
        "max_severity",
        "worst_window_start_s",
        "worst_window_end_s",
        "drift_count",
        "jitter_count",
        "design_jump_count",
    ]
    if multiband:
        fieldnames.extend(["worst_band", "worst_score", "bands_summary"])
    fieldnames.append("error")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="批量单轨音频分析（BandSync mono 管线）")
    parser.add_argument("input_dir", type=Path, help="包含音频的目录（子目录会递归扫描）")
    parser.add_argument(
        "--ext",
        action="append",
        default=[],
        help="要处理的扩展名（可多次指定，如 --ext mp3 --ext m4a）。默认处理 wav/mp3/m4a/flac/ogg/webm",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出目录，默认 <input_dir>/_bandsync_output",
    )
    parser.add_argument("--clear-output", action="store_true", help="清空已有输出")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个，0 表示全部")
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="使用旧的单频段 mono 管线（仅参考），默认用多频段管线",
    )
    args = parser.parse_args()

    input_dir: Path = args.input_dir
    if not input_dir.is_dir():
        raise SystemExit(f"目录不存在：{input_dir}")

    output_dir = args.output or (input_dir / "_bandsync_output")
    if args.clear_output and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exts = set(args.ext) if args.ext else AUDIO_EXTS_DEFAULT
    files = iter_audio_files(input_dir, exts)
    if args.limit and args.limit > 0:
        files = files[: args.limit]

    if not files:
        raise SystemExit(
            f"在 {input_dir} 下没找到可处理的音频（扩展={sorted(exts)}）。"
        )

    print(f"[batch] 找到 {len(files)} 个音频文件")
    print(f"[batch] 输出目录：{output_dir}")

    ffmpeg = find_ffmpeg()
    print(f"[batch] 使用 ffmpeg：{ffmpeg}")

    # 延迟导入避免 CLI 启动慢
    from analysis import AnalysisConfig
    from analysis.mono_pipeline import analyze_mono_session
    from analysis.mono_report import build_mono_report
    from analysis.multiband_pipeline import analyze_multiband_session

    use_multiband = not args.legacy

    config_path = Path("configs/analysis.json")
    config = AnalysisConfig.from_json(config_path) if config_path.is_file() else AnalysisConfig()

    rows: list[dict] = []
    for index, audio_path in enumerate(files, start=1):
        stem = safe_stem(audio_path)
        per_audio_dir = output_dir / stem
        per_audio_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{index}/{len(files)}] {audio_path.name}")

        row = {"file": audio_path.name, "status": "ok", "error": ""}
        try:
            # 转码（如果已经是 wav 也统一走一次，确保 22050 mono）
            target_wav = per_audio_dir / "source.wav"
            if audio_path.suffix.lower() == ".wav":
                shutil.copy2(audio_path, target_wav)
            else:
                transcode_to_wav(audio_path, target_wav, ffmpeg)

            if use_multiband:
                result = analyze_multiband_session(target_wav, config)
            else:
                result = analyze_mono_session(target_wav, config)

            # 保存 JSON
            json_path = per_audio_dir / "analysis.json"
            json_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )

            # 保存 Markdown 报告
            report_md = result.get("report_markdown")
            if not report_md:
                report_md = build_mono_report(result)
            md_path = per_audio_dir / "report.md"
            md_path.write_text(report_md, encoding="utf-8")

            summary = summarise_result(result, multiband=use_multiband)
            row.update(summary)
            extra = ""
            if use_multiband and summary.get("worst_band"):
                extra = f"  ⚠ 最差频段={summary['worst_band']}({summary['worst_score']})"
            print(
                f"       ✓ duration={summary['duration_s']:.1f}s  "
                f"beats={summary['detected_beats']}  "
                f"problems={summary['problem_count']}  "
                f"drift={summary['drift_count']} jitter={summary['jitter_count']}"
                f"{extra}"
            )
        except Exception as exc:  # noqa: BLE001
            row["status"] = "error"
            row["error"] = str(exc)[:500]
            print(f"       ✗ 失败：{exc}")
        rows.append(row)

    csv_path = output_dir / "summary.csv"
    write_summary_csv(rows, csv_path, multiband=use_multiband)

    ok = sum(1 for r in rows if r["status"] == "ok")
    fail = sum(1 for r in rows if r["status"] == "error")
    print("")
    print("=" * 50)
    mode_label = "多频段" if use_multiband else "单频段"
    print(f"[done] {mode_label} · 总计 {len(rows)} 个 · 成功 {ok} · 失败 {fail}")
    print(f"[done] 汇总：{csv_path.resolve()}")
    print(f"[done] 明细：{output_dir.resolve()}")


if __name__ == "__main__":
    main()
