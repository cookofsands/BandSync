"""Deterministic Chinese report for the mono-track pipeline."""

from __future__ import annotations

from typing import Any


def _fmt_range(seconds: float) -> str:
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes}:{rest:05.2f}"


def build_mono_report(result: dict[str, Any]) -> str:
    global_metrics = result["global_metrics"]
    tempo = global_metrics["tempo"]
    problems: list[dict[str, Any]] = result.get("problem_windows", [])
    windows: list[dict[str, Any]] = result.get("windows", [])
    quality = result.get("quality", {})

    parts: list[str] = [
        "本报告基于单轨混合录音的节拍稳定性分析，在 ±2–5 秒窗口粒度上"
        "识别持续渐快/渐慢和局部节奏波动。"
    ]

    average_bpm = tempo.get("average_bpm")
    tempo_cv = tempo.get("tempo_cv_pct")
    if average_bpm is not None and tempo_cv is not None:
        parts.append(
            f"整体录音估计速度约为 {average_bpm:.1f} BPM，拍间隔变异系数为 {tempo_cv:.1f}%。"
        )

    design_jumps = [w for w in windows if w.get("severity") == "design_jump"]
    if design_jumps:
        parts.append(
            "检测到以下速度设计变化（可能是写歌时就这么设计的，不计入异常）："
            + "；".join(
                f"{_fmt_range(float(w['start']))}–{_fmt_range(float(w['end']))}"
                for w in design_jumps
            )
        )

    if problems:
        drift_count = sum(1 for p in problems if p.get("kind") == "drift")
        jitter_count = sum(1 for p in problems if p.get("kind") == "jitter")
        if drift_count:
            parts.append(
                f"共发现 {drift_count} 段渐快/渐慢区间，{jitter_count} 段局部节奏波动区间。"
            )
        else:
            parts.append(f"共发现 {len(problems)} 段值得复听的节奏波动区间。")

        most_severe = max(problems, key=lambda item: float(item["score"]))
        parts.append(
            f"最值得复听的区间是 "
            f"{_fmt_range(float(most_severe['start']))}–"
            f"{_fmt_range(float(most_severe['end']))}："
            f"{'；'.join(str(reason) for reason in most_severe['reasons'])}。"
        )
        for problem in problems[:5]:
            parts.append(
                f"- {_fmt_range(float(problem['start']))}–"
                f"{_fmt_range(float(problem['end']))}（"
                f"{'渐快/渐慢' if problem.get('kind') == 'drift' else '节奏波动'}"
                f"，置信度 {float(problem.get('score', 0.0)):.1f}）："
                f"{'；'.join(str(reason) for reason in problem['reasons'])}"
            )
    else:
        parts.append("当前阈值下没有发现证据充分的节奏异常窗口。")

    warnings = quality.get("warnings", [])
    if warnings:
        parts.append(f"数据质量提示：{'；'.join(warnings)}。")

    parts.append(
        "单轨分析的时间定位精度约 ±2–5 秒，所有结论均应回到录音中人工确认；"
        "结果不等同于错音、演奏能力或责任归属判断。"
    )
    return "\n\n".join(parts)
