"""Deterministic evidence-grounded Chinese rehearsal report."""

from __future__ import annotations

from typing import Any


def build_template_report(result: dict[str, Any]) -> str:
    global_metrics = result["global_metrics"]
    tempo = global_metrics["tempo"]
    track_metrics = global_metrics["tracks"]
    problems = result.get("problem_windows", [])

    parts: list[str] = ["本报告以鼓轨作为动态时间参考，仅描述节奏稳定性与共享瞬态同步。"]
    average_bpm = tempo.get("average_bpm")
    tempo_cv = tempo.get("tempo_cv_pct")
    if average_bpm is not None and tempo_cv is not None:
        parts.append(
            f"鼓轨平均速度约为 {average_bpm:.1f} BPM，局部速度变异系数为 {tempo_cv:.1f}%。"
        )

    for instrument, metrics in track_metrics.items():
        median = metrics.get("median_offset_ms")
        absolute = metrics.get("median_abs_offset_ms")
        matched = metrics.get("matched_count", 0)
        coverage = metrics.get("coverage_pct", 0.0)
        reference_coverage = metrics.get("reference_coverage_pct", 0.0)
        if median is None or absolute is None:
            parts.append(f"{instrument} 没有足够的高置信度匹配事件，暂不作同步判断。")
            continue
        direction = "晚于" if median > 0 else "早于"
        if abs(median) < 1:
            direction_text = "与鼓轨的中位偏移接近 0ms"
        else:
            direction_text = f"中位趋势为{direction}鼓轨 {abs(median):.1f}ms"
        parts.append(
            f"{instrument} 共匹配 {matched} 个共享瞬态，目标轨覆盖率 {coverage:.1f}%，"
            f"鼓参考覆盖率 {reference_coverage:.1f}%；"
            f"{direction_text}，中位绝对偏移 {absolute:.1f}ms。"
        )

    if problems:
        most_severe = max(problems, key=lambda item: item["score"])
        parts.append(
            f"最值得复听的区间是 {most_severe['start']:.1f}s–{most_severe['end']:.1f}s："
            f"{'；'.join(most_severe['reasons'])}。"
        )
    else:
        parts.append("当前阈值下没有发现证据充分的严重问题窗口。")

    warnings = result.get("quality", {}).get("warnings", [])
    if warnings:
        parts.append(f"数据质量提示：{'；'.join(warnings)}。")
    parts.append("这些结果不等同于错音、演奏能力或责任归属判断。")
    return "\n\n".join(parts)
