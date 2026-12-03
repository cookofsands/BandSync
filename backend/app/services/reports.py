"""Optional LLM-backed rehearsal report generator with deterministic fallback."""

from __future__ import annotations

from typing import Any

from analysis.report import build_template_report
from backend.app.config import Settings
from backend.app.services.llm_client import (
    LlmCallResult,
    _fallback_structured,
    build_markdown_from_structured,
    call_llm_report,
)


def generate_report(
    result: dict[str, Any],
    settings: Settings,
    prefer_llm: bool,
) -> tuple[str, str, str | None, dict[str, Any]]:
    """生成报告。

    Returns
    -------
    content : str
        展示给用户的 markdown 正文。
    provider : str
        "ollama" | "remote" | "template" | "template-fallback"。
    model_name : str | None
        LLM 模型名，模板报告为 None。
    structured : dict[str, Any]
        若走 LLM，是合法的 ``LlmReportSchema`` 字典；模板报告时用 ``_fallback_structured`` 占位。
    """
    template_md = build_template_report(result)
    template_provider = "template"
    template_structured = _fallback_structured()
    if not prefer_llm:
        return template_md, template_provider, None, template_structured
    if not settings.llm_enabled:
        return template_md, "template-disabled", None, template_structured

    llm_result: LlmCallResult | None = None
    try:
        llm_result = call_llm_report(result, settings, prefer_llm=True)
    except Exception:  # 任何意料之外的异常都不能炸掉 API
        llm_result = None

    if llm_result is None or llm_result.structured is None:
        return template_md, "template-fallback", None, template_structured

    markdown = build_markdown_from_structured(llm_result.structured)
    # 把解析时的 warning 也塞进 structured 里，方便前端调试
    structured_dict = llm_result.structured.model_dump()
    if llm_result.warnings:
        structured_dict["_warnings"] = llm_result.warnings
    return markdown, llm_result.provider, llm_result.model_name, structured_dict


def report_provider_label(provider: str) -> str:
    return {
        "ollama": "ollama-local",
        "remote": "openai-compatible",
        "template": "template",
        "template-disabled": "template",
        "template-fallback": "template-fallback",
    }.get(provider, provider)


# ---------------------------------------------------------------------------
# 向后兼容的旧签名（只有三返回值），让外部任何直接 import 也能工作。
# ---------------------------------------------------------------------------


def generate_report_compat(
    result: dict[str, Any],
    settings: Settings,
    prefer_llm: bool,
) -> tuple[str, str, str | None]:
    content, provider, model_name, _structured = generate_report(result, settings, prefer_llm)
    return content, provider, model_name
