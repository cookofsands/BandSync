"""LLM client 与报告生成的健壮性单测。

不连外网、不依赖 Ollama，只测两件事：
1. Ollama / remote 全部挂掉时一定回落模板，不会炸掉 API；
2. 返回了符合 schema 的 JSON 时能正确解析成结构化段。
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from backend.app.config import Settings
from backend.app.services.llm_client import (
    LlmCallResult,
    LlmReportSchema,
    _ollama_chat,
    _ollama_generate,
    _parse_json_loose,
    _remote_chat,
    _validate,
    build_markdown_from_structured,
    call_llm_report,
)
from backend.app.services.reports import generate_report


SAMPLE_ANALYSIS: dict[str, Any] = {
    "global_metrics": {
        "tempo": {"average_bpm": 120.0, "tempo_cv_pct": 3.0},
        "tracks": {
            "guitar": {
                "median_offset_ms": 5.0,
                "median_abs_offset_ms": 7.0,
                "matched_count": 42,
                "coverage_pct": 90.0,
                "reference_coverage_pct": 85.0,
            }
        },
    },
    "problem_windows": [],
    "quality": {"warnings": []},
}


def _cfg(**overrides: Any) -> Settings:
    base = {
        "llm_enabled": True,
        "llm_mode": "auto",
        "llm_ollama_host": "http://127.0.0.1:11434",
        "llm_ollama_model": "qwen2.5:1.5b-instruct",
        "llm_base_url": "http://example.com",
        "llm_api_key": "dummy",
        "llm_model": "remote-model",
        "llm_timeout_seconds": 1.0,
    }
    base.update(overrides)
    return Settings(**base)


def _response(payload: Any) -> Any:
    """手工构造一个 httpx.Response-like 包装。"""

    class _R:
        def raise_for_status(self) -> None: ...
        def json(self) -> Any:
            return payload

    return _R()


class TestJsonParsing:
    def test_parse_json_loose_wraps_loose(self) -> None:
        raw = "```json\n{\"overall_rating\": 85}\n```\n"
        assert _parse_json_loose(raw) == {"overall_rating": 85}

    def test_parse_json_loose_from_surrounding_text(self) -> None:
        raw = "好的，这是 JSON：{\"overall_rating\": 42} 完毕。"
        assert _parse_json_loose(raw) == {"overall_rating": 42}

    def test_parse_json_loose_empty_returns_none(self) -> None:
        assert _parse_json_loose("") is None
        assert _parse_json_loose("not json at all") is None

    def test_validate_rejects_bad_rating(self) -> None:
        _, warnings = _validate({
            "overall_rating": 150, "summary": "ok",
            "strengths": [], "issues": [],
            "per_instrument_notes": {}, "worth_rehearing": "",
            "disclaimer": ""
        })
        assert warnings  # schema validation failed

    def test_validate_trims_extra_instruments(self) -> None:
        schema, _ = _validate({
            "overall_rating": 80,
            "summary": "ok",
            "strengths": [],
            "issues": [],
            "per_instrument_notes": {"drums": "稳", "mandolin": "ignored", "mix": "整"},
            "worth_rehearing": "12-18s",
            "disclaimer": "模板",
        })
        assert schema is not None
        assert "mandolin" not in schema.per_instrument_notes
        assert "mix" in schema.per_instrument_notes


class TestReportMarkdown:
    def test_build_markdown_contains_headings(self) -> None:
        schema = LlmReportSchema(
            overall_rating=85,
            summary="好",
            strengths=["鼓稳"],
            issues=["贝斯飘"],
            per_instrument_notes={"drums": "稳", "bass": "飘"},
            worth_rehearing="12-18s",
            disclaimer="鼓是参考",
        )
        md = build_markdown_from_structured(schema)
        assert "总体评价" in md
        assert "亮点" in md
        assert "关键问题" in md
        assert "鼓是参考" in md


class TestClientFallback:
    def test_ollama_all_fail_falls_back_quietly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _boom(*_args: Any, **_kwargs: Any) -> str:
            raise httpx.ConnectError("no ollama on this box")

        monkeypatch.setattr("backend.app.services.llm_client._ollama_chat", _boom)
        monkeypatch.setattr("backend.app.services.llm_client._remote_chat", _boom)

        res = call_llm_report(SAMPLE_ANALYSIS, _cfg(), prefer_llm=True)
        assert res is None  # 全部挂掉，返回 None 让上层回落模板

    def test_remote_mode_skips_ollama(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[str, ...]] = []

        def _spy_ollama(*args: Any, **kwargs: Any) -> str:
            calls.append(("ollama",) + args)
            raise RuntimeError("ollama should not be called")

        def _happy_remote(*_args: Any, **_kwargs: Any) -> str:
            return json.dumps({
                "overall_rating": 77, "summary": "还行",
                "strengths": [], "issues": [],
                "per_instrument_notes": {}, "worth_rehearing": "",
                "disclaimer": "模板",
            }, ensure_ascii=False)

        monkeypatch.setattr("backend.app.services.llm_client._ollama_chat", _spy_ollama)
        monkeypatch.setattr("backend.app.services.llm_client._ollama_generate", _spy_ollama)
        monkeypatch.setattr("backend.app.services.llm_client._remote_chat", _happy_remote)

        res = call_llm_report(SAMPLE_ANALYSIS, _cfg(llm_mode="remote"), prefer_llm=True)
        assert res is not None
        assert res.provider == "remote"
        assert "ollama" not in str(calls)

    def test_ollama_mode_skips_remote(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _happy_ollama_chat(*_args: Any, **_kwargs: Any) -> str:
            return json.dumps({
                "overall_rating": 55, "summary": "一般",
                "strengths": ["鼓稳"], "issues": [],
                "per_instrument_notes": {"drums": "稳"}, "worth_rehearing": "",
                "disclaimer": "模板",
            }, ensure_ascii=False)

        def _spy_remote(*_args: Any, **_kwargs: Any) -> str:
            raise RuntimeError("remote should not be called")

        monkeypatch.setattr("backend.app.services.llm_client._ollama_chat", _happy_ollama_chat)
        monkeypatch.setattr("backend.app.services.llm_client._remote_chat", _spy_remote)

        res = call_llm_report(SAMPLE_ANALYSIS, _cfg(llm_mode="ollama"), prefer_llm=True)
        assert res is not None
        assert res.provider == "ollama"
        assert res.model_name == "qwen2.5:1.5b-instruct"


class TestGenerateReportFallback:
    def test_prefer_llm_false_always_template(self) -> None:
        content, provider, model, structured = generate_report(
            SAMPLE_ANALYSIS, _cfg(), prefer_llm=False
        )
        assert provider in ("template", "template-disabled")
        assert model is None
        assert content
        assert structured.get("overall_rating") is None

    def test_llm_enabled_false_always_template(self) -> None:
        content, provider, model, _structured = generate_report(
            SAMPLE_ANALYSIS, _cfg(llm_enabled=False), prefer_llm=True
        )
        assert provider in ("template", "template-disabled")

    def test_call_llm_report_exception_becomes_template(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _boom(*_args: Any, **_kwargs: Any) -> LlmCallResult | None:
            raise RuntimeError("unexpected")

        monkeypatch.setattr("backend.app.services.reports.call_llm_report", _boom)

        content, provider, model, _structured = generate_report(
            SAMPLE_ANALYSIS, _cfg(), prefer_llm=True
        )
        assert provider == "template-fallback"
        assert model is None
        assert content  # 模板正文不能是空的

    def test_llm_ok_happy_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = LlmCallResult(
            text='{"overall_rating": 88}',
            structured=LlmReportSchema(
                overall_rating=88,
                summary="好",
                strengths=[],
                issues=[],
                per_instrument_notes={"guitar": "起稳"},
                worth_rehearing="",
                disclaimer="模板",
            ),
            provider="ollama",
            model_name="qwen2.5:1.5b-instruct",
            warnings=[],
        )
        monkeypatch.setattr("backend.app.services.reports.call_llm_report", lambda *_a, **_kw: fake)
        content, provider, model, structured = generate_report(
            SAMPLE_ANALYSIS, _cfg(), prefer_llm=True
        )
        assert provider == "ollama"
        assert model == "qwen2.5:1.5b-instruct"
        assert content
        assert structured["overall_rating"] == 88


class TestOllamaApi:
    def test_ollama_chat_url_and_payload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def _post(self: Any, url: str, **kwargs: Any) -> Any:
            captured["url"] = url
            captured["payload"] = kwargs["json"]
            return _response({"message": {"content": "ok"}})

        monkeypatch.setattr(httpx.Client, "post", _post)
        text = _ollama_chat(httpx.Client(), "http://host", "m", "sys", "usr", 1.0)
        assert text == "ok"
        assert captured["url"].endswith("/api/chat")
        assert captured["payload"]["model"] == "m"
        assert captured["payload"]["messages"][0]["role"] == "system"

    def test_ollama_generate_fallback_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def _post(self: Any, url: str, **kwargs: Any) -> Any:
            captured["url"] = url
            captured["payload"] = kwargs["json"]
            return _response({"response": "gen"})

        monkeypatch.setattr(httpx.Client, "post", _post)
        text = _ollama_generate(httpx.Client(), "http://host", "m", "p", 1.0)
        assert text == "gen"
        assert captured["url"].endswith("/api/generate")
        assert captured["payload"]["stream"] is False

    def test_remote_chat_uses_json_object_response_format(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def _post(self: Any, url: str, **kwargs: Any) -> Any:
            captured["url"] = url
            captured["headers"] = kwargs.get("headers")
            captured["payload"] = kwargs["json"]
            return _response({"choices": [{"message": {"content": "{\"ok\":1}"}}]})

        monkeypatch.setattr(httpx.Client, "post", _post)
        text = _remote_chat(httpx.Client(), "http://h", "k", "m", "s", "u", 1.0)
        assert text == '{"ok":1}'
        assert captured["url"].endswith("/chat/completions")
        assert captured["headers"]["Authorization"].startswith("Bearer")
        assert captured["payload"]["response_format"] == {"type": "json_object"}
