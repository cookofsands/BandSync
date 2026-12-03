"""LLM client with Ollama → OpenAI-compatible remote → deterministic template fallback."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from backend.app.config import Settings

SYSTEM_PROMPT = """你是乐队排练数据解释助手。只能引用输入 JSON 中存在的数据，不得修改数值，
不得推断错音、演奏能力或责任归属。必须说明鼓轨是动态参考，并在证据不足时明确拒绝判断。
请输出**严格的** JSON，必须能被 JSON.parse 直接解析，不包含 markdown 代码块或前后缀解释文字。
字段要求：
{
  "overall_rating": 0-100 整数 总体评价,
  "summary": "一两句总体结论",
  "strengths": ["亮点1", "亮点2"],
  "issues": ["关键问题1", "关键问题2"],
  "per_instrument_notes": {
    "drums": "...",
    "bass": "...",
    "guitar": "...",
    "vocals": "...",
    "piano": "...",
    "other": "...",
    "mix": "..."
  },
  "worth_rehearing": "最值得复听的区间描述，例如 '12.0s-18.5s 贝斯飘了 + 吉他起奏晚'",
  "disclaimer": "必须提到：鼓轨是动态时间参考，结论不等同错音/演奏能力判断"
}
"""

ALLOWED_INSTRUMENTS = ("drums", "bass", "guitar", "vocals", "piano", "other", "mix")


class LlmReportSchema(BaseModel):
    overall_rating: int = Field(ge=0, le=100)
    summary: str
    strengths: list[str]
    issues: list[str]
    per_instrument_notes: dict[str, str]
    worth_rehearing: str
    disclaimer: str


def _fallback_structured() -> dict[str, Any]:
    """返回一份合法的 schema 占位，用于模板报告的结构化段。"""
    return {
        "overall_rating": None,
        "summary": None,
        "strengths": [],
        "issues": [],
        "per_instrument_notes": {},
        "worth_rehearing": None,
        "disclaimer": None,
    }


def _compact_evidence(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "reference": result.get("reference"),
        "global_metrics": result.get("global_metrics"),
        "problem_windows": result.get("problem_windows", [])[:5],
        "quality": result.get("quality"),
        "global": result.get("global"),
        "group_metrics": result.get("group_metrics"),
    }


def _parse_json_loose(raw: str) -> dict[str, Any] | None:
    """从模型输出里抠出第一段能 parse 的 JSON 对象。"""
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.startswith("json"):
            stripped = stripped[4:]
        elif stripped.startswith("JSON"):
            stripped = stripped[4:]
        stripped = stripped.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(stripped[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


def _validate(obj: dict[str, Any]) -> tuple[LlmReportSchema | None, list[str]]:
    warnings: list[str] = []
    try:
        schema = LlmReportSchema(**obj)
    except ValidationError as exc:
        warnings.append(f"schema validation: {exc.errors()}")
        return None, warnings
    trimmed = dict(schema.per_instrument_notes)
    for k in list(trimmed.keys()):
        if k not in ALLOWED_INSTRUMENTS:
            trimmed.pop(k)
    for k in ALLOWED_INSTRUMENTS:
        trimmed.setdefault(k, "")
    schema.per_instrument_notes = trimmed
    return schema, warnings


# ---------------------------------------------------------------------------
# Ollama & remote — synchronous helpers (kept for the non-streaming path)
# ---------------------------------------------------------------------------


def _ollama_generate(
    client: httpx.Client,
    host: str,
    model: str,
    prompt: str,
    timeout: float,
) -> str:
    url = f"{host.rstrip('/')}/api/generate"
    response = client.post(
        url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    text = payload.get("response", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ollama returned an empty response")
    return text


def _ollama_chat(
    client: httpx.Client,
    host: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
) -> str:
    url = f"{host.rstrip('/')}/api/chat"
    response = client.post(
        url,
        json={
            "model": model,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    message = payload.get("message", {})
    text = message.get("content", "") if isinstance(message, dict) else ""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Ollama /api/chat returned an empty message.content")
    return text


def _remote_chat(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
) -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    response = client.post(
        url,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        json={
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    text = response.json()["choices"][0]["message"]["content"].strip()
    if not text:
        raise ValueError("Remote LLM returned an empty content")
    return text


# ---------------------------------------------------------------------------
# Ollama streaming helper — yields JSON chunks that the caller wraps as SSE.
# ---------------------------------------------------------------------------


def _ollama_chat_stream(
    client: httpx.Client,
    host: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
) -> Iterator[dict[str, Any]]:
    """Raw Ollama /api/chat stream.  Each yield is a single Ollama JSON frame.

    Callers read two fields off each frame:

    * ``frame["message"]["content"]`` — incremental token chunk (often 1–3 chars,
      sometimes empty on non-final frames)
    * ``frame.get("done")`` — True on the final frame; contains total eval counts
      but no additional content.
    """
    url = f"{host.rstrip('/')}/api/chat"
    with client.stream(
        "POST",
        url,
        json={
            "model": model,
            "stream": True,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=httpx.Timeout(timeout * 60, connect=timeout),
    ) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines():
            if not raw_line:
                continue
            try:
                frame = json.loads(raw_line)
            except Exception:
                continue
            yield frame


def _remote_chat_stream(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
) -> Iterator[dict[str, Any]]:
    """OpenAI-compatible remote stream.

    Remote providers typically wrap each chunk as SSE lines themselves
    (``data: {...}\n\n``), so we need to unwrap before yielding JSON.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    with client.stream(
        "POST",
        url,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        json={
            "model": model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "stream": True,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=httpx.Timeout(timeout * 60, connect=timeout),
    ) as response:
        response.raise_for_status()
        buffer: list[str] = []
        for raw_line in response.iter_lines():
            line = raw_line.strip() if raw_line else ""
            if not line:
                # blank line = end of one SSE event
                if buffer:
                    try:
                        yield json.loads("\n".join(buffer))
                    except Exception:
                        pass
                    buffer.clear()
                continue
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload == "[DONE]":
                    continue
                buffer.append(payload)
        if buffer:
            try:
                yield json.loads("\n".join(buffer))
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class LlmInvocationError(Exception):
    """任何 LLM 请求都失败时抛；由调用方决定是否 fallback 模板。"""


class LlmCallResult:
    def __init__(
        self,
        text: str,
        structured: LlmReportSchema | None,
        provider: str,
        model_name: str | None,
        warnings: list[str] | None = None,
    ) -> None:
        self.text = text
        self.structured = structured
        self.provider = provider
        self.model_name = model_name
        self.warnings = list(warnings or [])


def call_llm_report(
    result: dict[str, Any],
    settings: Settings,
    prefer_llm: bool,
) -> LlmCallResult | None:
    """在 ollama → remote 范围内尝试一次。失败返回 None，由调用方走模板。"""
    if not (settings.llm_enabled and prefer_llm):
        return None

    system = SYSTEM_PROMPT
    user_prompt = json.dumps(_compact_evidence(result), ensure_ascii=False)

    tried: list[str] = []

    def _parse(text: str, provider_label: str, model: str) -> LlmCallResult | None:
        obj = _parse_json_loose(text)
        if obj is None:
            tried.append(f"{provider_label}:json_parse_failed")
            return None
        schema, warns = _validate(obj)
        if schema is None:
            tried.append(f"{provider_label}:schema_invalid")
            return None
        return LlmCallResult(
            text=text,
            structured=schema,
            provider=provider_label,
            model_name=model,
            warnings=warns,
        )

    mode = (settings.llm_mode or "auto").lower()
    timeout = float(settings.llm_timeout_seconds)

    candidates: list[tuple[str, str, str]] = []
    if mode in ("auto", "ollama"):
        candidates.append(("ollama", settings.llm_ollama_host, settings.llm_ollama_model))
    if mode in ("auto", "remote") and (settings.llm_base_url and settings.llm_model):
        candidates.append(("remote", settings.llm_base_url, settings.llm_model))

    with httpx.Client(timeout=httpx.Timeout(timeout * 2.0, connect=timeout)) as client:
        for kind, host, model in candidates:
            try:
                if kind == "ollama":
                    try:
                        text = _ollama_chat(client, host, model, system, user_prompt, timeout)
                    except Exception:
                        prompt = f"{system}\n\n用户数据:\n{user_prompt}"
                        text = _ollama_generate(client, host, model, prompt, timeout)
                    call = _parse(text, "ollama", model)
                else:
                    text = _remote_chat(
                        client,
                        host,
                        settings.llm_api_key,
                        model,
                        system,
                        user_prompt,
                        timeout,
                    )
                    call = _parse(text, "remote", model)
                if call is not None:
                    return call
            except Exception as exc:
                tried.append(f"{kind}:{type(exc).__name__}")

    return None


class _StreamChunk:
    """SSE frame envelope.  One event per dict, final event carries the structured JSON."""

    __slots__ = ("event", "data")

    def __init__(self, event: str, data: dict[str, Any]):
        self.event = event
        self.data = data


def stream_llm_report(
    result: dict[str, Any],
    settings: Settings,
    prefer_llm: bool,
) -> Iterator[_StreamChunk]:
    """Generator of SSE frames for the streaming report endpoint.

    Emits:

    * ``event=start``    — 元信息（provider, model_name, heartbeat_interval_s）
    * ``event=token``    — 每个增量 token 字符串
    * ``event=done``     — 最终汇总（full_text, structured, provider, model_name,
                           warnings）。调用方可直接落库。
    * ``event=error``    — LLM 请求失败（所有候选都挂了）。前端收到后应回落模板。

    Heartbeat comment frames (``: ping\n\n``) are emitted by the endpoint
    wrapper, not here.
    """
    system = SYSTEM_PROMPT
    user_prompt = json.dumps(_compact_evidence(result), ensure_ascii=False)
    timeout = float(settings.llm_timeout_seconds) * 2.0

    mode = (settings.llm_mode or "auto").lower()
    candidates: list[tuple[str, str, str]] = []
    if mode in ("auto", "ollama"):
        candidates.append(("ollama", settings.llm_ollama_host, settings.llm_ollama_model))
    if mode in ("auto", "remote") and (settings.llm_base_url and settings.llm_model):
        candidates.append(("remote", settings.llm_base_url, settings.llm_model))

    # 未启用 LLM 或 prefer_llm=false → 直接结束事件，让调用方回落模板。
    if not (settings.llm_enabled and prefer_llm):
        yield _StreamChunk("error", {"message": "LLM disabled or prefer_llm=false"})
        return
    if not candidates:
        yield _StreamChunk("error", {"message": "no LLM backend configured"})
        return

    tried: list[str] = []

    for kind, host, model in candidates:
        provider_label = kind  # "ollama" / "remote"
        # 先告诉前端我们要用哪家后端，好显示 spinner 文案
        yield _StreamChunk(
            "start",
            {
                "provider": provider_label,
                "model_name": model,
            },
        )

        full_text_parts: list[str] = []
        try:
            if kind == "ollama":
                client = httpx.Client(timeout=httpx.Timeout(timeout * 30.0, connect=10.0))
                try:
                    frames_iter = _ollama_chat_stream(
                        client, host, model, system, user_prompt, timeout
                    )
                except Exception:
                    # Ollama 新版才支持 /api/chat 流式；旧版落 /api/generate
                    client.close()
                    prompt = f"{system}\n\n用户数据:\n{user_prompt}"
                    client = httpx.Client(timeout=httpx.Timeout(timeout * 30.0, connect=10.0))
                    frames_iter = _ollama_chat_stream(client, host, model, "", prompt, timeout)
                    # 降级成 /api/generate — 复用同一 stream helper 但 prompt 格式变
                try:
                    for frame in frames_iter:
                        msg = frame.get("message") if isinstance(frame.get("message"), dict) else {}
                        delta = msg.get("content", "")
                        if isinstance(delta, str) and delta:
                            full_text_parts.append(delta)
                            yield _StreamChunk("token", {"token": delta})
                        if frame.get("done"):
                            break
                finally:
                    client.close()
            else:
                client = httpx.Client(timeout=httpx.Timeout(timeout * 30.0, connect=10.0))
                try:
                    for frame in _remote_chat_stream(
                        client, host, settings.llm_api_key, model, system, user_prompt, timeout
                    ):
                        choices = frame.get("choices")
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {}).get("content", "")
                        if isinstance(delta, str) and delta:
                            full_text_parts.append(delta)
                            yield _StreamChunk("token", {"token": delta})
                        if choices[0].get("finish_reason"):
                            break
                finally:
                    client.close()

            full_text = "".join(full_text_parts)
            # 没有任何输出 → 换下一家
            if not full_text.strip():
                tried.append(f"{provider_label}:empty_stream")
                yield _StreamChunk("end", {"provider": provider_label, "reason": "empty"})
                continue

            obj = _parse_json_loose(full_text)
            schema, warns = (None, [])
            if obj is not None:
                schema, warns = _validate(obj)

            yield _StreamChunk(
                "done",
                {
                    "provider": provider_label,
                    "model_name": model,
                    "full_text": full_text,
                    "structured": schema.model_dump() if schema is not None else None,
                    "warnings": warns,
                },
            )
            return
        except Exception as exc:
            tried.append(f"{provider_label}:{type(exc).__name__}")
            try:
                client.close()  # type: ignore[name-defined]
            except Exception:
                pass

    # 所有候选都挂了
    yield _StreamChunk(
        "error",
        {"message": f"all LLM backends failed: {', '.join(tried)}"},
    )


def build_markdown_from_structured(schema: LlmReportSchema) -> str:
    """把结构化字段排版成自然可读的 markdown。"""
    lines: list[str] = []
    lines.append("# 乐队排练分析报告\n")
    if schema.overall_rating is not None:
        lines.append(f"**总体评价**：{schema.overall_rating}/100")
    if schema.summary:
        lines.append(f"\n{schema.summary}")
    if schema.strengths:
        lines.append("\n## 亮点")
        for s in schema.strengths:
            lines.append(f"- {s}")
    if schema.issues:
        lines.append("\n## 关键问题")
        for it in schema.issues:
            lines.append(f"- {it}")
    if schema.per_instrument_notes:
        lines.append("\n## 分轨观察")
        for instr in ALLOWED_INSTRUMENTS:
            note = schema.per_instrument_notes.get(instr, "")
            if note:
                lines.append(f"- **{instr}**：{note}")
    if schema.worth_rehearing:
        lines.append(f"\n## 建议复听\n{schema.worth_rehearing}")
    if schema.disclaimer:
        lines.append(f"\n---\n*免责声明：{schema.disclaimer}*")
    return "\n".join(lines)
