"""Pydantic transport schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TrackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    instrument: str
    original_filename: str
    sample_rate: float | None
    duration: float | None
    # Computed in the router; not persisted on the ORM row.
    file_url: str | None = None


class SessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    status: str
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    tracks: list[TrackResponse] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    session_id: str
    status: str


class ReportRequest(BaseModel):
    prefer_llm: bool = False


class ReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    provider: str
    model_name: str | None
    content: str
    created_at: datetime
    # Parsed from Report.structured_json (TEXT) on the fly; null for template reports.
    structured: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    llm_enabled: bool
    llm_backend: str = "disabled"  # "ollama" | "remote" | "ollama+remote" | "disabled"
    # New in P0 rollout: split demucs out of the analysis_mode string so the
    # frontend can render an explicit "6-stems available" badge.
    demucs_enabled: bool = False
    # P3-3: extended telemetry so the topbar can show the full deployment shape.
    demucs_model: str | None = None          # e.g. "HTDemucs4_6stems.th"
    demucs_stems: int = 6                    # 6 for our one supported model
    separations_count: int = 0               # 目前有多少个 session 有 Demucs 产物
    disk_usage_bytes: int = 0                # data/ + separations/ 目录总大小
    analysis_mode: str


class SeparateResponse(BaseModel):
    session_id: str
    status: str
    enqueue_analysis: bool


class SeparateRequest(BaseModel):
    name: str = ""
    enqueue_analysis: bool = True
