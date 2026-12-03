"""Persistent session, track, analysis, and report entities."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import DateTime, Float, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database import Base


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid4())


class RehearsalSession(Base):
    __tablename__ = "rehearsal_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(160))
    status: Mapped[str] = mapped_column(String(24), default="uploaded", index=True)
    analysis_mode: Mapped[str | None] = mapped_column(String(8), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    tracks: Mapped[list[Track]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    analysis: Mapped[AnalysisResult | None] = relationship(
        back_populates="session", cascade="all, delete-orphan", uselist=False
    )
    reports: Mapped[list[Report]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class Track(Base):
    __tablename__ = "tracks"
    __table_args__ = (UniqueConstraint("session_id", "instrument"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("rehearsal_sessions.id", ondelete="CASCADE"), index=True
    )
    instrument: Mapped[str] = mapped_column(String(24))
    original_filename: Mapped[str] = mapped_column(String(255))
    file_path: Mapped[str] = mapped_column(Text)
    sample_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration: Mapped[float | None] = mapped_column(Float, nullable=True)

    session: Mapped[RehearsalSession] = relationship(back_populates="tracks")


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("rehearsal_sessions.id", ondelete="CASCADE"), unique=True, index=True
    )
    result_json: Mapped[str] = mapped_column(Text)
    # P1-4: fingerprint of everything that can change the analysis output.
    # If both match on a rerun, we skip the expensive DSP pipeline and reuse
    # the previous result.  See analysis_runner._compute_fingerprint.
    input_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    config_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    session: Mapped[RehearsalSession] = relationship(back_populates="analysis")


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("rehearsal_sessions.id", ondelete="CASCADE"), index=True
    )
    provider: Mapped[str] = mapped_column(String(80))
    model_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    structured_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    session: Mapped[RehearsalSession] = relationship(back_populates="reports")
