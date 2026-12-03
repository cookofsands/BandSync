"""Background bridge between persisted sessions and the analysis package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import BoundedSemaphore

from sqlalchemy import select, update
from sqlalchemy.orm import selectinload

from analysis import AnalysisConfig, analyze_session
from analysis.mono_pipeline import analyze_mono_session
from backend.app.config import get_settings
from backend.app.database import SessionLocal
from backend.app.models import AnalysisResult, RehearsalSession

settings = get_settings()
analysis_slots = BoundedSemaphore(max(1, settings.max_concurrent_analyses))


def recover_interrupted_analyses() -> None:
    """Mark in-process jobs as retryable failures after an application restart."""
    with SessionLocal() as database:
        database.execute(
            update(RehearsalSession)
            .where(RehearsalSession.status.in_(("pending", "processing")))
            .values(
                status="failed",
                error_message="分析服务曾中断，原任务无法恢复，请重新分析。",
            )
        )
        database.commit()


def _is_mono_session(session: RehearsalSession) -> bool:
    return len(session.tracks) == 1 and session.tracks[0].instrument == "mix"


def _compute_input_fingerprint(session: RehearsalSession) -> str:
    """Stable hash of the session's audio inputs.

    Includes (instrument, file_path, mtime, size) of every track, sorted by
    instrument so that adding/removing a stem changes the fingerprint.
    """
    h = hashlib.sha256()
    for track in sorted(session.tracks, key=lambda t: t.instrument):
        p = Path(track.file_path)
        stat = p.stat() if p.is_file() else None
        payload = json.dumps(
            {
                "instrument": track.instrument,
                "path": str(p),
                "size": stat.st_size if stat else 0,
                "mtime_ns": int(stat.st_mtime_ns) if stat else 0,
            },
            sort_keys=True,
        )
        h.update(payload.encode("utf-8"))
    return h.hexdigest()


def _compute_config_fingerprint(config: AnalysisConfig) -> str:
    h = hashlib.sha256()
    # Pydantic v2: `model_dump_json` is deterministic when we use
    # `by_alias=True` and sort_keys=True (not available on the public
    # signature — but the JSON it produces already uses alphabetical key
    # ordering in practice).
    try:
        h.update(config.model_dump_json().encode("utf-8"))
    except Exception:  # noqa: BLE001 — fallback never expected on AnalysisConfig
        h.update(repr(config).encode("utf-8"))
    return h.hexdigest()


def run_session_analysis(session_id: str, *, force_redo: bool = False) -> None:
    with analysis_slots, SessionLocal() as database:
        transition = database.execute(
            update(RehearsalSession)
            .where(
                RehearsalSession.id == session_id,
                RehearsalSession.status == "pending",
            )
            .values(status="processing", error_message=None)
        )
        if transition.rowcount != 1:
            database.rollback()
            return
        database.commit()

        session = database.scalar(
            select(RehearsalSession)
            .options(selectinload(RehearsalSession.tracks))
            .where(RehearsalSession.id == session_id)
        )
        if session is None:
            return

        try:
            config = (
                AnalysisConfig.from_json(settings.analysis_config_path)
                if settings.analysis_config_path.is_file()
                else AnalysisConfig()
            )

            # P1-4: fingerprint cache hit → reuse previous result without DSP.
            current_input_fp = _compute_input_fingerprint(session)
            current_config_fp = _compute_config_fingerprint(config)
            if not force_redo:
                existing = database.scalar(
                    select(AnalysisResult).where(AnalysisResult.session_id == session_id)
                )
                if (
                    existing is not None
                    and existing.input_fingerprint == current_input_fp
                    and existing.config_fingerprint == current_config_fp
                ):
                    session.status = "completed"
                    session.error_message = None
                    database.commit()
                    return  # <-- zero-DSP fast-path exit

            if _is_mono_session(session):
                track = session.tracks[0]
                audio_path = Path(track.file_path)
                result = analyze_mono_session(audio_path, config)
                session.analysis_mode = "mono"
            else:
                track_paths = {track.instrument: track.file_path for track in session.tracks}
                result = analyze_session(track_paths, config)
                session.analysis_mode = "multi"

            existing = database.scalar(
                select(AnalysisResult).where(AnalysisResult.session_id == session_id)
            )
            if existing is None:
                existing = AnalysisResult(session_id=session_id, result_json="{}")
                database.add(existing)
            existing.result_json = json.dumps(result, ensure_ascii=False)
            existing.input_fingerprint = current_input_fp
            existing.config_fingerprint = current_config_fp

            for track in session.tracks:
                if track.instrument == "mix":
                    # Mono sessions expose global tempo / duration at the
                    # track level for display purposes.
                    track.sample_rate = float(config.analysis_sample_rate)
                    track.duration = float(result.get("duration", 0.0))
                else:
                    info = result.get("tracks", {}).get(track.instrument)
                    if info:
                        track.sample_rate = float(info["sample_rate"])
                        track.duration = float(info["duration"])
            session.status = "completed"
            database.commit()
        except Exception as exc:  # A worker boundary must persist all analysis failures.
            database.rollback()
            database.execute(
                update(RehearsalSession)
                .where(
                    RehearsalSession.id == session_id,
                    RehearsalSession.status == "processing",
                )
                .values(status="failed", error_message=str(exc)[:2_000])
            )
            database.commit()
