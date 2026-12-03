"""Session upload, analysis, playback, and report endpoints."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, selectinload

from backend.app.config import get_settings
from backend.app.database import get_db
from backend.app.models import AnalysisResult, RehearsalSession, Report, Track
from backend.app.schemas import (
    AnalyzeResponse,
    ReportRequest,
    ReportResponse,
    SeparateRequest,
    SeparateResponse,
    SessionResponse,
    TrackResponse,
)
from backend.app.services.analysis_runner import run_session_analysis
from backend.app.services.llm_client import stream_llm_report
from backend.app.services.reports import generate_report
from backend.app.services.separation_runner import (
    SeparationUnavailable,
    run_session_separation,
)
from backend.app.services.storage import (
    remove_session_directory,
    save_audio_upload,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])
DatabaseDep = Annotated[Session, Depends(get_db)]


def _file_url_for(request: Request, session_id: str, instrument: str) -> str:
    """Build the absolute URL for a single track's audio download.

    We lean on the incoming request's base URL so the frontend (or any HTTP
    client) can follow the URL directly without reconstructing it from path
    segments.
    """

    base = str(request.base_url).rstrip("/")
    return f"{base}/api/sessions/{session_id}/tracks/{instrument}/audio"


def _decorate_session_response(session: RehearsalSession, request: Request) -> SessionResponse:
    """Attach ``file_url`` to each track so the UI has direct download links."""
    tracks = [
        TrackResponse(
            id=t.id,
            instrument=t.instrument,
            original_filename=t.original_filename,
            sample_rate=t.sample_rate,
            duration=t.duration,
            file_url=_file_url_for(request, session.id, t.instrument),
        )
        for t in session.tracks
    ]
    return SessionResponse(
        id=session.id,
        name=session.name,
        status=session.status,
        error_message=session.error_message,
        created_at=session.created_at,
        updated_at=session.updated_at,
        tracks=tracks,
    )


def _load_session(database: Session, session_id: str) -> RehearsalSession:
    session = database.scalar(
        select(RehearsalSession)
        .options(selectinload(RehearsalSession.tracks))
        .where(RehearsalSession.id == session_id)
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.post("", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def create_session(
    name: Annotated[str, Form(min_length=1, max_length=160)],
    request: Request,
    database: DatabaseDep,
    drums: Annotated[UploadFile | None, File()] = None,
    bass: Annotated[UploadFile | None, File()] = None,
    guitar: Annotated[UploadFile | None, File()] = None,
    vocals: Annotated[UploadFile | None, File()] = None,
    piano: Annotated[UploadFile | None, File()] = None,
    other: Annotated[UploadFile | None, File()] = None,
    mix: Annotated[UploadFile | None, File()] = None,
) -> SessionResponse:
    """Create a rehearsal session.

    Two mutually exclusive modes are supported:

    * **Multi-track analysis** (drums + bass required, guitar/vocals/piano/other optional).
    * **Mono / mixed-track analysis** (a single ``mix`` upload). Useful when
      only a single rehearsal recording is available. Call ``POST /sessions/separate``
      on an existing mix session, or upload one here, to split it on-device with
      HTDemucs4_6stems before analysis.
    """
    settings = get_settings()
    normalized_name = name.strip()
    if not normalized_name:
        raise HTTPException(status_code=422, detail="Session name cannot be blank")

    # Decide mode first so we do not allow a mix + per-instrument upload
    # at the same time.
    has_multi = any(t is not None for t in (drums, bass, guitar, vocals, piano, other))
    if mix is not None and has_multi:
        raise HTTPException(
            status_code=422,
            detail=(
                "Upload either a single mix track or separate drums/bass/(guitar|vocals|piano|other) "
                "tracks, but not both at the same time."
            ),
        )
    if mix is None and drums is None:
        raise HTTPException(
            status_code=422,
            detail="Either a mix track or at least a drums track is required.",
        )

    session = RehearsalSession(name=normalized_name, status="uploaded")
    database.add(session)
    database.flush()
    session_directory = settings.data_dir / session.id

    uploads: list[tuple[str, UploadFile]]
    if mix is not None:
        uploads = [("mix", mix)]
    else:
        uploads = []
        for instr, upload in (
            ("drums", drums),
            ("bass", bass),
            ("guitar", guitar),
            ("vocals", vocals),
            ("piano", piano),
            ("other", other),
        ):
            if upload is not None:
                uploads.append((instr, upload))

    try:
        for instrument, upload in uploads:
            destination = (session_directory / f"{instrument}.wav").resolve()
            final_path, _ = await save_audio_upload(upload, destination, settings.max_upload_mb)
            session.tracks.append(
                Track(
                    instrument=instrument,
                    original_filename=upload.filename or f"{instrument}.wav",
                    file_path=str(final_path),
                )
            )
        database.commit()
        database.refresh(session)
        return _decorate_session_response(session, request)
    except Exception:
        database.rollback()
        remove_session_directory(session_directory)
        raise


@router.post("/separate", response_model=SeparateResponse, status_code=status.HTTP_202_ACCEPTED)
async def separate_mix_to_session(
    background_tasks: BackgroundTasks,
    database: DatabaseDep,
    mix: Annotated[UploadFile, File(...)],
    name: Annotated[str, Form(min_length=0, max_length=160)] = "",
    enqueue_analysis: Annotated[bool, Form()] = True,
) -> SeparateResponse:
    """Upload a single mix file, on-device separate 6 stems with HTDemucs4_6stems,
    and queue the standard band analysis pipeline.

    This endpoint is the "separate" part of the original MSST-WebUI pipeline
    exposed as a headless service. The ZLUDA shim is loaded automatically for
    AMD GPUs when ``BANDSYNC_DEMUCS_ENABLE_ZLUDA=true`` (the default); NVIDA
    cards see native CUDA with no extra intervention.
    """

    settings = get_settings()
    if not settings.demucs_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Demucs separation is disabled in backend configuration. "
                "Set BANDSYNC_DEMUCS_ENABLED=true and point "
                "BANDSYNC_DEMUCS_MODEL_PATH to HTDemucs4_6stems.th."
            ),
        )
    # Fail fast before allocating any DB row/disk if the settings are obviously bad
    try:
        from backend.app.services.separation_runner import (
            _build_separator,
        )  # local import to keep path bootstrap lazy

        del _build_separator
    except SeparationUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    display_name = (name or mix.filename or "Separated mix").strip()
    if not display_name:
        display_name = "Separated mix"
    session = RehearsalSession(name=display_name[:160], status="separating_pending")
    database.add(session)
    database.flush()
    session_directory = settings.data_dir / session.id
    destination = (session_directory / "mix.wav").resolve()
    try:
        final_path, _ = await save_audio_upload(mix, destination, settings.max_upload_mb)
        session.tracks.append(
            Track(
                instrument="mix",
                original_filename=mix.filename or "mix.wav",
                file_path=str(final_path),
            )
        )
        database.commit()
    except Exception:
        database.rollback()
        remove_session_directory(session_directory)
        raise

    background_tasks.add_task(run_session_separation, session.id, enqueue_analysis=enqueue_analysis)
    return SeparateResponse(
        session_id=session.id,
        status="separating_pending",
        enqueue_analysis=bool(enqueue_analysis),
    )


@router.post(
    "/{session_id}/separate",
    response_model=SeparateResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def separate_existing_session(
    session_id: str,
    request: SeparateRequest,
    background_tasks: BackgroundTasks,
    database: DatabaseDep,
) -> SeparateResponse:
    """Re-separate an already-uploaded mix session.

    Useful when the user uploaded the mix via ``POST /sessions`` first and
    then decides to run separation later, or when a prior separation failed
    and needs to be retried after fixing settings.
    """

    settings = get_settings()
    if not settings.demucs_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Set BANDSYNC_DEMUCS_ENABLED=true before requesting separation.",
        )

    session = _load_session(database, session_id)
    if session.status in {"separating_pending", "separating"}:
        raise HTTPException(status_code=409, detail="Separation is already running")
    mix_track = next((t for t in session.tracks if t.instrument == "mix"), None)
    if mix_track is None:
        raise HTTPException(
            status_code=422,
            detail="This session does not contain a mix track to separate.",
        )

    if request.name:
        trimmed = request.name.strip()
        if trimmed:
            session.name = trimmed[:160]

    database.execute(
        update(RehearsalSession)
        .where(RehearsalSession.id == session_id)
        .values(status="separating_pending", error_message=None)
    )
    database.commit()
    background_tasks.add_task(
        run_session_separation, session.id, enqueue_analysis=bool(request.enqueue_analysis)
    )
    return SeparateResponse(
        session_id=session.id,
        status="separating_pending",
        enqueue_analysis=bool(request.enqueue_analysis),
    )


@router.get("", response_model=list[SessionResponse])
def list_sessions(request: Request, database: DatabaseDep) -> list[SessionResponse]:
    raw = list(
        database.scalars(
            select(RehearsalSession)
            .options(selectinload(RehearsalSession.tracks))
            .order_by(RehearsalSession.created_at.desc())
        )
    )
    return [_decorate_session_response(s, request) for s in raw]


@router.get("/{session_id}", response_model=SessionResponse)
def get_session(session_id: str, request: Request, database: DatabaseDep) -> SessionResponse:
    return _decorate_session_response(_load_session(database, session_id), request)


@router.post("/{session_id}/analyze", response_model=AnalyzeResponse, status_code=202)
def start_analysis(
    session_id: str,
    background_tasks: BackgroundTasks,
    database: DatabaseDep,
    force: bool = False,
) -> AnalyzeResponse:
    session = _load_session(database, session_id)
    if session.status in {"pending", "processing"}:
        raise HTTPException(status_code=409, detail="Analysis is already running")
    transition = database.execute(
        update(RehearsalSession)
        .where(
            RehearsalSession.id == session_id,
            RehearsalSession.status.in_(("uploaded", "failed", "completed", "separated")),
        )
        .values(status="pending", error_message=None)
    )
    if transition.rowcount != 1:
        database.rollback()
        raise HTTPException(status_code=409, detail="Session cannot enter the analysis queue")
    if force:
        # Wipe the cached result so run_session_analysis recomputes everything.
        database.execute(delete(AnalysisResult).where(AnalysisResult.session_id == session_id))
    database.execute(delete(Report).where(Report.session_id == session_id))
    database.commit()
    background_tasks.add_task(run_session_analysis, session_id, force_redo=force)
    return AnalyzeResponse(session_id=session_id, status="pending")


@router.get("/{session_id}/analysis")
def get_analysis(session_id: str, database: DatabaseDep) -> dict:
    session = _load_session(database, session_id)
    if session.status == "failed":
        raise HTTPException(status_code=422, detail=session.error_message or "Analysis failed")
    if session.status != "completed":
        raise HTTPException(status_code=409, detail="Analysis is not ready")
    result = database.scalar(select(AnalysisResult).where(AnalysisResult.session_id == session_id))
    if result is None:
        raise HTTPException(status_code=404, detail="Analysis is not ready")
    return json.loads(result.result_json)


@router.get("/{session_id}/tracks/{instrument}/audio")
def get_track_audio(
    session_id: str,
    instrument: str,
    database: DatabaseDep,
) -> FileResponse:
    session = _load_session(database, session_id)
    track = next((item for item in session.tracks if item.instrument == instrument), None)
    if track is None:
        raise HTTPException(status_code=404, detail="Track not found")
    path = Path(track.file_path)
    if not path.is_file():
        raise HTTPException(status_code=410, detail="Track file is no longer available")
    return FileResponse(path, media_type="audio/wav", filename=track.original_filename)


def _deserialize_structured(report: Report) -> dict | None:
    if not report.structured_json:
        return None
    try:
        return json.loads(report.structured_json)
    except (TypeError, ValueError):
        return None


@router.post("/{session_id}/report")
def create_report(
    session_id: str,
    request: ReportRequest,
    database: DatabaseDep,
) -> ReportResponse:
    session = _load_session(database, session_id)
    if session.status != "completed":
        raise HTTPException(status_code=409, detail="Complete the analysis before reporting")
    analysis = database.scalar(
        select(AnalysisResult).where(AnalysisResult.session_id == session_id)
    )
    if analysis is None:
        raise HTTPException(
            status_code=409,
            detail="Complete the analysis before generating a report",
        )
    content, provider, model_name, structured = generate_report(
        json.loads(analysis.result_json), get_settings(), request.prefer_llm
    )
    report = Report(
        session_id=session_id,
        provider=provider,
        model_name=model_name,
        content=content,
        structured_json=json.dumps(structured) if structured else None,
    )
    database.add(report)
    database.commit()
    database.refresh(report)
    return ReportResponse(
        id=report.id,
        provider=report.provider,
        model_name=report.model_name,
        content=report.content,
        created_at=report.created_at,
        structured=_deserialize_structured(report),
    )


def _format_sse(event: str, data: object) -> str:
    """把 (event, data) 打包成 SSE 帧。 每行一个 ``data:``，最后空一行结束事件。"""
    payload = json.dumps(data, ensure_ascii=False) if not isinstance(data, str) else data
    lines = [f"event: {event}"]
    for line in payload.split("\n") or [""]:
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


@router.get("/{session_id}/report/stream")
def stream_report(
    session_id: str,
    database: DatabaseDep,
    prefer_llm: bool = True,
) -> StreamingResponse:
    """SSE 流式报告生成端点。

    事件类型：

    * ``start``   — 已选中的 provider / model_name
    * ``token``   — 每个增量 token 字符串（字符级，前端直接 append 就能"边生成边打"）
    * ``done``    — 完整 full_text + structured + provider/model_name；调用方可落库
    * ``error``   — 所有后端都挂了；前端收到后显示模板报告并提示 LLM 不可用

    额外：每隔 15s 发一个 SSE 注释帧 ``: ping`` 防止 Nginx / Cloudflare 断开。
    """
    session = _load_session(database, session_id)
    if session.status != "completed":
        raise HTTPException(status_code=409, detail="Complete the analysis before reporting")
    analysis = database.scalar(
        select(AnalysisResult).where(AnalysisResult.session_id == session_id)
    )
    if analysis is None:
        raise HTTPException(status_code=409, detail="Analysis is not ready")

    result_data = json.loads(analysis.result_json)
    settings = get_settings()

    def _emit_with_heartbeat(chunks: Iterator) -> Iterator[str]:
        last_ping = time.monotonic()
        for chunk in chunks:
            now = time.monotonic()
            if now - last_ping > 15.0:
                yield ": ping\n\n"
                last_ping = now
            yield _format_sse(chunk.event, chunk.data)
            last_ping = time.monotonic()
        # stream 结束后发一次注释帧让代理层 flush
        yield ": done\n\n"

    generator = stream_llm_report(result_data, settings, prefer_llm)
    return StreamingResponse(
        _emit_with_heartbeat(generator),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # 某些代理会缓冲响应直到 complete — 明确告诉它别 buffer。
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{session_id}/reports", response_model=list[ReportResponse])
def list_reports(session_id: str, database: DatabaseDep) -> list[ReportResponse]:
    _load_session(database, session_id)
    reports = list(
        database.scalars(
            select(Report).where(Report.session_id == session_id).order_by(Report.created_at.desc())
        )
    )
    return [
        ReportResponse(
            id=r.id,
            provider=r.provider,
            model_name=r.model_name,
            content=r.content,
            created_at=r.created_at,
            structured=_deserialize_structured(r),
        )
        for r in reports
    ]


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: str, database: DatabaseDep) -> None:
    settings = get_settings()
    session = _load_session(database, session_id)
    if session.status in {"pending", "processing", "separating", "separating_pending"}:
        raise HTTPException(status_code=409, detail="Cannot delete a running task")
    database.delete(session)
    database.commit()
    remove_session_directory(settings.data_dir / session_id)
    # P2-5: 级联清除 Demucs 6-stems 产物（如果存在）。Demucs 子目录按
    # session.id 命名，分离完会写入 demucs_separations_dir/<session_id>/。
    # 不关心这个目录是否存在——remove_session_directory 内部幂等。
    remove_session_directory(settings.demucs_separations_dir / session_id)
