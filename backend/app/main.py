"""BandSync FastAPI entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.sessions import router as sessions_router
from backend.app.config import get_settings
from backend.app.database import (
    Base,
    engine,
    ensure_schema_migrations_20260904,
)
from backend.app.schemas import HealthResponse
from backend.app.services.analysis_runner import recover_interrupted_analyses

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    ensure_schema_migrations_20260904()
    # Pay the librosa/numba JIT tax on boot so the user's first "开始分析"
    # call already sees the hot path.  Optional — never blocks startup
    # if librosa is missing or crashes.
    try:
        from analysis import warmup_jit

        warmup_jit()
    except Exception:  # noqa: BLE001 — boot must not fail
        pass
    recover_interrupted_analyses()
    yield


app = FastAPI(
    title="BandSync API",
    version="0.1.0",
    description="Drum-referenced multitrack rehearsal synchronization analysis",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(sessions_router, prefix="/api")


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    import os
    from pathlib import Path

    settings = get_settings()
    llm_cfg_ok = all([settings.llm_enabled, settings.llm_base_url, settings.llm_model])
    llm_backend = "disabled"
    if settings.llm_enabled:
        mode = (settings.llm_mode or "auto").lower()
        if mode == "ollama":
            llm_backend = "ollama"
        elif mode == "remote":
            llm_backend = "remote" if llm_cfg_ok else "disabled"
        elif mode == "auto":
            llm_backend = "ollama+remote" if llm_cfg_ok else "ollama"
    sep_ok = (
        bool(settings.demucs_enabled)
        and settings.demucs_model_path.is_file()
        and settings.demucs_config_path.is_file()
    )

    # P3-3: cheap filesystem telemetry (health endpoint is polled by the topbar
    # every ~10 s; keep this O(1) and don't walk huge trees — stat top-level
    # dirs and count session subdirectories only).
    def _dir_size(p: Path) -> int:
        if not p.is_dir():
            return 0
        total = 0
        for dirpath, _dirnames, filenames in os.walk(p):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
        return total

    data_bytes = _dir_size(settings.data_dir)
    sep_bytes = _dir_size(settings.demucs_separations_dir)
    disk_usage = data_bytes + sep_bytes

    sep_count = 0
    if settings.demucs_separations_dir.is_dir():
        sep_count = sum(
            1 for child in settings.demucs_separations_dir.iterdir() if child.is_dir()
        )

    demucs_model_name = settings.demucs_model_path.name if sep_ok else None
    return HealthResponse(
        status="ok",
        llm_enabled=bool(settings.llm_enabled),
        llm_backend=llm_backend,
        demucs_enabled=bool(sep_ok),
        demucs_model=demucs_model_name,
        demucs_stems=6,
        separations_count=sep_count,
        disk_usage_bytes=disk_usage,
        analysis_mode="offline-cpu" + ("+htdemucs4-6s" if sep_ok else ""),
    )


def run() -> None:
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run()

