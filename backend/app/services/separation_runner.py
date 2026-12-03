"""Background runner for on-device HTDemucs4_6stems separation.

The separation model is large and slow enough that we must never run it on the
FastAPI request thread. :func:`enqueue_separation` mirrors the analysis runner
pattern: transition a session row to ``separating``, run the CPU/GPU demux in
a worker bound by a global semaphore, then re-attach the separated tracks and
(optionally) queue the downstream analysis.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from threading import BoundedSemaphore

from sqlalchemy import select, update
from sqlalchemy.orm import selectinload

from analysis.demucs_sep import DemucsSeparator
from backend.app.config import get_settings
from backend.app.database import SessionLocal
from backend.app.models import RehearsalSession, Track
from backend.app.services.analysis_runner import run_session_analysis

settings = get_settings()
_separation_slots = BoundedSemaphore(max(1, getattr(settings, "max_concurrent_separations", 1)))


class SeparationUnavailable(RuntimeError):
    """Raised before enqueuing when settings explicitly disable demucs."""


def _instrument_order(instruments: list[str]) -> list[str]:
    """HTDemucs4_6stems -> BandSync canonical track order.

    ``other`` becomes the default melody carrier if the caller only asked for
    the legacy 4-5 instruments. We still persist all 6 so the user can later
    build their own grouping on top.
    """

    canonical = ["drums", "bass", "vocals", "guitar", "piano", "other"]
    return [instr for instr in canonical if instr in instruments] + [
        instr for instr in instruments if instr not in canonical
    ]


def _build_separator() -> DemucsSeparator:
    if not settings.demucs_enabled:
        raise SeparationUnavailable(
            "Demucs separation is disabled. Set BANDSYNC_DEMUCS_ENABLED=true and provide the checkpoint."
        )
    return DemucsSeparator(
        model_path=settings.demucs_model_path,
        config_path=settings.demucs_config_path,
        device=settings.demucs_device,
        enable_zluda_support=bool(settings.demucs_enable_zluda),
        batch_size=settings.demucs_batch_size,
        num_overlap=settings.demucs_num_overlap,
        use_tta=bool(settings.demucs_use_tta),
    )


def run_session_separation(session_id: str, *, enqueue_analysis: bool = True) -> None:
    with _separation_slots, SessionLocal() as database:
        transition = database.execute(
            update(RehearsalSession)
            .where(
                RehearsalSession.id == session_id,
                RehearsalSession.status == "separating_pending",
            )
            .values(status="separating", error_message=None)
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
        mix_track = next((t for t in session.tracks if t.instrument == "mix"), None)
        if mix_track is None:
            database.execute(
                update(RehearsalSession)
                .where(RehearsalSession.id == session_id)
                .values(status="failed", error_message="Missing mix track for separation")
            )
            database.commit()
            return

        try:
            separator = _build_separator()
            mix_path = Path(mix_track.file_path)
            if not mix_path.is_file():
                raise FileNotFoundError(f"Mix track missing on disk: {mix_path}")

            out_dir = settings.demucs_separations_dir.resolve() / session.id
            out_dir.mkdir(parents=True, exist_ok=True)
            artifacts = separator.separate_file(
                mix_path,
                out_dir,
                output_format=settings.demucs_output_format,
                stem_prefix="stem",
            )

            # Migrate from single-mix session to multi-stem session.
            # Preserve the original mix track for provenance (UI can hide it),
            # but remove any prior stem tracks in case of retry.
            from sqlalchemy import delete as sa_delete

            database.execute(
                sa_delete(Track).where(
                    Track.session_id == session_id,
                    Track.instrument.in_(list(artifacts.paths.keys())),
                )
            )

            duration = artifacts.num_samples / max(1, artifacts.sample_rate)
            for instr in _instrument_order(list(artifacts.paths.keys())):
                stem_path = artifacts.paths[instr]
                session.tracks.append(
                    Track(
                        instrument=instr,
                        original_filename=stem_path.name,
                        file_path=str(stem_path),
                        sample_rate=float(artifacts.sample_rate),
                        duration=float(duration),
                    )
                )
            mix_track.sample_rate = float(artifacts.sample_rate)
            mix_track.duration = float(duration)
            session.status = "separated" if not enqueue_analysis else "uploaded"
            session.error_message = None
            database.commit()
        except SeparationUnavailable as exc:
            database.execute(
                update(RehearsalSession)
                .where(RehearsalSession.id == session_id)
                .values(status="failed", error_message=str(exc)[:2000])
            )
            database.commit()
            return
        except Exception as exc:  # Separation failures must be persisted.
            database.rollback()
            bad_dir = settings.demucs_separations_dir.resolve() / session_id
            if bad_dir.exists():
                shutil.rmtree(bad_dir, ignore_errors=True)
            database.execute(
                update(RehearsalSession)
                .where(
                    RehearsalSession.id == session_id,
                    RehearsalSession.status == "separating",
                )
                .values(status="failed", error_message=str(exc)[:2000])
            )
            database.commit()
            return

    if enqueue_analysis:
        run_session_analysis(session_id)
