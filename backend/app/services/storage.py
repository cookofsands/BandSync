"""Bounded streaming storage for uploaded audio files."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from fastapi import HTTPException, UploadFile, status

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm"}
FFMPEG_CANDIDATES = [
    r"C:\Softwares\ffmpeg\bin\ffmpeg.exe",
    "ffmpeg",
]


def _find_ffmpeg() -> str | None:
    for candidate in FFMPEG_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return str(path)
    return None


async def save_audio_upload(
    upload: UploadFile, destination: Path, max_upload_mb: int
) -> tuple[Path, bool]:
    """Save an uploaded audio file, converting non-WAV uploads to WAV.

    Returns
    -------
    (final_path, was_converted) : tuple[Path, bool]
        The final path that the analysis pipeline should consume and whether
        the file was transcoded from its original format.
    """
    filename = upload.filename or "unnamed.wav"
    suffix = Path(filename).suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"{filename} is not a supported audio file (.wav/.mp3/.m4a/...)",
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    is_wav = suffix == ".wav"
    raw_path = destination if is_wav else destination.with_suffix(suffix)
    maximum_bytes = max_upload_mb * 1024 * 1024
    written = 0
    try:
        with raw_path.open("wb") as output:
            while chunk := await upload.read(1024 * 1024):
                written += len(chunk)
                if written > maximum_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"{filename} exceeds the {max_upload_mb} MB limit",
                    )
                output.write(chunk)
    except Exception:
        raw_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if written == 0:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"{filename} is empty")

    if is_wav:
        return raw_path, False

    # Transcode to 22050 Hz mono WAV via ffmpeg so the analysis pipeline
    # always sees a uniform format regardless of what the user uploaded.
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Non-WAV uploads require ffmpeg to be installed on the server.",
        )
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_path),
        "-ar",
        "22050",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio transcoding timed out: {exc}",
        ) from exc
    if completed.returncode != 0 or not destination.is_file():
        raw_path.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio transcoding failed: {completed.stderr[:500]}",
        )
    raw_path.unlink(missing_ok=True)
    return destination, True


async def save_wav_upload(upload: UploadFile, destination: Path, max_upload_mb: int) -> int:
    """Backward-compatible wrapper: requires .wav and streams to disk."""
    final_path, was_converted = await save_audio_upload(upload, destination, max_upload_mb)
    if was_converted:
        # The old contract is "bytes written"; we don't have that exactly after
        # transcode, but the file on disk is the one to use.
        return int(final_path.stat().st_size)
    return int(final_path.stat().st_size)


def remove_session_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
