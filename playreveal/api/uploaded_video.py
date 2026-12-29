"""The video that comes with a new game: stored in its folder, and checked to be one."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import HTTPException, UploadFile, status


def _copy_limited(upload: UploadFile, dest: Path, max_bytes: int) -> bool:
    """Copy the upload to *dest*; False if it exceeds *max_bytes* (the file is closed either way)."""
    written = 0
    with dest.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                return False
            out.write(chunk)
    return True


def assert_readable_video(path: Path) -> None:
    """422 unless OpenCV opens *path*, reads its first frame and reports a frame rate."""
    import cv2  # lazy: heavy import

    cap = cv2.VideoCapture(str(path))
    try:
        readable = cap.isOpened() and cap.read()[0] and (cap.get(cv2.CAP_PROP_FPS) or 0.0) > 0
    finally:
        cap.release()  # before the caller deletes the folder (Windows keeps open files locked)
    if not readable:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The file is not a readable video (it could not be decoded)",
        )


def save_video(upload: UploadFile, dest: Path, max_bytes: int) -> None:
    """Store the upload as the game's video; any failure leaves no game folder behind."""
    game_dir = dest.parent
    game_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not _copy_limited(upload, dest, max_bytes):
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"The video is larger than the maximum allowed ({max_bytes / 1024**3:.0f} GB)",
            )
        assert_readable_video(dest)
    except BaseException as why:
        shutil.rmtree(game_dir, ignore_errors=True)
        if isinstance(why, OSError):  # the disk is full
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE, detail=f"The video cannot be stored: {why.strerror}",
            ) from why
        raise
