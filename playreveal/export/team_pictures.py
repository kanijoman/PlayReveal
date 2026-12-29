"""A few pictures of each team, cut out of the video, so that whoever reads the report sees which one is which (#219)."""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl

from playreveal.identification.looks import cut_out
from playreveal.identification.models import Team
from playreveal.ingestion.video_reader import VideoReader
from playreveal.tables import BOX
from playreveal.utils.atomic import write_bytes_atomic

_FOLDER = "teams"  # in that of the results of the game
_JPEG_QUALITY = 90


def write_team_pictures(video: VideoReader, shown: pl.DataFrame, results: Path) -> None:
    """Cut out those *shown* of each team (`WhoIsWho.shown`), in place of the pictures of any analysis before."""
    import cv2  # noqa: PLC0415 (lazy)

    shutil.rmtree(results / _FOLDER, ignore_errors=True)
    numbered = shown.with_columns(number=pl.int_range(1, pl.len() + 1).over("team"))
    for frame, picture in video.pictures_at([video.source_number(frame) for frame in shown["frame_idx"].unique().sort()]):
        for row in numbered.iter_rows(named=True):
            if video.source_number(row["frame_idx"]) == frame:
                person = cut_out(picture, [row[side] for side in BOX])
                jpeg = cv2.imencode(".jpg", person, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])[1]
                write_bytes_atomic(results / _FOLDER / f"{row['team']}-{row['number']}.jpg", jpeg.tobytes())


def team_pictures(results: Path, team: Team) -> list[Path]:
    """Those that there are of a team, in the order of the match."""
    return sorted((results / _FOLDER).glob(f"{team.value}-*.jpg"))
