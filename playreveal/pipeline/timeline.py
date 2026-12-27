"""From what was seen in a video, once it has gone by, to its timeline."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from playreveal.config import Phase1Config
from playreveal.court.coordinates import VideoCourt
from playreveal.export.models import GameTimeline, Replay
from playreveal.ingestion.video_reader import VideoReader
from playreveal.signals.enrichment import enrich_video
from playreveal.tracking.cleaning import clean_proximity, clean_records
from playreveal.tracking.models import TrackFrame


def timeline_of(
    video_path: Path, video: VideoReader, seen: deque[TrackFrame], court: VideoCourt, replays: Sequence[range],
    cfg: Phase1Config,
) -> GameTimeline:
    """The timeline of a video from who was *seen* in each of its frames, in order, and the *court* where they stand.

    It empties *seen*: each frame is let go as it becomes records, because those of a match take gigabytes.
    """
    fps, instants = video.effective_fps, [frame.timestamp_ms for frame in seen]
    records, proximity = enrich_video((seen.popleft() for _ in range(len(seen))), court, fps=fps, cfg=cfg)
    records = clean_records(records, fps=fps, cfg=cfg, stretches=court.stretches, replays=replays)
    return GameTimeline(
        video_path=str(video_path),
        processed_at=datetime.now(UTC),
        fps=fps,
        total_frames=video.frames_delivered,  # what was processed, not what the container announced
        replays=[Replay(first_frame_idx=replay.start, last_frame_idx=replay[-1], start_ms=instants[replay.start],
                        end_ms=instants[replay[-1]]) for replay in replays],
        records=records,
        proximity_records=clean_proximity(proximity, records),
    )
