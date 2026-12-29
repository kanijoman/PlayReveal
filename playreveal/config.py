"""Central configuration for Phase 1 pipeline.

All numeric thresholds are defined here, those of the court in `playreveal.config_court`, those of the signals in
`playreveal.config_signals`, those of the broadcast in `playreveal.config_broadcast` and those of who is who in
`playreveal.config_people`. No magic numbers in domain code.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from playreveal.config_broadcast import ReplayConfig
from playreveal.config_court import (
    CalibrationConfig,
    CameraConfig,
    CourtModelsConfig,
    CourtTrackingConfig,
)
from playreveal.config_people import LooksConfig, TeamsConfig
from playreveal.config_signals import BallContactConfig, MotionConfig, PlayFilterConfig

logger = logging.getLogger(__name__)

__all__ = [
    "BallContactConfig",
    "CalibrationConfig",
    "CameraConfig",
    "CourtModelsConfig",
    "CourtTrackingConfig",
    "EvaluationConfig",
    "JerseyColorConfig",
    "LooksConfig",
    "MotionConfig",
    "Phase1Config",
    "PlayFilterConfig",
    "PreannotationConfig",
    "ReplayConfig",
    "TeamsConfig",
    "get_config",
    "seconds_to_frames",
]


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Frames that fit in *seconds* at *fps*, at least one, never rounded up.

    Thresholds are configured in seconds because a count of frames changes meaning with the
    processed fps (60 frames are 2.4 s at 25 fps and 1.2 s at 50). The epsilon absorbs float
    products such as 2.4 * 25 = 59.99999999999999.
    """
    return max(1, int(seconds * fps + 1e-9))


def _auto_device() -> str:
    """Return the best available compute device: 'cuda' > 'mps' > 'cpu'.

    Imports torch lazily so missing torch doesn't crash config load.
    """
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class JerseyColorConfig(BaseModel):
    """Pixel selection of the dominant jersey colour (playreveal/identification/color_extractor.py).

    OpenCV HSV: H 0-179, S and V 0-255. The teal court floor sits at S 55-65, so a white jersey
    is S below 50.
    """

    model_config = {"frozen": True}

    # White jersey: bright, unsaturated pixels, enough of the crop to be the jersey.
    white_max_saturation: float = Field(50.0, ge=0.0, le=255.0)
    white_min_value: float = Field(180.0, ge=0.0, le=255.0)
    white_min_share: float = Field(0.15, gt=0.0, le=1.0)
    # Black or dark jersey: dark pixels, enough of the crop.
    dark_max_value: float = Field(80.0, ge=0.0, le=255.0)
    dark_min_share: float = Field(0.10, gt=0.0, le=1.0)
    # Coloured jersey: pixels above this saturation; the most saturated half (at most
    # chromatic_max_samples of them) gives the colour.
    chromatic_min_saturation: float = Field(50.0, ge=0.0, le=255.0)
    chromatic_max_samples: int = Field(200, gt=0)


class Phase1Config(BaseModel):
    """Immutable configuration for the Phase 1 pipeline."""

    model_config = {"frozen": True}

    # --- Model ---
    device: str = Field(default_factory=_auto_device)
    confidence_threshold: float = Field(0.45, ge=0.0, le=1.0)
    # Local detector family: RF-DETR (Apache 2.0; #16, #158) or YOLOv8 (Ultralytics, AGPL: to compare).
    detector_backend: Literal["rfdetr", "yolo"] = "rfdetr"
    # YOLO only: its weights and the long side it works at (Ultralytics default 640; frames reach it unresized).
    model_path: Path = Path("models/basketball.pt")
    detector_imgsz: int = Field(640, gt=0)
    # RF-DETR only. Base and Medium were no better on the bench than Small, and slower.
    rfdetr_size: Literal["nano", "small", "base", "medium", "large"] = "small"
    # Where the RF-DETR checkpoints live (RF-DETR's own cache); never downloaded during a run.
    rfdetr_weights_dir: Path = Path.home() / ".cache" / "roboflow" / "models"

    # Frames that the detector sees at once. On the RTX 5070, with RF-DETR Small at 1080p, one takes 14.7 ms alone and 5.7
    # among eight; sixteen at once are no faster (docs/evaluaciones/2026-12-28_partido-completo.md, #60).
    detection_batch_size: int = Field(8, gt=0)

    # What is known of so much video (s) is kept as soon as it has gone by, and it is the most that an analysis that is
    # interrupted has to do again (#17): about a minute. Each one costs placing the camera in two more frames.
    part_length_s: float = Field(300.0, gt=0.0)

    # Roboflow hosted inference (optional — set to use the API instead of local weights).
    # Value format: "<project-slug>/<version>"  e.g. "basketball-players-fy4c2-vfsuv/7"
    # API key is read from the ROBOFLOW_API_KEY environment variable at runtime.
    roboflow_model_id: str | None = None

    # Secondary ball-detection model (optional; YOLO only: RF-DETR gives the ball of its own checkpoint until #21).
    # When set, PlayerDetector runs a second YOLO inference pass with this model
    # and merges BALL detections into the primary batch.
    # Set PLAYREVEAL_BALL_MODEL_PATH env var or pass directly via Phase1Config.
    ball_model_path: Path | None = None

    # --- Video processing ---
    target_fps: float = Field(25.0, gt=0.0)
    target_frame_size: tuple[int, int] = (1280, 720)

    # --- Tracking ---
    tracker_max_age: int = Field(60, gt=0)
    tracker_min_hits: int = Field(3, gt=0)
    # Maximum ByteTrack association cost 1 - IoU * confidence (not an IoU): see TrackerConfig.
    tracker_matching_threshold: float = Field(0.8, gt=0.0, le=1.0)
    track_activation_threshold: float = Field(0.45, ge=0.0, le=1.0)

    # Fraction of frames whose inference may fail before the analysis is declared failed.
    max_failed_frame_ratio: float = Field(0.1, ge=0.0, le=1.0)

    # Ball gaps between two detections are filled (with a calibration only) up to these limits.
    ball_interp_max_gap_s: float = Field(2.4, gt=0.0)
    ball_interp_max_speed_ms: float = Field(20.0, gt=0.0)

    # Fraction of the frames announced by the container that may be missing (truncated file,
    # read error) before the analysis reports an incomplete video.
    max_missing_frame_ratio: float = Field(0.02, ge=0.0, le=1.0)

    # Acceptance of an analysis (QualityReport.is_acceptable): share of frames below
    # min_players_per_frame, mean detection confidence and share of lost track frames.
    quality_max_low_coverage_ratio: float = Field(0.3, ge=0.0, le=1.0)
    quality_min_avg_confidence: float = Field(0.4, ge=0.0, le=1.0)
    quality_max_lost_ratio: float = Field(0.5, ge=0.0, le=1.0)

    # --- Court calibration ---
    # The camera of the match is looked for in its own video, and goes before the points marked by hand (#20).
    auto_calibration: bool = True
    homography_points_path: Path | None = None
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    court_tracking: CourtTrackingConfig = Field(default_factory=CourtTrackingConfig)
    court_models: CourtModelsConfig = Field(default_factory=CourtModelsConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)

    # --- Broadcast ---
    replays: ReplayConfig = Field(default_factory=ReplayConfig)

    # --- Quality thresholds ---
    min_players_per_frame: int = Field(3, gt=0)

    # --- Signal derivation ---
    motion: MotionConfig = Field(default_factory=MotionConfig)
    proximity_max_distance_m: float = Field(4.0, gt=0.0)
    # Two people around that distance are in and out of it all the time: apart for no longer than this, they are listed
    # once. A minute of play has 2,600 stretches without it, 1,000 with it and 850 with twice as long.
    proximity_max_gap_s: float = Field(0.5, gt=0.0)

    # --- Tracking quality ---
    min_track_frames: int = Field(10, gt=0)
    # Calibrated videos only: people outside the court (bench, crowd) are dropped from the timeline.
    drop_out_of_play: bool = True
    play_filter: PlayFilterConfig = Field(default_factory=PlayFilterConfig)
    # Calibrated videos only: the ball in the air has no floor position (#36).
    ball_contact: BallContactConfig = Field(default_factory=BallContactConfig)

    # --- Who is who ---
    looks: LooksConfig = Field(default_factory=LooksConfig)
    teams: TeamsConfig = Field(default_factory=TeamsConfig)

    # --- Team identification ---
    color_sample_frames: int = Field(150, gt=0)
    jersey_region_ratio: float = Field(0.6, gt=0.0, le=1.0)
    n_team_clusters: int = Field(3, ge=2)
    min_jersey_region_px: int = Field(200, gt=0)
    jersey_color: JerseyColorConfig = Field(default_factory=JerseyColorConfig)

    # --- Storage ---
    output_dir: Path = Path("outputs")
    # A match lasts up to two hours and a half, and the ones there are take from 5 to 11 GB in full HD: twice as much fits.
    max_upload_bytes: int = Field(20 * 1024**3, gt=0)

    # --- Evaluation bench (docs/DATA_FORMATS.md) ---
    bench_dir: Path = Path("data/bench")  # clips/ and annotations/, outside git
    bench_manifest_path: Path = Path("bench/manifest.json")  # versioned in git
    bench_court_frames_path: Path = Path("bench/court-frames.json")  # frames whose court is annotated (#183)
    bench_people_path: Path = Path("bench/people.json")  # people who are labelled one by one (#22)

    @field_validator("target_frame_size", mode="before")
    @classmethod
    def _validate_two_positive_ints(cls, v: object) -> object:
        if isinstance(v, list | tuple) and len(v) == 2:
            if all(isinstance(x, int) and x > 0 for x in v):
                return v
        raise ValueError("Must be a tuple of two positive integers")

    def game_dir(self, game_id: str) -> Path:
        """Returns the output directory for a specific game session."""
        return self.output_dir / game_id


class EvaluationConfig(BaseModel):
    """Immutable thresholds of the evaluation bench (scripts/evaluate.py)."""

    model_config = {"frozen": True}

    iou_threshold: float = Field(0.5, gt=0.0, le=1.0)  # CLEAR/Identity matching (MOT standard)
    ball_match_factor: float = Field(1.0, gt=0.0)  # match radius = factor × GT ball size
    event_tolerance_s: float = Field(1.0, ge=0.0)
    # Performance budget (scripts/profile_pipeline.py, #62), fixed before measuring: the game is
    # processed in less than its duration. Above the Python-share alert (approved 16/12/2026) the
    # language evaluation (Rust/C++ in the hot spot) opens.
    budget_realtime_factor: float = Field(1.0, gt=0.0)
    budget_game_minutes: float = Field(40.0, gt=0.0)
    python_share_alert: float = Field(0.25, gt=0.0, le=1.0)
    # Frozen video (a stuck stream, a pause: #126): the picture stops changing and would be scored as
    # live play. A pixel changed when its gray level moves by more than the delta; a pair of frames is the
    # same picture when fewer than this share of pixels changed. The delta is low enough to see the grain of
    # the camera, which is all that a still one shows of an empty court in a timeout (#182). At 5 levels the
    # freezes of the bench and of two whole matches are found from a share of 0.00003, and the stillest moment
    # that is not one would be from 0.0009; at 25 levels both change nothing.
    frozen_pixel_delta: int = Field(5, ge=0, le=255)
    frozen_max_changed_fraction: float = Field(0.0003, gt=0.0, le=1.0)
    frozen_min_frames: int = Field(5, ge=2)  # shorter stills are ordinary pauses, not worth marking
    # Court drawn over a frame while its points are annotated (#183): a point every this many metres
    # keeps the arcs round at 1440p (~2000 points for the whole court).
    court_overlay_step_m: float = Field(0.1, gt=0.0)


class PreannotationConfig(BaseModel):
    """SAM 3 pre-annotation of the bench (scripts/preannotate_sam.py); always human-corrected."""

    model_config = {"frozen": True}

    # SAM License (Meta): allowed for annotating and training, not in the product (DECISIONS).
    sam_model_id: str = "facebook/sam3"
    # Text prompt -> bench track class name (playreveal.evaluation.annotations.TrackClass).
    prompts: dict[str, str] = Field(default_factory=lambda: {
        "basketball player": "PLAYER",
        "referee": "REFEREE",
        "basketball": "BALL",
        "basketball hoop": "HOOP",
    })
    # SAM state grows per frame and per object: chunks of this many frames (one session
    # each) peak at ~3.4 GiB allocated; with PyTorch's cache and other apps, 60-120 frame
    # chunks overflowed the 8 GiB card (Windows then pages to shared memory, ~10x slower).
    # Ids are stitched on the shared boundary frame; no VRAM is left behind between chunks.
    chunk_frames: int = Field(default=40, ge=2)
    stitch_iou: float = Field(default=0.5, gt=0.0, le=1.0)
    # A new session re-detects objects of the boundary frame late (SAM hotstart delay, ~15
    # frames): within this many frames a new id may still continue an unclaimed object (#68).
    stitch_grace_frames: int = Field(default=15, ge=0)
    # SAM's memory grows with every tracked object (default cap 10000) and crowds are
    # found as "basketball player": 10 players + 3 referees + ball + 2 hoops + spare.
    max_objects: int = Field(default=40, ge=1)
    # Cap on PyTorch's share of the GPU: at the cap the caching allocator frees its unused
    # blocks and retries, instead of growing past the card (Windows would then page to
    # shared memory and the run slows ~10x). Peak need of a 40-frame chunk: ~3.4-4.4 GiB.
    vram_fraction: float = Field(default=0.7, gt=0.0, le=1.0)
    # Longest box side per class, as a fraction of the frame height: "basketball" also
    # finds the court and ball racks (boxes of 100-800 px at 1080p; a ball is 20-60 px).
    max_side_frac: dict[str, float] = Field(default_factory=lambda: {"BALL": 0.08})
    # CVAT export keeps only the keyframes needed to rebuild each box within this many
    # pixels by interpolation, so correcting a track means moving a few keyframes.
    cvat_keyframe_tolerance_px: float = Field(default=2.0, ge=0.0)
    # Importing from CVAT warns about a court node this far (px) from where the homography of
    # the other nodes of its keyframe puts it, and the court annotation page (#183) marks it.
    # Measured on bfl-zamora-1: well-annotated frames stay under ~13 px, the misplaced nodes found
    # were 30-170 px off.
    court_node_deviation_px: float = Field(default=20.0, gt=0.0)
    # How far (px) a careful click lands from the crossing it marks. A court node only counts as
    # checked when, with the other clicks this far off, the place the others give it moves less than
    # half of court_node_deviation_px (#185). With 3 px, a simulation of the bench frames reproduced
    # the leave-one-out error measured on line crossings (median 0.13 m simulated, 0.11 m measured).
    court_click_noise_px: float = Field(default=3.0, gt=0.0)
    # Importing from CVAT suggests merging a track with the one that ended up to this many frames
    # before it (5 s at 30 fps) if the jump is at most this many body heights per frame (a sprint
    # is ~0.15 heights/frame at 30 fps; the broadcast camera pans, hence the slack).
    merge_max_gap_frames: int = Field(default=150, ge=1)
    merge_max_shift_heights: float = Field(default=0.15, gt=0.0)
    # Importing from CVAT also reports two people whose boxes are this similar (IoU) on at least
    # this many frames: SAM draws a second box on the same person with another prompt.
    duplicate_iou: float = Field(default=0.7, gt=0.0, le=1.0)
    # Rule limits on court at once (importing warns above them; people come and go from the shot,
    # so no per-clip count is stored): at most 3 referees and 5 + 5 players.
    max_referees_on_court: int = Field(default=3, ge=1)
    max_players_on_court: int = Field(default=10, ge=1)
    max_balls_on_court: int = Field(default=1, ge=1)  # the game ball; cart balls are not annotated
    duplicate_min_frames: int = Field(default=3, ge=1)
    # ...and only if they coincide in at least this share of the frames both tracks exist in: two
    # players who overlap in an occlusion and then separate are not a duplicate (#154).
    duplicate_min_share: float = Field(default=0.5, gt=0.0, le=1.0)


_default_config: Phase1Config | None = None


# Sections where any field can be set in the environment, by its name in capitals after the prefix.
_BY_FIELD: tuple[tuple[str, type[BaseModel], str], ...] = (
    ("court_tracking", CourtTrackingConfig, "PLAYREVEAL_COURT_"),
    ("court_models", CourtModelsConfig, "PLAYREVEAL_COURT_MODELS_"),
    ("camera", CameraConfig, "PLAYREVEAL_CAMERA_"),
    ("motion", MotionConfig, "PLAYREVEAL_MOTION_"),
    ("replays", ReplayConfig, "PLAYREVEAL_REPLAYS_"),
    ("looks", LooksConfig, "PLAYREVEAL_LOOKS_"),
    ("teams", TeamsConfig, "PLAYREVEAL_TEAMS_"),
)


def _set_by_field() -> dict[str, object]:
    """The sections of `_BY_FIELD` with something set. Pydantic reads the values; those of a tuple come as JSON."""
    import json
    import os

    sections: dict[str, object] = {}
    for name, section, prefix in _BY_FIELD:
        given = {field: value for field in section.model_fields if (value := os.getenv(prefix + field.upper()))}
        if given:
            sections[name] = section(**{f: json.loads(v) if v.startswith("[") else v for f, v in given.items()})
    return sections


def _section_overrides() -> dict[str, object]:
    """Sub-configs built from their PLAYREVEAL_* variables."""
    import os

    kwargs = _set_by_field()
    contact = {f: float(v) for f, env in (("min_contact_s", "PLAYREVEAL_BALL_MIN_CONTACT_S"),
                                          ("gap_s", "PLAYREVEAL_BALL_GAP_S"),
                                          ("margin_frac", "PLAYREVEAL_BALL_MARGIN_FRAC"))
               if (v := os.getenv(env))}
    if contact:
        kwargs["ball_contact"] = BallContactConfig(**contact)
    calibration = {f: float(v) for f, env in (("ransac_threshold_m", "PLAYREVEAL_CALIBRATION_RANSAC_M"),
                                              ("max_leave_one_out_error_m", "PLAYREVEAL_CALIBRATION_MAX_ERROR_M"))
                   if (v := os.getenv(env))}
    if calibration:
        kwargs["calibration"] = CalibrationConfig(**calibration)
    margin = os.getenv("PLAYREVEAL_PLAY_MARGIN_M")
    if margin:
        kwargs["play_filter"] = PlayFilterConfig(margin_m=float(margin))
    return kwargs


def _warn_of_unused_ball_model(cfg: Phase1Config) -> None:
    if cfg.ball_model_path and (cfg.roboflow_model_id or cfg.detector_backend != "yolo"):
        logger.warning("PLAYREVEAL_BALL_MODEL_PATH is ignored: only the YOLO detector uses a second model for the ball "
                       "(PLAYREVEAL_DETECTOR_BACKEND=yolo)")


def get_config() -> Phase1Config:
    """Returns the singleton default config, loading .env on first call."""
    global _default_config
    if _default_config is None:
        import os

        try:
            from dotenv import load_dotenv

            load_dotenv()  # loads .env from CWD or parent dirs
        except ImportError:
            pass  # python-dotenv optional

        kwargs: dict[str, object] = {"roboflow_model_id": os.getenv("ROBOFLOW_MODEL_ID") or None}
        for field, env in (("model_path", "PLAYREVEAL_MODEL_PATH"), ("ball_model_path", "PLAYREVEAL_BALL_MODEL_PATH"),
                           ("bench_dir", "PLAYREVEAL_BENCH_DIR"), ("rfdetr_weights_dir", "PLAYREVEAL_RFDETR_WEIGHTS_DIR")):
            if value := os.getenv(env):
                kwargs[field] = Path(value)
        for field, env in (("detector_backend", "PLAYREVEAL_DETECTOR_BACKEND"),
                           ("rfdetr_size", "PLAYREVEAL_RFDETR_SIZE")):
            if value := os.getenv(env):
                kwargs[field] = value
        if "model_path" in kwargs:  # weights that only fit YOLO: the default detector would ignore them silently
            kwargs.setdefault("detector_backend", "yolo")
        for field, env in (("drop_out_of_play", "PLAYREVEAL_DROP_OUT_OF_PLAY"),
                           ("auto_calibration", "PLAYREVEAL_AUTO_CALIBRATION")):
            if value := os.getenv(env):
                kwargs[field] = value.strip().lower() in ("1", "true", "yes")
        kwargs.update(_section_overrides())
        _default_config = Phase1Config(**kwargs)
        _warn_of_unused_ball_model(_default_config)
    return _default_config


def set_config(config: Phase1Config) -> None:
    """Override the global config (useful in tests and CLI entrypoints)."""
    global _default_config
    _default_config = config
