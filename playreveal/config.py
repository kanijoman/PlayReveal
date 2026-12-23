"""Central configuration for Phase 1 pipeline.

All numeric thresholds are defined here. No magic numbers in domain code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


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


class BallContactConfig(BaseModel):
    """When the ball counts as in a player's hands (playreveal/tracking/ball_state.py, #36)."""

    model_config = {"frozen": True}

    # The holder's box is widened by this fraction of its height around the ball (hands reach out).
    margin_frac: float = Field(0.1, ge=0.0)
    # The ball must stay on the same player this long: a pass crossing a defender's box in the
    # image overlaps it for a few frames only. Shorter gaps (hands hide the ball) do not break it.
    min_contact_s: float = Field(0.3, gt=0.0)
    gap_s: float = Field(0.2, ge=0.0)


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


class PlayFilterConfig(BaseModel):
    """Which tracked people are in play (playreveal/tracking/play_filter.py, #70)."""

    model_config = {"frozen": True}

    # The court polygon is widened by this margin (m): runs along the sideline, throw-ins and
    # chases after the ball leave the lines. Bench, table and crowd stay further out.
    margin_m: float = Field(2.0, ge=0.0)
    # Decision window (centred, s): a track enters play when this share of it is on the court
    # and leaves when it falls below the lower share; two thresholds avoid flicker (hysteresis).
    window_s: float = Field(3.0, gt=0.0)
    enter_fraction: float = Field(0.6, gt=0.0, le=1.0)
    exit_fraction: float = Field(0.3, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> PlayFilterConfig:
        if self.exit_fraction > self.enter_fraction:
            raise ValueError(f"exit_fraction {self.exit_fraction} above enter_fraction {self.enter_fraction}")
        return self


class CalibrationConfig(BaseModel):
    """Manual court calibration: which clicks disagree, and when the fit is trusted (#123)."""

    model_config = {"frozen": True}

    # A click farther than this (court metres) from the fit of the others is an outlier (RANSAC).
    ransac_threshold_m: float = Field(0.3, gt=0.0)
    # Validated when, leaving each point out in turn, the worst error predicted on it is at most this.
    # Needs at least five points: four always fit exactly.
    max_leave_one_out_error_m: float = Field(0.5, gt=0.0)


class CourtTrackingConfig(BaseModel):
    """Following the court from frame to frame with image features, between two calibrations (#20)."""

    model_config = {"frozen": True}

    # Frames are analysed at this width (the homography is converted back to full resolution).
    analysis_width: int = Field(640, gt=0)
    max_features: int = Field(800, gt=0)
    min_feature_distance_px: int = Field(8, gt=0)
    # A feature tracked forward and back must return within this distance (px) to be kept.
    max_round_trip_px: float = Field(1.0, gt=0.0)
    ransac_threshold_px: float = Field(3.0, gt=0.0)
    # The motion is trusted with at least this many agreeing features and this share of those tracked.
    min_inliers: int = Field(25, gt=0)
    min_inlier_ratio: float = Field(0.5, gt=0.0, le=1.0)
    # Correlation of the grey histograms of two consecutive frames below this is a shot cut.
    cut_min_correlation: float = Field(0.6, ge=-1.0, le=1.0)
    # Landmarks anchor a frame only if four of them have no three on a line: every triangle they form
    # on the court spans at least this area (m²). Otherwise the homography is free along a line.
    anchor_min_triangle_m2: float = Field(1.0, gt=0.0)
    # Graphics burnt into the picture (score bar, logo) do not move with the camera, so their corners
    # vote for "no motion" and hold the court registration back (#164). They are the pixels that stay
    # put while the camera moves: grey std over `overlay_sample_frames` frames spread over the clip
    # below `overlay_max_std`, cleaned by an opening and grown by a dilation (kernel sides in px).
    overlay_sample_frames: int = Field(60, gt=1)
    overlay_min_frames: int = Field(8, gt=1)
    overlay_max_std: float = Field(4.0, gt=0.0)
    overlay_open_px: int = Field(5, gt=0)
    overlay_dilate_px: int = Field(9, gt=0)
    # More static pixels than this share of the frame means the camera hardly moves: nothing tells
    # the graphics from the court, and masking them all would leave no feature to follow.
    overlay_max_fraction: float = Field(0.4, gt=0.0, le=1.0)
    # Registration against keyframes (#168): a broadcast camera only pans and zooms, so any two frames
    # of a shot are related by a homography (stands and boards included). Each frame is matched with
    # local features directly against the anchor and the latest keyframes instead of being chained
    # from its neighbour, so the error does not pile up frame after frame. Optical flow is the fallback.
    use_keyframes: bool = True
    # SIFT: the most accurate, ≈ 25 ms a frame (30-38 fps with decoding); ORB: ≈ 3 times faster
    # (50-77 fps) and a few cm worse, p90 up to 0.35 m instead of 0.23 m (bench, #168).
    feature_detector: Literal["sift", "orb"] = "sift"
    feature_count: int = Field(2000, gt=0)
    # ORB corner threshold: lower than OpenCV's 20, broadcast floors are smooth.
    orb_fast_threshold: int = Field(10, gt=0)
    match_ratio: float = Field(0.75, gt=0.0, lt=1.0)  # Lowe's ratio test between the two nearest descriptors
    match_min_inliers: int = Field(40, gt=0)
    match_min_inlier_ratio: float = Field(0.25, gt=0.0, le=1.0)
    # A frame whose best match has fewer inliers than this becomes a keyframe (the view has moved on).
    keyframe_min_inliers: int = Field(150, gt=0)
    # Keyframes tried per frame: the anchor (no accumulated error) and the latest ones.
    keyframe_window: int = Field(4, gt=0)


class CourtLineFitConfig(BaseModel):
    """Fitting a homography to the court lines, each template line only to its own class (#172).

    Pixel sizes are at the scale of the line maps. Measured on 5 unseen arenas (#170): from the
    keypoint model's 0.65-1.5 m to 0.12-0.26 m; starts off by 2-3 m still converge.
    """

    model_config = {"frozen": True}

    template_step_m: float = Field(0.1, gt=0.0)
    # Coarse to fine: distances are capped at each of these (px), so far lines stop pulling.
    coarse_to_fine_px: tuple[float, ...] = (48.0, 16.0, 5.0)
    # Robust (soft L1) scale: this share of the cap, at least `min_robust_scale_px`.
    robust_scale_fraction: float = Field(0.125, gt=0.0)
    min_robust_scale_px: float = Field(1.5, gt=0.0)
    # Inside a thick predicted band the distance is 0: (1 - probability) × this pulls to its centre.
    probability_weight_px: float = Field(3.0, ge=0.0)
    jacobian_step_px: float = Field(0.25, gt=0.0)
    max_evaluations: int = Field(200, gt=0)
    # Fewer template points in view than this, or a view narrower than this (m), is no fit.
    min_visible_points: int = Field(50, gt=0)
    min_extent_m: float = Field(1.0, gt=0.0)
    # Score: share of the template points in view within this distance (px) of their line.
    score_px: float = Field(2.0, gt=0.0)
    # Starts tried (court metres added to the initial homography); the best score wins.
    start_offsets_m: tuple[tuple[float, float], ...] = (
        (0.0, 0.0), (2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0),
        (2.0, 2.0), (-2.0, 2.0), (2.0, -2.0), (-2.0, -2.0), (4.0, 0.0), (-4.0, 0.0),
    )


class CourtModelsConfig(BaseModel):
    """Court models trained on DeepSportRadar with synthetic camera poses (#170, #173): landmark
    keypoints (YOLOv8-pose, the 25 landmarks) and line classes (U-Net, the 7 classes of court_lines)."""

    model_config = {"frozen": True}

    keypoint_weights: Path = Path("models/court_keypoints.pt")
    line_weights: Path = Path("models/court_lines.pt")
    keypoint_imgsz: int = Field(960, gt=0)
    keypoint_box_conf: float = Field(0.1, ge=0.0, le=1.0)  # court box; each landmark has its own score
    keypoint_min_conf: float = Field(0.3, ge=0.0, le=1.0)
    line_encoder: str = "resnet34"
    line_work_width: int = Field(960, gt=0)  # frames are segmented at this width


class AutoAnchorConfig(BaseModel):
    """Automatic anchor of a shot (#175): keypoints of every `keypoint_step_frames` frames, carried to the
    reference frame by the registration and fitted together (RANSAC, court metres), then to the lines."""

    model_config = {"frozen": True}

    keypoint_step_frames: int = Field(5, gt=0)
    pooled_ransac_m: float = Field(0.5, gt=0.0)
    min_pooled_points: int = Field(8, ge=4)


class Phase1Config(BaseModel):
    """Immutable configuration for the Phase 1 pipeline."""

    model_config = {"frozen": True}

    # --- Model ---
    model_path: Path = Path("models/basketball.pt")
    device: str = Field(default_factory=_auto_device)
    confidence_threshold: float = Field(0.45, ge=0.0, le=1.0)
    # Long side the local detector works at (Ultralytics default 640); frames reach it unresized.
    detector_imgsz: int = Field(640, gt=0)
    # Local detector family: YOLOv8 (Ultralytics, AGPL: experiments) or RF-DETR (Apache 2.0, #16).
    detector_backend: Literal["yolo", "rfdetr"] = "yolo"
    rfdetr_size: Literal["nano", "small", "base", "medium", "large"] = "small"
    # Where the RF-DETR checkpoints live (RF-DETR's own cache); never downloaded during a run.
    rfdetr_weights_dir: Path = Path.home() / ".cache" / "roboflow" / "models"

    # Roboflow hosted inference (optional — set to use the API instead of local weights).
    # Value format: "<project-slug>/<version>"  e.g. "basketball-players-fy4c2-vfsuv/7"
    # API key is read from the ROBOFLOW_API_KEY environment variable at runtime.
    roboflow_model_id: str | None = None

    # Secondary ball-detection model (optional).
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
    homography_points_path: Path | None = None
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    court_tracking: CourtTrackingConfig = Field(default_factory=CourtTrackingConfig)
    court_models: CourtModelsConfig = Field(default_factory=CourtModelsConfig)
    court_line_fit: CourtLineFitConfig = Field(default_factory=CourtLineFitConfig)
    auto_anchor: AutoAnchorConfig = Field(default_factory=AutoAnchorConfig)

    # --- Quality thresholds ---
    min_players_per_frame: int = Field(3, gt=0)

    # --- Signal derivation ---
    stationary_threshold_ms: float = Field(0.3, ge=0.0)
    # A track unseen for longer than this restarts its speed (an occlusion, not a sprint).
    signal_max_gap_s: float = Field(0.4, gt=0.0)
    proximity_max_distance_m: float = Field(4.0, gt=0.0)

    # --- Tracking quality ---
    min_track_frames: int = Field(10, gt=0)
    # Calibrated videos only: people outside the court (bench, crowd) are dropped from the timeline.
    drop_out_of_play: bool = True
    play_filter: PlayFilterConfig = Field(default_factory=PlayFilterConfig)
    # Calibrated videos only: the ball in the air has no floor position (#36).
    ball_contact: BallContactConfig = Field(default_factory=BallContactConfig)

    # --- Team identification ---
    color_sample_frames: int = Field(150, gt=0)
    jersey_region_ratio: float = Field(0.6, gt=0.0, le=1.0)
    n_team_clusters: int = Field(3, ge=2)
    min_jersey_region_px: int = Field(200, gt=0)
    jersey_color: JerseyColorConfig = Field(default_factory=JerseyColorConfig)

    # --- Storage ---
    output_dir: Path = Path("outputs")
    max_upload_bytes: int = Field(4 * 1024**3, gt=0)  # 4 GB

    # --- Evaluation bench (docs/DATA_FORMATS.md) ---
    bench_dir: Path = Path("data/bench")  # clips/ and annotations/, outside git
    bench_manifest_path: Path = Path("bench/manifest.json")  # versioned in git
    bench_court_frames_path: Path = Path("bench/court-frames.json")  # frames whose court is annotated (#183)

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
    # live play. A pixel changed when its gray level moves by more than the delta (compression noise
    # stays below it); a pair of frames is the same picture when fewer than this share of pixels changed.
    frozen_pixel_delta: int = Field(25, ge=0, le=255)
    frozen_max_changed_fraction: float = Field(0.001, gt=0.0, le=1.0)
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


def _section_overrides() -> dict[str, object]:
    """Sub-configs (`ball_contact`, `calibration`, `play_filter`, `court_tracking`) built from their PLAYREVEAL_* variables."""
    import os

    kwargs: dict[str, object] = {}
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
    court = {f: v for f in CourtTrackingConfig.model_fields if (v := os.getenv(f"PLAYREVEAL_COURT_{f.upper()}"))}
    if court:
        kwargs["court_tracking"] = CourtTrackingConfig(**court)  # pydantic coerces the strings
    margin = os.getenv("PLAYREVEAL_PLAY_MARGIN_M")
    if margin:
        kwargs["play_filter"] = PlayFilterConfig(margin_m=float(margin))
    return kwargs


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
        drop = os.getenv("PLAYREVEAL_DROP_OUT_OF_PLAY")
        if drop:
            kwargs["drop_out_of_play"] = drop.strip().lower() in ("1", "true", "yes")
        kwargs.update(_section_overrides())
        _default_config = Phase1Config(**kwargs)
    return _default_config


def set_config(config: Phase1Config) -> None:
    """Override the global config (useful in tests and CLI entrypoints)."""
    global _default_config
    _default_config = config
