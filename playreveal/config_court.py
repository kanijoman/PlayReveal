"""Thresholds of the court: calibration, registration between frames, court models (see `playreveal.config`)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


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
    # vote for "no motion" and hold the court registration back (#164). They are the edges that stay on
    # the same pixels over frames with different views (#186): up to `overlay_sample_frames` of them,
    # each at least `overlay_min_change` grey levels (mean of a thumbnail) from the others. With fewer
    # than `overlay_min_frames` the camera hardly moves and nothing tells the graphics from the court.
    overlay_sample_frames: int = Field(48, gt=1)
    overlay_min_change: float = Field(8.0, gt=0.0)
    overlay_min_frames: int = Field(8, gt=1)
    # A steady edge: median gradient (Sobel) above this, and a typical deviation below this share of it.
    overlay_min_edge: float = Field(40.0, gt=0.0)
    overlay_max_deviation: float = Field(0.3, gt=0.0)
    # Edges this close (px) are one graphic; smaller blobs (px²) are noise; the mask grows by the dilation.
    overlay_close_px: int = Field(15, gt=0)
    overlay_min_blob_px: int = Field(60, gt=0)
    overlay_dilate_px: int = Field(9, gt=0)
    # A mask over more than this share of the frame is not graphics.
    overlay_max_fraction: float = Field(0.25, gt=0.0, le=1.0)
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
