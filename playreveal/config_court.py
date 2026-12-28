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
    # Two consecutive frames are of different shots when their pictures, this wide, correlate less than this (#193).
    # In an hour of two matches and the clips of the bench every cut is at 0.64 or less and every wipe goes below it;
    # play stays over 0.82 in the matches and over 0.74 in the clips, some of which skip frames.
    cut_picture_width: int = Field(32, gt=1)
    cut_min_correlation: float = Field(0.7, ge=-1.0, le=1.0)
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
    # Matches that stay on the same pixels (within so many px) mean that the camera did not move only if they are
    # this share of the features of the poorer frame: fewer are a graphic that the mask above missed, or could not
    # find in a short clip (#187). On the bench without the mask, 0.03 to 0.18 the graphics, which are 97 % of all
    # the wrong links, and from 0.2 the frames that do show the same view.
    still_max_px: float = Field(1.5, gt=0.0)
    still_min_share: float = Field(0.15, gt=0.0, le=1.0)
    # A frame whose best match has fewer inliers than this becomes a keyframe (the view has moved on).
    keyframe_min_inliers: int = Field(150, gt=0)
    # Keyframes tried per frame: the anchor (no accumulated error) and the latest ones.
    keyframe_window: int = Field(4, gt=0)


class CourtModelsConfig(BaseModel):
    """The court line model (#173, #188): a U-Net with the 7 classes of `court_lines`."""

    model_config = {"frozen": True}

    line_weights: Path = Path("models/court_lines.pt")
    line_encoder: str = "resnet34"
    # Width at which the frames are segmented: the lines of FEB TV are thin, and are found best at the full size
    # of the video (#187), one of those it learns at. Only the keyframes go through the model.
    line_work_width: int = Field(1920, gt=0)


class CameraConfig(BaseModel):
    """One calibration per match (#187): the camera is adjusted to what its keyframes have in common and to
    the court lines they see. Pixels are those of `CourtTrackingConfig.analysis_width`."""

    model_config = {"frozen": True}

    # Keyframes the match is calibrated with: one every so many seconds, spread evenly if they were too many.
    keyframe_every_s: float = Field(2.0, gt=0.0)
    max_keyframes: int = Field(150, ge=2)
    # Links between frames: matched points kept of each one, spread over what both frames see, and the
    # inliers from which more of them do not make a link any better.
    link_points: int = Field(24, ge=4)
    full_weight_inliers: int = Field(200, gt=0)
    # Map of the keyframes: the inliers of a link that costs as much as one more link on the way (few of them,
    # and well backed); starting focals tried (shortest and longest in picture widths, and how many); times it
    # starts again from the links that agree; how wrong a link may be at each round (px), and how much at the
    # end to say that it agrees.
    map_hop_inliers: int = Field(100, gt=0)
    map_focals: tuple[float, float] = (0.6, 4.0)
    map_starts: int = Field(16, gt=0)
    map_restarts: int = Field(2, ge=0)
    map_scales_px: tuple[float, ...] = (60.0, 15.0, 4.0, 2.0)
    agree_px: float = Field(6.0, gt=0.0)
    # Court lines: weight of those of a frame against its links, the distance (px) at which one stops being
    # right, the template points a frame must have in view to weigh in full, and the distance within which
    # a line counts as found.
    line_weight: float = Field(1.0, gt=0.0)
    line_scale_px: float = Field(1.5, gt=0.0)
    min_line_points: int = Field(60, gt=0)
    line_hit_px: float = Field(1.33, gt=0.0)
    # Search of the court: random cameras tried, where they may stand (m: along the court, before the near
    # sideline, height: from a tripod on the floor up, #213) and their focal (picture widths); the views whose lines score them, never of the share
    # that sees the fewest (no class counts for more than `rich_class_pixels`); the line pixels taken of each
    # class in each (none below `min_class_pixels`, less weight below `full_class_pixels`, all three of the
    # line model), and the distance (m) beyond which a pixel is just wrong.
    search_cameras: int = Field(30_000, gt=0)
    camera_ranges_m: tuple[tuple[float, float], ...] = ((3.0, 25.0), (-28.0, -1.5), (1.5, 14.0))
    camera_focals: tuple[float, float] = (0.55, 3.2)
    search_views: int = Field(6, gt=0)
    poorer_share: float = Field(0.4, ge=0.0, lt=1.0)
    rich_class_pixels: int = Field(400, gt=0)
    search_points: int = Field(60, gt=0)
    min_class_pixels: int = Field(25, gt=0)
    full_class_pixels: int = Field(300, gt=0)
    search_cap_m: float = Field(1.5, gt=0.0)
    # The best of them that put the picture this far apart (m) on the court, taken from so many times more,
    # refined with the lines of more views: how many, and from how far (px) a line pulls.
    search_starts: int = Field(8, gt=0)
    starts_apart_m: float = Field(1.0, ge=0.0)
    starts_pool: int = Field(75, gt=0)
    fit_views: int = Field(24, gt=0)
    fit_caps_px: tuple[float, ...] = (31.0, 11.0, 3.5)
    min_fit_scale_px: float = Field(1.0, gt=0.0)
    # Whole adjustment, coarse to fine: how wrong a link may be and from how far a line pulls (px), and how
    # much of a lens is usual (the radial term of `camera.model.bend`; 0.03 moves the corners by 1 %). Any line
    # out of its place asks for a lens that is not there, but two halls of the bench have one of 0.14: with four
    # times less room (0.03) and few lines seen, the court of one was 0.38 m off, and with this 0.08 (#188).
    adjust_stages_px: tuple[tuple[float, float], ...] = ((60.0, 24.0), (15.0, 12.0), (4.0, 6.0), (2.0, 4.0))
    usual_lens: float = Field(0.12, gt=0.0)
    # The last of those stages, with the views that came loose from the rest already back where their links say (#214).
    put_back_stages: int = Field(2, gt=0)
    # The size of the court (#191), measured once the camera is adjusted to an official one: how much it is held back to
    # 28 x 15 m (m), how far from that a side must be to believe it, the share of the lines that must then be in their
    # place, and what courts may measure (length and width). The clips of the bench with an official court gave it within
    # 0.29 m, and so did their halves and thirds; that of the other hall, 0.61 to 0.71 m shorter. Held back three times
    # less, courts put in a wrong place found another size that suited them better; none had more than 0.41 of the lines.
    usual_court_m: float = Field(1.0, gt=0.0)
    official_within_m: float = Field(0.4, ge=0.0)
    other_size_min_score: float = Field(0.5, gt=0.0, le=1.0)
    court_sizes_m: tuple[tuple[float, float], tuple[float, float]] = ((22.0, 30.0), (12.0, 17.0))
    # The court is found when at least this share of the lines in view is where the camera says. In 207 calibrations
    # of the twelve halls of the bench with an official court (whole matches and parts, the lines of three models),
    # those of 0.39 and up were right, those of 0.17 and down were not, and there was none from 0.22 to 0.38 (#176).
    min_score: float = Field(0.3, gt=0.0, le=1.0)
    # The camera from points of the court that a person marked in some keyframes, instead of its lines: the focals tried
    # (times that of the map: the shortest, the longest and how many), and how wrong a mark and a link may be at each
    # stage (px). Marks are few but right: they may ask for any lens.
    marks_zooms: tuple[float, float] = (0.7, 1.45)
    marks_starts: int = Field(9, gt=0)
    marks_stages_px: tuple[tuple[float, float], ...] = ((15.0, 15.0), (6.0, 4.0), (2.0, 2.0), (1.5, 2.0))
    marks_usual_lens: float = Field(0.2, gt=0.0)
    # Any other frame is placed by its links to the keyframes that look the most like the last one, and to
    # some spread over all of them when those have fewer matched points than needed (after a cut).
    locate_closest: int = Field(4, gt=0)
    locate_spread: int = Field(16, gt=0)
    locate_inliers: int = Field(150, gt=0)
    locate_scales_px: tuple[float, ...] = (15.0, 4.0, 2.0)
    # Following the camera: one frame placed every so many seconds, the rest interpolated. In a match, twice as many
    # frames in between multiply by three what the camera is off when it starts, stops or turns back (#193).
    sample_every_s: float = Field(0.2, gt=0.0)
    # Solver (Levenberg-Marquardt): steps at most, and the relative gain below which it stops. The first is only not
    # to go on for ever: placing a frame takes 3, a clip of the bench 17 at most, a whole match 27, and 84 the clip
    # whose lens bends the map the most, which was left 0.7 m off at one end when it was cut short at 20 (#188).
    max_steps: int = Field(200, gt=0)
    min_gain: float = Field(1e-5, gt=0.0)
