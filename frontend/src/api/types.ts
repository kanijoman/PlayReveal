/** Type definitions matching FastAPI Pydantic schemas. */

export type GameStatus =
  | 'UPLOADED'
  | 'TEAM_ASSIGNMENT'
  | 'READY'
  | 'ANALYZING'
  | 'DONE'
  | 'FAILED';

export type TeamScope = 'TEAM_A' | 'TEAM_B' | 'BOTH';
export type TeamLabel = 'TEAM_A' | 'TEAM_B' | 'REFEREE' | 'OTHER';

/** Returned by GET /games (list). */
export interface GameResponse {
  id: string;
  name: string;
  status: GameStatus;
  analyzed_team: TeamScope;
  team_a_name: string | null;
  team_b_name: string | null;
  created_at: string;
}

export interface ControlPointSetResponse {
  validated: boolean;
  reprojection_error: number | null;
}

/** Returned by GET /games/{id}. */
export interface GameDetailResponse {
  id: string;
  name: string;
  status: GameStatus;
  analyzed_team: TeamScope;
  team_a_name: string | null;
  team_b_name: string | null;
  created_at: string;
  control_point_set: ControlPointSetResponse | null;
  team_clusters: TeamClusterResponse[];
  timeline_path: string | null;
  quality_report_path: string | null;
  video_filename: string | null;
}

export interface ControlPointIn {
  pixel_x: number;
  pixel_y: number;
  court_x_m: number;
  court_y_m: number;
}

export interface HomographyPreviewResponse {
  bird_eye_view_base64: string;
  /** Worst error predicting a point left out; null with fewer than five points. */
  reprojection_error: number | null;
  validated: boolean;
  /** Clicks (in the order sent) that disagree with the rest. */
  outlier_indices: number[];
}

export interface CandidateFrameResponse {
  second: number;
  thumbnail_base64: string;
}

export interface CalibrationProfileResponse {
  id: number;
  name: string;
  created_at: string;
  reprojection_error: number;
}

export interface TeamClusterResponse {
  cluster_index: number;
  dominant_color_hsv: number[];  // [H, S, V] OpenCV format
  assigned_label: TeamLabel | null;
  suggested_label: TeamLabel | null;
  suggestion_confidence: number | null;
  thumbnail_urls: string[];
}

// The run id travels back with the labels so the server can refuse labels meant for older clusters.
export interface TeamClustersResponse {
  extraction_run_id: string | null;
  clusters: TeamClusterResponse[];
}

export interface AnalysisStatusResponse {
  status: GameStatus;
  progress_pct: number;
  current_step: string;
  errors: string[];
}

export interface ExtractionStatusResponse {
  extraction_status: 'IDLE' | 'RUNNING' | 'DONE' | 'ERROR' | 'CANCELLED';
  extraction_progress_pct: number;
  extraction_error: string | null;  // why the last run ended in ERROR
}

// --- Timeline / Report ---

export interface BoundingBox {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface CourtPos {
  x_m: number;
  y_m: number;
}

export interface TrackRecord {
  track_id: number;
  frame_idx: number;
  timestamp_ms: number;
  bbox: BoundingBox;
  // null = not known, here (no camera for that frame, ball in the air) and in the speed below: never read it as 0.
  court_pos: CourtPos | null;
  confidence: number;
  track_state: string;
  detection_class: string;
  velocity_ms: number | null;
  acceleration_ms2: number;
  heading_deg: number | null;
  is_stationary: boolean | null;
}

export interface ProximityRecord {
  track_id_a: number;
  track_id_b: number;
  frame_idx: number;
  timestamp_ms: number;
  distance_m: number;
}

export interface TimelineResponse {
  video_path: string;
  processed_at: string;
  fps: number;
  total_frames: number;
  records: TrackRecord[];
  proximity_records: ProximityRecord[];
}

// --- Court annotation of the calibration bench (#183) ---

/** Landmark id (court/referencePoints.ts) -> [x, y] pixel of the full-resolution frame. */
export type CourtPointMap = Record<string, [number, number]>;

export interface BenchCourtFrameResponse {
  frame: number; // numbered from 1, as the bench reads the clip
  points: number; // court points saved for it
  extracted: boolean; // its picture is on disk (scripts/bench.py court-frames)
}

/** Returned by GET /bench/court/clips. */
export interface BenchCourtClipResponse {
  clip_id: string;
  width: number;
  height: number;
  frames: BenchCourtFrameResponse[];
}

/** Body and answer of GET/PUT /bench/court/clips/{id}/frames/{n}/points and POST .../overlay. */
export interface CourtPoints {
  points: CourtPointMap;
}

/** too_few: under 4 points; degenerate: they do not fix the court (three or more on one line). */
export type CourtOverlayStatus = 'ok' | 'too_few' | 'degenerate';
/** exact: 4 points (the court passes through all); unclear: they disagree, too few or too close to say which. */
export type CourtCheck = 'exact' | 'agree' | 'deviating' | 'unclear';

/** Returned by POST /bench/court/clips/{id}/overlay: the court the points define. */
export interface CourtOverlayResponse {
  status: CourtOverlayStatus;
  lines: [number, number][][]; // court markings as polylines in image pixels
  residuals: Record<string, number>; // px from each point to the court drawn
  deviating: string[]; // points off where the others put them (the court is drawn without them)
  check: CourtCheck | null; // null when no court is drawn
  unchecked: string[]; // points that agree but the others place too loosely to tell (#185)
}
