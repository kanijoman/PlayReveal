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
  court_pos: CourtPos;
  confidence: number;
  track_state: string;
  detection_class: string;
  // null = speed not measured (first record of a track or after an occlusion): never read it as 0.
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
