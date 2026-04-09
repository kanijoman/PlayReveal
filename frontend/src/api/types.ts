/** Type definitions matching FastAPI Pydantic schemas. */

export type GameStatus =
  | 'UPLOADED'
  | 'CALIBRATING'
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
  created_at: string;
  control_point_set: ControlPointSetResponse | null;
  team_clusters: TeamClusterResponse[];
  timeline_path: string | null;
  quality_report_path: string | null;
}

export interface ControlPointIn {
  pixel_x: number;
  pixel_y: number;
  court_x_m: number;
  court_y_m: number;
}

export interface HomographyPreviewResponse {
  bird_eye_view_base64: string;
  reprojection_error: number;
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
  thumbnail_urls: string[];
}

export interface AnalysisStatusResponse {
  status: GameStatus;
  progress_pct: number;
  errors: string[];
  quality_report: Record<string, unknown> | null;
}

export interface ExtractionStatusResponse {
  extraction_status: 'IDLE' | 'RUNNING' | 'DONE' | 'ERROR';
  extraction_progress_pct: number;
}
