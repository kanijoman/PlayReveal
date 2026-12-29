/** Type definitions matching FastAPI Pydantic schemas. */

export type GameStatus =
  | 'UPLOADED'
  | 'ANALYZING'
  | 'DONE'
  | 'FAILED';

/** The two teams of a match: A is the one with the lighter shirt. */
export type Team = 'A' | 'B';

/** Returned by GET /games (list). */
export interface GameResponse {
  id: string;
  name: string;
  status: GameStatus;
  team_a_name: string | null;
  team_b_name: string | null;
  created_at: string;
  progress_pct: number | null;  // of the analysis going on: null when there is none
  remaining_s: number | null;
  match: CardMatchResponse | null;
}

/** What the list of games says of the official match of each. */
export interface CardMatchResponse {
  competition: string;
  season: string;
  date: string | null;
  home: CardClubResponse;
  away: CardClubResponse;
  home_points: number | null;
  away_points: number | null;
}

export interface CardClubResponse {
  name: string;
  shirt: string | null;  // #rrggbb, the first one
}

/** Returned by GET /videos: one that is already in the computer of the server. */
export interface LocalVideoResponse {
  path: string;
  name: string;
  folder: string;
  size_bytes: number;
  modified: string;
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
  team_a_name: string | null;
  team_b_name: string | null;
  created_at: string;
  control_point_set: ControlPointSetResponse | null;
  timeline_path: string | null;
  quality_report_path: string | null;
  video_filename: string | null;
  video_found: boolean;  // false if it has been moved or deleted
  match: GameMatchResponse | null;  // the official one it is of, if somebody has chosen it
}

// --- Official matches (#220) ---

/** Returned by GET /competitions: a group, or a stage, of a competition in a season. */
export interface CompetitionResponse {
  id: string;
  federation: 'feb' | 'fbcyl';
  name: string;
  season: string;
  group: string;
  games: number;
}

/** Returned by GET /competitions/matches. */
export interface SeasonMatchResponse {
  competition_id: string;
  stage: string;
  code: string;
  date: string | null;  // the local time of the match, without a zone
  home: string;  // as it was called that day
  away: string;
  home_club: string;  // as it is called now: the same in all its matches of the season
  away_club: string;
  home_points: number | null;
  away_points: number | null;
}

/** Body of PUT /games/{id}/match. */
export interface MatchChoice {
  competition_id: string;
  code: string;
}

export interface KitResponse {
  shirt: string;  // #rrggbb
  shorts: string | null;
}

export interface ClubResponse {
  name: string;
  first_kit: KitResponse | null;
  second_kit: KitResponse | null;
  players: { id: string; number: string | null; name: string }[];
}

/** The official match that a game is of. */
export interface GameMatchResponse {
  competition: CompetitionResponse;
  code: string;
  date: string | null;
  home: ClubResponse;
  away: ClubResponse;
  home_points: number | null;
  away_points: number | null;
  home_team: Team | null;  // which team of the analysis the home club is; null while it is not known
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

export interface AnalysisStatusResponse {
  status: GameStatus;
  progress_pct: number;
  current_step: string;
  elapsed_s: number | null;  // of the analysis going on: null when there is none
  remaining_s: number | null;  // an estimate: null until there is one
  errors: string[];
}

// --- Report ---

/** Returned by GET and PUT /games/{id}/teams: the two that the analysis told apart, or none. */
export interface TeamResponse {
  team: Team;
  name: string | null;  // nobody has said it yet
  shirt: string;  // #rrggbb
  shorts: string;
  picture_urls: string[];
}

/** Body of PUT /games/{id}/teams. */
export interface TeamNames {
  a: string;
  b: string;
}

/** A page of a list: `total` is of the whole list. */
export interface PageResponse<Row> {
  total: number;
  items: Row[];
}

/** Returned by GET /games/{id}/analysis/tracks. */
export interface TrackSummaryResponse {
  track_id: number;
  detection_class: string;
  team: Team | null;  // of a player; null if it is not known
  first_timestamp_ms: number;
  frame_count: number;
  avg_velocity_ms: number | null;  // m/s; null when no speed was measured, never 0
}

/** Returned by GET /games/{id}/analysis/proximity. */
export interface ProximityStretchResponse {
  track_id_a: number;
  track_id_b: number;
  start_ms: number;
  end_ms: number;
  min_distance_m: number;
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
