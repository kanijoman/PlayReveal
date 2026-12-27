import api from './client';
import { type LoadedPage, ROWS_PER_PAGE } from '../lib/pages';
import type { UploadProgress } from '../lib/uploadProgress';
import type {
  GameResponse,
  GameDetailResponse,
  TeamScope,
  ControlPointIn,
  HomographyPreviewResponse,
  CandidateFrameResponse,
  CalibrationProfileResponse,
  TeamClustersResponse,
  AnalysisStatusResponse,
  ExtractionStatusResponse,
  PageResponse,
  ProximityStretchResponse,
  TeamLabel,
  TrackSummaryResponse,
} from './types';

// --- Games ---

export async function listGames(): Promise<GameResponse[]> {
  const res = await api.get<GameResponse[]>('/games');
  return res.data;
}

export async function getGame(id: string): Promise<GameDetailResponse> {
  const res = await api.get<GameDetailResponse>(`/games/${id}`);
  return res.data;
}

export async function createGame(
  file: File,
  name: string,
  analyzedTeam: TeamScope,
  teamAName?: string,
  teamBName?: string,
  onProgress?: (p: UploadProgress) => void,
): Promise<GameResponse> {
  const form = new FormData();
  form.append('video', file);
  form.append('name', name);
  form.append('analyzed_team', analyzedTeam);
  if (teamAName) form.append('team_a_name', teamAName);
  if (teamBName) form.append('team_b_name', teamBName);
  const res = await api.post<GameResponse>('/games', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    // A whole match takes minutes to upload: no 30 s timeout, and the progress is shown.
    timeout: 0,
    onUploadProgress: (e) => onProgress?.({ loaded: e.loaded, total: e.total ?? 0 }),
  });
  return res.data;
}

export async function deleteGame(id: string): Promise<void> {
  await api.delete(`/games/${id}`);
}

// --- Calibration ---

export function calibrationFrameUrl(id: string, second?: number): string {
  const q = second !== undefined ? `?second=${second}` : '';
  return `/api/games/${id}/calibration/frame${q}`;
}

export async function listCandidateFrames(id: string): Promise<CandidateFrameResponse[]> {
  const res = await api.get<CandidateFrameResponse[]>(`/games/${id}/calibration/frames`);
  return res.data;
}

/** The server refuses to lose the finished analysis of a game if the request does not say that the user knows it. */
const knowing = (discardAnalysis: boolean) => ({ params: { discard_analysis: discardAnalysis } });

export async function submitControlPoints(
  id: string,
  points: ControlPointIn[],
  discardAnalysis: boolean,
): Promise<HomographyPreviewResponse> {
  const res = await api.post<HomographyPreviewResponse>(
    `/games/${id}/calibration/control-points`,
    { points },
    knowing(discardAnalysis),
  );
  return res.data;
}

export async function deleteCalibration(id: string): Promise<void> {
  await api.delete(`/games/${id}/calibration`);
}

export async function applyCalibrationProfile(
  gameId: string,
  profileId: number,
  discardAnalysis: boolean,
): Promise<HomographyPreviewResponse> {
  const res = await api.post<HomographyPreviewResponse>(
    `/games/${gameId}/calibration/apply-profile/${profileId}`,
    null,
    knowing(discardAnalysis),
  );
  return res.data;
}

// --- Calibration profiles ---

export async function listCalibrationProfiles(): Promise<CalibrationProfileResponse[]> {
  const res = await api.get<CalibrationProfileResponse[]>('/calibration-profiles');
  return res.data;
}

export async function saveCalibrationProfile(
  name: string,
  gameId: string,
): Promise<CalibrationProfileResponse> {
  const res = await api.post<CalibrationProfileResponse>('/calibration-profiles', {
    name,
    game_id: gameId,
  });
  return res.data;
}

export async function deleteCalibrationProfile(profileId: number): Promise<void> {
  await api.delete(`/calibration-profiles/${profileId}`);
}

// --- Teams ---

export async function extractTeams(id: string, discardAnalysis: boolean): Promise<void> {
  await api.post(`/games/${id}/teams/extract`, null, knowing(discardAnalysis));
}

export async function cancelExtraction(id: string): Promise<void> {
  await api.post(`/games/${id}/teams/extract-cancel`);
}

export async function getExtractionStatus(id: string): Promise<ExtractionStatusResponse> {
  const res = await api.get<ExtractionStatusResponse>(`/games/${id}/teams/extract-status`);
  return res.data;
}

export async function getTeams(id: string): Promise<TeamClustersResponse> {
  const res = await api.get<TeamClustersResponse>(`/games/${id}/teams`);
  return res.data;
}

export async function assignTeams(
  id: string,
  extractionRunId: string | null,
  assignments: { cluster_index: number; label: TeamLabel }[],
): Promise<void> {
  await api.post(`/games/${id}/teams/assign`, {
    extraction_run_id: extractionRunId,
    assignments,
  });
}

// --- Analysis ---

export async function startAnalysis(id: string): Promise<void> {
  await api.post(`/games/${id}/analysis/start`);
}

export async function getAnalysisStatus(id: string): Promise<AnalysisStatusResponse> {
  const res = await api.get<AnalysisStatusResponse>(`/games/${id}/analysis/status`);
  return res.data;
}

export async function getQualityReport(id: string): Promise<Record<string, unknown>> {
  const res = await api.get<Record<string, unknown>>(`/games/${id}/analysis/quality-report`);
  return res.data;
}

async function getPage<Row>(id: string, list: string, page: number): Promise<LoadedPage<Row>> {
  const params = { offset: page * ROWS_PER_PAGE, limit: ROWS_PER_PAGE };
  const res = await api.get<PageResponse<Row>>(`/games/${id}/analysis/${list}`, { params });
  return { page, ...res.data };
}

export const getTrackPage = (id: string, page: number) => getPage<TrackSummaryResponse>(id, 'tracks', page);

export const getProximityPage = (id: string, page: number) => getPage<ProximityStretchResponse>(id, 'proximity', page);
