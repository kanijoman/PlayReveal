import api from './client';
import type { BenchCourtClipResponse, CourtOverlayResponse, CourtPointMap, CourtPoints } from './types';

// --- Court annotation of the calibration bench (#183) ---

function frameUrl(clipId: string, frame: number): string {
  return `/bench/court/clips/${encodeURIComponent(clipId)}/frames/${frame}`;
}

export async function listBenchCourtClips(): Promise<BenchCourtClipResponse[]> {
  const res = await api.get<BenchCourtClipResponse[]>('/bench/court/clips');
  return res.data;
}

export function benchCourtImageUrl(clipId: string, frame: number): string {
  return `/api${frameUrl(clipId, frame)}/image`;
}

export async function getBenchCourtPoints(clipId: string, frame: number): Promise<CourtPointMap> {
  const res = await api.get<CourtPoints>(`${frameUrl(clipId, frame)}/points`);
  return res.data.points;
}

export async function saveBenchCourtPoints(clipId: string, frame: number, points: CourtPointMap): Promise<CourtPointMap> {
  const res = await api.put<CourtPoints>(`${frameUrl(clipId, frame)}/points`, { points });
  return res.data.points;
}

export async function fetchCourtOverlay(clipId: string, points: CourtPointMap): Promise<CourtOverlayResponse> {
  const res = await api.post<CourtOverlayResponse>(`/bench/court/clips/${encodeURIComponent(clipId)}/overlay`, { points });
  return res.data;
}
