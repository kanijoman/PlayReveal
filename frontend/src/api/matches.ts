import api from './client';
import type { CompetitionResponse, GameMatchResponse, MatchChoice, SeasonMatchResponse, Team } from './types';

// The first time that a competition is asked for, the server has to download it.
const SLOW = { timeout: 120_000 };

export async function listCompetitions(): Promise<CompetitionResponse[]> {
  const res = await api.get<CompetitionResponse[]>('/competitions', SLOW);
  return res.data;
}

/** Those of all the stages of a competition in a season, from the last one. */
export async function listMatches(asked: { federation: string; name: string; season: string }): Promise<SeasonMatchResponse[]> {
  const res = await api.get<SeasonMatchResponse[]>('/competitions/matches', { ...SLOW, params: asked });
  return res.data;
}

export async function chooseMatch(gameId: string, choice: MatchChoice): Promise<GameMatchResponse> {
  const res = await api.put<GameMatchResponse>(`/games/${gameId}/match`, choice, SLOW);
  return res.data;
}

export async function removeMatch(gameId: string): Promise<void> {
  await api.delete(`/games/${gameId}/match`);
}

/** Which team of the analysis is the home club. */
export async function sayHomeTeam(gameId: string, team: Team): Promise<GameMatchResponse> {
  const res = await api.put<GameMatchResponse>(`/games/${gameId}/match/home`, { team });
  return res.data;
}
