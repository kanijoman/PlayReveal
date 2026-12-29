import type { CompetitionResponse, MatchSummaryResponse } from '../api/types';

type Federation = CompetitionResponse['federation'];

/** What somebody has chosen in the dropdowns so far. */
export interface Picked {
  name?: string;
  season?: string;
  competitionId?: string;
}

/** What each dropdown offers and what is chosen in it ('' if nothing is). */
export interface Levels {
  federations: { federation: Federation; names: string[] }[];
  name: string;
  seasons: string[];
  season: string;
  groups: CompetitionResponse[];
  competitionId: string;
}

const unique = (values: string[]) => [...new Set(values)].sort((a, b) => a.localeCompare(b, 'es'));

/** The season is the last one unless another is chosen, and a stage that is the only one needs no choosing. */
export function levels(all: CompetitionResponse[], picked: Picked): Levels {
  const federations = (['feb', 'fbcyl'] as const)
    .map((federation) => ({ federation, names: unique(all.filter((one) => one.federation === federation).map((one) => one.name)) }))
    .filter(({ names }) => names.length > 0);
  const ofName = all.filter((one) => one.name === picked.name);
  const seasons = unique(ofName.map((one) => one.season)).reverse();
  const season = picked.season !== undefined && seasons.includes(picked.season) ? picked.season : seasons[0] ?? '';
  const groups = ofName.filter((one) => one.season === season);
  const chosen = groups.length === 1 ? groups[0] : groups.find((one) => one.id === picked.competitionId);
  return { federations, name: ofName.length ? picked.name! : '', seasons, season, groups, competitionId: chosen?.id ?? '' };
}

/** The matches of each day ('' for those whose date is not known), in the order in which they come. */
export function byDay(matches: MatchSummaryResponse[]): { day: string; matches: MatchSummaryResponse[] }[] {
  const days = new Map<string, MatchSummaryResponse[]>();
  for (const match of matches) {
    const day = match.date?.slice(0, 10) ?? '';
    days.set(day, [...(days.get(day) ?? []), match]);
  }
  return [...days].map(([day, those]) => ({ day, matches: those }));
}

/** "Norte 88 - 71 Sur", or without the points if they are not known. */
export function matchTitle({ home, away, home_points, away_points }: Pick<MatchSummaryResponse, 'home' | 'away' | 'home_points' | 'away_points'>): string {
  return home_points === null || away_points === null ? `${home} - ${away}` : `${home} ${home_points} - ${away_points} ${away}`;
}
