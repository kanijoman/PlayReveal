import type { CompetitionResponse, SeasonMatchResponse } from '../api/types';

type Federation = CompetitionResponse['federation'];

/** The competition that somebody has chosen; the season is the last one unless another is said. */
export interface Picked {
  federation?: Federation;
  name?: string;
  season?: string;
}

/** What the first dropdowns offer, and the season chosen ('' if there is no competition). */
export interface Levels {
  federations: { federation: Federation; names: string[] }[];
  seasons: string[];
  season: string;
}

const unique = (values: string[]) => [...new Set(values)].sort((a, b) => a.localeCompare(b, 'es'));

export function levels(all: CompetitionResponse[], picked: Picked): Levels {
  const federations = (['feb', 'fbcyl'] as const)
    .map((federation) => ({ federation, names: unique(all.filter((one) => one.federation === federation).map((one) => one.name)) }))
    .filter(({ names }) => names.length > 0);
  const seasons = unique(all.filter((one) => one.federation === picked.federation && one.name === picked.name).map((one) => one.season)).reverse();
  return { federations, seasons, season: seasons.find((one) => one === picked.season) ?? seasons[0] ?? '' };
}

export function clubsOf(matches: SeasonMatchResponse[]): string[] {
  return unique(matches.flatMap((match) => [match.home_club, match.away_club]));
}

export function matchesOfClub(matches: SeasonMatchResponse[], club: string): SeasonMatchResponse[] {
  return matches.filter((match) => match.home_club === club || match.away_club === club);
}

/** "Norte 88 - 71 Sur", or without the points if they are not known. */
export function matchTitle({ home, away, home_points, away_points }: Pick<SeasonMatchResponse, 'home' | 'away' | 'home_points' | 'away_points'>): string {
  return home_points === null || away_points === null ? `${home} - ${away}` : `${home} ${home_points} - ${away_points} ${away}`;
}
