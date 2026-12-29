/** From 1,800 groups of competitions to one match: competition, club and match, whatever the stage (#220, #224). */
import { describe, expect, it } from 'vitest';
import type { CompetitionResponse, SeasonMatchResponse } from '../../api/types';
import { clubsOf, levels, matchesOfClub, matchTitle } from '../matchPicker';

const group = (name: string, season: string, stage: string, federation: 'feb' | 'fbcyl' = 'feb'): CompetitionResponse =>
  ({ id: `${name}|${season}|${stage}`, federation, name, season, group: stage, games: 2 });
const ALL = [group('LIGA', '2025/2026', 'Final'), group('LIGA', '2026/2027', 'A'), group('LIGA', '2026/2027', 'B'), group('COPA', '2025/2026', 'Final'),
  group('LIGA', '2024/2025', 'A', 'fbcyl')];

const match = (code: string, home: string, away: string, points: number | null = 80): SeasonMatchResponse => ({
  competition_id: 'x', stage: 'A', code, date: null, home, away, home_club: home, away_club: away, home_points: points, away_points: points === null ? null : 70,
});

describe('the levels of the picker', () => {
  it('begin with the competitions, each once and by federation', () => {
    expect(levels(ALL, {})).toEqual({
      federations: [{ federation: 'feb', names: ['COPA', 'LIGA'] }, { federation: 'fbcyl', names: ['LIGA'] }], seasons: [], season: '',
    });
  });

  it('go to the last season on their own, and never ask for the stage', () => {
    const LIGA = { federation: 'feb', name: 'LIGA' } as const;
    expect(levels(ALL, LIGA)).toMatchObject({ seasons: ['2026/2027', '2025/2026'], season: '2026/2027' });
    expect(levels(ALL, { ...LIGA, season: '2025/2026' }).season).toBe('2025/2026');
  });

  it('do not mix two federations, and forget a season that is not of the competition', () => {
    expect(levels(ALL, { federation: 'fbcyl', name: 'LIGA', season: '2026/2027' })).toMatchObject({ seasons: ['2024/2025'], season: '2024/2025' });
  });
});

describe('the matches of a club', () => {
  const played = [match('3', 'Ávila', 'Zamora'), match('2', 'Burgos', 'Ávila'), match('1', 'Zamora', 'Burgos')];

  it('are found by the clubs there are, each once and in order', () => {
    expect(clubsOf(played)).toEqual(['Ávila', 'Burgos', 'Zamora']);
  });

  it('are those at home and away, as the server orders them', () => {
    expect(matchesOfClub(played, 'Ávila').map((one) => one.code)).toEqual(['3', '2']);
    expect(matchesOfClub(played, '')).toEqual([]);
  });

  it('are of the club whatever it was called that day', () => {
    expect(matchesOfClub([{ ...match('1', 'Básquet Menorca', 'Sur'), home_club: 'Talis Menorca' }], 'Talis Menorca')).toHaveLength(1);
  });

  it('say how they ended, if it is known', () => {
    expect(matchTitle(match('1', 'Norte', 'Sur'))).toBe('Norte 80 - 70 Sur');
    expect(matchTitle(match('1', 'Norte', 'Sur', null))).toBe('Norte - Sur');
    expect(matchTitle(match('1', 'Norte', 'Sur', 0))).toBe('Norte 0 - 70 Sur');
  });
});
