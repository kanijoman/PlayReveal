/** From 1,800 groups of competitions to one match, by dropdowns (#220). */
import { describe, expect, it } from 'vitest';
import type { CompetitionResponse, MatchSummaryResponse } from '../../api/types';
import { byDay, levels, matchTitle } from '../matchPicker';

const group = (name: string, season: string, stage: string, federation: 'feb' | 'fbcyl' = 'feb'): CompetitionResponse =>
  ({ id: `${name}|${season}|${stage}`, federation, name, season, group: stage, games: 2 });
const ALL = [group('LIGA', '2025/2026', 'Final'), group('LIGA', '2026/2027', 'A'), group('LIGA', '2026/2027', 'B'), group('COPA', '2025/2026', 'Final'),
  group('JUNIOR', '2026/2027', 'A', 'fbcyl')];

const match = (code: string, date: string | null, points: number | null = 80): MatchSummaryResponse =>
  ({ code, date, home: 'Norte', away: 'Sur', home_points: points, away_points: points ? 70 : points });

describe('the levels of the picker', () => {
  it('begin with the names of the competitions, each once and by federation', () => {
    expect(levels(ALL, {})).toEqual({
      federations: [{ federation: 'feb', names: ['COPA', 'LIGA'] }, { federation: 'fbcyl', names: ['JUNIOR'] }],
      name: '', seasons: [], season: '', groups: [], competitionId: '',
    });
  });

  it('go to the last season on their own, and wait if there is something to choose', () => {
    const chosen = levels(ALL, { name: 'LIGA' });
    expect([chosen.seasons, chosen.season, chosen.groups.map((one) => one.group), chosen.competitionId]).toEqual(
      [['2026/2027', '2025/2026'], '2026/2027', ['A', 'B'], '']);
    expect(levels(ALL, { name: 'LIGA', competitionId: 'LIGA|2026/2027|B' }).competitionId).toBe('LIGA|2026/2027|B');
  });

  it('do not ask what has only one answer', () => {
    expect(levels(ALL, { name: 'COPA' }).competitionId).toBe('COPA|2025/2026|Final');
  });

  it('forget what does not belong to what is chosen above', () => {
    expect(levels(ALL, { name: 'COPA', season: '2026/2027', competitionId: 'LIGA|2026/2027|B' })).toMatchObject(
      { season: '2025/2026', competitionId: 'COPA|2025/2026|Final' });
  });
});

describe('the matches of a group', () => {
  it('come by day, as the server orders them', () => {
    const days = byDay([match('3', '2026-10-10T20:00:00'), match('2', '2026-10-03T20:30:00'), match('1', '2026-10-03T18:00:00'), match('0', null)]);
    expect(days.map(({ day, matches }) => [day, matches.map((one) => one.code)])).toEqual(
      [['2026-10-10', ['3']], ['2026-10-03', ['2', '1']], ['', ['0']]]);
  });

  it('say how they ended, if it is known', () => {
    expect(matchTitle(match('1', null))).toBe('Norte 80 - 70 Sur');
    expect(matchTitle(match('1', null, null))).toBe('Norte - Sur');
    expect(matchTitle(match('1', null, 0))).toBe('Norte 0 - 0 Sur');
  });
});
