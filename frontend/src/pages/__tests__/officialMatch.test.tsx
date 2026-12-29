/** The official match of a game: it is never needed, and with it nobody writes the names of the clubs (#220). */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import type { ReactElement } from 'react';
import { renderToString } from 'react-dom/server';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import type { GameMatchResponse, TeamResponse } from '../../api/types';
import MatchPicker from '../../components/MatchPicker';
import MatchSection from '../../components/MatchSection';
import TeamsSection from '../../components/TeamsSection';
import { TRANSLATIONS } from '../../i18n/translations';
import NewGame from '../NewGame';

const t = TRANSLATIONS.es;

const club = (name: string, shirt: string | null) => ({
  name, first_kit: shirt ? { shirt, shorts: null } : null, second_kit: null,
  players: [{ id: '1', number: '00', name: `Base de ${name}` }, { id: '2', number: null, name: 'Sin número' }],
});
const MATCH: GameMatchResponse = {
  competition: { id: 'x', federation: 'feb', name: 'LIGA UNO', season: '2026/2027', group: 'A', games: 2 },
  code: '100', date: '2026-10-03T18:30:00', home: club('Norte', '#aa0000'), away: club('Sur', null), home_points: 88, away_points: 71, home_team: 'B',
};
const team = (which: 'A' | 'B', name: string | null): TeamResponse => ({ team: which, name, shirt: '#ffffff', shorts: '#ffffff', picture_urls: [] });

function html(element: ReactElement, data: [unknown[], unknown][] = [], client = new QueryClient()): string {
  for (const [key, value] of data) client.setQueryData(key, value);
  return renderToString(<QueryClientProvider client={client}><MemoryRouter>{element}</MemoryRouter></QueryClientProvider>).replace(/<!-- -->/g, '');
}

describe('uploading a video', () => {
  it('offers to choose the match, and says that it is optional', () => {
    const page = html(<NewGame />, [[['competitions'], [MATCH.competition]]]);
    for (const text of [t.matchTitle, t.matchOptional, t.pickCompetition, 'LIGA UNO']) expect(page).toContain(text);
  });
});

describe('the picker', () => {
  it('waits for the lists', () => {
    expect(html(<MatchPicker onPick={() => undefined} />)).toContain(t.loadingCompetitions);
  });

  // The archive is published every day: a page left open never saw the new matches
  it('asks for the lists again when they are old', () => {
    const client = new QueryClient();
    client.setQueryData(['competitions'], [MATCH.competition]);
    html(<MatchPicker onPick={() => undefined} />, [], client);
    const query = client.getQueryCache().find({ queryKey: ['competitions'] })!;
    const { staleTime } = query.options as { staleTime: number };
    expect(query.isStaleByTime(staleTime)).toBe(false);
    query.setState({ dataUpdatedAt: Date.now() - 24 * 3600 * 1000 });
    expect(query.isStaleByTime(staleTime)).toBe(true);
  });

  it('keeps the lists there are when they cannot be asked for again', () => {
    const client = new QueryClient();
    client.setQueryData(['competitions'], [MATCH.competition]);
    client.getQueryCache().find({ queryKey: ['competitions'] })!.setState({ status: 'error', error: new Error('no network') });
    expect(html(<MatchPicker onPick={() => undefined} />, [], client)).toContain('LIGA UNO');
  });
});

describe('the match of a game', () => {
  it('is told with its clubs, kits and players', () => {
    const section = html(<MatchSection gameId="g1" match={MATCH} />);
    for (const text of ['Norte 88 - 71 Sur', 'LIGA UNO', '2026/2027', '#aa0000', 'Base de Sur', '00', t.changeMatch, t.removeMatch]) expect(section).toContain(text);
  });

  it('can be chosen later', () => {
    const section = html(<MatchSection gameId="g1" match={null} />);
    expect(section).toContain(t.chooseMatch);
    expect(section).not.toContain(t.removeMatch);
  });

  it('says that it could not be saved with the video, until there is one', () => {
    const section = (match: GameMatchResponse | null) => html(<MatchSection gameId="g1" match={match} notSaved="no network" />);
    expect(section(null)).toContain(`${t.matchNotSaved} no network`);
    expect(section(MATCH)).not.toContain(t.matchNotSaved);
  });

  it.each([['es', /analiza/], ['en', /analys/]] as const)('does not say that the video is being analysed, which may not be (%s)', (lang, word) => {
    expect(TRANSLATIONS[lang].matchNotSaved).not.toMatch(word);
  });
});

describe('the teams of the report', () => {
  const page = (match: GameMatchResponse | null, a: string | null, b: string | null) =>
    html(<TeamsSection gameId="g1" match={match} />, [[['teams', 'g1'], [team('A', a), team('B', b)]]]);

  it('have the names of the match, which can be swapped and are not written', () => {
    const section = page(MATCH, 'Sur', 'Norte');
    for (const text of ['Sur', 'Norte', t.swapTeams]) expect(section).toContain(text);
    expect(section).not.toContain('<input');
  });

  it('ask which one is the home club when it is not known', () => {
    const section = page({ ...MATCH, home_team: null }, null, null);
    expect(section.split(`${t.thisTeamIs} Norte`)).toHaveLength(3);  // a button in each
    expect(section).not.toContain(t.swapTeams);
  });

  it('are named by hand without a match', () => {
    const section = page(null, 'Amigos', null);
    expect(section).toContain('<input');
    expect(section).toContain(t.saveNames);
  });
});
