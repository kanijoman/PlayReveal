/** The home says at a glance which match each game is, how it ended and how far its analysis has got (#225). */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderToString } from 'react-dom/server';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import type { GameResponse } from '../../api/types';
import Layout from '../../components/Layout';
import { TRANSLATIONS } from '../../i18n/translations';
import Dashboard from '../Dashboard';

const t = TRANSLATIONS.es;
const GAME: GameResponse = {
  id: 'g1', name: 'Mi partido', status: 'DONE', team_a_name: null, team_b_name: null, created_at: '2026-12-23T10:00:00Z',
  progress_pct: null, remaining_s: null, match: null,
};
const MATCH = {
  competition: 'LIGA UNO', season: '2026/2027', date: '2026-10-03T18:30:00', home_points: 62, away_points: 60,
  home: { name: 'Norte', shirt: '#aa0000' }, away: { name: 'Sur', shirt: null },
};

function home(games: GameResponse[]): string {
  const client = new QueryClient();
  client.setQueryData(['games'], games);
  const router = createMemoryRouter([{ element: <Layout />, children: [{ path: '/', element: <Dashboard /> }] }]);
  return renderToString(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>).replace(/<!-- -->/g, '');
}

describe('the home', () => {
  it('tells a game by its match', () => {
    const html = home([{ ...GAME, match: MATCH }]);
    for (const text of ['Norte', 'Sur', '62', '60', 'LIGA UNO', '#aa0000', t.statusDone, 'href="/games/g1"']) expect(html).toContain(text);
  });

  it('tells one without a match by its name', () => {
    expect(home([GAME])).toContain('Mi partido');
  });

  it('says how far an analysis has got and how long it has left', () => {
    const html = home([{ ...GAME, status: 'ANALYZING', progress_pct: 41.6, remaining_s: 1449.7 }]);
    for (const text of ['42%', '24:10', 'role="progressbar"']) expect(html).toContain(text);
    expect(home([GAME])).not.toContain('role="progressbar"');
  });

  it('says how to begin when there is nothing', () => {
    const html = home([]);
    expect(html).toContain(t.noGames);
    expect(html).toContain('href="/new"');
  });

  it('keeps the tool of the bench out of the menu, but at hand', () => {
    const html = home([]);
    expect(html.slice(0, html.indexOf('</header>'))).not.toContain('/bench/court');
    expect(html).toContain('/bench/court');
  });
});
