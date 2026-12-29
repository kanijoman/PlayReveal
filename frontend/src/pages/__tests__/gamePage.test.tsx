/** A game has a single page, whatever its analysis has got to (#225), and its video may be outside its folder (#223). */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderToString } from 'react-dom/server';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import type { GameDetailResponse, GameStatus, LocalVideoResponse } from '../../api/types';
import { ROUTES } from '../../routes';
import { TRANSLATIONS } from '../../i18n/translations';
import VideoPicker from '../../components/VideoPicker';

const t = TRANSLATIONS.es;
const game = (status: GameStatus, more: Partial<GameDetailResponse> = {}): GameDetailResponse => ({
  id: 'g1', name: 'Coruña - Valencia', status, team_a_name: null, team_b_name: null, created_at: '2026-12-23T10:00:00Z', timeline_path: null,
  quality_report_path: null, video_filename: 'match.mp4', video_found: true, match: null, control_point_set: null, ...more,
});

function at(path: string, data: GameDetailResponse): { html: string; path: string } {
  const client = new QueryClient();
  client.setQueryData(['games', 'g1'], data);
  client.setQueryData(['analysis-status', 'g1'], { status: data.status, progress_pct: 10, current_step: 'detecting', elapsed_s: 5, remaining_s: null, errors: [] });
  const router = createMemoryRouter(ROUTES, { initialEntries: [path] });
  const html = renderToString(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return { html: html.replace(/<!-- -->/g, ''), path: router.state.location.pathname };
}

describe('the page of a game', () => {
  it('shows the progress while it is analysed, and the report when it is done', () => {
    expect(at('/games/g1', game('ANALYZING')).html).toContain(t.analysisSteps.detecting);
    const done = at('/games/g1', game('DONE')).html;
    expect(done).toContain('src="/api/games/g1/video"');
    expect(done).not.toContain(t.analysisSteps.detecting);
  });

  it.each(['analyze', 'report'])('is where the old address /%s goes', async (old) => {
    const router = createMemoryRouter(ROUTES, { initialEntries: [`/games/g1/${old}`] });
    await new Promise<void>((done) => {
      const settled = () => router.state.navigation.state === 'idle' && router.state.location.pathname === '/games/g1';
      if (settled()) done();
      else router.subscribe(() => settled() && done());
    });
    expect(router.state.location.pathname).toBe('/games/g1');
  });

  it('says which match it is and how it ended', () => {
    const club = (name: string) => ({ name, first_kit: null, second_kit: null, players: [] });
    const { html } = at('/games/g1', game('UPLOADED', { match: {
      competition: { id: 'x', federation: 'feb', name: 'LIGA UNO', season: '2026/2027', group: 'A', games: 2 },
      code: '100', date: null, home: club('Norte'), away: club('Sur'), home_points: 88, away_points: 71, home_team: null,
    } }));
    for (const text of ['Norte', 'Sur', '88', '71', 'LIGA UNO · 2026/2027 · A']) expect(html).toContain(text);
  });

  it('says that the video has been moved, instead of a player that fails', () => {
    const { html } = at('/games/g1', game('DONE', { video_found: false }));
    expect(html).toContain(`${t.videoMoved} match.mp4`);
    expect(html).not.toContain('<video');
  });
});

describe('choosing the video', () => {
  const VIDEO: LocalVideoResponse = {
    path: 'C:\\Descargas\\Coruña.mp4', name: 'Coruña.mp4', folder: 'Descargas', size_bytes: 10_840_110_423, modified: '2026-12-23T11:29:00Z',
  };
  function picker(videos: LocalVideoResponse[] | Error): string {
    const client = new QueryClient();
    if (videos instanceof Error) client.getQueryCache().build(client, { queryKey: ['videos'], retry: false }).setState({ status: 'error', error: videos });
    else client.setQueryData(['videos'], videos);
    return renderToString(<QueryClientProvider client={client}><VideoPicker onPick={() => undefined} /></QueryClientProvider>).replace(/<!-- -->/g, '');
  }

  it('begins with those of the computer, which are not copied', () => {
    const html = picker([VIDEO]);
    for (const text of ['Coruña.mp4', 'Descargas', '10,1 GB', t.videoNotCopied]) expect(html).toContain(text);
  });

  it('can always be uploaded', () => {
    for (const videos of [[VIDEO], [], new Error('old server')]) expect(picker(videos)).toContain(t.videoFromUpload);
    expect(picker([])).toContain(t.noLocalVideos);
  });
});

it.each(['analyze', 'report'])('going back from the old address of %s leaves the game', async (old) => {
  const router = createMemoryRouter(ROUTES, { initialEntries: ['/', `/games/g1/${old}`] });  // from a bookmark
  await vi.waitFor(() => expect(router.state.location.pathname).toBe('/games/g1'));
  await router.navigate(-1);
  await vi.waitFor(() => expect(router.state.location.pathname).toBe('/'));
  router.dispose();
});
