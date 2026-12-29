/**
 * Symptom (#118): the report downloaded the whole timeline, 120 MB for ten minutes of video, and drew a row for every
 * pair of people in every frame, about 15,000 a minute: the tab froze.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderToString } from 'react-dom/server';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import api from '../../api/client';
import { getProximityPage, getTrackPage } from '../../api/games';
import type { ProximityStretchResponse, Team, TeamResponse, TrackSummaryResponse } from '../../api/types';
import { TRANSLATIONS } from '../../i18n/translations';
import GameDetail from '../GameDetail';

const t = TRANSLATIONS.es;

const track = (id: number, speed: number | null = 1.5, team: Team | null = null): TrackSummaryResponse => ({
  track_id: id, detection_class: 'PLAYER', team, first_timestamp_ms: 40 * id, frame_count: 10, avg_velocity_ms: speed,
});
const close = (id: number): ProximityStretchResponse => ({
  track_id_a: id, track_id_b: id + 1, start_ms: 1000 * id, end_ms: 1000 * id + 480, min_distance_m: 1.234,
});
const fifty = <Row,>(row: (id: number) => Row): Row[] => Array.from({ length: 50 }, (_, id) => row(id));

/** The report of a game with those pages of its two lists, or the errors that came instead, as text. */
function report(lists: Record<string, unknown>, analysed = true, teams?: TeamResponse[]): string {
  const client = new QueryClient({ defaultOptions: { queries: { retryOnMount: false } } });
  client.setQueryData(['games', 'g1'], { id: 'g1', name: 'Coruña', status: 'DONE', timeline_path: analysed ? 'timeline.json' : null, match: null });
  if (teams) client.setQueryData(['teams', 'g1'], teams);
  for (const [name, page] of Object.entries(lists)) {
    const query = client.getQueryCache().build(client, { queryKey: [name, 'g1', 0] });
    if (page instanceof Error) query.setState({ status: 'error', error: page });
    else query.setData(page);
  }
  const router = createMemoryRouter([{ path: '/games/:id', element: <GameDetail /> }], { initialEntries: ['/games/g1'] });
  return renderToString(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
}

const rows = (html: string) => html.split('<tbody>').slice(1).map((table) => table.split('</tbody>')[0].split('<tr').length - 1);

describe('the lists of the report', () => {
  afterEach(() => { vi.restoreAllMocks(); });

  it('are asked for a page at a time', async () => {
    const get = vi.spyOn(api, 'get').mockResolvedValue({ data: { total: 160, items: [] } });
    expect(await getTrackPage('g1', 0)).toEqual({ page: 0, total: 160, items: [] });
    expect(await getProximityPage('g1', 3)).toEqual({ page: 3, total: 160, items: [] });
    expect(get.mock.calls).toEqual([
      ['/games/g1/analysis/tracks', { params: { offset: 0, limit: 50 } }],
      ['/games/g1/analysis/proximity', { params: { offset: 150, limit: 50 } }],
    ]);
  });

  it('have one page of rows each, however long they are', () => {
    const html = report({
      tracks: { page: 0, total: 1234, items: fifty(track) }, proximity: { page: 0, total: 98765, items: fifty(close) },
    });
    expect(rows(html)).toEqual([50, 50]);
    expect(html).toContain(`1–50 ${t.rowsOf} 1234`);
    expect(html).toContain(`1–50 ${t.rowsOf} 98765`);
  });

  it('say who was seen, and a dash for a speed that was never measured (#144)', () => {
    const html = report({ tracks: { page: 0, total: 3, items: [track(1), track(2, null), track(3, 0)] } });
    const cells = html.split('<tbody>')[1].split('</tbody>')[0].split('<tr').slice(1).map((row) => row.replace(/<[^>]*>/g, '|'));
    expect(cells.map((row) => row.split('|').filter(Boolean).slice(-1)[0])).toEqual(['1.50', '—', '0.00']);
  });

  it('say from when to when two people were close and the closest they got', () => {
    const html = report({ tracks: { page: 0, total: 1, items: [track(1)] }, proximity: { page: 0, total: 1, items: [close(7)] } });
    for (const text of ['7.00', '7.48', '7 ↔ 8', '1.23']) expect(html).toContain(text);
  });

  it('say so when there is nothing to list', () => {
    expect(report({ proximity: { page: 0, total: 0, items: [] } })).toContain(t.noProximity);
    const none = report({}, false);
    expect(none).toContain(t.noTimeline);
    expect(none).not.toContain(t.trackBrowser);
  });

  it('can be asked for again when a page does not come', () => {
    const html = report({ tracks: new Error('Network Error'), proximity: { page: 0, total: 1, items: [close(7)] } });
    const [people, pairs] = html.split(t.trackBrowser)[1].split(t.proximityEvents);
    expect(people).toMatch(new RegExp(`Network Error.*<button[^>]*>${t.retry}</button>`));
    expect(pairs).not.toContain(t.retry);
  });
});

describe('the teams of the report (#219)', () => {
  const teams: TeamResponse[] = [
    { team: 'A', name: 'Zamora', shirt: '#f0f0f0', shorts: '#101010', picture_urls: ['/media/g1/teams/A-1.jpg?v=1'] },
    { team: 'B', name: null, shirt: '#c02020', shorts: '#c02020', picture_urls: [] },
  ];

  it('are shown with their pictures and what they wear, and may be named', () => {
    const html = report({}, true, teams);
    for (const text of [t.teamsTitle, 'value="Zamora"', '/media/g1/teams/A-1.jpg?v=1', '#f0f0f0', '#c02020', t.saveNames]) expect(html).toContain(text);
  });

  it('say whose each track is, by the name of the team if it has one', () => {
    const html = report({ tracks: { page: 0, total: 3, items: [track(1, 1, 'A'), track(2, 1, 'B'), track(3, 1)] } }, true, teams);
    const cells = html.split('<tbody>')[1].split('</tbody>')[0].split('<tr').slice(1).map((row) => row.replace(/<[^>]*>/g, '|').split('|').filter(Boolean));
    expect(cells.map((row) => row.slice(-4)[0])).toEqual(['Zamora', t.teamB, '—']);
  });

  it('are said not to be known when they could not be told apart', () => {
    const html = report({}, true, []);
    expect(html).toContain(t.teamsNotFound);
    expect(html).not.toContain(t.saveNames);
  });
});
