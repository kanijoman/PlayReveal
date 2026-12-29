// @vitest-environment jsdom
/** What happens when somebody clicks or an answer changes, in a page that is alive (review of #226). */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as games from '../../api/games';
import type { AnalysisStatusResponse, SeasonMatchResponse } from '../../api/types';
import { LangProvider, useLang } from '../../i18n';
import AnalysisPanel from '../AnalysisPanel';
import FramePicker from '../FramePicker';
import MatchPicker from '../MatchPicker';
import VideoPicker from '../VideoPicker';

let root: Root;
let place: HTMLElement;
let client: QueryClient;

beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const kept = new Map<string, string>();  // some versions of Node have a localStorage of their own, which hides that of the page
  vi.stubGlobal('localStorage', { getItem: (key: string) => kept.get(key) ?? null, setItem: (key: string, value: string) => kept.set(key, value) });
  client = new QueryClient({ defaultOptions: { queries: { staleTime: 5000, retry: false } } });
  place = document.body.appendChild(document.createElement('div'));
  root = createRoot(place);
});
afterEach(async () => {
  await act(async () => root.unmount());
  client.clear();
  place.remove();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const show = (page: ReactNode) => act(async () => root.render(<QueryClientProvider client={client}>{page}</QueryClientProvider>));
const pass = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const button = (text: string) => [...place.querySelectorAll('button')].find((one) => one.textContent?.includes(text))!;
const press = (text: string) => act(async () => button(text).click());
async function choose(at: number, value: string) {
  const select = place.querySelectorAll('select')[at];
  await act(async () => { select.value = value; select.dispatchEvent(new Event('change', { bubbles: true })); });
}

it('the tab of the videos that is already open does not forget the video chosen', async () => {
  client.setQueryData(['videos'], [{ path: 'C:\\a.mp4', name: 'a.mp4', folder: 'Vídeos', size_bytes: 1, modified: '2026-12-23T11:29:00Z' }]);
  const onPick = vi.fn();
  await show(<VideoPicker onPick={onPick} />);
  await press('a.mp4');
  await press('En este ordenador');
  expect(onPick).toHaveBeenLastCalledWith({ path: 'C:\\a.mp4' });
  await press('Subir un archivo');
  expect(onPick).toHaveBeenLastCalledWith(null);
});

it('the match chosen is still marked when the list comes again with another score', async () => {
  const match: SeasonMatchResponse = {
    competition_id: 'x', stage: 'A', code: '1', date: null, home: 'Norte', away: 'Sur', home_club: 'Norte', away_club: 'Sur', home_points: null, away_points: null,
  };
  client.setQueryData(['competitions'], [{ id: 'x', federation: 'feb', name: 'LIGA', season: '2026/2027', group: 'A', games: 1 }]);
  client.setQueryData(['matches', 'feb', 'LIGA', '2026/2027'], [match]);
  await show(<MatchPicker onPick={() => undefined} />);
  await choose(0, 'feb|LIGA');
  await choose(2, 'Norte');
  await press('Norte - Sur');
  await act(async () => { client.setQueryData(['matches', 'feb', 'LIGA', '2026/2027'], [{ ...match, home_points: 80, away_points: 70 }]); });
  await pass(50);
  expect(button('Norte 80 - 70 Sur').getAttribute('aria-pressed')).toBe('true');
});

describe('a game that is being analysed', () => {
  const status = (its: AnalysisStatusResponse['status'], pct: number): AnalysisStatusResponse =>
    ({ status: its, progress_pct: pct, current_step: 'detecting', elapsed_s: null, remaining_s: null, errors: [] });

  it('is asked about even if the last that was known is that it failed', async () => {
    client.setQueryData(['analysis-status', 'g1'], status('FAILED', 10));
    vi.spyOn(games, 'getAnalysisStatus').mockResolvedValue(status('ANALYZING', 42));
    await show(<AnalysisPanel gameId="g1" status="ANALYZING" />);
    await pass(2500);
    expect(place.textContent).toContain('42%');
  });

  it('has its page asked for again until it says that it ended', async () => {
    vi.spyOn(games, 'getAnalysisStatus').mockImplementation(async () => status('DONE', 100));
    const again = vi.spyOn(client, 'invalidateQueries');
    await show(<AnalysisPanel gameId="g1" status="ANALYZING" />);
    await pass(2500);
    await pass(2500);
    expect(again.mock.calls.length).toBeGreaterThan(1);
  });
});

it('the page says the language it is in, also the one remembered', async () => {
  localStorage.setItem('playreveal_lang', 'en');
  function Spanish() { const { setLang } = useLang(); return <button onClick={() => setLang('es')}>es</button>; }
  await show(<LangProvider><Spanish /></LangProvider>);
  expect(document.documentElement.lang).toBe('en');
  await press('es');
  expect(document.documentElement.lang).toBe('es');
});

it('the texts over a frame are read in both themes', async () => {
  const frames = [{ second: 1, thumbnail_base64: '' }, { second: 2, thumbnail_base64: '' }];
  await show(<FramePicker frames={frames} selectedSecond={1} onSelect={() => undefined} hint="" />);
  const [chosen, other] = place.querySelectorAll('button');
  expect(chosen.querySelector('svg')!.getAttribute('class')).toContain('text-accent-ink');
  expect(other.querySelector('span')!.className).not.toContain('bg-black');  // the ink follows the theme, and black does not
});
