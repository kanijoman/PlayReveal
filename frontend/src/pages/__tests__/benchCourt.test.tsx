/** What the court annotation page shows when the server fails: rendered to text, no browser needed (#183). */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderToString } from 'react-dom/server';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { beforeEach, describe, expect, it } from 'vitest';
import type { BenchCourtClipResponse } from '../../api/types';
import BenchCourt from '../BenchCourt';

const CLIPS = ['bench-court-clips'];
const POINTS = ['bench-court-points', 'c1', 7];
const CLIP: BenchCourtClipResponse = {
  clip_id: 'c1', width: 1280, height: 720, frames: [{ frame: 7, points: 1, extracted: true }],
};

let client: QueryClient;
beforeEach(() => {
  // Without retryOnMount a query that failed is shown as failed, not as asking again.
  client = new QueryClient({ defaultOptions: { queries: { retryOnMount: false } } });
});

/** The query failed the last time it asked, whatever it already had. */
function failed(queryKey: unknown[], message: string) {
  const query = client.getQueryCache().build(client, { queryKey });
  query.setState({ ...query.state, status: 'error', fetchStatus: 'idle', error: new Error(message) });
}

function page(): string {
  const router = createMemoryRouter([{ path: '/bench/court', element: <BenchCourt /> }], { initialEntries: ['/bench/court'] });
  return renderToString(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
}

describe('the court page when the server stops answering', () => {
  it('keeps the editor and says so if the clips cannot be refreshed regression', () => {
    client.setQueryData(CLIPS, [CLIP]);
    client.setQueryData(POINTS, { c_bl: [1, 2] });
    failed(CLIPS, 'sin conexión');
    expect(page()).toContain('<canvas');
    expect(page()).toContain('sin conexión');
  });

  it('keeps the editor and says so if the points cannot be refreshed regression', () => {
    client.setQueryData(CLIPS, [CLIP]);
    client.setQueryData(POINTS, { c_bl: [1, 2] });
    failed(POINTS, 'sin conexión');
    expect(page()).toContain('<canvas');
    expect(page()).toContain('sin conexión');
  });

  it('has nothing to keep if they never loaded: only the reason', () => {
    failed(CLIPS, 'sin conexión');
    expect(page()).toContain('sin conexión');
    expect(page()).not.toContain('<canvas');
  });
});
