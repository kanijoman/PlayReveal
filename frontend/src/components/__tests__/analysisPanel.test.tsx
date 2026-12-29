/** Analysing a whole match takes most of an hour: how long it has left is seen, and one that was interrupted goes on (#17). */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { renderToString } from 'react-dom/server';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import type { AnalysisStatusResponse, GameStatus } from '../../api/types';
import { TRANSLATIONS } from '../../i18n/translations';
import AnalysisPanel from '../AnalysisPanel';

const t = TRANSLATIONS.es;

/** The panel of the analysis of a game with that status, as text. */
function page(status: Partial<AnalysisStatusResponse> & { status: GameStatus }): string {
  const client = new QueryClient();
  client.setQueryData(['analysis-status', 'g1'], {
    progress_pct: 0, current_step: '', elapsed_s: null, remaining_s: null, errors: [], ...status,
  });
  const router = createMemoryRouter([{ path: '/', element: <AnalysisPanel gameId="g1" status={status.status} /> }]);
  const html = renderToString(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return html.replace(/<!-- -->/g, '');
}

describe('the panel of an analysis', () => {
  it('says how far it has got, how long it has been going and how long it has left', () => {
    const html = page({ status: 'ANALYZING', progress_pct: 41.6, current_step: 'detecting', elapsed_s: 754.2, remaining_s: 1449.7 });
    for (const text of ['42%', t.analysisSteps.detecting, `${t.elapsed} 12:34`, `${t.remaining} 24:10`]) expect(html).toContain(text);
    expect(html).not.toContain(t.retryAnalysis);
  });

  it('says only what is known: at the beginning there is no telling how long it has left', () => {
    const html = page({ status: 'ANALYZING', current_step: 'starting', elapsed_s: 3 });
    expect(html).toContain(`${t.elapsed} 0:03`);
    expect(html).not.toContain(t.remaining);
    expect(page({ status: 'ANALYZING' })).not.toContain(t.elapsed);
  });

  it('of one that waits for another says so, and not how long it has been going', () => {
    const html = page({ status: 'ANALYZING', current_step: 'queued', elapsed_s: 40 });
    expect(html).toContain(t.analysisSteps.queued);
    expect(html).not.toContain(t.elapsed);
  });

  it('of one that failed says why, and it can go on from there', () => {
    const html = page({ status: 'FAILED', errors: ['CUDA out of memory'] });
    for (const text of [t.analysisFailed, 'CUDA out of memory', t.retryAnalysis, t.retryHint]) expect(html).toContain(text);
  });

  it('offers to start one only of a game just uploaded, and only then', () => {
    expect(page({ status: 'UPLOADED' })).toContain(t.startAnalysis);
    for (const status of ['ANALYZING', 'FAILED'] as const) expect(page({ status })).not.toContain(t.startAnalysis);
  });
});
