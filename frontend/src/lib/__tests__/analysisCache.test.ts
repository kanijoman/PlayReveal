/**
 * Symptom: calibrating or extracting the colours again discards an analysis, but the web still remembered
 * that it was DONE, so the page of the new analysis went straight to the report of the old one.
 */
import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { describe, expect, it, vi } from 'vitest';
import { forgetAnalysis } from '../analysisCache';

describe('forgetAnalysis', () => {
  it('drops what is known of the analysis of that game only regression', () => {
    const client = new QueryClient();
    const kept = [['games', 'g1'], ['teams', 'g1'], ['analysis-status', 'g2'], ['tracks', 'g2', 0]];
    const dropped = [['analysis-status', 'g1'], ['quality-report', 'g1'], ['tracks', 'g1', 0], ['tracks', 'g1', 3], ['proximity', 'g1', 0]];
    for (const key of [...kept, ...dropped]) client.setQueryData(key, 'old');
    forgetAnalysis(client, 'g1');
    expect(dropped.filter((key) => client.getQueryData(key) !== undefined)).toEqual([]);
    expect(kept.map((key) => client.getQueryData(key))).toEqual(['old', 'old', 'old', 'old']);
    // The game itself changed: it is asked for again.
    expect(client.getQueryState(['games', 'g1'])?.isInvalidated).toBe(true);
  });

  it('asks again for what is on the screen: the page of an analysis that failed is that of the one that goes on', async () => {
    const client = new QueryClient();
    client.setQueryData(['analysis-status', 'g1'], 'FAILED');
    let shown: unknown;
    const page = new QueryObserver(client, { queryKey: ['analysis-status', 'g1'], queryFn: () => 'ANALYZING', staleTime: Infinity });
    const leave = page.subscribe(({ data }) => { shown = data; });
    forgetAnalysis(client, 'g1');
    await vi.waitFor(() => expect(shown).toBe('ANALYZING'));
    leave();
  });
});
