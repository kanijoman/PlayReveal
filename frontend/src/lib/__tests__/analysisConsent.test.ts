/**
 * Symptom (review of #198): the question was decided by the status the page remembered. If the analysis finished while
 * the user was marking the court, the page still had ANALYZING, asked nothing and the analysis was lost.
 */

import { QueryClient } from '@tanstack/react-query';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { getGame } from '../../api/games';
import type { GameDetailResponse, GameStatus } from '../../api/types';
import { withConsent } from '../analysisConsent';
import { markingDiscardsAnalysis } from '../gameFlow';

vi.mock('../../api/games', () => ({ getGame: vi.fn() }));

const LOSING = { loses: markingDiscardsAnalysis, message: 'Lose it?' };
const answer = (status: GameStatus) => vi.mocked(getGame).mockResolvedValue({ id: 'g1', status } as GameDetailResponse);

/** The page remembers *remembered* as if it had just read it; the server says *now*. */
function pageThatRemembers(remembered: GameStatus, now: GameStatus): QueryClient {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: 5_000 } } });
  client.setQueryData(['games', 'g1'], { id: 'g1', status: remembered });
  answer(now);
  return client;
}

describe('withConsent', () => {
  const act = vi.fn((discard: boolean) => Promise.resolve(`done, discard=${discard}`));
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('asks about an analysis that finished without the page knowing regression', async () => {
    const confirm = vi.fn(() => false);
    const result = await withConsent(pageThatRemembers('ANALYZING', 'DONE'), 'g1', LOSING, act, confirm);
    expect(confirm).toHaveBeenCalledWith('Lose it?');
    expect(result).toBeNull();
    expect(act).not.toHaveBeenCalled();
  });

  it('tells the server that the user accepted to lose it', async () => {
    const result = await withConsent(pageThatRemembers('DONE', 'DONE'), 'g1', LOSING, act, () => true);
    expect(result).toBe('done, discard=true');
  });

  it('asks nothing when there is nothing to lose, and does not say that there is', async () => {
    const confirm = vi.fn(() => true);
    const result = await withConsent(pageThatRemembers('DONE', 'READY'), 'g1', LOSING, act, confirm);
    expect(confirm).not.toHaveBeenCalled();
    expect(result).toBe('done, discard=false');
  });

  it('does nothing if the game cannot be read', async () => {
    const client = pageThatRemembers('READY', 'READY');
    vi.mocked(getGame).mockRejectedValue(new Error('Network Error'));
    await expect(withConsent(client, 'g1', LOSING, act, () => true)).rejects.toThrow('Network Error');
    expect(act).not.toHaveBeenCalled();
  });
});
