import type { QueryClient } from '@tanstack/react-query';

/**
 * The analysis of a game is no more, because it was discarded or another one begins: forget what the web knew of
 * it, and ask again for what is on the screen. If its status stayed as DONE, the page of the new analysis would go
 * straight to the old report.
 */
export function forgetAnalysis(client: QueryClient, gameId: string): void {
  for (const key of ['analysis-status', 'quality-report', 'teams', 'tracks', 'proximity']) client.resetQueries({ queryKey: [key, gameId] });
  client.invalidateQueries({ queryKey: ['games', gameId] });
}
