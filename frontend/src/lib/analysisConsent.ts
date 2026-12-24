import type { QueryClient } from '@tanstack/react-query';
import { getGame } from '../api/games';
import type { GameStatus } from '../api/types';

/** When an action throws away the finished analysis of a game, and how to ask the user about it. */
interface Loss {
  loses: (status: GameStatus) => boolean;
  message: string;
}

/** An action on a game that is told whether the user accepted to lose its finished analysis, and tells the server. */
export type Discarding<T> = (discardAnalysis: boolean) => Promise<T>;

/**
 * Act on a game, with the user's word first if that loses its finished analysis; null if the user declines. The game
 * is read again: a page left open while the analysis ran does not know that it has finished. It could still finish
 * after this, so the server refuses to lose an analysis if it is not told that the user accepted.
 */
export async function withConsent<T>(
  client: QueryClient,
  gameId: string,
  { loses, message }: Loss,
  act: Discarding<T>,
  confirm: (message: string) => boolean = (m) => window.confirm(m),
): Promise<T | null> {
  const game = await client.fetchQuery({ queryKey: ['games', gameId], queryFn: () => getGame(gameId), staleTime: 0 });
  const discards = loses(game.status);
  return discards && !confirm(message) ? null : act(discards);
}
