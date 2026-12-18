import type { GameStatus } from '../api/types';

/** Re-running "extract colours" on these games clears the finished analysis. */
export function reextractDiscardsAnalysis(status: GameStatus): boolean {
  return status === 'READY' || status === 'DONE';
}

/** A failed analysis can be started again (the API allows FAILED -> ANALYZING). */
export function canRetryAnalysis(status: GameStatus): boolean {
  return status === 'FAILED';
}
