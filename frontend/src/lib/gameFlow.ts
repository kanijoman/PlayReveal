import type { GameStatus } from '../api/types';

const NEXT_STEP: Record<GameStatus, 'teams' | 'analyze' | 'report' | null> = {
  UPLOADED: 'teams',
  TEAM_ASSIGNMENT: 'teams',
  READY: 'analyze',
  ANALYZING: 'analyze',
  DONE: 'report',
  FAILED: null,
};

/** The page where a game goes on; null if all there is to do is to retry. Calibrating is no step: the analysis does it. */
export function nextStep(status: GameStatus): 'teams' | 'analyze' | 'report' | null {
  return NEXT_STEP[status];
}

/** Marking the court by hand is offered until there is a finished analysis, whose report says if it is needed. */
export function courtCanBeMarked(status: GameStatus): boolean {
  return status !== 'ANALYZING' && status !== 'DONE';
}

/** Marking the court of a finished analysis clears it: the game goes back to READY. */
export function markingDiscardsAnalysis(status: GameStatus): boolean {
  return status === 'DONE';
}

/** Re-running "extract colours" on these games clears the finished analysis. */
export function reextractDiscardsAnalysis(status: GameStatus): boolean {
  return status === 'READY' || status === 'DONE';
}

/** A failed analysis can be started again (the API allows FAILED -> ANALYZING). */
export function canRetryAnalysis(status: GameStatus): boolean {
  return status === 'FAILED';
}
