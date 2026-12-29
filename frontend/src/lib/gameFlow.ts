import type { GameStatus } from '../api/types';

const NEXT_STEP: Record<GameStatus, 'analyze' | 'report' | null> = {
  UPLOADED: 'analyze',
  ANALYZING: 'analyze',
  DONE: 'report',
  FAILED: null,
};

/** The page where a game goes on; null if all there is to do is to retry. The analysis finds the court and the teams. */
export function nextStep(status: GameStatus): 'analyze' | 'report' | null {
  return NEXT_STEP[status];
}

/** Marking the court by hand is offered until there is a finished analysis, whose report says if it is needed. */
export function courtCanBeMarked(status: GameStatus): boolean {
  return status !== 'ANALYZING' && status !== 'DONE';
}

/** Marking the court of a finished analysis, or repeating it, clears it. */
export function hasAnalysisToLose(status: GameStatus): boolean {
  return status === 'DONE';
}

/** A failed analysis can be started again (the API allows FAILED -> ANALYZING). */
export function canRetryAnalysis(status: GameStatus): boolean {
  return status === 'FAILED';
}
