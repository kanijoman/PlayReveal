/**
 * The game state machine is enforced by the API (409 on illegal moves); these
 * helpers decide what the web offers so it never proposes a move the API
 * would reject, and warns before a move that discards finished work.
 */

import { describe, expect, it } from 'vitest';
import { canRetryAnalysis, courtCanBeMarked, markingDiscardsAnalysis, nextStep, reextractDiscardsAnalysis } from '../gameFlow';
import type { GameStatus } from '../../api/types';

const ALL: GameStatus[] = [
  'UPLOADED',
  'TEAM_ASSIGNMENT',
  'READY',
  'ANALYZING',
  'DONE',
  'FAILED',
];

describe('reextractDiscardsAnalysis', () => {
  it.each(ALL)('%s', (status) => {
    // Re-running the colour extraction clears the analysis of READY and DONE
    // games, so only those need a confirmation.
    expect(reextractDiscardsAnalysis(status)).toBe(status === 'READY' || status === 'DONE');
  });
});

describe('nextStep', () => {
  it('goes through the teams, never through the court: the analysis finds it by itself (#20)', () => {
    expect(ALL.map(nextStep)).toEqual(['teams', 'teams', 'analyze', 'analyze', 'report', null]);
  });
});

describe('marking the court by hand (#20)', () => {
  it.each(ALL)('is offered before an analysis or after one that failed: %s', (status) => {
    expect(courtCanBeMarked(status)).toBe(status !== 'ANALYZING' && status !== 'DONE');
  });

  it.each(ALL)('needs a confirmation if there is an analysis to lose: %s', (status) => {
    expect(markingDiscardsAnalysis(status)).toBe(status === 'DONE');
  });
});

describe('canRetryAnalysis', () => {
  it.each(ALL)('%s', (status) => {
    expect(canRetryAnalysis(status)).toBe(status === 'FAILED');
  });
});
