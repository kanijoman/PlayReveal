/**
 * The game state machine is enforced by the API (409 on illegal moves); these
 * helpers decide what the web offers so it never proposes a move the API
 * would reject, and warns before a move that discards finished work.
 */

import { describe, expect, it } from 'vitest';
import { canRetryAnalysis, courtCanBeMarked, hasAnalysisToLose, nextStep } from '../gameFlow';
import type { GameStatus } from '../../api/types';

const ALL: GameStatus[] = [
  'UPLOADED',
  'ANALYZING',
  'DONE',
  'FAILED',
];

describe('nextStep', () => {
  it('needs nothing by hand: the analysis finds the court and tells the teams apart (#20, #219)', () => {
    expect(ALL.map(nextStep)).toEqual(['analyze', 'analyze', 'report', null]);
  });
});

describe('marking the court by hand (#20)', () => {
  it.each(ALL)('is offered before an analysis or after one that failed: %s', (status) => {
    expect(courtCanBeMarked(status)).toBe(status !== 'ANALYZING' && status !== 'DONE');
  });

  it.each(ALL)('needs a confirmation if there is an analysis to lose: %s', (status) => {
    expect(hasAnalysisToLose(status)).toBe(status === 'DONE');
  });
});

describe('canRetryAnalysis', () => {
  it.each(ALL)('%s', (status) => {
    expect(canRetryAnalysis(status)).toBe(status === 'FAILED');
  });
});
