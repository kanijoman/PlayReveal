/**
 * The game state machine is enforced by the API (409 on illegal moves); these
 * helpers decide what the web offers so it never proposes a move the API
 * would reject, and warns before a move that discards finished work.
 */

import { describe, expect, it } from 'vitest';
import { canRetryAnalysis, reextractDiscardsAnalysis } from '../gameFlow';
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

describe('canRetryAnalysis', () => {
  it.each(ALL)('%s', (status) => {
    expect(canRetryAnalysis(status)).toBe(status === 'FAILED');
  });
});
