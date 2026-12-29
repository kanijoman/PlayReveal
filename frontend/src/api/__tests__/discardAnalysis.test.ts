/**
 * What discards the finished analysis of a game says to the server whether the user knows it: without it the server
 * refuses, because the page may not have seen the analysis finish (review of #198).
 */

import { afterEach, describe, expect, it } from 'vitest';
import MockAdapter from 'axios-mock-adapter';
import api from '../client';
import { applyCalibrationProfile, startAnalysis, submitControlPoints } from '../games';

const mock = new MockAdapter(api);
afterEach(() => mock.reset());

describe('what discards a finished analysis', () => {
  it.each([
    ['/games/g1/calibration/control-points', (known: boolean) => submitControlPoints('g1', [], known)],
    ['/games/g1/calibration/apply-profile/3', (known: boolean) => applyCalibrationProfile('g1', 3, known)],
    ['/games/g1/analysis/start', (known: boolean) => startAnalysis('g1', known)],
  ])('%s says whether the user knows it', async (url, send) => {
    const said: unknown[] = [];
    mock.onPost(url).reply((config) => {
      said.push(config.params);
      return [200, {}];
    });
    await send(false);
    await send(true);
    expect(said).toEqual([{ discard_analysis: false }, { discard_analysis: true }]);
  });
});
