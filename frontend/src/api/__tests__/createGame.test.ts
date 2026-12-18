/**
 * Uploading a whole match takes minutes: the 30 s default timeout aborted it after almost
 * everything was sent, with no progress shown (#101).
 */

import { afterEach, describe, expect, it } from 'vitest';
import MockAdapter from 'axios-mock-adapter';
import api from '../client';
import { createGame } from '../games';
import { describeUpload } from '../../lib/uploadProgress';

const mock = new MockAdapter(api);
afterEach(() => mock.reset());

const GAME = { id: 'g1', name: 'x' };

describe('createGame', () => {
  it('has no timeout, so a long upload is not aborted', async () => {
    let timeout: number | undefined = -1;
    mock.onPost('/games').reply((config) => {
      timeout = config.timeout;
      return [201, GAME];
    });
    await createGame(new File(['x'], 'clip.mp4'), 'x', 'BOTH');
    expect(timeout).toBe(0);
  });

  it('reports the progress of the upload', async () => {
    mock.onPost('/games').reply((config) => {
      config.onUploadProgress?.({ loaded: 50, total: 200, bytes: 50, lengthComputable: true } as never);
      return [201, GAME];
    });
    const seen: number[] = [];
    await createGame(new File(['x'], 'clip.mp4'), 'x', 'BOTH', undefined, undefined, (p) => seen.push(p.loaded / p.total));
    expect(seen).toEqual([0.25]);
  });
});

describe('describeUpload', () => {
  it('computes percentage, elapsed and remaining time', () => {
    const d = describeUpload(250, 1000, 0, 10_000);
    expect(d.pct).toBe(25);
    expect(d.elapsedS).toBe(10);
    expect(d.remainingS).toBe(30);
  });

  it('has no estimate before anything is sent', () => {
    expect(describeUpload(0, 1000, 0, 1000).remainingS).toBeNull();
  });

  it('is complete at 100 % with nothing remaining', () => {
    const d = describeUpload(1000, 1000, 0, 5000);
    expect(d.pct).toBe(100);
    expect(d.remainingS).toBe(0);
  });

  it('keeps 100 % for a complete transfer: 995 of 1000 bytes is 99 %', () => {
    const d = describeUpload(995, 1000, 0, 10_000);
    expect(d.pct).toBe(99);
    expect(d.remainingS).toBe(0);
  });

  it('copes with an unknown total', () => {
    expect(describeUpload(10, 0, 0, 1000).pct).toBe(0);
  });
});
