/**
 * Regression tests for the Axios response interceptor in client.ts.
 *
 * Bug: FastAPI returns { detail: "..." } on 4xx/5xx responses, but the raw
 * Axios error only exposed "Request failed with status code 422".  The
 * interceptor was added to extract the human-readable `detail` and re-throw
 * it as a proper Error message.
 */

import { afterEach, describe, expect, it } from 'vitest';
import MockAdapter from 'axios-mock-adapter';
import api from '../client';

const mock = new MockAdapter(api);
afterEach(() => mock.reset());

describe('API client interceptor — extracts FastAPI detail from error responses', () => {
  it('passes through successful responses unchanged', async () => {
    mock.onGet('/health').reply(200, { ok: true });
    const res = await api.get('/health');
    expect(res.data).toEqual({ ok: true });
  });

  it('extracts a string detail from a 422 response', async () => {
    mock.onGet('/test').reply(422, {
      detail: 'Homography computation failed: control points may be collinear',
    });
    await expect(api.get('/test')).rejects.toThrow(
      'Homography computation failed: control points may be collinear',
    );
  });

  it('joins Pydantic validation error array into a single message', async () => {
    mock.onGet('/test').reply(422, {
      detail: [
        { msg: 'field required', loc: ['body', 'points'] },
        { msg: 'value is not a valid integer', loc: ['body', 'points', 0, 'pixel_x'] },
      ],
    });
    await expect(api.get('/test')).rejects.toThrow(
      'field required; value is not a valid integer',
    );
  });

  it('falls back to the raw Axios error when no detail field is present', async () => {
    mock.onGet('/test').reply(500, { message: 'Internal Server Error' });
    // Should still reject — just with the original AxiosError
    await expect(api.get('/test')).rejects.toBeDefined();
  });

  it('extracts detail from 404 responses too', async () => {
    mock.onGet('/games/missing').reply(404, { detail: 'Game not found' });
    await expect(api.get('/games/missing')).rejects.toThrow('Game not found');
  });
});
