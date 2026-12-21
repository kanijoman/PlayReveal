/**
 * Labels are tied to the colour extraction the user looked at: GET returns the run id and
 * the assignment sends it back, so the server can refuse labels meant for older clusters (#151).
 */

import { afterEach, describe, expect, it } from 'vitest';
import MockAdapter from 'axios-mock-adapter';
import api from '../client';
import { assignTeams, getTeams } from '../games';

const mock = new MockAdapter(api);
afterEach(() => mock.reset());

describe('team assignment contract', () => {
  it('reads the run id together with the clusters', async () => {
    mock.onGet('/games/g1/teams').reply(200, { extraction_run_id: 'run-1', clusters: [] });
    const teams = await getTeams('g1');
    expect(teams.extraction_run_id).toBe('run-1');
    expect(teams.clusters).toEqual([]);
  });

  it('sends the run id back with the labels', async () => {
    let body: unknown;
    mock.onPost('/games/g1/teams/assign').reply((config) => {
      body = JSON.parse(config.data);
      return [200];
    });
    await assignTeams('g1', 'run-1', [{ cluster_index: 0, label: 'TEAM_A' }]);
    expect(body).toEqual({
      extraction_run_id: 'run-1',
      assignments: [{ cluster_index: 0, label: 'TEAM_A' }],
    });
  });

  it('sends null when the game has no extraction yet', async () => {
    let body: { extraction_run_id?: unknown } = {};
    mock.onPost('/games/g1/teams/assign').reply((config) => {
      body = JSON.parse(config.data);
      return [200];
    });
    await assignTeams('g1', null, []);
    expect(body.extraction_run_id).toBeNull();
  });
});
