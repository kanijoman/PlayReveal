/** The teams come from the analysis, and only their names go back (#219). */

import { afterEach, describe, expect, it } from 'vitest';
import MockAdapter from 'axios-mock-adapter';
import api from '../client';
import { getTeams, nameTeams } from '../games';

const mock = new MockAdapter(api);
afterEach(() => mock.reset());

const TEAM = { team: 'A', name: null, shirt: '#ffffff', shorts: '#000000', picture_urls: [] };

describe('the teams of a game', () => {
  it('are read, and named', async () => {
    let sent: unknown;
    mock.onGet('/games/g1/teams').reply(200, [TEAM]);
    mock.onPut('/games/g1/teams').reply((config) => {
      sent = JSON.parse(config.data as string);
      return [200, [{ ...TEAM, name: 'Zamora' }]];
    });
    expect(await getTeams('g1')).toEqual([TEAM]);
    expect((await nameTeams('g1', { a: 'Zamora', b: '' }))[0].name).toBe('Zamora');
    expect(sent).toEqual({ a: 'Zamora', b: '' });
  });
});
