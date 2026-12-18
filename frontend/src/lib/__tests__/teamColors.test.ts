/**
 * The colour swatch is the only visual clue to tell the clusters apart, and the
 * dropdowns must show what the user already saved, not CLIP's suggestion again (#100).
 */

import { describe, expect, it } from 'vitest';
import { hsvToHex, initialAssignments } from '../teamColors';
import type { TeamClusterResponse } from '../../api/types';

describe('hsvToHex (OpenCV HSV: H 0-179, S and V 0-255)', () => {
  it.each([
    ['white', [0, 0, 255], '#ffffff'],
    ['black', [0, 0, 0], '#000000'],
    ['navy', [120, 255, 80], '#000050'],
    ['red', [0, 255, 255], '#ff0000'],
    ['green', [60, 255, 255], '#00ff00'],
    ['blue', [120, 255, 255], '#0000ff'],
    ['grey', [0, 0, 128], '#808080'],
  ])('%s', (_name, hsv, hex) => {
    expect(hsvToHex(hsv as number[])).toBe(hex);
  });

  it('shows black for a malformed colour instead of throwing', () => {
    expect(hsvToHex([])).toBe('#000000');
  });
});

function cluster(over: Partial<TeamClusterResponse>): TeamClusterResponse {
  return {
    cluster_index: 0,
    dominant_color_hsv: [0, 0, 0],
    assigned_label: null,
    suggested_label: null,
    suggestion_confidence: null,
    thumbnail_urls: [],
    ...over,
  };
}

describe('initialAssignments', () => {
  it('prefers the saved label over the suggestion', () => {
    const out = initialAssignments([
      cluster({ cluster_index: 0, assigned_label: 'TEAM_B', suggested_label: 'TEAM_A' }),
    ]);
    expect(out).toEqual({ 0: 'TEAM_B' });
  });

  it('falls back to the suggestion when nothing was saved', () => {
    const out = initialAssignments([cluster({ cluster_index: 1, suggested_label: 'REFEREE' })]);
    expect(out).toEqual({ 1: 'REFEREE' });
  });

  it('leaves a cluster without label or suggestion unassigned', () => {
    expect(initialAssignments([cluster({ cluster_index: 2 })])).toEqual({});
  });
});
