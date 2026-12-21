import { describe, expect, it } from 'vitest';
import type { TeamClusterResponse } from '../../api/types';
import { reconcileAssignments } from '../teamColors';

function cluster(index: number, suggested: TeamClusterResponse['suggested_label'] = null): TeamClusterResponse {
  return {
    cluster_index: index,
    dominant_color_hsv: [0, 0, 0],
    assigned_label: null,
    suggested_label: suggested,
    suggestion_confidence: null,
    thumbnail_urls: [],
  };
}

describe('reconcileAssignments', () => {
  const clusters = [cluster(0, 'TEAM_A'), cluster(1)];

  it('keeps the choices made on the same extraction run', () => {
    const out = reconcileAssignments({ 1: 'TEAM_B' }, 'run-1', { extraction_run_id: 'run-1', clusters });
    expect(out).toEqual({ 0: 'TEAM_A', 1: 'TEAM_B' });
  });

  it('drops the choices made on another run instead of merging them (review of #156)', () => {
    const out = reconcileAssignments({ 0: 'REFEREE', 1: 'TEAM_B' }, 'run-1', { extraction_run_id: 'run-2', clusters });
    expect(out).toEqual({ 0: 'TEAM_A' });
  });

  it('starts from the suggestions when nothing was loaded before', () => {
    const out = reconcileAssignments({}, undefined, { extraction_run_id: null, clusters });
    expect(out).toEqual({ 0: 'TEAM_A' });
  });

  it('does not match a game without run to a draft that had none loaded yet', () => {
    expect(reconcileAssignments({ 1: 'TEAM_B' }, undefined, { extraction_run_id: null, clusters })).toEqual({ 0: 'TEAM_A' });
  });
});
