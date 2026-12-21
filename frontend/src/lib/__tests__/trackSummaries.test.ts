import { describe, expect, it } from 'vitest';
import type { TrackRecord } from '../../api/types';
import { buildTrackSummaries } from '../trackSummaries';

function record(track_id: number, timestamp_ms: number, velocity_ms: number | null): TrackRecord {
  return {
    track_id,
    frame_idx: Math.round(timestamp_ms / 40),
    timestamp_ms,
    bbox: { x_min: 0, y_min: 0, x_max: 10, y_max: 20 },
    court_pos: { x_m: 1, y_m: 1 },
    confidence: 0.9,
    track_state: 'CONFIRMED',
    detection_class: 'PLAYER',
    velocity_ms,
    acceleration_ms2: 0,
    heading_deg: velocity_ms === null ? null : 0,
    is_stationary: velocity_ms === null ? null : velocity_ms < 0.3,
  } as TrackRecord;
}

describe('buildTrackSummaries', () => {
  it('averages only the records whose speed was measured (#144)', () => {
    // The first record of a track has no speed: counting it as 0 dragged the mean down.
    const [summary] = buildTrackSummaries([record(1, 0, null), record(1, 40, 4), record(1, 80, 6)]);
    expect(summary.avg_velocity).toBe(5);
    expect(summary.frame_count).toBe(3);
  });

  it('has no average when no record has a measured speed', () => {
    const [summary] = buildTrackSummaries([record(1, 0, null)]);
    expect(summary.avg_velocity).toBeNull();
  });

  it('keeps a measured 0 as a measurement', () => {
    const [summary] = buildTrackSummaries([record(1, 0, null), record(1, 40, 0)]);
    expect(summary.avg_velocity).toBe(0);
  });

  it('sorts tracks by first appearance', () => {
    const out = buildTrackSummaries([record(2, 80, 1), record(1, 0, 1)]);
    expect(out.map((s) => s.track_id)).toEqual([1, 2]);
  });
});
