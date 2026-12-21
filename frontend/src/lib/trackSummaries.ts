import type { TrackRecord } from '../api/types';

export interface TrackSummary {
  track_id: number;
  detection_class: string;
  frame_count: number;
  first_timestamp_ms: number;
  /** Mean of the measured speeds; null when none was measured (never 0 for "unknown"). */
  avg_velocity: number | null;
}

interface Accumulator {
  class: string;
  count: number;
  first_ms: number;
  vel_sum: number;
  vel_count: number;
}

export function buildTrackSummaries(records: TrackRecord[]): TrackSummary[] {
  const map = new Map<number, Accumulator>();
  for (const r of records) {
    // A record without speed (first of its track or after an occlusion) is not a 0 m/s sample.
    const speed = r.velocity_ms;
    const entry = map.get(r.track_id);
    if (!entry) {
      map.set(r.track_id, {
        class: r.detection_class,
        count: 1,
        first_ms: r.timestamp_ms,
        vel_sum: speed ?? 0,
        vel_count: speed === null ? 0 : 1,
      });
    } else {
      entry.count++;
      if (speed !== null) {
        entry.vel_sum += speed;
        entry.vel_count++;
      }
      if (r.timestamp_ms < entry.first_ms) entry.first_ms = r.timestamp_ms;
    }
  }
  return Array.from(map.entries())
    .map(([id, e]) => ({
      track_id: id,
      detection_class: e.class,
      frame_count: e.count,
      first_timestamp_ms: e.first_ms,
      avg_velocity: e.vel_count > 0 ? e.vel_sum / e.vel_count : null,
    }))
    .sort((a, b) => a.first_timestamp_ms - b.first_timestamp_ms);
}
