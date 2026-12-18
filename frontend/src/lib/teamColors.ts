import type { TeamClusterResponse, TeamLabel } from '../api/types';

/** OpenCV HSV (H 0-179, S and V 0-255) to a CSS hex colour. A malformed colour is black. */
export function hsvToHex(hsv: number[]): string {
  if (hsv.length < 3 || hsv.some((x) => !Number.isFinite(x))) return '#000000';
  const h = ((hsv[0] * 2) % 360 + 360) % 360;
  const s = Math.min(Math.max(hsv[1] / 255, 0), 1);
  const v = Math.min(Math.max(hsv[2] / 255, 0), 1);
  const f = (n: number) => {
    const k = (n + h / 60) % 6;
    return v - v * s * Math.max(0, Math.min(k, 4 - k, 1));
  };
  const hex = (x: number) => Math.round(x * 255).toString(16).padStart(2, '0');
  return `#${hex(f(5))}${hex(f(3))}${hex(f(1))}`;
}

/** What each dropdown starts with: the saved label, else CLIP's suggestion, else nothing. */
export function initialAssignments(clusters: TeamClusterResponse[]): Record<number, TeamLabel> {
  const out: Record<number, TeamLabel> = {};
  for (const c of clusters) {
    const label = c.assigned_label ?? c.suggested_label;
    if (label) out[c.cluster_index] = label;
  }
  return out;
}
