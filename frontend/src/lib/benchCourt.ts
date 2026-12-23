/**
 * Court annotation of the calibration bench (#183): the saved points of a frame as the picker places
 * them and back, whether there are unsaved changes, and moving through the frames. Pure, for node tests.
 */
import type { BenchCourtClipResponse, CourtCheck, CourtOverlayResponse, CourtPointMap } from '../api/types';
import type { PlacedPoint } from '../court/placedPoint';
import { REFERENCE_POINTS } from '../court/referencePoints';

const ORDER = new Map(REFERENCE_POINTS.map((r, i) => [r.id, i]));

/** The saved points as the picker places them, in the order of the catalogue (unknown ids last). */
export function toPlaced(points: CourtPointMap): PlacedPoint[] {
  const rank = (id: string) => ORDER.get(id) ?? ORDER.size;
  return Object.keys(points)
    .sort((a, b) => rank(a) - rank(b))
    .map((id) => ({ refId: id, pixel_x: points[id][0], pixel_y: points[id][1] }));
}

/** The placed points as the API takes them: landmark id -> [x, y]. */
export function toPointMap(placed: PlacedPoint[]): CourtPointMap {
  return Object.fromEntries(placed.map((p) => [p.refId, [p.pixel_x, p.pixel_y]]));
}

/** True when both have the same points at the same pixels, whatever their order. */
export function samePoints(a: CourtPointMap, b: CourtPointMap): boolean {
  const ids = Object.keys(a);
  return ids.length === Object.keys(b).length
    && ids.every((id) => id in b && a[id][0] === b[id][0] && a[id][1] === b[id][1]);
}

/** The edits left to save once the points *sent* are stored: those made while they were on their way. */
export function unsavedAfter(edited: CourtPointMap | null, sent: CourtPointMap): CourtPointMap | null {
  return edited !== null && !samePoints(edited, sent) ? edited : null;
}

/** What the server said of some points, and which points they were. */
export interface CheckedPoints {
  points: CourtPointMap;
  overlay: CourtOverlayResponse;
}

/** What is known of *points*: nothing while the last answer is about the ones before an edit. */
export function checkOf(checked: CheckedPoints | undefined, points: CourtPointMap): CourtOverlayResponse | undefined {
  return checked && samePoints(checked.points, points) ? checked.overlay : undefined;
}

/** The frame *step* places from *current* in the list, kept at its ends; the first if *current* is not listed. */
export function stepFrame(frames: number[], current: number, step: number): number | null {
  if (frames.length === 0) return null;
  const at = frames.indexOf(current);
  if (at < 0) return frames[0];
  return frames[Math.min(frames.length - 1, Math.max(0, at + step))];
}

/** How many of the clip's frames to annotate have points saved. */
export function annotatedFrames(clip: BenchCourtClipResponse): number {
  return clip.frames.filter((f) => f.points > 0).length;
}

/** Where the named points are among the placed ones: the indices the canvas rings. */
export function indicesOf(placed: PlacedPoint[], ids: string[]): number[] {
  return placed.flatMap((p, i) => (ids.includes(p.refId) ? [i] : []));
}

/** What the panel says of a court drawn: the server's check, except that the points only all agree
 * when the others check every one of them; otherwise only the checked ones do, if any (#185). */
export type CourtVerdict = CourtCheck | 'agreePartly' | 'agreeUnchecked';

export function verdictOf(overlay: CourtOverlayResponse): CourtVerdict {
  const check = overlay.check ?? 'exact';
  if (check !== 'agree' || overlay.unchecked.length === 0) return check;
  const noneChecked = Object.keys(overlay.residuals).every((id) => overlay.unchecked.includes(id));
  return noneChecked ? 'agreeUnchecked' : 'agreePartly';
}
