import { REFERENCE_POINTS } from './referencePoints';

/** A reference point the user has clicked on the frame (bitmap pixels). */
export interface PlacedPoint {
  refId: string;
  pixel_x: number;
  pixel_y: number;
}

/** A placed point with the court position (m) of its reference point: what the API receives. */
export interface ClickedPoint {
  pixel_x: number;
  pixel_y: number;
  court_x_m: number;
  court_y_m: number;
}

export function toClickedPoints(placed: PlacedPoint[]): ClickedPoint[] {
  return placed.map((p) => {
    const ref = REFERENCE_POINTS.find((r) => r.id === p.refId)!;
    return { pixel_x: p.pixel_x, pixel_y: p.pixel_y, court_x_m: ref.x_m, court_y_m: ref.y_m };
  });
}
