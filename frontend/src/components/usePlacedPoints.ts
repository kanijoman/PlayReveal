import { useState } from 'react';
import { nextUnplaced, placePoint, type PlacedPoint } from '../court/placedPoint';
import { REFERENCE_POINTS } from '../court/referencePoints';

/**
 * The points placed on the frame and the one the next click places (the first not placed yet, after
 * each click). Starts from *initial* (the saved points); *onChange* hears every change.
 */
export function usePlacedPoints(initial: PlacedPoint[], onChange?: (placed: PlacedPoint[]) => void) {
  const [placed, setPlaced] = useState<PlacedPoint[]>(initial);
  const [activeId, setActiveId] = useState<string>(nextUnplaced(initial, '') ?? REFERENCE_POINTS[0].id);

  function update(next: PlacedPoint[]): PlacedPoint[] {
    setPlaced(next);
    onChange?.(next);
    return next;
  }

  return {
    placed,
    activeId,
    setActiveId,
    /** Place (or move) the active point at bitmap pixel (x, y); returns the new points. */
    place(x: number, y: number): PlacedPoint[] {
      const next = update(placePoint(placed, activeId, x, y));
      const following = nextUnplaced(next, activeId);
      if (following) setActiveId(following);
      return next;
    },
    remove(refId: string): PlacedPoint[] {
      return update(placed.filter((p) => p.refId !== refId));
    },
    clear(): PlacedPoint[] {
      setActiveId(REFERENCE_POINTS[0].id);
      return update([]);
    },
  };
}
