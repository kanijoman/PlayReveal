import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { fetchCourtOverlay } from '../api/benchCourt';
import type { CourtPointMap } from '../api/types';
import { checkOf, samePoints, type CheckedPoints } from '../lib/benchCourt';

// The court is asked for once the points stop changing for this long: a click, not every render.
const SETTLE_MS = 250;

/**
 * The court the points of a frame define (POST /bench/court/clips/{id}/overlay, #183). `lines` stay on
 * screen while the next court is computed; `check` and `error` are only given for the points as they
 * are now, so nothing said of the points before an edit is shown as if it were about the new ones.
 * One frame per mount: the page remounts it when the frame changes.
 */
export function useCourtOverlay(clipId: string, points: CourtPointMap) {
  const [settled, setSettled] = useState(points);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(points), SETTLE_MS);
    return () => clearTimeout(timer);
  }, [points]);
  const court = useQuery({
    queryKey: ['bench-court-overlay', clipId, settled],
    queryFn: async (): Promise<CheckedPoints> => ({ points: settled, overlay: await fetchCourtOverlay(clipId, settled) }),
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: false,
  });
  return {
    lines: court.data?.overlay.lines,
    check: checkOf(court.data, points),
    error: samePoints(settled, points) ? court.error : null,
  };
}
