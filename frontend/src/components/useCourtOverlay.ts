import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { fetchCourtOverlay } from '../api/benchCourt';
import type { CourtPointMap } from '../api/types';

// The court is asked for once the points stop changing for this long: a click, not every render.
const SETTLE_MS = 250;

/**
 * The court the points of a frame define (POST /bench/court/clips/{id}/overlay, #183), kept on screen
 * while the next one is computed. One frame per mount: the page remounts it when the frame changes.
 */
export function useCourtOverlay(clipId: string, points: CourtPointMap) {
  const [settled, setSettled] = useState(points);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(points), SETTLE_MS);
    return () => clearTimeout(timer);
  }, [points]);
  return useQuery({
    queryKey: ['bench-court-overlay', clipId, settled],
    queryFn: () => fetchCourtOverlay(clipId, settled),
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: false,
  });
}
