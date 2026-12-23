import { useCallback, useEffect, useRef, useState } from 'react';
import type { PlacedPoint } from '../court/placedPoint';
import { GROUP_COLORS, REFERENCE_POINTS } from '../court/referencePoints';

/** Court markings drawn over the frame, as polylines in bitmap pixels. */
export type Polylines = [number, number][][];

const NO_LINES: Polylines = [];
const NO_MARKS = (): number[] => [];
// The court is drawn thinner than the points: ~3 px on a 2.5K frame, ~1.3 px once shown ~1100 px wide.
const LINE_WIDTH_PER_PX = 1 / 900;
// Ring of a point: red when it is off the others (#123, #183), dashed yellow when nothing checks it (#185).
const RINGS = {
  off: { color: '#ef4444', width: 5, dash: [] as number[] },
  unchecked: { color: '#facc15', width: 4, dash: [5, 4] },
  plain: { color: '#fff', width: 2, dash: [] as number[] },
};

function paintLines(ctx: CanvasRenderingContext2D, lines: Polylines, width: number) {
  // Magenta: no court paints its lines in it; yellow hid the drawing on yellow painted lines (#185).
  ctx.strokeStyle = 'rgba(255, 0, 255, 0.85)';
  ctx.lineWidth = Math.max(2, width * LINE_WIDTH_PER_PX);
  for (const line of lines) {
    ctx.beginPath();
    line.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.stroke();
  }
}

function ringOf(i: number, marks: number[], unchecked: number[]) {
  if (marks.includes(i)) return RINGS.off;
  return unchecked.includes(i) ? RINGS.unchecked : RINGS.plain;
}

function paintPoints(ctx: CanvasRenderingContext2D, pts: PlacedPoint[], marks: number[], unchecked: number[]) {
  pts.forEach((p, i) => {
    const ref_pt = REFERENCE_POINTS.find((r) => r.id === p.refId);
    const color = GROUP_COLORS[ref_pt?.group ?? ''] ?? '#f97316';
    const ring = ringOf(i, marks, unchecked);
    ctx.beginPath();
    ctx.arc(p.pixel_x, p.pixel_y, 9, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = ring.color;
    ctx.lineWidth = ring.width;
    ctx.setLineDash(ring.dash);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 13px sans-serif';
    ctx.fillText(`${i + 1}`, p.pixel_x + 12, p.pixel_y + 5);
  });
}

/**
 * The frame on a canvas with the placed points over it. Loads `frameUrl` (a load that finishes
 * after the frame changed does not paint the old one, #117) and repaints on demand.
 * `marksFor` gives which of the points to ring in red (the outliers of the verdict, #123);
 * `overlay` is the court the points define, drawn under them (#183); `uncheckedFor` gives which
 * points to ring in dashed yellow, the ones the others place too loosely to check them (#185).
 */
export function useFrameCanvas(
  frameUrl: string,
  placed: PlacedPoint[],
  marksFor: (pts: PlacedPoint[]) => number[],
  overlay: Polylines = NO_LINES,
  uncheckedFor: (pts: PlacedPoint[]) => number[] = NO_MARKS,
) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [frameFailed, setFrameFailed] = useState(false);
  const latest = useRef({ placed, marksFor, overlay, uncheckedFor });
  latest.current = { placed, marksFor, overlay, uncheckedFor };

  const redraw = useCallback((pts: PlacedPoint[]) => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !img || !ctx) return;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);
    paintLines(ctx, latest.current.overlay, canvas.width);
    paintPoints(ctx, pts, latest.current.marksFor(pts), latest.current.uncheckedFor(pts));
  }, []);

  useEffect(() => {
    let stale = false;
    const img = new Image();
    setFrameFailed(false);
    img.onload = () => {
      if (stale) return;
      imgRef.current = img;
      redraw(latest.current.placed);
    };
    img.onerror = () => {
      if (!stale) setFrameFailed(true);
    };
    img.src = frameUrl;
    return () => {
      stale = true;
    };
  }, [frameUrl, redraw]);

  return { canvasRef, imgRef, frameFailed, redraw };
}
