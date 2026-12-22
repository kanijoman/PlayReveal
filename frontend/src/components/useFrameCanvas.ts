import { useCallback, useEffect, useRef, useState } from 'react';
import type { PlacedPoint } from '../court/placedPoint';
import { GROUP_COLORS, REFERENCE_POINTS } from '../court/referencePoints';

/** Court markings drawn over the frame, as polylines in bitmap pixels. */
export type Polylines = [number, number][][];

const NO_LINES: Polylines = [];
// The court is drawn thinner than the points: ~3 px on a 2.5K frame, ~1.3 px once shown ~1100 px wide.
const LINE_WIDTH_PER_PX = 1 / 900;

function paintLines(ctx: CanvasRenderingContext2D, lines: Polylines, width: number) {
  ctx.strokeStyle = 'rgba(250, 204, 21, 0.85)'; // Tailwind yellow-400: visible on wood and on paint
  ctx.lineWidth = Math.max(2, width * LINE_WIDTH_PER_PX);
  for (const line of lines) {
    ctx.beginPath();
    line.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.stroke();
  }
}

function paintPoints(ctx: CanvasRenderingContext2D, pts: PlacedPoint[], marks: number[]) {
  pts.forEach((p, i) => {
    const ref_pt = REFERENCE_POINTS.find((r) => r.id === p.refId);
    const color = GROUP_COLORS[ref_pt?.group ?? ''] ?? '#f97316';
    const outlier = marks.includes(i);
    ctx.beginPath();
    ctx.arc(p.pixel_x, p.pixel_y, 9, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = outlier ? '#ef4444' : '#fff';
    ctx.lineWidth = outlier ? 5 : 2;
    ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 13px sans-serif';
    ctx.fillText(`${i + 1}`, p.pixel_x + 12, p.pixel_y + 5);
  });
}

/**
 * The frame on a canvas with the placed points over it. Loads `frameUrl` (a load that finishes
 * after the frame changed does not paint the old one, #117) and repaints on demand.
 * `marksFor` gives which of the points to ring in red (the outliers of the verdict, #123);
 * `overlay` is the court the points define, drawn under them (#183).
 */
export function useFrameCanvas(
  frameUrl: string,
  placed: PlacedPoint[],
  marksFor: (pts: PlacedPoint[]) => number[],
  overlay: Polylines = NO_LINES,
) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [frameFailed, setFrameFailed] = useState(false);
  const latest = useRef({ placed, marksFor, overlay });
  latest.current = { placed, marksFor, overlay };

  const redraw = useCallback((pts: PlacedPoint[]) => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !img || !ctx) return;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);
    paintLines(ctx, latest.current.overlay, canvas.width);
    paintPoints(ctx, pts, latest.current.marksFor(pts));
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
