import { useRef, useEffect, useState, forwardRef, useImperativeHandle } from 'react';
import { useT } from '../i18n';
import { clientToImagePx } from '../lib/canvasGeometry';
import { outlierMarks } from '../lib/calibrationVerdict';
import { GROUP_COLORS, REFERENCE_POINTS } from '../court/referencePoints';

// ── Zoom constants ────────────────────────────────────────────────────────────
const ZOOM_FACTOR = 4;
const ZOOM_W = 200;
const ZOOM_H = 140;

export interface ClickedPoint {
  pixel_x: number;
  pixel_y: number;
  court_x_m: number;
  court_y_m: number;
}

interface PlacedPoint {
  refId: string;
  pixel_x: number;
  pixel_y: number;
}

export interface CourtPointPickerHandle {
  getPoints: () => ClickedPoint[];
  clearPoints: () => void;
}

const NO_OUTLIERS: number[] = [];

interface Props {
  frameUrl: string;
  /** Placed points (in the order of getPoints) that disagree with the rest: drawn in red (#123). */
  outlierIndices?: number[];
}

const CourtPointPicker = forwardRef<CourtPointPickerHandle, Props>(
  ({ frameUrl, outlierIndices = NO_OUTLIERS }, ref) => {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const zoomCanvasRef = useRef<HTMLCanvasElement>(null);
    const imgRef = useRef<HTMLImageElement | null>(null);
    const [activeId, setActiveId] = useState<string>(REFERENCE_POINTS[0].id);
    const [placed, setPlaced] = useState<PlacedPoint[]>([]);
    const [isHovering, setIsHovering] = useState(false);
    // The points of the last getPoints(): the outlier indices of a verdict refer to them (#123).
    const sentRef = useRef<PlacedPoint[]>([]);
    const [frameFailed, setFrameFailed] = useState(false);
    const t = useT();

    /** Label of a group / point by id (translations.ts; tests check every id has one). */
    function groupLabel(g: string) {
      return t.courtGroups[g as keyof typeof t.courtGroups] ?? g;
    }
    function pointLabel(id: string) {
      return t.courtPoints[id as keyof typeof t.courtPoints] ?? id;
    }

    useImperativeHandle(ref, () => ({
      getPoints: () => {
        sentRef.current = placed;
        return placed.map((p) => {
          const ref_pt = REFERENCE_POINTS.find((r) => r.id === p.refId)!;
          return {
            pixel_x: p.pixel_x,
            pixel_y: p.pixel_y,
            court_x_m: ref_pt.x_m,
            court_y_m: ref_pt.y_m,
          };
        });
      },
      clearPoints: () => {
        if (imgRef.current) redraw([], imgRef.current);
        setPlaced([]);
        setActiveId(REFERENCE_POINTS[0].id);
      },
    }));

    // A new verdict re-marks the points that are already on the canvas (#123).
    useEffect(() => {
      if (imgRef.current) redraw(placed, imgRef.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [outlierIndices]);

    useEffect(() => {
      // A load that finishes after the frame changed must not paint the old frame (#117).
      let stale = false;
      const img = new Image();
      setFrameFailed(false);
      img.onload = () => {
        if (stale) return;
        imgRef.current = img;
        redraw(placed, img);
      };
      img.onerror = () => {
        if (!stale) setFrameFailed(true);
      };
      img.src = frameUrl;
      return () => {
        stale = true;
      };
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [frameUrl]);

    function redraw(pts: PlacedPoint[], img: HTMLImageElement) {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      ctx.drawImage(img, 0, 0);

      // Marks only while the points are the ones the verdict was about: an edit invalidates them.
      const marks = outlierMarks(pts, sentRef.current, outlierIndices);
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

    function drawZoom(canvasPx: number, canvasPy: number) {
      const zCanvas = zoomCanvasRef.current;
      const mainCanvas = canvasRef.current;
      if (!zCanvas || !mainCanvas) return;
      const ctx = zCanvas.getContext('2d');
      if (!ctx) return;

      const sw = ZOOM_W / ZOOM_FACTOR;
      const sh = ZOOM_H / ZOOM_FACTOR;
      const sx = Math.max(0, Math.min(canvasPx - sw / 2, mainCanvas.width - sw));
      const sy = Math.max(0, Math.min(canvasPy - sh / 2, mainCanvas.height - sh));

      ctx.clearRect(0, 0, ZOOM_W, ZOOM_H);
      ctx.drawImage(mainCanvas, sx, sy, sw, sh, 0, 0, ZOOM_W, ZOOM_H);

      // Red crosshairs at center
      ctx.strokeStyle = 'rgba(255, 50, 50, 0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ZOOM_W / 2, 0);
      ctx.lineTo(ZOOM_W / 2, ZOOM_H);
      ctx.moveTo(0, ZOOM_H / 2);
      ctx.lineTo(ZOOM_W, ZOOM_H / 2);
      ctx.stroke();
    }

    /** Bitmap pixel under the pointer, or null when it is in a letterbox band (#117). */
    function pixelUnderPointer(e: React.MouseEvent<HTMLCanvasElement>): { x: number; y: number } | null {
      const canvas = canvasRef.current;
      if (!canvas || !imgRef.current) return null;
      return clientToImagePx(
        e.clientX,
        e.clientY,
        canvas.getBoundingClientRect(),
        { width: canvas.width, height: canvas.height },
      );
    }

    function handleMouseMove(e: React.MouseEvent<HTMLCanvasElement>) {
      const pt = pixelUnderPointer(e);
      if (pt) drawZoom(pt.x, pt.y);
    }

    function handleCanvasClick(e: React.MouseEvent<HTMLCanvasElement>) {
      const pt = pixelUnderPointer(e);
      if (!pt) return;
      const { x: px, y: py } = pt;

      const updated = placed.filter((p) => p.refId !== activeId);
      const newPlaced = [...updated, { refId: activeId, pixel_x: px, pixel_y: py }];
      setPlaced(newPlaced);
      if (imgRef.current) redraw(newPlaced, imgRef.current);
      // Redraw zoom after placing so the dot appears in it too
      setTimeout(() => drawZoom(px, py), 0);

      const unplaced = REFERENCE_POINTS.find(
        (r) => r.id !== activeId && !newPlaced.some((p) => p.refId === r.id)
      );
      if (unplaced) setActiveId(unplaced.id);
    }

    function removePoint(refId: string) {
      if (!imgRef.current) return;
      const updated = placed.filter((p) => p.refId !== refId);
      setPlaced(updated);
      redraw(updated, imgRef.current);
    }

    function clearAll() {
      if (!imgRef.current) return;
      setPlaced([]);
      redraw([], imgRef.current);
      setActiveId(REFERENCE_POINTS[0].id);
    }

    const groups = Array.from(new Set(REFERENCE_POINTS.map((r) => r.group)));

    return (
      <div className="flex gap-4">
        {/* ── Sidebar ── */}
        <div className="w-72 shrink-0 space-y-3 overflow-y-auto max-h-[80vh] pr-1">
          <p className="text-xs text-gray-400 mb-1">{t.pickerHint}</p>
          <p className="text-xs text-yellow-500/80 italic mb-2">{t.pickerPerspectiveNote}</p>
          {groups.map((group) => (
            <div key={group}>
              <p className="text-xs font-semibold uppercase tracking-wide mb-1"
                 style={{ color: GROUP_COLORS[group] }}>
                {groupLabel(group)}
              </p>
              <div className="space-y-0.5">
                {REFERENCE_POINTS.filter((r) => r.group === group).map((refPt) => {
                  const isPlaced = placed.some((p) => p.refId === refPt.id);
                  const isActive = activeId === refPt.id;
                  const placedIdx = placed.findIndex((p) => p.refId === refPt.id);
                  return (
                    <div
                      key={refPt.id}
                      className={`flex items-center justify-between rounded px-2 py-1 text-xs cursor-pointer
                        ${isActive ? 'ring-1 ring-white bg-gray-700' : 'hover:bg-gray-800'}
                        ${isPlaced ? 'opacity-100' : 'opacity-70'}`}
                      onClick={() => setActiveId(refPt.id)}
                    >
                      <span className="flex items-center gap-1.5">
                        <span
                          className="inline-block w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ background: GROUP_COLORS[group] }}
                        />
                        {isPlaced && (
                          <span className="text-gray-400 font-mono">{placedIdx + 1}.</span>
                        )}
                        <span className={isPlaced ? 'text-white' : 'text-gray-400'}>
                          {pointLabel(refPt.id)}
                        </span>
                      </span>
                      <span className="flex items-center gap-1 shrink-0">
                        {isPlaced && (
                          <button
                            type="button"
                            onClick={(e) => { e.stopPropagation(); removePoint(refPt.id); }}
                            className="text-red-400 hover:text-red-300 ml-1"
                            title={t.pickerRemove}
                          >
                            ✕
                          </button>
                        )}
                        {isActive && !isPlaced && (
                          <span className="text-blue-400">{t.pickerClickFrame}</span>
                        )}
                        {isActive && isPlaced && (
                          <span className="text-yellow-400">{t.pickerReclickMove}</span>
                        )}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}

          <div className="pt-2 border-t border-gray-700 text-xs text-gray-400">
            <strong className={placed.length >= 4 ? 'text-green-400' : 'text-yellow-400'}>
              {placed.length} / {REFERENCE_POINTS.length}
            </strong>
            {placed.length < 4 ? ` ${t.pickerNeedFour}` : ` ${t.pickerReady}`}
          </div>

          {placed.length > 0 && (
            <button
              type="button"
              onClick={clearAll}
              className="text-red-400 hover:text-red-300 text-xs"
            >
              {t.pickerClearAll}
            </button>
          )}
        </div>

        {/* ── Canvas ── */}
        <div className="relative flex-1">
          {frameFailed && (
            <p role="alert" className="mb-2 text-sm text-red-400">{t.frameLoadError}</p>
          )}
          <canvas
            ref={canvasRef}
            onClick={handleCanvasClick}
            onMouseMove={handleMouseMove}
            onMouseEnter={() => setIsHovering(true)}
            onMouseLeave={() => setIsHovering(false)}
            className="w-full cursor-crosshair border border-gray-600 rounded"
            style={{ maxHeight: '80vh', objectFit: 'contain' }}
          />

          {/* Zoom loupe — top-right corner of the frame */}
          {isHovering && (
            <div className="absolute top-2 right-2 pointer-events-none">
              <canvas
                ref={zoomCanvasRef}
                width={ZOOM_W}
                height={ZOOM_H}
                className="border-2 border-blue-400 rounded shadow-lg"
                style={{ width: ZOOM_W, height: ZOOM_H, display: 'block' }}
              />
              <p className="text-center text-xs text-blue-300 mt-0.5">×{ZOOM_FACTOR}</p>
            </div>
          )}

          {placed.length > 0 && (
            <ol className="mt-2 text-xs text-gray-400 space-y-0.5 columns-2">
              {placed.map((p, i) => {
                const ref_pt = REFERENCE_POINTS.find((r) => r.id === p.refId)!;
                return (
                  <li key={p.refId}>
                    <span style={{ color: GROUP_COLORS[ref_pt.group] }}>●</span>{' '}
                    {i + 1}. {pointLabel(ref_pt.id)}
                  </li>
                );
              })}
            </ol>
          )}
        </div>
      </div>
    );
  }
);

CourtPointPicker.displayName = 'CourtPointPicker';
export default CourtPointPicker;
