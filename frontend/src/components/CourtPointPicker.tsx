import { useRef, useEffect, useState, forwardRef, useImperativeHandle } from 'react';
import { useLang, useT } from '../i18n';
import { clientToImagePx } from '../lib/canvasGeometry';

/**
 * FIBA standard court: 28 m × 15 m.
 * Origin: bottom-left corner (x=0, y=0). x → length axis, y → width axis.
 *
 * Reference points catalogue — user can pick any ≥ 4 visible ones.
 * Grouped by zone so the UI can render them clearly.
 */
export interface RefPoint {
  id: string;
  label: string;
  group: string;
  x_m: number;
  y_m: number;
}

export const REFERENCE_POINTS: RefPoint[] = [
  // ── Corners ────────────────────────────────────────────────────────────
  { id: 'c_bl', group: 'Corners',           label: 'Bottom-left corner',            x_m:  0,    y_m:  0    },
  { id: 'c_br', group: 'Corners',           label: 'Bottom-right corner',           x_m: 28,    y_m:  0    },
  { id: 'c_tr', group: 'Corners',           label: 'Top-right corner',              x_m: 28,    y_m: 15    },
  { id: 'c_tl', group: 'Corners',           label: 'Top-left corner',               x_m:  0,    y_m: 15    },

  // ── Midcourt ───────────────────────────────────────────────────────────
  { id: 'm_bl', group: 'Midcourt',          label: 'Midcourt line – bottom',        x_m: 14,    y_m:  0    },
  { id: 'm_br', group: 'Midcourt',          label: 'Midcourt line – top',           x_m: 14,    y_m: 15    },

  // ── Elbows: free-throw lane sides (FIBA key 4.90 m wide: y = 5.05 / 9.95) ──
  // Keep in sync with playreveal/court/landmarks.py (tests/unit/test_court_landmarks.py)
  // Left basket (x=0 end)
  { id: 'ft_l_b', group: 'Elbow (left)',  label: 'Left elbow – bottom', x_m:  5.8,  y_m:  5.05 },
  { id: 'ft_l_t', group: 'Elbow (left)',  label: 'Left elbow – top',    x_m:  5.8,  y_m:  9.95 },

  // Right basket (x=28 end)
  { id: 'ft_r_b', group: 'Elbow (right)', label: 'Right elbow – bottom', x_m: 22.2,  y_m:  5.05 },
  { id: 'ft_r_t', group: 'Elbow (right)', label: 'Right elbow – top',    x_m: 22.2,  y_m:  9.95 },

  // ── Paint area — baseline corners only (foul-line corners = elbows above) ──
  { id: 'ln_l_bb', group: 'Paint (left)',  label: 'Left paint – baseline bottom',  x_m:  0,   y_m:  5.05 },
  { id: 'ln_l_bt', group: 'Paint (left)',  label: 'Left paint – baseline top',     x_m:  0,   y_m:  9.95 },

  { id: 'ln_r_bb', group: 'Paint (right)', label: 'Right paint – baseline bottom', x_m: 28,   y_m:  5.05 },
  { id: 'ln_r_bt', group: 'Paint (right)', label: 'Right paint – baseline top',    x_m: 28,   y_m:  9.95 },

  // ── 3-point line corners (left, where arc meets baseline) ──────────────
  // FIBA: 3pt arc 6.75 m from the basket centre (x=1.575, y=7.5); the straight
  // corner lines run 0.90 m from the sidelines and meet the baseline at y = 0.9 / 14.1
  { id: '3p_l_b',  group: '3-point (left)',  label: '3pt corner – left bottom',     x_m:  0,    y_m:  0.9  },
  { id: '3p_l_t',  group: '3-point (left)',  label: '3pt corner – left top',        x_m:  0,    y_m: 14.1  },

  // ── 3-point line corners (right) ───────────────────────────────────────
  { id: '3p_r_b',  group: '3-point (right)', label: '3pt corner – right bottom',    x_m: 28,    y_m:  0.9  },
  { id: '3p_r_t',  group: '3-point (right)', label: '3pt corner – right top',       x_m: 28,    y_m: 14.1  },

];

/** Colour per group for the dot rendered on canvas */
const GROUP_COLORS: Record<string, string> = {
  'Corners':        '#f97316',  // orange
  'Midcourt':       '#a78bfa',  // violet
  'Elbow (left)':   '#34d399',  // emerald
  'Elbow (right)':  '#34d399',
  'Paint (left)':   '#60a5fa',  // blue
  'Paint (right)':  '#60a5fa',
  '3-point (left)': '#fbbf24',  // amber
  '3-point (right)':'#fbbf24',
};

// ── Translations ──────────────────────────────────────────────────────────────

const ES_GROUPS: Record<string, string> = {
  'Corners':        'Esquinas',
  'Midcourt':       'Línea central',
  'Elbow (left)':   'Codos (izq.)',
  'Elbow (right)':  'Codos (der.)',
  'Paint (left)':   'Zona (izq.)',
  'Paint (right)':  'Zona (der.)',
  '3-point (left)': 'Triple (izq.)',
  '3-point (right)':'Triple (der.)',
};

const ES_LABELS: Record<string, string> = {
  c_bl:    'Esquina inf. izquierda',
  c_br:    'Esquina inf. derecha',
  c_tr:    'Esquina sup. derecha',
  c_tl:    'Esquina sup. izquierda',
  m_bl:    'Línea central – abajo',
  m_br:    'Línea central – arriba',
  ft_l_b:  'Codo izq. inferior',
  ft_l_t:  'Codo izq. superior',
  ft_r_b:  'Codo der. inferior',
  ft_r_t:  'Codo der. superior',
  ln_l_bb: 'Zona izq. – fondo inferior',
  ln_l_bt: 'Zona izq. – fondo superior',
  ln_r_bb: 'Zona der. – fondo inferior',
  ln_r_bt: 'Zona der. – fondo superior',
  '3p_l_b':  'Triple – izq. inferior',
  '3p_l_t':  'Triple – izq. superior',
  '3p_r_b':  'Triple – der. inferior',
  '3p_r_t':  'Triple – der. superior',
};

const UI_STRINGS = {
  es: {
    hint: 'Selecciona un punto y haz clic en el encuadre. Mín. 4 puntos visibles.',
    perspectiveNote: 'Izquierda y derecha se refieren al lado del vídeo tal como lo ves tú como espectador, no al sentido del ataque.',
    clickFrame: '← clic en el frame',
    reclickMove: '← clic para mover',
    needFour: '— necesitas al menos 4',
    ready: '— listo para calcular',
    clearAll: 'Borrar todos los puntos',
  },
  en: {
    hint: 'Select a point below, then click its position on the frame. Place ≥ 4 visible points.',
    perspectiveNote: 'Left and right refer to the video sides as seen by you, the viewer — not relative to the direction of play.',
    clickFrame: '← click frame',
    reclickMove: '← re-click to move',
    needFour: '— need at least 4',
    ready: '— ready to calculate',
    clearAll: 'Clear all points',
  },
} as const;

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

interface Props {
  frameUrl: string;
  /** Placed points (in the order of getPoints) that disagree with the rest: drawn in red (#123). */
  outlierIndices?: number[];
}

const CourtPointPicker = forwardRef<CourtPointPickerHandle, Props>(
  ({ frameUrl, outlierIndices = [] }, ref) => {
    const { lang } = useLang();
    const ui = UI_STRINGS[lang];

    const canvasRef = useRef<HTMLCanvasElement>(null);
    const zoomCanvasRef = useRef<HTMLCanvasElement>(null);
    const imgRef = useRef<HTMLImageElement | null>(null);
    const [activeId, setActiveId] = useState<string>(REFERENCE_POINTS[0].id);
    const [placed, setPlaced] = useState<PlacedPoint[]>([]);
    const [isHovering, setIsHovering] = useState(false);
    const [frameFailed, setFrameFailed] = useState(false);
    const t = useT();

    /** Translate a group name */
    function groupLabel(g: string) {
      return lang === 'es' ? (ES_GROUPS[g] ?? g) : g;
    }
    /** Translate a point label by id */
    function pointLabel(id: string, fallback: string) {
      return lang === 'es' ? (ES_LABELS[id] ?? fallback) : fallback;
    }

    useImperativeHandle(ref, () => ({
      getPoints: () =>
        placed.map((p) => {
          const ref_pt = REFERENCE_POINTS.find((r) => r.id === p.refId)!;
          return {
            pixel_x: p.pixel_x,
            pixel_y: p.pixel_y,
            court_x_m: ref_pt.x_m,
            court_y_m: ref_pt.y_m,
          };
        }),
      clearPoints: () => {
        if (imgRef.current) redraw([], imgRef.current);
        setPlaced([]);
        setActiveId(REFERENCE_POINTS[0].id);
      },
    }));

    // A new verdict re-marks the points that are already on the canvas (#123).
    const outlierKey = outlierIndices.join(',');
    useEffect(() => {
      if (imgRef.current) redraw(placed, imgRef.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [outlierKey]);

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

      pts.forEach((p, i) => {
        const ref_pt = REFERENCE_POINTS.find((r) => r.id === p.refId);
        const color = GROUP_COLORS[ref_pt?.group ?? ''] ?? '#f97316';
        const outlier = outlierIndices.includes(i);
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
          <p className="text-xs text-gray-400 mb-1">{ui.hint}</p>
          <p className="text-xs text-yellow-500/80 italic mb-2">{ui.perspectiveNote}</p>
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
                          {pointLabel(refPt.id, refPt.label)}
                        </span>
                      </span>
                      <span className="flex items-center gap-1 shrink-0">
                        {isPlaced && (
                          <button
                            type="button"
                            onClick={(e) => { e.stopPropagation(); removePoint(refPt.id); }}
                            className="text-red-400 hover:text-red-300 ml-1"
                            title="Remove"
                          >
                            ✕
                          </button>
                        )}
                        {isActive && !isPlaced && (
                          <span className="text-blue-400">{ui.clickFrame}</span>
                        )}
                        {isActive && isPlaced && (
                          <span className="text-yellow-400">{ui.reclickMove}</span>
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
            {placed.length < 4 ? ` ${ui.needFour}` : ` ${ui.ready}`}
          </div>

          {placed.length > 0 && (
            <button
              type="button"
              onClick={clearAll}
              className="text-red-400 hover:text-red-300 text-xs"
            >
              {ui.clearAll}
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
                    {i + 1}. {pointLabel(ref_pt.id, ref_pt.label)}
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
