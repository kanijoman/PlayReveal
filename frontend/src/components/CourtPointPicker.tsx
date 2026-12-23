import { useRef, useEffect, useState, forwardRef, useImperativeHandle } from 'react';
import { useT } from '../i18n';
import { clientToImagePx } from '../lib/canvasGeometry';
import { indicesOf } from '../lib/benchCourt';
import { outlierMarks } from '../lib/calibrationVerdict';
import { toClickedPoints, type ClickedPoint, type PlacedPoint } from '../court/placedPoint';
import PlacedPointsLegend from './PlacedPointsLegend';
import PointSidebar from './PointSidebar';
import ZoomLoupe from './ZoomLoupe';
import { useFrameCanvas, type Polylines } from './useFrameCanvas';
import { usePlacedPoints } from './usePlacedPoints';
import { useZoomLoupe } from './useZoomLoupe';

export type { ClickedPoint };

export interface CourtPointPickerHandle {
  getPoints: () => ClickedPoint[];
  clearPoints: () => void;
}

const NO_OUTLIERS: number[] = [];
const NO_POINTS: PlacedPoint[] = [];
const NO_IDS: string[] = [];

interface Props {
  frameUrl: string;
  /** Placed points (in the order of getPoints) that disagree with the rest: drawn in red (#123). */
  outlierIndices?: number[];
  /** Points already on the frame when it opens (the saved ones, #183). */
  initialPoints?: PlacedPoint[];
  /** Hears the points after every change. */
  onPointsChange?: (placed: PlacedPoint[]) => void;
  /** The court the points define, drawn under them. */
  overlay?: Polylines;
  /** Points to ring in red by id (the ones that disagree with the others). */
  markedIds?: string[];
  /** Points to ring in dashed yellow by id: the others place them too loosely to check them (#185). */
  uncheckedIds?: string[];
}

const CourtPointPicker = forwardRef<CourtPointPickerHandle, Props>(
  ({ frameUrl, outlierIndices = NO_OUTLIERS, initialPoints = NO_POINTS, onPointsChange, overlay, markedIds = NO_IDS,
    uncheckedIds = NO_IDS }, ref) => {
    const { placed, activeId, setActiveId, place, remove, clear } = usePlacedPoints(initialPoints, onPointsChange);
    const [isHovering, setIsHovering] = useState(false);
    // The points of the last getPoints(): the outlier indices of a verdict refer to them (#123).
    const sentRef = useRef<PlacedPoint[]>([]);
    const t = useT();

    // Marks only while the points are the ones the verdict was about: an edit invalidates them.
    const { canvasRef, imgRef, frameFailed, redraw } = useFrameCanvas(
      frameUrl,
      placed,
      (pts) => [...outlierMarks(pts, sentRef.current, outlierIndices), ...indicesOf(pts, markedIds)],
      overlay,
      (pts) => indicesOf(pts, uncheckedIds),
    );
    const { zoomCanvasRef, drawZoom } = useZoomLoupe(canvasRef);

    useImperativeHandle(ref, () => ({
      getPoints: () => {
        sentRef.current = placed;
        return toClickedPoints(placed);
      },
      clearPoints: () => redraw(clear()),
    }));

    // A new verdict or a new court re-marks the points that are already on the canvas (#123, #183).
    useEffect(() => {
      redraw(placed);
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [outlierIndices, overlay, markedIds, uncheckedIds]);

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
      redraw(place(pt.x, pt.y));
      // Redraw zoom after placing so the dot appears in it too
      setTimeout(() => drawZoom(pt.x, pt.y), 0);
    }

    return (
      <div className="flex gap-4">
        <PointSidebar
          placed={placed}
          activeId={activeId}
          onSelect={setActiveId}
          onRemove={(refId) => imgRef.current && redraw(remove(refId))}
          onClearAll={() => imgRef.current && redraw(clear())}
        />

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
          {isHovering && <ZoomLoupe canvasRef={zoomCanvasRef} />}
          <PlacedPointsLegend placed={placed} />
        </div>
      </div>
    );
  }
);

CourtPointPicker.displayName = 'CourtPointPicker';
export default CourtPointPicker;
