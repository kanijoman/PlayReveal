import { useRef, useEffect, useState, forwardRef, useImperativeHandle } from 'react';
import { useT } from '../i18n';
import { clientToImagePx } from '../lib/canvasGeometry';
import { outlierMarks } from '../lib/calibrationVerdict';
import { toClickedPoints, type ClickedPoint, type PlacedPoint } from '../court/placedPoint';
import { REFERENCE_POINTS } from '../court/referencePoints';
import PlacedPointsLegend from './PlacedPointsLegend';
import PointSidebar from './PointSidebar';
import ZoomLoupe from './ZoomLoupe';
import { useFrameCanvas } from './useFrameCanvas';
import { useZoomLoupe } from './useZoomLoupe';

export type { ClickedPoint };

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
    const [activeId, setActiveId] = useState<string>(REFERENCE_POINTS[0].id);
    const [placed, setPlaced] = useState<PlacedPoint[]>([]);
    const [isHovering, setIsHovering] = useState(false);
    // The points of the last getPoints(): the outlier indices of a verdict refer to them (#123).
    const sentRef = useRef<PlacedPoint[]>([]);
    const t = useT();

    // Marks only while the points are the ones the verdict was about: an edit invalidates them.
    const { canvasRef, imgRef, frameFailed, redraw } = useFrameCanvas(frameUrl, placed, (pts) =>
      outlierMarks(pts, sentRef.current, outlierIndices),
    );
    const { zoomCanvasRef, drawZoom } = useZoomLoupe(canvasRef);

    useImperativeHandle(ref, () => ({
      getPoints: () => {
        sentRef.current = placed;
        return toClickedPoints(placed);
      },
      clearPoints: () => {
        redraw([]);
        setPlaced([]);
        setActiveId(REFERENCE_POINTS[0].id);
      },
    }));

    // A new verdict re-marks the points that are already on the canvas (#123).
    useEffect(() => {
      redraw(placed);
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [outlierIndices]);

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
      redraw(newPlaced);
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
      redraw(updated);
    }

    function clearAll() {
      if (!imgRef.current) return;
      setPlaced([]);
      redraw([]);
      setActiveId(REFERENCE_POINTS[0].id);
    }

    return (
      <div className="flex gap-4">
        <PointSidebar
          placed={placed}
          activeId={activeId}
          onSelect={setActiveId}
          onRemove={removePoint}
          onClearAll={clearAll}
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
