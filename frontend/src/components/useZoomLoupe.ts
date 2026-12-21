import { useCallback, useRef, type RefObject } from 'react';
import { ZOOM, zoomSourceRect } from '../lib/canvasGeometry';

/** The loupe canvas and the function that paints the area around a bitmap pixel of `mainCanvas`. */
export function useZoomLoupe(mainCanvas: RefObject<HTMLCanvasElement | null>) {
  const zoomCanvasRef = useRef<HTMLCanvasElement>(null);

  const drawZoom = useCallback(
    (px: number, py: number) => {
      const zCanvas = zoomCanvasRef.current;
      const main = mainCanvas.current;
      const ctx = zCanvas?.getContext('2d');
      if (!zCanvas || !main || !ctx) return;
      const src = zoomSourceRect(px, py, { width: main.width, height: main.height });
      ctx.clearRect(0, 0, ZOOM.width, ZOOM.height);
      ctx.drawImage(main, src.x, src.y, src.width, src.height, 0, 0, ZOOM.width, ZOOM.height);

      // Red crosshairs at centre
      ctx.strokeStyle = 'rgba(255, 50, 50, 0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ZOOM.width / 2, 0);
      ctx.lineTo(ZOOM.width / 2, ZOOM.height);
      ctx.moveTo(0, ZOOM.height / 2);
      ctx.lineTo(ZOOM.width, ZOOM.height / 2);
      ctx.stroke();
    },
    [mainCanvas],
  );

  return { zoomCanvasRef, drawZoom };
}
