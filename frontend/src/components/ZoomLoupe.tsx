import type { Ref } from 'react';
import { ZOOM } from '../lib/canvasGeometry';

/** The magnifier in the top-right corner of the frame; painted through `useZoomLoupe`. */
export default function ZoomLoupe({ canvasRef }: { canvasRef: Ref<HTMLCanvasElement> }) {
  return (
    <div className="absolute top-2 right-2 pointer-events-none">
      <canvas
        ref={canvasRef}
        width={ZOOM.width}
        height={ZOOM.height}
        className="border-2 border-accent rounded shadow-lg"
        style={{ width: ZOOM.width, height: ZOOM.height, display: 'block' }}
      />
      <p className="text-center text-xs text-secondary-text mt-0.5">×{ZOOM.factor}</p>
    </div>
  );
}
