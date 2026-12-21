/**
 * Geometry of a canvas drawn with `object-fit: contain`: the bitmap keeps its aspect ratio and
 * is centred in its box, leaving bands where nothing is painted. Pure (no DOM), so it runs in
 * node tests. A click must be scaled with the painted rectangle, not with the whole box (#117).
 */

export interface Size {
  width: number;
  height: number;
}

export interface Box extends Size {
  left: number;
  top: number;
}

/** The rectangle (CSS px) where a bitmap of `natural` size is painted inside `box`; null if degenerate. */
export function containRect(box: Box, natural: Size): Box | null {
  if (!(natural.width > 0 && natural.height > 0 && box.width > 0 && box.height > 0)) return null;
  const scale = Math.min(box.width / natural.width, box.height / natural.height);
  const width = natural.width * scale;
  const height = natural.height * scale;
  return {
    left: box.left + (box.width - width) / 2,
    top: box.top + (box.height - height) / 2,
    width,
    height,
  };
}

/**
 * Client coordinates → integer bitmap pixels. Null when the point is in a band, outside the
 * painted picture: the user did not click the frame.
 */
export function clientToImagePx(
  clientX: number,
  clientY: number,
  box: Box,
  natural: Size,
): { x: number; y: number } | null {
  const rect = containRect(box, natural);
  if (!rect) return null;
  const u = (clientX - rect.left) / rect.width;
  const v = (clientY - rect.top) / rect.height;
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  return {
    x: Math.min(natural.width - 1, Math.floor(u * natural.width)),
    y: Math.min(natural.height - 1, Math.floor(v * natural.height)),
  };
}

/** Size of the loupe canvas (CSS px) and its magnification over the main canvas. */
export const ZOOM = { width: 200, height: 140, factor: 4 } as const;

/**
 * The window of the main bitmap the loupe magnifies: centred on the pointer (bitmap px) and kept
 * inside the bitmap so the loupe never shows what is outside the frame.
 */
export function zoomSourceRect(
  px: number,
  py: number,
  natural: Size,
  loupe: Size = ZOOM,
  factor: number = ZOOM.factor,
): { x: number; y: number; width: number; height: number } {
  const width = loupe.width / factor;
  const height = loupe.height / factor;
  return {
    x: Math.max(0, Math.min(px - width / 2, natural.width - width)),
    y: Math.max(0, Math.min(py - height / 2, natural.height - height)),
    width,
    height,
  };
}
