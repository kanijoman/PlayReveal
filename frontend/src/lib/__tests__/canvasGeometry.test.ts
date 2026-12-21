import { describe, expect, it } from 'vitest';
import { clientToImagePx, containRect, zoomSourceRect } from '../canvasGeometry';

// A canvas whose bitmap is 1920×1080 drawn with object-fit: contain in an 1000×800 box.
const NATURAL = { width: 1920, height: 1080 };

describe('containRect', () => {
  it('places the picture in the bands of a box taller than the image', () => {
    // scale = min(1000/1920, 800/1080): the width is the limit, so top and bottom bands appear.
    const r = containRect({ left: 0, top: 0, width: 1000, height: 800 }, NATURAL);
    expect(r).not.toBeNull();
    expect(r!.width).toBeCloseTo(1000);
    expect(r!.height).toBeCloseTo(562.5);
    expect(r!.left).toBeCloseTo(0);
    expect(r!.top).toBeCloseTo(118.75);
  });

  it('is the whole box when the aspect ratios match', () => {
    const r = containRect({ left: 10, top: 20, width: 960, height: 540 }, NATURAL);
    expect(r).toEqual({ left: 10, top: 20, width: 960, height: 540 });
  });

  it('is null for a box or an image with no size', () => {
    expect(containRect({ left: 0, top: 0, width: 0, height: 540 }, NATURAL)).toBeNull();
    expect(containRect({ left: 0, top: 0, width: 960, height: 540 }, { width: 0, height: 0 })).toBeNull();
  });
});

describe('clientToImagePx', () => {
  // Regression (#117): the click was scaled with the whole box, so a click on the left edge of
  // the picture was stored at x ≈ 260 px when the bands pushed the picture to the middle.
  it('maps the left edge of the picture to x = 0 when there are bands regression', () => {
    const box = { left: 0, top: 0, width: 1000, height: 800 };
    const left = 0;
    const middleHeight = 400; // centre of the picture vertically, in client pixels
    expect(clientToImagePx(left, middleHeight, box, NATURAL)).toEqual({ x: 0, y: 540 });
  });

  it('maps the centre of the picture to the centre of the image', () => {
    const box = { left: 0, top: 0, width: 1000, height: 800 };
    // The picture spans x 0..1000 and y 118.75..681.25: its centre is (500, 400).
    expect(clientToImagePx(500, 400, box, NATURAL)).toEqual({ x: 960, y: 540 });
  });

  it('is null in the bands above the picture', () => {
    const box = { left: 0, top: 0, width: 1000, height: 800 };
    expect(clientToImagePx(500, 50, box, NATURAL)).toBeNull();
  });

  it('keeps the pixel scale when there are no bands', () => {
    const box = { left: 0, top: 0, width: 960, height: 540 };
    expect(clientToImagePx(480, 270, box, NATURAL)).toEqual({ x: 960, y: 540 });
  });

  it('never returns the pixel past the last column or row', () => {
    const box = { left: 0, top: 0, width: 960, height: 540 };
    expect(clientToImagePx(960, 540, box, NATURAL)).toEqual({ x: 1919, y: 1079 });
  });
});

describe('zoomSourceRect (the loupe window over the main canvas)', () => {
  const loupe = { width: 200, height: 140 };

  it('centres the window on the pointer, ×4', () => {
    expect(zoomSourceRect(500, 300, { width: 1000, height: 600 }, loupe, 4)).toEqual({ x: 475, y: 282.5, width: 50, height: 35 });
  });

  it('keeps the window inside the bitmap at every edge', () => {
    const natural = { width: 1000, height: 600 };
    expect(zoomSourceRect(0, 0, natural, loupe, 4)).toMatchObject({ x: 0, y: 0 });
    expect(zoomSourceRect(1000, 600, natural, loupe, 4)).toMatchObject({ x: 950, y: 565 });
  });
});
