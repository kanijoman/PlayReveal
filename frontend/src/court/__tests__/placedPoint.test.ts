import { describe, expect, it } from 'vitest';
import { nextUnplaced, placePoint, type PlacedPoint } from '../placedPoint';
import { REFERENCE_POINTS } from '../referencePoints';

const BL: PlacedPoint = { refId: 'c_bl', pixel_x: 10, pixel_y: 20 };
const BR: PlacedPoint = { refId: 'c_br', pixel_x: 90, pixel_y: 20 };

describe('placePoint', () => {
  it('adds a point not placed yet at the end', () => {
    expect(placePoint([BL], 'm_c', 50, 40)).toEqual([BL, { refId: 'm_c', pixel_x: 50, pixel_y: 40 }]);
  });

  it('moves a placed point, which goes last: the numbering follows the clicks', () => {
    expect(placePoint([BL, BR], 'c_bl', 12, 22)).toEqual([BR, { refId: 'c_bl', pixel_x: 12, pixel_y: 22 }]);
  });

  it('does not change the points it is given', () => {
    const placed = [BL, BR];
    placePoint(placed, 'c_bl', 1, 1);
    expect(placed).toEqual([BL, BR]);
  });
});

describe('nextUnplaced', () => {
  it('is the first point of the catalogue not placed, other than the active one', () => {
    expect(nextUnplaced([BL], 'c_br')).toBe('c_tr');
    expect(nextUnplaced([], '')).toBe(REFERENCE_POINTS[0].id);
  });

  it('is null when every point is placed', () => {
    const all = REFERENCE_POINTS.map((r) => ({ refId: r.id, pixel_x: 0, pixel_y: 0 }));
    expect(nextUnplaced(all, 'c_bl')).toBeNull();
  });
});
