import { describe, expect, it } from 'vitest';
import type { BenchCourtClipResponse, CourtCheck, CourtOverlayResponse } from '../../api/types';
import {
  annotatedFrames, checkOf, indicesOf, samePoints, stepFrame, toPlaced, toPointMap, unsavedAfter, verdictOf,
} from '../benchCourt';

describe('saved points and placed points (#183)', () => {
  it('the saved points come back in the order of the catalogue', () => {
    expect(toPlaced({ m_c: [5, 6], c_bl: [1, 2] })).toEqual([
      { refId: 'c_bl', pixel_x: 1, pixel_y: 2 },
      { refId: 'm_c', pixel_x: 5, pixel_y: 6 },
    ]);
  });

  it('a saved point the catalogue does not know is kept, after the others: saving again must not lose it', () => {
    expect(toPlaced({ zz: [3, 4], c_bl: [1, 2] }).map((p) => p.refId)).toEqual(['c_bl', 'zz']);
  });

  it('the placed points go to the API as id -> [x, y], and come back the same', () => {
    const points = { c_bl: [1.5, 2] as [number, number], m_c: [5, 6] as [number, number] };
    expect(toPointMap(toPlaced(points))).toEqual(points);
  });
});

describe('samePoints', () => {
  const saved = { c_bl: [1, 2] as [number, number], m_c: [5, 6] as [number, number] };

  it('the same points in another order are not a change', () => {
    expect(samePoints({ m_c: [5, 6], c_bl: [1, 2] }, saved)).toBe(true);
  });

  it('a point moved, added or removed is a change', () => {
    expect(samePoints({ c_bl: [1, 3], m_c: [5, 6] }, saved)).toBe(false);
    expect(samePoints({ ...saved, c_br: [9, 9] }, saved)).toBe(false);
    expect(samePoints({ c_bl: [1, 2] }, saved)).toBe(false);
  });
});

describe('unsavedAfter', () => {
  const sent = { c_bl: [1, 2] as [number, number] };

  it('keeps the edits made while the points were being saved regression', () => {
    const meanwhile = { c_bl: [1, 9] as [number, number] };
    expect(unsavedAfter(meanwhile, sent)).toBe(meanwhile);
  });

  it('has nothing left to save when the points are still those sent', () => {
    expect(unsavedAfter({ c_bl: [1, 2] }, sent)).toBeNull();
    expect(unsavedAfter(null, sent)).toBeNull();
  });
});

describe('checkOf', () => {
  const overlay: CourtOverlayResponse = {
    status: 'ok', lines: [], residuals: { c_bl: 1 }, deviating: [], check: 'agree', unchecked: [],
  };
  const checked = { points: { c_bl: [1, 2] as [number, number] }, overlay };

  it('is what the server said of these points', () => {
    expect(checkOf(checked, { c_bl: [1, 2] })).toBe(overlay);
  });

  it('says nothing of points moved since: the last verdict was about others regression', () => {
    expect(checkOf(checked, { c_bl: [1, 60] })).toBeUndefined();
    expect(checkOf(undefined, {})).toBeUndefined();
  });
});

describe('stepFrame', () => {
  const frames = [7, 20, 33];

  it('goes to the next and the previous frame of the list', () => {
    expect(stepFrame(frames, 20, 1)).toBe(33);
    expect(stepFrame(frames, 20, -1)).toBe(7);
  });

  it('stays at the ends of the list', () => {
    expect(stepFrame(frames, 33, 1)).toBe(33);
    expect(stepFrame(frames, 7, -1)).toBe(7);
  });

  it('starts at the first frame when the current one is not listed, and has none for an empty list', () => {
    expect(stepFrame(frames, 99, 1)).toBe(7);
    expect(stepFrame([], 7, 1)).toBeNull();
  });
});

describe('annotatedFrames', () => {
  it('counts the frames with points saved', () => {
    const clip: BenchCourtClipResponse = {
      clip_id: 'c1', width: 1280, height: 720,
      frames: [{ frame: 7, points: 9, extracted: true }, { frame: 20, points: 0, extracted: true }],
    };
    expect(annotatedFrames(clip)).toBe(1);
  });
});

describe('indicesOf', () => {
  it('gives where the named points are among the placed ones (the marks of the canvas)', () => {
    const placed = toPlaced({ c_bl: [1, 2], m_c: [5, 6], m_bl: [3, 4] });
    expect(indicesOf(placed, ['m_bl', 'zz'])).toEqual([1]);
  });
});

describe('verdictOf (#185)', () => {
  // A court is only checked with five points or more: the ones the panel lists.
  const PLACED = ['ft_r_t', 'ft_r_b', 'ln_r_bt', 'ln_r_bb', '3p_r_c'];
  const drawn = (check: CourtCheck | null, unchecked: string[] = []): CourtOverlayResponse => ({
    status: 'ok', lines: [], residuals: Object.fromEntries(PLACED.map((id) => [id, 2])), deviating: [],
    check, unchecked,
  });

  it('says every point agrees only when the others check every one of them', () => {
    expect(verdictOf(drawn('agree'))).toBe('agree');
    expect(verdictOf(drawn('agree', ['ln_r_bb']))).toBe('agreePartly');
  });

  it('does not say the points agree when the others check none of them (claret-tgn-1, frame 1876)', () => {
    expect(verdictOf(drawn('agree', [...PLACED].reverse()))).toBe('agreeUnchecked');
  });

  it('keeps the other verdicts as the server gives them', () => {
    expect(verdictOf(drawn('unclear'))).toBe('unclear');
    expect(verdictOf(drawn('deviating', ['ln_r_bb']))).toBe('deviating');
    expect(verdictOf(drawn('exact'))).toBe('exact');
  });
});
