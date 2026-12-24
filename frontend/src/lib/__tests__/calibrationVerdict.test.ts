import { describe, expect, it } from 'vitest';
import {
  calibrationUnverified, calibrationVerdict, courtOfReport, outlierMarks, type CalibrationResult,
} from '../calibrationVerdict';

const verified: CalibrationResult = { reprojection_error: 0.04, validated: true, outlier_indices: [] };

describe('calibrationVerdict', () => {
  it('a validated calibration can continue and be saved as a profile', () => {
    const v = calibrationVerdict(verified);
    expect(v.quality).toBe('verified');
    expect(v.canContinue).toBe(true);
    expect(v.canSaveProfile).toBe(true);
  });

  // Regression (#123): the web decided with its own thresholds on an error measured on the points
  // of the fit, so a mis-click with four points was "excellent". The backend decides now.
  it('a calibration the backend did not validate cannot continue, whatever the error regression', () => {
    const v = calibrationVerdict({ reprojection_error: 0.2, validated: false, outlier_indices: [] });
    expect(v.quality).toBe('rejected');
    expect(v.canContinue).toBe(false);
    expect(v.canSaveProfile).toBe(false);
  });

  it('four points are not verifiable: no error to show, and nothing to continue with', () => {
    const v = calibrationVerdict({ reprojection_error: null, validated: false, outlier_indices: [] });
    expect(v.quality).toBe('notVerifiable');
    expect(v.canContinue).toBe(false);
  });

  it('passes the mis-clicked points through so the picker can mark them', () => {
    const v = calibrationVerdict({ reprojection_error: 3.1, validated: false, outlier_indices: [2] });
    expect(v.outlierIndices).toEqual([2]);
  });
});

// Regression (review of #152): the marks are indices into the points that were sent. Moving or
// removing a point reorders them, and the red ring landed on another point.
describe('outlierMarks', () => {
  const sent = [
    { refId: 'c_bl', pixel_x: 10, pixel_y: 10 },
    { refId: 'c_br', pixel_x: 90, pixel_y: 10 },
    { refId: 'c_tr', pixel_x: 90, pixel_y: 60 },
  ];

  it('keeps the marks while the points are the ones that were sent', () => {
    expect(outlierMarks([...sent], sent, [2])).toEqual([2]);
  });

  it('drops them when a point is moved regression', () => {
    const moved = [sent[0], sent[1], { ...sent[2], pixel_x: 95 }];
    expect(outlierMarks(moved, sent, [2])).toEqual([]);
  });

  it('drops them when a point is removed or re-placed (the order changes) regression', () => {
    expect(outlierMarks([sent[0], sent[2]], sent, [2])).toEqual([]);
    expect(outlierMarks([sent[1], sent[2], sent[0]], sent, [2])).toEqual([]);
  });
});

describe('calibrationUnverified', () => {
  it.each([
    [{ calibration_validated: false }, true],
    [{ calibration_validated: true }, false],
    [{ calibration_validated: null }, false],
    [{}, false],
  ])('%j → %s', (report, expected) => {
    expect(calibrationUnverified(report)).toBe(expected);
  });
});

describe('courtOfReport', () => {
  it.each([
    [{ calibration_source: 'automatic', court_frames_ratio: 0.98 }, { source: 'automatic', framesRatio: 0.98 }],
    [{ calibration_source: 'manual', court_frames_ratio: 1 }, { source: 'manual', framesRatio: 1 }],
    [{ calibration_source: null, court_frames_ratio: 0 }, { source: 'none', framesRatio: 0 }],
    // A report from before the analysis looked for the court does not say that there was none.
    [{ calibration_validated: true }, { source: 'unknown', framesRatio: null }],
  ])('%j → %j', (report, expected) => {
    expect(courtOfReport(report)).toEqual(expected);
  });
});
