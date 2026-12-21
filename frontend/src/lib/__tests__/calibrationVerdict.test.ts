import { describe, expect, it } from 'vitest';
import { calibrationVerdict, type CalibrationResult } from '../calibrationVerdict';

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
