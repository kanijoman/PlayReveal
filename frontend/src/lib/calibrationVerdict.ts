/**
 * What the user may do with a calibration, from the backend's verdict (#123).
 * The backend decides `validated` (leave-one-out error, RANSAC outliers); the web only reads it.
 * Pure, so it runs in node tests.
 */

/** The fields of HomographyPreviewResponse that the verdict needs. */
export interface CalibrationResult {
  reprojection_error: number | null;
  validated: boolean;
  outlier_indices: number[];
}

export type CalibrationQuality = 'verified' | 'rejected' | 'notVerifiable';

export interface CalibrationVerdict {
  quality: CalibrationQuality;
  canContinue: boolean;
  canSaveProfile: boolean;
  outlierIndices: number[];
}

export function calibrationVerdict(result: CalibrationResult): CalibrationVerdict {
  let quality: CalibrationQuality;
  if (result.validated) quality = 'verified';
  else if (result.reprojection_error === null) quality = 'notVerifiable';
  else quality = 'rejected';
  return {
    quality,
    canContinue: result.validated,
    canSaveProfile: result.validated,
    outlierIndices: result.outlier_indices,
  };
}
