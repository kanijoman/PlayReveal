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

/** A point placed on the frame, as the picker keeps it. */
export interface PlacedPointLike {
  refId: string;
  pixel_x: number;
  pixel_y: number;
}

/**
 * The outlier indices refer to the points that were sent. They only mark the right points while
 * the current ones are exactly those, in the same order; any edit invalidates the marks.
 */
export function outlierMarks(
  current: PlacedPointLike[],
  sent: PlacedPointLike[],
  indices: number[],
): number[] {
  const same =
    current.length === sent.length &&
    current.every(
      (p, i) => p.refId === sent[i].refId && p.pixel_x === sent[i].pixel_x && p.pixel_y === sent[i].pixel_y,
    );
  return same ? indices : [];
}

/**
 * The quality report says the homography of the analysis was not verified (#153). Only an explicit
 * `false` counts: null/absent is a report without calibration or from before the field existed.
 */
export function calibrationUnverified(report: Record<string, unknown>): boolean {
  return report.calibration_validated === false;
}
