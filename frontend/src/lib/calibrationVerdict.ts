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

/** Where the positions of an analysis come from; `unknown` in a report from before it said so. */
export type CourtSource = 'automatic' | 'manual' | 'none' | 'unknown';

/** What the court found in the video measures (#191), as text; null if it was not measured: one marked by hand is taken for official. */
export function courtSizeOfReport(report: Record<string, unknown>): string | null {
  const { calibration_source: source, court_length_m: length, court_width_m: width } = report;
  if (source !== 'automatic' || typeof length !== 'number' || typeof width !== 'number') return null;
  return `${Number(length.toFixed(1))} × ${Number(width.toFixed(1))} m`;
}

/** What the quality report says of the court (#20): its source and the part of the frames in which it is known. */
export function courtOfReport(report: Record<string, unknown>): { source: CourtSource; framesRatio: number | null } {
  const { calibration_source: source, court_frames_ratio: ratio } = report;
  const framesRatio = typeof ratio === 'number' ? ratio : null;
  if (source === 'automatic' || source === 'manual') return { source, framesRatio };
  return { source: source === null ? 'none' : 'unknown', framesRatio };
}
