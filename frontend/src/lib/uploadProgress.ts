export interface UploadProgress {
  loaded: number;
  total: number;
}

export interface UploadDescription {
  pct: number;
  elapsedS: number;
  /** null while it cannot be estimated (nothing sent yet). */
  remainingS: number | null;
}

/** Percentage, elapsed and estimated remaining seconds of an upload started at *startedMs*. */
export function describeUpload(loaded: number, total: number, startedMs: number, nowMs: number): UploadDescription {
  const elapsedS = Math.max(0, Math.round((nowMs - startedMs) / 1000));
  if (total <= 0) return { pct: 0, elapsedS, remainingS: null };
  const pct = Math.min(100, Math.round((loaded / total) * 100));
  if (loaded <= 0 || elapsedS <= 0) return { pct, elapsedS, remainingS: loaded >= total ? 0 : null };
  const remainingS = Math.max(0, Math.round((elapsedS * (total - loaded)) / loaded));
  return { pct, elapsedS, remainingS };
}

/** mm:ss (or h:mm:ss) for a number of seconds. */
export function formatSeconds(s: number): string {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = String(m).padStart(h > 0 ? 2 : 1, '0');
  return `${h > 0 ? `${h}:` : ''}${mm}:${String(sec).padStart(2, '0')}`;
}
