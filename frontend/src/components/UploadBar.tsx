import { useEffect, useState } from 'react';
import { useT } from '../i18n';
import { describeUpload, formatSeconds, type UploadProgress } from '../lib/uploadProgress';
import ProgressBar from './ui/ProgressBar';

export default function UploadBar({ progress, startedMs }: { progress: UploadProgress; startedMs: number }) {
  const t = useT();
  const [now, setNow] = useState(() => Date.now());
  // The clock keeps running when no progress event arrives (stalled upload, server checking the video).
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const d = describeUpload(progress.loaded, progress.total, startedMs, now);
  const mb = (b: number) => (b / 1024 ** 2).toFixed(0);
  return (
    <div className="space-y-1.5">
      <ProgressBar pct={d.pct} label={t.uploading} />
      <p className="text-xs text-ink-muted">
        {mb(progress.loaded)} / {mb(progress.total)} MB · {d.pct}% · {t.elapsed} {formatSeconds(d.elapsedS)}
        {d.remainingS !== null && d.pct < 100 && ` · ${t.remaining} ${formatSeconds(d.remainingS)}`}
      </p>
      {d.pct >= 100 && <p className="text-xs text-secondary-text">{t.checkingVideo}</p>}
    </div>
  );
}
