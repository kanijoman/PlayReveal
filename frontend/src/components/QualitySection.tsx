import { Link } from 'react-router-dom';
import { useT } from '../i18n';
import { calibrationUnverified, courtOfReport, courtSizeOfReport } from '../lib/calibrationVerdict';
import { formatSeconds } from '../lib/uploadProgress';

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-gray-800 rounded p-4">
      <p className="text-xs text-gray-400 mb-1 uppercase tracking-wide">{label}</p>
      <p className="text-lg font-semibold">{value}</p>
    </div>
  );
}

/** A number of the report as text; a dash if it is not there. */
function shown(value: unknown, text: (value: number) => string = String): string {
  return typeof value === 'number' ? text(value) : '—';
}

const percent = (digits: number) => (ratio: number) => `${(ratio * 100).toFixed(digits)}%`;

/** Why the positions are not to be trusted, or are not there, and what can be done about it. */
function CourtWarning({ gameId, message }: { gameId: string; message: string }) {
  const t = useT();
  return (
    <div className="text-sm text-yellow-400 bg-yellow-900/30 rounded px-3 py-2 mb-3">
      <p>{message}</p>
      <p className="mt-1 text-xs">
        <Link to={`/games/${gameId}/calibrate`} className="underline hover:text-yellow-200">{t.markCourt}</Link>
        {'. '}{t.markCourtHint}
      </p>
    </div>
  );
}

/** How much of the video shows again what had already been on air; nothing in a report from before it was looked for. */
function Replays({ report }: { report: Record<string, unknown> }) {
  const t = useT();
  const { replay_count: count, replay_seconds: seconds } = report;
  if (typeof count !== 'number' || typeof seconds !== 'number') return null;
  const lasting = count > 0 ? ` (${formatSeconds(Math.round(seconds))}), ${t.replaysLeftOut}` : '';
  return <p className="mt-1 text-xs text-gray-500">{`${t.replays}: ${count}${lasting}`}</p>;
}

interface Props {
  gameId: string;
  report: Record<string, unknown>;
  /** What the analysis had to say although it ended well. */
  warnings: string[];
}

/** What the quality report says of an analysis: how much was seen, where the positions come from and the warnings. */
export default function QualitySection({ gameId, report, warnings }: Props) {
  const t = useT();
  const court = courtOfReport(report);
  const courtSize = courtSizeOfReport(report);
  return (
    <section>
      <h2 className="text-sm font-semibold text-gray-400 uppercase mb-3">{t.qualityMetrics}</h2>
      {court.source === 'none' && <CourtWarning gameId={gameId} message={t.courtNotFound} />}
      {calibrationUnverified(report) && <CourtWarning gameId={gameId} message={t.calibrationUnverified} />}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-3">
        <MetricCard label={t.totalFrames} value={shown(report.total_frames)} />
        <MetricCard label={t.avgDetections} value={shown(report.avg_detections_per_frame, (n) => n.toFixed(1))} />
        <MetricCard label={t.avgConfidence} value={shown(report.avg_track_confidence, percent(0))} />
        <MetricCard label={t.ballVisibility} value={shown(report.ball_visibility_ratio, percent(0))} />
      </div>
      <p className="text-xs text-gray-500">
        {`${t.lostTrackRatio}: ${shown(report.lost_track_ratio, percent(1))}  |  `}
        {`${t.idSwitches}: ${shown(report.track_id_switch_count)}`}
        {court.source === 'automatic' && `  |  ${t.courtFoundInVideo}: ${shown(court.framesRatio, percent(1))}`}
        {courtSize && `  |  ${t.courtSize}: ${courtSize}`}
        {court.source === 'manual' && `  |  ${t.courtMarkedByHandLimit}`}
      </p>
      <Replays report={report} />
      {warnings.length > 0 && (
        <div className="mt-3 text-xs text-gray-400">
          <h3 className="font-semibold">{t.analysisWarnings}</h3>
          <ul className="list-disc pl-4">
            {warnings.map((warning) => <li key={warning}>{warning}</li>)}
          </ul>
        </div>
      )}
    </section>
  );
}
