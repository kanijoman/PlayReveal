import { useParams, Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { getGame, getAnalysisStatus } from '../api/games';
import { useT } from '../i18n';

function MetricCard({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="bg-gray-800 rounded p-4">
      <p className="text-xs text-gray-400 mb-1 uppercase tracking-wide">{label}</p>
      <p className="text-lg font-semibold">{value}</p>
    </div>
  );
}

export default function Report() {
  const t = useT();
  const { id } = useParams<{ id: string }>();

  const { data: game } = useQuery({
    queryKey: ['games', id],
    queryFn: () => getGame(id!),
    enabled: !!id,
  });

  const { data: status } = useQuery({
    queryKey: ['analysis-status', id],
    queryFn: () => getAnalysisStatus(id!),
    enabled: !!id,
  });

  if (!id) return null;

  const report = status?.quality_report as Record<string, unknown> | null;

  return (
    <div className="p-6">
      <div className="flex items-center justify-between mb-6">
        <div>
          <Link to="/" className="text-blue-400 text-sm hover:underline">{t.backToDashboard}</Link>
          <h1 className="text-2xl font-bold mt-1">{game?.name ?? t.gameReport}</h1>
        </div>
        <span className="bg-emerald-600 text-white text-xs px-2 py-1 rounded">{t.statusDone}</span>
      </div>

      {report ? (
        <div>
          <h2 className="text-sm font-semibold text-gray-400 uppercase mb-3">{t.qualityMetrics}</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
            <MetricCard
              label={t.totalFrames}
              value={String(report.total_frames ?? '—')}
            />
            <MetricCard
              label={t.avgDetections}
              value={
                typeof report.avg_detections_per_frame === 'number'
                  ? report.avg_detections_per_frame.toFixed(1)
                  : '—'
              }
            />
            <MetricCard
              label={t.avgConfidence}
              value={
                typeof report.avg_track_confidence === 'number'
                  ? `${(report.avg_track_confidence * 100).toFixed(0)}%`
                  : '—'
              }
            />
            <MetricCard
              label={t.ballVisibility}
              value={
                typeof report.ball_visibility_ratio === 'number'
                  ? `${(report.ball_visibility_ratio * 100).toFixed(0)}%`
                  : '—'
              }
            />
          </div>

          <p className="text-xs text-gray-500">
            {t.lostTrackRatio}:{' '}
            {typeof report.lost_track_ratio === 'number'
              ? `${(report.lost_track_ratio * 100).toFixed(1)}%`
              : '—'}
            {'  |  '}
            {t.idSwitches}: {String(report.track_id_switch_count ?? '—')}
          </p>
        </div>
      ) : (
        <p className="text-gray-500">{t.noReport}</p>
      )}

      {game?.timeline_path && (
        <div className="mt-6 p-4 bg-gray-800 rounded text-sm">
          <p className="text-gray-400 text-xs uppercase mb-1">Output File</p>
          <code className="text-green-400 break-all">{game.timeline_path}</code>
        </div>
      )}
    </div>
  );
}
