import { useRef, useMemo, useState } from 'react';
import { useParams, Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { getGame, getQualityReport, getTimeline } from '../api/games';
import type { TrackRecord } from '../api/types';
import { useT } from '../i18n';
import { detectionClassLabel, gameStatusLabel } from '../lib/enumLabels';

interface TrackSummary {
  track_id: number;
  detection_class: string;
  frame_count: number;
  first_timestamp_ms: number;
  avg_velocity: number;
}

function buildTrackSummaries(records: TrackRecord[]): TrackSummary[] {
  const map = new Map<number, { class: string; count: number; first_ms: number; vel_sum: number }>();
  for (const r of records) {
    const entry = map.get(r.track_id);
    if (!entry) {
      map.set(r.track_id, {
        class: r.detection_class,
        count: 1,
        first_ms: r.timestamp_ms,
        vel_sum: r.velocity_ms,
      });
    } else {
      entry.count++;
      entry.vel_sum += r.velocity_ms;
      if (r.timestamp_ms < entry.first_ms) entry.first_ms = r.timestamp_ms;
    }
  }
  return Array.from(map.entries())
    .map(([id, e]) => ({
      track_id: id,
      detection_class: e.class,
      frame_count: e.count,
      first_timestamp_ms: e.first_ms,
      avg_velocity: e.count > 0 ? e.vel_sum / e.count : 0,
    }))
    .sort((a, b) => a.first_timestamp_ms - b.first_timestamp_ms);
}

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
  const videoRef = useRef<HTMLVideoElement>(null);
  const [selectedMs, setSelectedMs] = useState<number | null>(null);

  const { data: game } = useQuery({
    queryKey: ['games', id],
    queryFn: () => getGame(id!),
    enabled: !!id,
  });

  const { data: report } = useQuery({
    queryKey: ['quality-report', id],
    queryFn: () => getQualityReport(id!),
    enabled: !!id,
    retry: false,
  });

  const { data: timeline, isLoading: timelineLoading } = useQuery({
    queryKey: ['timeline', id],
    queryFn: () => getTimeline(id!),
    enabled: !!id && !!game?.timeline_path,
    retry: false,
  });

  const trackSummaries = useMemo(
    () => (timeline ? buildTrackSummaries(timeline.records) : []),
    [timeline],
  );

  const videoUrl = game?.video_filename ? `/media/${id}/${game.video_filename}` : null;
  const csvUrl = `/media/${id}/tracks.csv`;

  function seekTo(ms: number) {
    setSelectedMs(ms);
    if (videoRef.current) {
      try {
        videoRef.current.currentTime = ms / 1000;
        videoRef.current.play().catch(() => {/* browser may block autoplay */});
      } catch {
        // video format not supported — selectedMs still shows timestamp
      }
      videoRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }

  if (!id) return null;

  return (
    <div className="p-6 space-y-8">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <Link to="/" className="text-blue-400 text-sm hover:underline">{t.backToDashboard}</Link>
          <h1 className="text-2xl font-bold mt-1">{game?.name ?? t.gameReport}</h1>
        </div>
        <div className="flex items-center gap-3">
          {game?.timeline_path && (
            <a
              href={csvUrl}
              download
              className="text-sm bg-gray-700 hover:bg-gray-600 text-white px-3 py-1.5 rounded"
            >
              ↓ {t.exportCsv}
            </a>
          )}
          <span className="bg-emerald-600 text-white text-xs px-2 py-1 rounded">{game ? gameStatusLabel(t, game.status) : t.loading}</span>
        </div>
      </div>

      {/* Quality metrics */}
      {report ? (
        <section>
          <h2 className="text-sm font-semibold text-gray-400 uppercase mb-3">{t.qualityMetrics}</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-3">
            <MetricCard label={t.totalFrames} value={String(report.total_frames ?? '\u2014')} />
            <MetricCard
              label={t.avgDetections}
              value={typeof report.avg_detections_per_frame === 'number'
                ? report.avg_detections_per_frame.toFixed(1) : '\u2014'}
            />
            <MetricCard
              label={t.avgConfidence}
              value={typeof report.avg_track_confidence === 'number'
                ? `${(report.avg_track_confidence * 100).toFixed(0)}%` : '\u2014'}
            />
            <MetricCard
              label={t.ballVisibility}
              value={typeof report.ball_visibility_ratio === 'number'
                ? `${(report.ball_visibility_ratio * 100).toFixed(0)}%` : '\u2014'}
            />
          </div>
          <p className="text-xs text-gray-500">
            {t.lostTrackRatio}:{' '}
            {typeof report.lost_track_ratio === 'number'
              ? `${(report.lost_track_ratio * 100).toFixed(1)}%` : '\u2014'}
            {'  |  '}
            {t.idSwitches}: {String(report.track_id_switch_count ?? '\u2014')}
          </p>
        </section>
      ) : (
        <p className="text-gray-500">{t.noReport}</p>
      )}

      {/* Video player */}
      {videoUrl ? (
        <section>
          <div className="flex items-center gap-3 mb-3">
            <h2 className="text-sm font-semibold text-gray-400 uppercase">{t.videoPlayer}</h2>
            {selectedMs !== null && (
              <span className="text-xs bg-blue-700 text-white px-2 py-0.5 rounded font-mono">
                ▶ {(selectedMs / 1000).toFixed(2)} s
              </span>
            )}
          </div>
          <video
            ref={videoRef}
            src={videoUrl}
            controls
            className="w-full max-h-96 rounded bg-black"
          >
            <p className="text-gray-400 p-4">{t.videoNotSupported}</p>
          </video>
          <a
            href={videoUrl}
            download
            className="inline-block mt-2 text-xs text-blue-400 hover:underline"
          >
            ↓ {t.downloadVideo}
          </a>
        </section>
      ) : selectedMs !== null ? (
        <section>
          <h2 className="text-sm font-semibold text-gray-400 uppercase mb-3">{t.videoPlayer}</h2>
          <div className="bg-gray-800 rounded p-4 text-sm text-gray-300">
            <span className="font-mono text-blue-400 text-lg">{(selectedMs / 1000).toFixed(2)} s</span>
            <span className="ml-3 text-gray-500">{t.videoNotSupported}</span>
          </div>
        </section>
      ) : null}

      {/* Track browser */}
      <section>
        <h2 className="text-sm font-semibold text-gray-400 uppercase mb-3">{t.trackBrowser}</h2>
        {timelineLoading && <p className="text-gray-500 text-sm">{t.loadingTimeline}</p>}
        {!timelineLoading && !timeline && <p className="text-gray-500 text-sm">{t.noTimeline}</p>}
        {timeline && trackSummaries.length > 0 && (
          <>
            <p className="text-xs text-gray-500 mb-2">{t.seekHint} · {trackSummaries.length} {t.tracksCount}</p>
            <div className="overflow-y-auto max-h-72 rounded border border-gray-700">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-gray-400 uppercase bg-gray-800 sticky top-0">
                  <tr>
                    <th className="px-3 py-2">{t.colTrackId}</th>
                    <th className="px-3 py-2">{t.colClass}</th>
                    <th className="px-3 py-2">{t.colFirstSeen}</th>
                    <th className="px-3 py-2">{t.colFrames}</th>
                    <th className="px-3 py-2">{t.colAvgVelocity}</th>
                  </tr>
                </thead>
                <tbody>
                  {trackSummaries.map((s) => (
                    <tr
                      key={s.track_id}
                      onClick={() => seekTo(s.first_timestamp_ms)}
                      className={`border-t border-gray-700 cursor-pointer transition-colors ${
                        selectedMs === s.first_timestamp_ms
                          ? 'bg-blue-900 text-white'
                          : 'hover:bg-gray-700'
                      }`}
                    >
                      <td className="px-3 py-2 font-mono">{s.track_id}</td>
                      <td className="px-3 py-2 capitalize text-xs">{detectionClassLabel(t, s.detection_class)}</td>
                      <td className="px-3 py-2">{(s.first_timestamp_ms / 1000).toFixed(2)}</td>
                      <td className="px-3 py-2">{s.frame_count}</td>
                      <td className="px-3 py-2">{s.avg_velocity.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      {/* Proximity events */}
      {timeline && (
        <section>
          <h2 className="text-sm font-semibold text-gray-400 uppercase mb-3">{t.proximityEvents}</h2>
          {timeline.proximity_records.length === 0 ? (
            <p className="text-gray-500 text-sm">{t.noProximity}</p>
          ) : (
            <div className="overflow-y-auto max-h-64 rounded border border-gray-700">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-gray-400 uppercase bg-gray-800 sticky top-0">
                  <tr>
                    <th className="px-3 py-2">{t.colTimestamp}</th>
                    <th className="px-3 py-2">{t.colTracks}</th>
                    <th className="px-3 py-2">{t.colDistance}</th>
                  </tr>
                </thead>
                <tbody>
                  {timeline.proximity_records.map((p, i) => (
                    <tr
                      key={i}
                      onClick={() => seekTo(p.timestamp_ms)}
                      className={`border-t border-gray-700 cursor-pointer transition-colors ${
                        selectedMs === p.timestamp_ms
                          ? 'bg-blue-900 text-white'
                          : 'hover:bg-gray-700'
                      }`}
                    >
                      <td className="px-3 py-2">{(p.timestamp_ms / 1000).toFixed(2)}</td>
                      <td className="px-3 py-2 font-mono">{p.track_id_a} ↔ {p.track_id_b}</td>
                      <td className="px-3 py-2">{p.distance_m.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

