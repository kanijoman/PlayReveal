import { useRef, useState } from 'react';
import { useParams, Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { getAnalysisStatus, getGame, getProximityPage, getQualityReport, getTeams, getTrackPage } from '../api/games';
import PagedTable from '../components/PagedTable';
import QualitySection from '../components/QualitySection';
import TeamsSection from '../components/TeamsSection';
import { useT } from '../i18n';
import { detectionClassLabel, gameStatusLabel, teamName } from '../lib/enumLabels';

const seconds = (ms: number) => (ms / 1000).toFixed(2);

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

  // An analysis that ends well also has things to say: the court it did not find, a truncated video…
  const { data: analysis } = useQuery({
    queryKey: ['analysis-status', id],
    queryFn: () => getAnalysisStatus(id!),
    enabled: !!id,
  });

  const { data: teams } = useQuery({
    queryKey: ['teams', id],
    queryFn: () => getTeams(id!),
    enabled: !!id && !!game?.timeline_path,
    retry: false,
  });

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
  const moments = { gameId: id, selectedMs, onSeek: seekTo };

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

      {report ? (
        <QualitySection gameId={id} report={report} warnings={analysis?.errors ?? []} />
      ) : (
        <p className="text-gray-500">{t.noReport}</p>
      )}

      {game?.timeline_path && <TeamsSection gameId={id} match={game.match} />}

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

      {game?.timeline_path ? (
        <>
          <PagedTable
            {...moments}
            name="tracks"
            title={t.trackBrowser}
            empty={t.noTimeline}
            load={getTrackPage}
            startOf={(track) => track.first_timestamp_ms}
            columns={[
              { title: t.colTrackId, text: (track) => String(track.track_id) },
              { title: t.colClass, text: (track) => detectionClassLabel(t, track.detection_class) },
              { title: t.colTeam, text: (track) => (track.team ? teamName(t, track.team, teams ?? []) : '—') },
              { title: t.colStart, text: (track) => seconds(track.first_timestamp_ms) },
              { title: t.colFrames, text: (track) => String(track.frame_count) },
              { title: t.colAvgVelocity, text: (track) => track.avg_velocity_ms?.toFixed(2) ?? '—' },
            ]}
          />
          <PagedTable
            {...moments}
            name="proximity"
            title={t.proximityEvents}
            empty={t.noProximity}
            load={getProximityPage}
            startOf={(pair) => pair.start_ms}
            columns={[
              { title: t.colStart, text: (pair) => seconds(pair.start_ms) },
              { title: t.colEnd, text: (pair) => seconds(pair.end_ms) },
              { title: t.colTracks, text: (pair) => `${pair.track_id_a} ↔ ${pair.track_id_b}` },
              { title: t.colMinDistance, text: (pair) => pair.min_distance_m.toFixed(2) },
            ]}
          />
        </>
      ) : (
        <p className="text-gray-500 text-sm">{t.noTimeline}</p>
      )}
    </div>
  );
}

