import { useQuery } from '@tanstack/react-query';
import { Download } from 'lucide-react';
import { useRef, useState } from 'react';
import { gameVideoUrl, getAnalysisStatus, getProximityPage, getQualityReport, getTeams, getTrackPage } from '../api/games';
import type { GameDetailResponse } from '../api/types';
import { useT } from '../i18n';
import { detectionClassLabel, teamName } from '../lib/enumLabels';
import PagedTable from './PagedTable';
import QualitySection from './QualitySection';
import TeamsSection from './TeamsSection';
import Card from './ui/Card';

const seconds = (ms: number) => (ms / 1000).toFixed(2);

/** What the analysis of a game found, next to its video. */
export default function GameReport({ game }: { game: GameDetailResponse }) {
  const t = useT();
  const { id } = game;
  const videoRef = useRef<HTMLVideoElement>(null);
  const [selectedMs, setSelectedMs] = useState<number | null>(null);
  const { data: report } = useQuery({ queryKey: ['quality-report', id], queryFn: () => getQualityReport(id), retry: false });
  // An analysis that ends well also has things to say: the court it did not find, a truncated video…
  const { data: analysis } = useQuery({ queryKey: ['analysis-status', id], queryFn: () => getAnalysisStatus(id) });

  function seekTo(ms: number) {
    setSelectedMs(ms);
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = ms / 1000;
    video.play().catch(() => {/* the browser may not let it start by itself, or not know the format */});
    video.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  return (
    <>
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-3">
        <Card title={t.videoPlayer} className="lg:col-span-2"
          actions={selectedMs !== null && <span className="rounded bg-accent/20 px-2 py-0.5 font-mono text-xs text-accent-text">{seconds(selectedMs)} s</span>}>
          {game.video_found ? (
            <video ref={videoRef} src={gameVideoUrl(id)} controls preload="metadata" className="aspect-video w-full rounded bg-black">
              {t.videoNotSupported}
            </video>
          ) : <p className="text-sm text-warn-text">{t.videoMoved} {game.video_filename}</p>}
        </Card>
        {report
          ? <QualitySection gameId={id} report={report} warnings={analysis?.errors ?? []} />
          : <Card title={t.qualityMetrics}><p className="text-sm text-ink-muted">{t.noReport}</p></Card>}
      </div>
      {game.timeline_path && <TeamsSection gameId={id} match={game.match} />}
      {game.timeline_path ? <Lists gameId={id} selectedMs={selectedMs} onSeek={seekTo} /> : <p className="text-sm text-ink-muted">{t.noTimeline}</p>}
    </>
  );
}

function Lists(moments: { gameId: string; selectedMs: number | null; onSeek: (ms: number) => void }) {
  const t = useT();
  const { gameId } = moments;
  const { data: teams } = useQuery({ queryKey: ['teams', gameId], queryFn: () => getTeams(gameId), retry: false });
  return (
    <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-2">
      <Card title={t.trackBrowser} actions={(
        <a href={`/media/${gameId}/tracks.csv`} download className="btn-secondary px-2.5 py-1 text-xs">
          <Download className="h-3.5 w-3.5" aria-hidden="true" />{t.exportCsv}
        </a>
      )}>
        <PagedTable
          {...moments}
          name="tracks"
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
      </Card>
      <Card title={t.proximityEvents}>
        <PagedTable
          {...moments}
          name="proximity"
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
      </Card>
    </div>
  );
}
