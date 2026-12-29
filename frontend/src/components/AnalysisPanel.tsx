import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';
import { getAnalysisStatus } from '../api/games';
import type { GameStatus } from '../api/types';
import { useT } from '../i18n';
import { analysisStepLabel } from '../lib/enumLabels';
import { formatSeconds } from '../lib/uploadProgress';
import StartAnalysis from './StartAnalysis';
import Card from './ui/Card';
import ProgressBar from './ui/ProgressBar';

/** What there is of the analysis of a game that has no report yet: starting it, how far it has got or why it failed. */
export default function AnalysisPanel({ gameId, status }: { gameId: string; status: GameStatus }) {
  const t = useT();
  if (status === 'ANALYZING') return <Progress gameId={gameId} />;
  if (status === 'FAILED') return <Failure gameId={gameId} />;
  return (
    <Card title={t.analyzeTitle}>
      <p className="mb-4 text-sm text-ink-muted">{t.readyHint}</p>
      <StartAnalysis gameId={gameId} />
    </Card>
  );
}

/** Only while the game says that it is being analysed: until it stops saying so, both are asked for. */
function Progress({ gameId }: { gameId: string }) {
  const t = useT();
  const queryClient = useQueryClient();
  const { data: status, error, dataUpdatedAt } = useQuery({
    queryKey: ['analysis-status', gameId],
    queryFn: () => getAnalysisStatus(gameId),
    refetchInterval: 2000,
  });
  const ended = !!status && status.status !== 'ANALYZING';
  useEffect(() => {
    if (ended) queryClient.invalidateQueries({ queryKey: ['games'] });  // the page goes on to the report, or to what went wrong
  }, [ended, dataUpdatedAt, queryClient]);

  if (!status) return <Card title={t.analyzeTitle}><p className="text-sm text-ink-muted">{error ? error.message : t.loading}</p></Card>;
  const waiting = status.current_step === 'queued';  // for another game: its time has not begun
  return (
    <Card title={t.analyzeTitle}>
      <div className="space-y-3">
        <div className="flex items-baseline gap-3">
          <p className="font-display text-3xl font-bold tabular-nums">{Math.round(status.progress_pct)}%</p>
          <p className="text-sm font-medium">{status.current_step && analysisStepLabel(t, status.current_step)}</p>
        </div>
        <ProgressBar pct={status.progress_pct} label={t.processing} />
        <p className="text-sm text-ink-muted">
          {[
            !waiting && status.elapsed_s !== null && `${t.elapsed} ${formatSeconds(Math.round(status.elapsed_s))}`,
            status.remaining_s !== null && `${t.remaining} ${formatSeconds(Math.round(status.remaining_s))}`,
          ].filter(Boolean).join(' · ')}
        </p>
        <p className="text-xs text-ink-faint">{t.canLeave}</p>
      </div>
    </Card>
  );
}

function Failure({ gameId }: { gameId: string }) {
  const t = useT();
  const { data: status } = useQuery({ queryKey: ['analysis-status', gameId], queryFn: () => getAnalysisStatus(gameId) });
  return (
    <Card title={t.analysisFailed} className="border-bad/40">
      <ul className="mb-4 list-disc space-y-1 pl-4 text-sm text-ink-muted">
        {status?.errors.map((error, i) => <li key={i}>{error}</li>)}
      </ul>
      <StartAnalysis gameId={gameId} again />
    </Card>
  );
}
