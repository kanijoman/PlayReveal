import { useLocation, useParams, Link, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { getGame } from '../api/games';
import MatchSection from '../components/MatchSection';
import StartAnalysis from '../components/StartAnalysis';
import { canRetryAnalysis, courtCanBeMarked, hasAnalysisToLose, nextStep } from '../lib/gameFlow';
import type { GameStatus } from '../api/types';
import { useT } from '../i18n';
import { gameStatusLabel } from '../lib/enumLabels';

export default function GameDetail() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const state = useLocation().state as { matchError?: string } | null;  // from the page that uploads

  const { data: game, isLoading } = useQuery({
    queryKey: ['games', id],
    queryFn: () => getGame(id!),
    enabled: !!id,
    refetchInterval: (q) => q.state.data?.status === 'ANALYZING' ? 3000 : false,
  });

  if (!id || isLoading) return <p className="p-6 text-gray-400">{t.loading}</p>;
  if (!game) return <p className="p-6 text-red-400">{t.gameNotFound}</p>;

  const STEP_LABEL: Partial<Record<GameStatus, string>> = {
    UPLOADED: t.startAnalysisBtn,
    ANALYZING: t.viewProgress,
    DONE: t.viewReport,
  };

  const nextRoute = nextStep(game.status);
  const nextLabel = STEP_LABEL[game.status];
  const byHand = game.control_point_set;

  return (
    <div className="p-6 max-w-2xl">
      <Link to="/" className="text-blue-400 text-sm hover:underline">{t.backToDashboard}</Link>
      <h1 className="text-2xl font-bold mt-2 mb-6">{game.name}</h1>

      <div className="bg-gray-800 rounded p-4 space-y-2 text-sm mb-6">
        <div className="flex justify-between gap-4">
          <span className="text-gray-400 shrink-0">{t.statusLabel}</span>
          <span className="font-semibold">{gameStatusLabel(t, game.status)}</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-gray-400 shrink-0">{t.courtLabel}</span>
          <span className="text-right">
            {byHand ? `${t.courtMarkedByHand} ${byHand.reprojection_error?.toFixed(3) ?? '—'} m` : t.courtFoundAlone}
          </span>
        </div>
      </div>

      {state?.matchError && <p className="text-amber-400 text-sm mb-3">{t.matchNotSaved} {state.matchError}</p>}
      <MatchSection gameId={id} match={game.match} />

      {nextRoute && nextLabel && (
        <button
          onClick={() => navigate(`/games/${id}/${nextRoute}`)}
          className="bg-blue-600 hover:bg-blue-500 text-white px-5 py-2 rounded text-sm"
        >
          {nextLabel}
        </button>
      )}

      {canRetryAnalysis(game.status) && (
        <div className="space-y-3">
          <p className="text-red-400">{t.pipelineFailed}</p>
          <StartAnalysis gameId={id} again onStarted={() => navigate(`/games/${id}/analyze`)} />
        </div>
      )}

      {hasAnalysisToLose(game.status) && (
        <div className="mt-6">
          <StartAnalysis gameId={id} repeat onStarted={() => navigate(`/games/${id}/analyze`)} />
        </div>
      )}

      {courtCanBeMarked(game.status) && (
        <p className="mt-6 text-xs text-gray-400">
          <Link to={`/games/${id}/calibrate`} className="text-blue-400 hover:underline">{t.markCourt}</Link>
          {'. '}{t.markCourtHint}
        </p>
      )}
    </div>
  );
}
