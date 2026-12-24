import { useParams, Link, useNavigate } from 'react-router-dom';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { getGame, startAnalysis } from '../api/games';
import { forgetAnalysis } from '../lib/analysisCache';
import { canRetryAnalysis, courtCanBeMarked, nextStep } from '../lib/gameFlow';
import type { GameStatus } from '../api/types';
import { useT } from '../i18n';
import { teamScopeLabel } from '../lib/enumLabels';

export default function GameDetail() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [retryError, setRetryError] = useState<string | null>(null);

  const { data: game, isLoading } = useQuery({
    queryKey: ['games', id],
    queryFn: () => getGame(id!),
    enabled: !!id,
    refetchInterval: (q) => q.state.data?.status === 'ANALYZING' ? 3000 : false,
  });

  const { mutate: retry, isPending: retrying } = useMutation({
    mutationFn: () => startAnalysis(id!),
    onSuccess: () => {
      setRetryError(null);
      forgetAnalysis(queryClient, id!);
      queryClient.invalidateQueries({ queryKey: ['games'] });
      navigate(`/games/${id}/analyze`);
    },
    onError: (err: Error) => setRetryError(err.message),
  });

  if (!id || isLoading) return <p className="p-6 text-gray-400">{t.loading}</p>;
  if (!game) return <p className="p-6 text-red-400">{t.gameNotFound}</p>;

  const STEP_LABEL: Partial<Record<GameStatus, string>> = {
    UPLOADED: t.assignTeams,
    TEAM_ASSIGNMENT: t.assignTeams,
    READY: t.startAnalysisBtn,
    ANALYZING: t.viewProgress,
    DONE: t.viewReport,
  };

  const statusLabel: Record<string, string> = {
    UPLOADED: t.statusUploaded,
    TEAM_ASSIGNMENT: t.statusTeamAssignment,
    READY: t.statusReady,
    ANALYZING: t.statusAnalyzing,
    DONE: t.statusDone,
    FAILED: t.statusFailed,
  };

  const nextRoute = nextStep(game.status);
  const nextLabel = STEP_LABEL[game.status];
  const byHand = game.control_point_set;

  return (
    <div className="p-6 max-w-2xl">
      <Link to="/" className="text-blue-400 text-sm hover:underline">{t.backToDashboard}</Link>
      <h1 className="text-2xl font-bold mt-2 mb-1">{game.name}</h1>
      <p className="text-sm text-gray-400 mb-6">{t.teamLabel}: {teamScopeLabel(t, game.analyzed_team)}</p>

      <div className="bg-gray-800 rounded p-4 space-y-2 text-sm mb-6">
        <div className="flex justify-between gap-4">
          <span className="text-gray-400 shrink-0">{t.statusLabel}</span>
          <span className="font-semibold">{statusLabel[game.status] ?? game.status}</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-gray-400 shrink-0">{t.courtLabel}</span>
          <span className="text-right">
            {byHand ? `${t.courtMarkedByHand} ${byHand.reprojection_error?.toFixed(3) ?? '—'} m` : t.courtFoundAlone}
          </span>
        </div>
      </div>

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
          <button
            onClick={() => retry()}
            disabled={retrying}
            className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-5 py-2 rounded text-sm"
          >
            {retrying ? t.retrying : t.retryAnalysis}
          </button>
          {retryError && <p className="text-red-400 text-sm">{retryError}</p>}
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
