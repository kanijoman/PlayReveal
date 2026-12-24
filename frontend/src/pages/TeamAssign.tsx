import { useState, useEffect, useRef } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { getGame, getTeams, extractTeams, cancelExtraction, assignTeams, getExtractionStatus } from '../api/games';
import type { TeamLabel, TeamClusterResponse, ExtractionStatusResponse } from '../api/types';
import { useT } from '../i18n';
import { forgetAnalysis } from '../lib/analysisCache';
import { withConsent } from '../lib/analysisConsent';
import { reextractDiscardsAnalysis } from '../lib/gameFlow';
import { hsvToHex, reconcileAssignments } from '../lib/teamColors';

const LABEL_OPTIONS: TeamLabel[] = ['TEAM_A', 'TEAM_B', 'REFEREE', 'OTHER'];

function labelMap(
  t: ReturnType<typeof useT>,
  teamAName?: string | null,
  teamBName?: string | null,
): Record<TeamLabel, string> {
  return {
    TEAM_A: teamAName || t.labelTeamA,
    TEAM_B: teamBName || t.labelTeamB,
    REFEREE: t.labelReferee,
    OTHER: t.labelOther,
  };
}

function hsvSwatchStyle(hsv: number[]): React.CSSProperties {
  return { backgroundColor: hsvToHex(hsv), width: 40, height: 40, borderRadius: 4, border: '1px solid #4b5563' };
}

function ExtractionProgress({ pct, onCancel }: { pct: number; onCancel: () => void }) {
  const t = useT();
  return (
    <div className="space-y-2">
      <p className="text-sm text-blue-300">{t.extractionProgress}</p>
      <div className="w-full bg-gray-700 rounded-full h-2.5">
        <div className="bg-blue-500 h-2.5 rounded-full transition-all duration-500" style={{ width: `${pct}%` }} />
      </div>
      <div className="flex items-center gap-3">
        <p className="text-xs text-gray-400">{Math.round(pct)}%</p>
        <button onClick={onCancel} className="text-xs text-red-400 hover:text-red-300 underline">
          {t.cancelExtraction}
        </button>
      </div>
    </div>
  );
}

export default function TeamAssign() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [assignments, setAssignments] = useState<Record<number, TeamLabel>>({});
  const [error, setError] = useState<string | null>(null);
  const wasRunning = useRef(false);
  const draftRun = useRef<string | null | undefined>(undefined);  // the run the choices were made on

  const { data: game } = useQuery({
    queryKey: ['games', id],
    queryFn: () => getGame(id!),
    enabled: !!id,
  });

  const { data: teams, isLoading, isFetching: reloading } = useQuery({
    queryKey: ['teams', id],
    queryFn: () => getTeams(id!),
    enabled: !!id,
  });

  // The server is the source of truth: reading it on mount resumes a run started before a reload.
  const { data: extractionStatus } = useQuery({
    queryKey: ['extract-status', id],
    queryFn: () => getExtractionStatus(id!),
    enabled: !!id,
    refetchInterval: (query) => (query.state.data?.extraction_status === 'RUNNING' ? 2000 : false),
  });
  const clusters = teams?.clusters;
  const phase = extractionStatus?.extraction_status;
  const running = phase === 'RUNNING';

  useEffect(() => {
    if (running) {
      wasRunning.current = true;
    } else if (phase === 'DONE' && wasRunning.current) {
      wasRunning.current = false;
      setAssignments({});  // new clusters: the old choices no longer apply
      queryClient.invalidateQueries({ queryKey: ['teams', id] });
      forgetAnalysis(queryClient, id!);
    } else if (phase) {
      wasRunning.current = false;
    }
  }, [running, phase, id, queryClient]);

  // Pre-fill the dropdowns: the saved label first, CLIP's suggestion otherwise.
  useEffect(() => {
    if (!teams?.clusters.length) return;
    const run = draftRun.current;
    draftRun.current = teams.extraction_run_id;
    setAssignments((prev) => reconcileAssignments(prev, run, teams));
  }, [teams]);

  // Re-extracting on a READY/DONE game discards its analysis: ask first.
  const { mutate: extract, isPending: starting } = useMutation({
    mutationFn: () =>
      withConsent(queryClient, id!, { loses: reextractDiscardsAnalysis, message: t.confirmReextract }, async (discardAnalysis) => {
        await extractTeams(id!, discardAnalysis);
        return true;
      }),
    onSuccess: async (started) => {
      if (!started) return;  // the user would not lose the analysis
      setError(null);
      // A status read sent before the POST must not land after the RUNNING written below.
      await queryClient.cancelQueries({ queryKey: ['extract-status', id] });
      // Show the run as started now, so a stale DONE/ERROR of the previous one is not read as its result.
      queryClient.setQueryData<ExtractionStatusResponse>(['extract-status', id], {
        extraction_status: 'RUNNING',
        extraction_progress_pct: 0,
        extraction_error: null,
      });
    },
    onError: (err: Error) => setError(err.message),
  });

  const { mutate: cancel } = useMutation({
    mutationFn: () => cancelExtraction(id!),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['extract-status', id] }),
    onError: (err: Error) => setError(err.message),
  });

  const { mutate: assign, isPending: assigning } = useMutation({
    mutationFn: () => {
      const list = Object.entries(assignments).map(([idx, label]) => ({
        cluster_index: parseInt(idx),
        label,
      }));
      if (list.length < (clusters?.length ?? 3)) throw new Error(t.labelAll);
      return assignTeams(id!, teams?.extraction_run_id ?? null, list);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['games', id] });
      navigate(`/games/${id}/analyze`);
    },
    onError: (err: Error) => {
      setError(err.message);
      if (err.message === t.labelAll) return;
      // The server may have refused because the colours were extracted again: reload the clusters.
      // The choices are dropped only if the run changed (reconcileAssignments), not on a network error.
      queryClient.invalidateQueries({ queryKey: ['teams', id] });
    },
  });

  if (!id) return null;

  const failure =
    phase === 'ERROR'
      ? `${t.extractionFailed}${extractionStatus?.extraction_error ? `: ${extractionStatus.extraction_error}` : ''}`
      : null;
  const banner = error ?? failure;

  if (isLoading) return <p className="p-6 text-gray-400">{t.loadingClusters}</p>;

  return (
    <div className="p-6 max-w-3xl">
      <h1 className="text-xl font-bold mb-2">{t.teamIdTitle}</h1>
      <p className="text-sm text-gray-400 mb-5">{t.teamIdHint}</p>

      {(!clusters || clusters.length === 0) ? (
        <div>
          <p className="text-gray-500 mb-3">{t.noClusters}</p>
          {banner && <p className="text-red-400 text-sm mb-3">{banner}</p>}
          {phase === 'CANCELLED' && <p className="text-yellow-400 text-sm mb-3">{t.extractionCancelled}</p>}
          {running ? (
            <ExtractionProgress pct={extractionStatus?.extraction_progress_pct ?? 0} onCancel={() => cancel()} />
          ) : (
            <button
              onClick={() => extract()}
              disabled={starting}
              className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-4 py-2 rounded text-sm"
            >
              {t.extractColors}
            </button>
          )}
        </div>
      ) : (
        <div className="space-y-4">
          {clusters.map((cluster: TeamClusterResponse) => (
            <div key={cluster.cluster_index} className="flex items-center gap-4 bg-gray-800 rounded p-3">
              <div style={hsvSwatchStyle(cluster.dominant_color_hsv)} />
              <div className="flex-1">
                <p className="text-sm font-medium mb-1">{t.clusterLabel} {cluster.cluster_index + 1}</p>
                <p className="text-xs text-gray-400">
                  {t.hsvLabel} {cluster.dominant_color_hsv.map(v => Math.round(v)).join(', ')}
                </p>
                {cluster.suggested_label && (
                  <p className="text-xs text-purple-400 mt-0.5">
                    {t.aiSuggestedLabel}{cluster.suggestion_confidence != null
                      ? ` (${Math.round(cluster.suggestion_confidence * 100)}%)`
                      : ''}
                  </p>
                )}
              </div>
              <select
                disabled={reloading}
                value={assignments[cluster.cluster_index] ?? ''}
                onChange={(e) =>
                  setAssignments((prev) => ({
                    ...prev,
                    [cluster.cluster_index]: e.target.value as TeamLabel,
                  }))
                }
                className="bg-gray-700 border border-gray-600 rounded px-3 py-1.5 text-sm focus:outline-none"
              >
                <option value="" disabled>{t.assignPlaceholder}</option>
                {LABEL_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>{labelMap(t, game?.team_a_name, game?.team_b_name)[opt]}</option>
                ))}
              </select>
            </div>
          ))}

          {banner && <p className="text-red-400 text-sm">{banner}</p>}
          {phase === 'CANCELLED' && <p className="text-yellow-400 text-sm">{t.extractionCancelled}</p>}

          {running && (
            <div className="pt-1">
              <ExtractionProgress pct={extractionStatus?.extraction_progress_pct ?? 0} onCancel={() => cancel()} />
            </div>
          )}

          <div className="flex gap-3 pt-2">
            <button
              onClick={() => assign()}
              disabled={assigning || running || reloading}
              className="bg-green-600 hover:bg-green-500 disabled:opacity-50 text-white px-5 py-2 rounded text-sm"
            >
              {assigning ? t.saving : t.saveAssignments}
            </button>
            <button
              onClick={() => extract()}
              disabled={running || starting}
              className="bg-blue-700 hover:bg-blue-600 disabled:opacity-50 text-white px-4 py-2 rounded text-sm"
            >
              {running ? t.extracting : t.reExtractColors}
            </button>
            <button onClick={() => navigate(-1)} className="text-gray-400 hover:text-white text-sm px-4 py-2">
              {t.cancel}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
