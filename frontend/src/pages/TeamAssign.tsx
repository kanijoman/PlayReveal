import { useState, useEffect } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { getGame, getTeams, extractTeams, cancelExtraction, assignTeams, getExtractionStatus } from '../api/games';
import type { TeamLabel, TeamClusterResponse } from '../api/types';
import { useT } from '../i18n';
import { reextractDiscardsAnalysis } from '../lib/gameFlow';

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
  // Convert HSV to hsl for CSS (approximate: h=hsv[0]*2, s=hsv[1]/255*100, l=50-based)
  const h = Math.round(hsv[0] * 2);
  const s = Math.round((hsv[1] / 255) * 100);
  const l = Math.round(30 + (hsv[2] / 255) * 40);
  return { backgroundColor: `hsl(${h}, ${s}%, ${l}%)`, width: 40, height: 40, borderRadius: 4 };
}

export default function TeamAssign() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [assignments, setAssignments] = useState<Record<number, TeamLabel>>({});
  const [error, setError] = useState<string | null>(null);
  const [pollingActive, setPollingActive] = useState(false);

  const { data: game } = useQuery({
    queryKey: ['games', id],
    queryFn: () => getGame(id!),
    enabled: !!id,
  });

  const { data: clusters, isLoading } = useQuery({
    queryKey: ['teams', id],
    queryFn: () => getTeams(id!),
    enabled: !!id,
  });

  const { data: extractionStatus } = useQuery({
    queryKey: ['extract-status', id],
    queryFn: () => getExtractionStatus(id!),
    enabled: !!id && pollingActive,
    refetchInterval: (query) => {
      const s = query.state.data?.extraction_status;
      // Keep polling while running OR while we haven't received a status yet.
      if (!pollingActive) return false;
      if (!s || s === 'RUNNING') return 2000;
      return false;
    },
  });

  useEffect(() => {
    if (!pollingActive) return;
    const s = extractionStatus?.extraction_status;
    if (!s || s === 'RUNNING') return;  // still in progress or data not yet arrived
    if (s === 'DONE') {
      setPollingActive(false);
      queryClient.invalidateQueries({ queryKey: ['teams', id] });
    } else if (s === 'ERROR') {
      setPollingActive(false);
      setError(t.extractionProgress);
    }
  }, [extractionStatus, pollingActive, id, queryClient, t.extractionProgress]);

  // Pre-fill assignments from CLIP suggestions when clusters first load.
  useEffect(() => {
    if (!clusters?.length) return;
    setAssignments((prev) => {
      const next = { ...prev };
      for (const c of clusters) {
        if (next[c.cluster_index] === undefined && c.suggested_label) {
          next[c.cluster_index] = c.suggested_label as TeamLabel;
        }
      }
      return next;
    });
  }, [clusters]);

  const { mutate: extract } = useMutation({
    mutationFn: () => extractTeams(id!),
    onSuccess: () => {
      setError(null);
      setAssignments({});
      // Clear any cached extract-status so the useEffect doesn't immediately
      // see a stale 'DONE' from the previous run and abort polling.
      queryClient.removeQueries({ queryKey: ['extract-status', id] });
      setPollingActive(true);
    },
    onError: (err: Error) => setError(err.message),
  });

  // Re-extracting on a READY/DONE game discards its analysis: ask first.
  const requestExtract = () => {
    if (game && reextractDiscardsAnalysis(game.status) && !window.confirm(t.confirmReextract)) return;
    setAssignments({});
    extract();
  };

  const { mutate: cancel } = useMutation({
    mutationFn: () => cancelExtraction(id!),
    onSuccess: () => setPollingActive(false),
    onError: (err: Error) => setError(err.message),
  });

  const { mutate: assign, isPending: assigning } = useMutation({
    mutationFn: () => {
      const list = Object.entries(assignments).map(([idx, label]) => ({
        cluster_index: parseInt(idx),
        label,
      }));
      if (list.length < (clusters?.length ?? 3)) throw new Error(t.labelAll);
      return assignTeams(id!, list);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['games', id] });
      navigate(`/games/${id}/analyze`);
    },
    onError: (err: Error) => setError(err.message),
  });

  if (!id) return null;

  if (isLoading) return <p className="p-6 text-gray-400">{t.loadingClusters}</p>;

  return (
    <div className="p-6 max-w-3xl">
      <h1 className="text-xl font-bold mb-2">{t.teamIdTitle}</h1>
      <p className="text-sm text-gray-400 mb-5">{t.teamIdHint}</p>

      {(!clusters || clusters.length === 0) ? (
        <div>
          <p className="text-gray-500 mb-3">{t.noClusters}</p>
          {error && <p className="text-red-400 text-sm mb-3">{error}</p>}
          {pollingActive ? (
            <div className="space-y-2">
              <p className="text-sm text-blue-300">{t.extractionProgress}</p>
              <div className="w-full bg-gray-700 rounded-full h-2.5">
                <div
                  className="bg-blue-500 h-2.5 rounded-full transition-all duration-500"
                  style={{ width: `${extractionStatus?.extraction_progress_pct ?? 0}%` }}
                />
              </div>
              <div className="flex items-center gap-3">
                <p className="text-xs text-gray-400">{Math.round(extractionStatus?.extraction_progress_pct ?? 0)}%</p>
                <button
                  onClick={() => cancel()}
                  className="text-xs text-red-400 hover:text-red-300 underline"
                >
                  {t.cancelExtraction}
                </button>
              </div>
            </div>
          ) : (
            <button
              onClick={requestExtract}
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
                  HSV: {cluster.dominant_color_hsv.map(v => Math.round(v)).join(', ')}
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

          {error && <p className="text-red-400 text-sm">{error}</p>}

          {pollingActive && (
            <div className="space-y-1 pt-1">
              <p className="text-sm text-blue-300">{t.extractionProgress}</p>
              <div className="w-full bg-gray-700 rounded-full h-2.5">
                <div
                  className="bg-blue-500 h-2.5 rounded-full transition-all duration-500"
                  style={{ width: `${extractionStatus?.extraction_progress_pct ?? 0}%` }}
                />
              </div>
              <div className="flex items-center gap-3">
                <p className="text-xs text-gray-400">{Math.round(extractionStatus?.extraction_progress_pct ?? 0)}%</p>
                <button
                  onClick={() => cancel()}
                  className="text-xs text-red-400 hover:text-red-300 underline"
                >
                  {t.cancelExtraction}
                </button>
              </div>
            </div>
          )}

          <div className="flex gap-3 pt-2">
            <button
              onClick={() => assign()}
              disabled={assigning || pollingActive}
              className="bg-green-600 hover:bg-green-500 disabled:opacity-50 text-white px-5 py-2 rounded text-sm"
            >
              {assigning ? t.saving : t.saveAssignments}
            </button>
            <button
              onClick={requestExtract}
              disabled={pollingActive}
              className="bg-blue-700 hover:bg-blue-600 disabled:opacity-50 text-white px-4 py-2 rounded text-sm"
            >
              {pollingActive ? t.extracting : t.reExtractColors}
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
