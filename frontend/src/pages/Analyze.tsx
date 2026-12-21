import { useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { useQuery, useMutation } from '@tanstack/react-query';
import { getAnalysisStatus, startAnalysis } from '../api/games';
import { useT } from '../i18n';
import { analysisStepLabel } from '../lib/enumLabels';

export default function Analyze() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [startError, setStartError] = useState<string | null>(null);
  // Set to true as soon as the 202 response arrives; drives polling independently
  // of the server status (which may still be READY when the 202 comes back).
  const [hasStarted, setHasStarted] = useState(false);

  const { mutate: start, isPending: starting } = useMutation({
    mutationFn: () => startAnalysis(id!),
    onSuccess: () => setHasStarted(true),
    onError: (err: Error) => setStartError(err.message),
  });

  const { data: status } = useQuery({
    queryKey: ['analysis-status', id],
    queryFn: () => getAnalysisStatus(id!),
    enabled: !!id,
    refetchInterval: (query) => {
      const s = query.state.data?.status;
      // Poll when we've started (until DONE/FAILED) or when already ANALYZING
      if (s === 'DONE' || s === 'FAILED') return false;
      if (hasStarted || s === 'ANALYZING') return 2000;
      return false;
    },
  });

  useEffect(() => {
    if (status?.status === 'DONE') {
      navigate(`/games/${id}/report`);
    }
  }, [status?.status, id, navigate]);

  if (!id) return null;

  const pct = status?.progress_pct ?? 0;
  const isAnalyzing = hasStarted || status?.status === 'ANALYZING';

  return (
    <div className="p-6 max-w-xl">
      <h1 className="text-xl font-bold mb-4">{t.analyzeTitle}</h1>

      {!isAnalyzing && (!status || status.status === 'READY') && (
        <div>
          <p className="text-gray-400 mb-4 text-sm">{t.readyHint}</p>
          <button
            onClick={() => { setStartError(null); start(); }}
            disabled={starting}
            className="bg-purple-600 hover:bg-purple-500 disabled:opacity-50 text-white px-5 py-2 rounded text-sm"
          >
            {starting ? t.starting : t.startAnalysis}
          </button>
          {startError && <p className="text-red-400 text-sm mt-3">{startError}</p>}
        </div>
      )}

      {isAnalyzing && status?.status !== 'FAILED' && (
        <div>
          <p className="text-gray-400 text-sm mb-3">{t.processing} {Math.round(pct)}%</p>
          <div className="w-full bg-gray-700 rounded h-3">
            <div
              className="bg-purple-500 h-3 rounded transition-all"
              style={{ width: `${pct}%` }}
            />
          </div>
          {status?.current_step && (
            <p className="text-xs text-gray-500 mt-2">{analysisStepLabel(t, status.current_step)}</p>
          )}
        </div>
      )}

      {status?.status === 'FAILED' && (
        <div>
          <p className="text-red-400 mb-2">{t.analysisFailed}</p>
          <ul className="text-xs text-gray-400 list-disc pl-4">
            {status.errors.map((e, i) => <li key={i}>{e}</li>)}
          </ul>
        </div>
      )}
    </div>
  );
}
