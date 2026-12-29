import { useEffect } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { getAnalysisStatus } from '../api/games';
import StartAnalysis from '../components/StartAnalysis';
import { useT } from '../i18n';
import { analysisStepLabel } from '../lib/enumLabels';
import { formatSeconds } from '../lib/uploadProgress';

export default function Analyze() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const { data: status, error } = useQuery({
    queryKey: ['analysis-status', id],
    queryFn: () => getAnalysisStatus(id!),
    enabled: !!id,
    refetchInterval: (query) => (query.state.data?.status === 'ANALYZING' ? 2000 : false),
  });

  useEffect(() => {
    if (status?.status === 'DONE') {
      navigate(`/games/${id}/report`);
    }
  }, [status?.status, id, navigate]);

  if (!id) return null;
  const waiting = status?.current_step === 'queued';  // for another game: its time has not begun

  return (
    <div className="p-6 max-w-xl">
      <h1 className="text-xl font-bold mb-4">{t.analyzeTitle}</h1>

      {!status && (error ? <p className="text-red-400 text-sm">{error.message}</p> : <p className="text-gray-400">{t.loading}</p>)}

      {status?.status === 'UPLOADED' && (
        <div>
          <p className="text-gray-400 mb-4 text-sm">{t.readyHint}</p>
          <StartAnalysis gameId={id} />
        </div>
      )}

      {status?.status === 'ANALYZING' && (
        <div>
          <p className="text-gray-400 text-sm mb-3">
            {t.processing} {Math.round(status.progress_pct)}%
            {!waiting && status.elapsed_s !== null && ` · ${t.elapsed} ${formatSeconds(Math.round(status.elapsed_s))}`}
            {status.remaining_s !== null && ` · ${t.remaining} ${formatSeconds(Math.round(status.remaining_s))}`}
          </p>
          <div className="w-full bg-gray-700 rounded h-3">
            <div
              className="bg-purple-500 h-3 rounded transition-all"
              style={{ width: `${status.progress_pct}%` }}
            />
          </div>
          {status.current_step && (
            <p className="text-xs text-gray-500 mt-2">{analysisStepLabel(t, status.current_step)}</p>
          )}
        </div>
      )}

      {status?.status === 'FAILED' && (
        <div>
          <p className="text-red-400 mb-2">{t.analysisFailed}</p>
          <ul className="text-xs text-gray-400 list-disc pl-4 mb-4">
            {status.errors.map((e, i) => <li key={i}>{e}</li>)}
          </ul>
          <StartAnalysis gameId={id} again />
        </div>
      )}
    </div>
  );
}
