import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { startAnalysis } from '../api/games';
import { useT } from '../i18n';
import { forgetAnalysis } from '../lib/analysisCache';
import { withConsent } from '../lib/analysisConsent';
import { hasAnalysisToLose } from '../lib/gameFlow';

interface Props {
  gameId: string;
  /** The one before failed: this one goes on from there. */
  again?: boolean;
  /** There is a finished one, which is lost. */
  repeat?: boolean;
  onStarted?: () => void;
}

/** The button that starts the analysis of a game, and says why when it cannot. */
export default function StartAnalysis({ gameId, again = false, repeat = false, onStarted }: Props) {
  const t = useT();
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);

  const { mutate: start, isPending: starting } = useMutation({
    mutationFn: () =>
      withConsent(queryClient, gameId, { loses: hasAnalysisToLose, message: t.confirmRepeatAnalysis }, async (discardAnalysis) => {
        await startAnalysis(gameId, discardAnalysis);
        return true;
      }),
    onSuccess: (started) => {
      if (!started) return;  // the user would not lose the analysis
      setError(null);
      forgetAnalysis(queryClient, gameId);
      queryClient.invalidateQueries({ queryKey: ['games'] });
      onStarted?.();
    },
    onError: (err: Error) => setError(err.message),
  });

  const label = again ? t.retryAnalysis : repeat ? t.repeatAnalysis : t.startAnalysis;
  return (
    <div className="space-y-3">
      <button
        onClick={() => start()}
        disabled={starting}
        className="bg-purple-600 hover:bg-purple-500 disabled:opacity-50 text-white px-5 py-2 rounded text-sm"
      >
        {starting ? t.starting : label}
      </button>
      {again && <p className="text-xs text-gray-400">{t.retryHint}</p>}
      {error && <p className="text-red-400 text-sm">{error}</p>}
    </div>
  );
}
