import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { startAnalysis } from '../api/games';
import { useT } from '../i18n';
import { forgetAnalysis } from '../lib/analysisCache';

interface Props {
  gameId: string;
  /** The one before failed: this one goes on from there. */
  again?: boolean;
  onStarted?: () => void;
}

/** The button that starts the analysis of a game, and says why when it cannot. */
export default function StartAnalysis({ gameId, again = false, onStarted }: Props) {
  const t = useT();
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);

  const { mutate: start, isPending: starting } = useMutation({
    mutationFn: () => startAnalysis(gameId),
    onSuccess: () => {
      setError(null);
      forgetAnalysis(queryClient, gameId);
      queryClient.invalidateQueries({ queryKey: ['games'] });
      onStarted?.();
    },
    onError: (err: Error) => setError(err.message),
  });

  const label = again ? t.retryAnalysis : t.startAnalysis;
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
