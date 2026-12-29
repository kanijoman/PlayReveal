import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { startAnalysis } from '../api/games';
import { useT } from '../i18n';
import { forgetAnalysis } from '../lib/analysisCache';
import { withConsent } from '../lib/analysisConsent';
import { hasAnalysisToLose } from '../lib/gameFlow';
import Button from './ui/Button';

interface Props {
  gameId: string;
  /** The one before failed: this one goes on from there. */
  again?: boolean;
  /** There is a finished one, which is lost. */
  repeat?: boolean;
}

/** The button that starts the analysis of a game, and says why when it cannot. */
export default function StartAnalysis({ gameId, again = false, repeat = false }: Props) {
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
    },
    onError: (err: Error) => setError(err.message),
  });

  const label = again ? t.retryAnalysis : repeat ? t.repeatAnalysis : t.startAnalysis;
  return (
    <div className="space-y-3">
      <Button variant={repeat ? 'secondary' : 'primary'} onClick={() => start()} disabled={starting}>{starting ? t.starting : label}</Button>
      {again && <p className="text-xs text-ink-muted">{t.retryHint}</p>}
      {error && <p className="text-bad-text text-sm">{error}</p>}
    </div>
  );
}
