import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Trash2 } from 'lucide-react';
import { Link } from 'react-router-dom';
import { deleteGame } from '../api/games';
import type { GameResponse } from '../api/types';
import { useLang, useT } from '../i18n';
import { runIfConfirmed } from '../lib/confirmAction';
import { formatDay } from '../lib/format';
import { formatSeconds } from '../lib/uploadProgress';
import Scoreboard from './Scoreboard';
import StatusBadge from './StatusBadge';
import ProgressBar from './ui/ProgressBar';

/** A game at a glance; all of it goes to its page, except the button that deletes it. */
export default function GameCard({ game }: { game: GameResponse }) {
  const t = useT();
  const { lang } = useLang();
  const queryClient = useQueryClient();
  const { mutate: remove, isPending, error } = useMutation({
    mutationFn: () => deleteGame(game.id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['games'] }),
    onError: () => {/* shown below */},
  });
  const { match } = game;
  const about = match ? [match.competition, match.date && formatDay(match.date, lang)] : [formatDay(game.created_at, lang)];

  return (
    <article className="card relative flex flex-col gap-4 p-5 transition-shadow hover:shadow-panel">
      <div className="flex items-start gap-3">
        <p className="min-w-0 flex-1 truncate text-xs text-ink-muted">{about.filter(Boolean).join(' · ')}</p>
        <StatusBadge status={game.status} />
      </div>
      <Link to={`/games/${game.id}`} aria-label={game.name} className="flex-1 after:absolute after:inset-0">
        {match
          ? <Scoreboard home={{ ...match.home, points: match.home_points }} away={{ ...match.away, points: match.away_points }} />
          : <span className="font-display text-lg font-semibold">{game.name}</span>}
      </Link>
      {game.progress_pct !== null && (
        <div className="space-y-1.5">
          <ProgressBar pct={game.progress_pct} label={t.processing} />
          <p className="text-xs text-ink-muted">
            {Math.round(game.progress_pct)}%{game.remaining_s !== null && ` · ${t.remaining} ${formatSeconds(Math.round(game.remaining_s))}`}
          </p>
        </div>
      )}
      {error && <p className="text-xs text-bad-text">{error.message}</p>}
      {game.status !== 'ANALYZING' && (
        <button
          onClick={() => runIfConfirmed(`${t.confirmDeleteGame}\n\n${game.name}`, () => remove())}
          disabled={isPending} title={t.delete} aria-label={`${t.delete} ${game.name}`}
          className="btn-ghost relative z-10 -mb-2 -mr-2 self-end p-2 hover:text-bad-text"
        >
          <Trash2 className="h-4 w-4" aria-hidden="true" />
        </button>
      )}
    </article>
  );
}
