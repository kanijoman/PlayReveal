import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { chooseMatch, removeMatch } from '../api/matches';
import type { ClubResponse, GameMatchResponse } from '../api/types';
import { useT } from '../i18n';
import MatchPicker, { type PickedMatch } from './MatchPicker';
import Swatch from './Swatch';
import Card from './ui/Card';

function Club({ club }: { club: ClubResponse }) {
  const t = useT();
  return (
    <div className="space-y-2">
      <p className="flex items-center gap-2 font-semibold">
        {club.first_kit && <Swatch colour={club.first_kit.shirt} title={t.firstKit} />}
        {club.second_kit && <Swatch colour={club.second_kit.shirt} title={t.secondKit} />}
        {club.name}
      </p>
      <details>
        <summary className="cursor-pointer text-xs text-ink-muted">{t.squad} ({club.players.length})</summary>
        <ul className="mt-2 text-xs space-y-0.5">
          {club.players.map((player) => (
            <li key={player.id}><span className="inline-block w-8 font-mono text-ink-muted">{player.number ?? '—'}</span>{player.name}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

/** The clubs of the official match that a game is of (the page says above how it ended), which can be chosen, changed and taken away at any time (#220). `notSaved` is why the
 *  one that was chosen with the video could not be saved. */
export default function MatchSection({ gameId, match, notSaved }: { gameId: string; match: GameMatchResponse | null; notSaved?: string }) {
  const t = useT();
  const queryClient = useQueryClient();
  const [choosing, setChoosing] = useState(false);
  const [picked, setPicked] = useState<PickedMatch | null>(null);
  const { mutate: save, isPending, isSuccess, error } = useMutation({
    mutationFn: async (choice: PickedMatch | null) => {
      if (choice) await chooseMatch(gameId, { competition_id: choice.competition_id, code: choice.code });
      else await removeMatch(gameId);
    },
    onSuccess: () => {
      setChoosing(false);
      setPicked(null);
      queryClient.invalidateQueries({ queryKey: ['games'] });
      queryClient.invalidateQueries({ queryKey: ['teams', gameId] });
    },
    onError: () => {/* shown below */},
  });
  const link = 'btn-secondary';

  return (
    <Card title={t.matchTitle}>
      <div className="space-y-4 text-sm">
      {match && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2"><Club club={match.home} /><Club club={match.away} /></div>
      )}
      {notSaved && !match && !isSuccess && <p className="text-warn-text">{t.matchNotSaved} {notSaved}</p>}
      {!match && !choosing && <p className="text-ink-muted">{t.noMatch}</p>}
      {choosing ? (
        <div className="space-y-4">
          <MatchPicker onPick={setPicked} />
          <div className="flex gap-3">
            <button onClick={() => save(picked)} disabled={!picked || isPending} className="btn-primary">
              {isPending ? t.saving : t.saveMatch}
            </button>
            <button onClick={() => { setChoosing(false); setPicked(null); }} className={link}>{t.cancel}</button>
          </div>
        </div>
      ) : (
        <div className="flex gap-3">
          <button onClick={() => setChoosing(true)} className={link}>{match ? t.changeMatch : t.chooseMatch}</button>
          {match && <button onClick={() => save(null)} disabled={isPending} className={link}>{t.removeMatch}</button>}
        </div>
      )}
      {error && <p className="text-bad-text">{error.message}</p>}
      </div>
    </Card>
  );
}
