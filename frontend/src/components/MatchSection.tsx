import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { chooseMatch, removeMatch } from '../api/matches';
import type { ClubResponse, GameMatchResponse } from '../api/types';
import { useLang, useT } from '../i18n';
import { matchTitle } from '../lib/matchPicker';
import MatchPicker, { type PickedMatch } from './MatchPicker';
import Swatch from './Swatch';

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
        <summary className="cursor-pointer text-xs text-gray-400">{t.squad} ({club.players.length})</summary>
        <ul className="mt-2 text-xs space-y-0.5">
          {club.players.map((player) => (
            <li key={player.id}><span className="inline-block w-8 font-mono text-gray-400">{player.number ?? '—'}</span>{player.name}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

/** The official match that a game is of, which can be chosen, changed and taken away at any time (#220). `notSaved` is why the
 *  one that was chosen with the video could not be saved. */
export default function MatchSection({ gameId, match, notSaved }: { gameId: string; match: GameMatchResponse | null; notSaved?: string }) {
  const t = useT();
  const { lang } = useLang();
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
  const link = 'text-blue-400 hover:underline disabled:opacity-50';

  return (
    <section className="bg-gray-800 rounded p-4 space-y-4 text-sm mb-6">
      <h2 className="text-xs font-semibold text-gray-400 uppercase">{t.matchTitle}</h2>
      {match && (
        <>
          <div>
            <p className="text-base font-semibold">
              {matchTitle({ home: match.home.name, away: match.away.name, home_points: match.home_points, away_points: match.away_points })}
            </p>
            <p className="text-xs text-gray-400">
              {[match.competition.name, match.competition.season, match.competition.group,
                match.date && new Date(match.date).toLocaleString(lang === 'es' ? 'es-ES' : 'en-GB', { dateStyle: 'medium', timeStyle: 'short' }),
              ].filter(Boolean).join(' · ')}
            </p>
          </div>
          <div className="grid gap-4 sm:grid-cols-2"><Club club={match.home} /><Club club={match.away} /></div>
        </>
      )}
      {notSaved && !match && !isSuccess && <p className="text-amber-400">{t.matchNotSaved} {notSaved}</p>}
      {!match && !choosing && <p className="text-gray-400">{t.noMatch}</p>}
      {choosing ? (
        <div className="space-y-4">
          <MatchPicker onPick={setPicked} />
          <div className="flex gap-4">
            <button onClick={() => save(picked)} disabled={!picked || isPending} className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-4 py-1.5 rounded">
              {isPending ? t.saving : t.saveMatch}
            </button>
            <button onClick={() => { setChoosing(false); setPicked(null); }} className={link}>{t.cancel}</button>
          </div>
        </div>
      ) : (
        <div className="flex gap-4">
          <button onClick={() => setChoosing(true)} className={link}>{match ? t.changeMatch : t.chooseMatch}</button>
          {match && <button onClick={() => save(null)} disabled={isPending} className={link}>{t.removeMatch}</button>}
        </div>
      )}
      {error && <p className="text-red-400">{error.message}</p>}
    </section>
  );
}
