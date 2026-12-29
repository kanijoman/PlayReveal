import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { getTeams, nameTeams } from '../api/games';
import type { TeamNames, TeamResponse } from '../api/types';
import { useT } from '../i18n';
import { teamName } from '../lib/enumLabels';

function Swatch({ colour, title }: { colour: string; title: string }) {
  return <span title={title} className="inline-block w-6 h-6 rounded border border-gray-500" style={{ backgroundColor: colour }} />;
}

/** The two teams that the analysis told apart, with what they wear; their names are optional and repeat nothing (#219). */
export default function TeamsSection({ gameId }: { gameId: string }) {
  const t = useT();
  const { data: teams, error } = useQuery({ queryKey: ['teams', gameId], queryFn: () => getTeams(gameId), retry: false });
  return (
    <section>
      <h2 className="text-sm font-semibold text-gray-400 uppercase mb-3">{t.teamsTitle}</h2>
      {error && <p className="text-red-400 text-sm">{error.message}</p>}
      {teams?.length === 0 && <p className="text-gray-500 text-sm">{t.teamsNotFound}</p>}
      {!!teams?.length && <TeamNamesForm key={teams.map((team) => team.name).join('|')} gameId={gameId} teams={teams} />}
    </section>
  );
}

function TeamNamesForm({ gameId, teams }: { gameId: string; teams: TeamResponse[] }) {
  const t = useT();
  const queryClient = useQueryClient();
  const saved = (team: 'A' | 'B') => teams.find((one) => one.team === team)?.name ?? '';
  const [names, setNames] = useState<TeamNames>({ a: saved('A'), b: saved('B') });
  const { mutate: save, isPending, error } = useMutation({
    mutationFn: () => nameTeams(gameId, names),
    onSuccess: (named) => {
      queryClient.setQueryData(['teams', gameId], named);
      queryClient.invalidateQueries({ queryKey: ['games'] });
    },
    onError: () => {/* shown below */},
  });
  const changed = names.a !== saved('A') || names.b !== saved('B');

  return (
    <form onSubmit={(e) => { e.preventDefault(); save(); }} className="space-y-3">
      <div className="grid gap-4 md:grid-cols-2">
        {teams.map((team) => {
          const key = team.team === 'A' ? 'a' : 'b';
          return (
            <div key={team.team} className="bg-gray-800 rounded p-4 space-y-3">
              <div className="flex items-center gap-2">
                <Swatch colour={team.shirt} title={t.shirt} />
                <Swatch colour={team.shorts} title={t.shorts} />
                <input
                  value={names[key]}
                  maxLength={255}
                  aria-label={teamName(t, team.team, [])}
                  placeholder={teamName(t, team.team, [])}
                  onChange={(e) => setNames({ ...names, [key]: e.target.value })}
                  className="flex-1 min-w-0 bg-gray-900 border border-gray-600 rounded px-3 py-1.5 text-sm focus:outline-none focus:border-blue-400"
                />
              </div>
              <div className="flex gap-2">
                {team.picture_urls.map((url) => <img key={url} src={url} alt={teamName(t, team.team, teams)} className="h-32 rounded" />)}
              </div>
            </div>
          );
        })}
      </div>
      <div className="flex items-center gap-3">
        <button type="submit" disabled={!changed || isPending} className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-4 py-1.5 rounded text-sm">
          {isPending ? t.saving : t.saveNames}
        </button>
        <p className="text-xs text-gray-400">{t.teamsHint}</p>
      </div>
      {error && <p className="text-red-400 text-sm">{error.message}</p>}
    </form>
  );
}
