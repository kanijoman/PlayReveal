import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { getTeams, nameTeams } from '../api/games';
import { sayHomeTeam } from '../api/matches';
import type { GameMatchResponse, Team, TeamNames, TeamResponse } from '../api/types';
import { useT } from '../i18n';
import { teamName } from '../lib/enumLabels';
import Swatch from './Swatch';
import Card from './ui/Card';

/**
 * The two teams that the analysis told apart, with what they wear (#219). Their names are those of the official match, if it has been
 * chosen (#220), or the ones that somebody writes, which are optional; none of it repeats the analysis.
 */
export default function TeamsSection({ gameId, match }: { gameId: string; match: GameMatchResponse | null }) {
  const t = useT();
  const { data: teams, error } = useQuery({ queryKey: ['teams', gameId], queryFn: () => getTeams(gameId), retry: false });
  return (
    <Card title={t.teamsTitle}>
      {error && <p className="text-bad-text text-sm">{error.message}</p>}
      {teams?.length === 0 && <p className="text-ink-faint text-sm">{t.teamsNotFound}</p>}
      {!!teams?.length && match && <ClubsOfTheMatch gameId={gameId} teams={teams} match={match} />}
      {!!teams?.length && !match && <TeamNamesForm key={teams.map((team) => team.name).join('|')} gameId={gameId} teams={teams} />}
    </Card>
  );
}

function Pictures({ team, teams }: { team: TeamResponse; teams: TeamResponse[] }) {
  const t = useT();
  return (
    <div className="flex gap-2">
      {team.picture_urls.map((url) => <img key={url} src={url} alt={teamName(t, team.team, teams)} className="h-32 rounded" />)}
    </div>
  );
}

/** Which club each team is comes from what they wear: it can be put right, and it is asked when it is not known. */
function ClubsOfTheMatch({ gameId, teams, match }: { gameId: string; teams: TeamResponse[]; match: GameMatchResponse }) {
  const t = useT();
  const queryClient = useQueryClient();
  const { mutate: say, isPending, error } = useMutation({
    mutationFn: (team: Team) => sayHomeTeam(gameId, team),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['games'] });
      queryClient.invalidateQueries({ queryKey: ['teams', gameId] });
    },
    onError: () => {/* shown below */},
  });
  const button = 'btn-secondary';

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {teams.map((team) => (
          <div key={team.team} className="rounded border border-line p-4 space-y-3">
            <p className="flex items-center gap-2 font-semibold"><Swatch colour={team.shirt} title={t.shirt} />{teamName(t, team.team, teams)}</p>
            <Pictures team={team} teams={teams} />
            {!match.home_team && <button onClick={() => say(team.team)} disabled={isPending} className={button}>{`${t.thisTeamIs} ${match.home.name}`}</button>}
          </div>
        ))}
      </div>
      {match.home_team && (
        <div className="flex items-center gap-3">
          <button onClick={() => say(match.home_team === 'A' ? 'B' : 'A')} disabled={isPending} className={button}>{t.swapTeams}</button>
          <p className="text-xs text-ink-muted">{t.swapTeamsHint}</p>
        </div>
      )}
      {error && <p className="text-bad-text text-sm">{error.message}</p>}
    </div>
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
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {teams.map((team) => {
          const key = team.team === 'A' ? 'a' : 'b';
          return (
            <div key={team.team} className="rounded border border-line p-4 space-y-3">
              <div className="flex items-center gap-2">
                <Swatch colour={team.shirt} title={t.shirt} />
                <input
                  value={names[key]}
                  maxLength={255}
                  aria-label={teamName(t, team.team, [])}
                  placeholder={teamName(t, team.team, [])}
                  onChange={(e) => setNames({ ...names, [key]: e.target.value })}
                  className="input min-w-0 flex-1"
                />
              </div>
              <Pictures team={team} teams={teams} />
            </div>
          );
        })}
      </div>
      <div className="flex items-center gap-3">
        <button type="submit" disabled={!changed || isPending} className="btn-primary">
          {isPending ? t.saving : t.saveNames}
        </button>
        <p className="text-xs text-ink-muted">{t.teamsHint}</p>
      </div>
      {error && <p className="text-bad-text text-sm">{error.message}</p>}
    </form>
  );
}
