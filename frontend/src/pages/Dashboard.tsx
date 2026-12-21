import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { listGames, deleteGame } from '../api/games';
import type { GameResponse } from '../api/types';
import { useLang, useT } from '../i18n';
import { teamScopeLabel } from '../lib/enumLabels';
import { runIfConfirmed } from '../lib/confirmAction';

const STATUS_BADGE: Record<string, string> = {
  UPLOADED: 'bg-gray-500',
  TEAM_ASSIGNMENT: 'bg-blue-500',
  READY: 'bg-green-500',
  ANALYZING: 'bg-purple-500',
  DONE: 'bg-emerald-600',
  FAILED: 'bg-red-600',
};

function GameRow({ game }: { game: GameResponse }) {
  const t = useT();
  const { lang } = useLang();
  const queryClient = useQueryClient();
  const [error, setError] = useState<string | null>(null);
  const { mutate: remove } = useMutation({
    mutationFn: () => deleteGame(game.id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['games'] }),
    onError: (err: Error) => setError(err.message),
  });

  const statusLabel: Record<string, string> = {
    UPLOADED: t.statusUploaded,
    TEAM_ASSIGNMENT: t.statusTeamAssignment,
    READY: t.statusReady,
    ANALYZING: t.statusAnalyzing,
    DONE: t.statusDone,
    FAILED: t.statusFailed,
  };

  const teamNames = [game.team_a_name, game.team_b_name].filter(Boolean).join(' vs ');

  return (
    <tr className="border-b border-gray-700">
      <td className="py-2 px-3">
        <Link to={`/games/${game.id}`} className="text-blue-400 hover:underline">
          {game.name}
        </Link>
        {teamNames && <p className="text-xs text-gray-500 mt-0.5">{teamNames}</p>}
        {error && <p className="text-xs text-red-400 mt-0.5">{error}</p>}
      </td>
      <td className="py-2 px-3">
        <span className={`rounded px-2 py-0.5 text-xs text-white ${STATUS_BADGE[game.status] ?? 'bg-gray-600'}`}>
          {statusLabel[game.status] ?? game.status}
        </span>
      </td>
      <td className="py-2 px-3 text-sm text-gray-400">{teamScopeLabel(t, game.analyzed_team)}</td>
      <td className="py-2 px-3 text-sm text-gray-400">
        {new Date(game.created_at).toLocaleString(lang === 'es' ? 'es-ES' : 'en-GB')}
      </td>
      <td className="py-2 px-3 text-right">
        <button
          onClick={() => runIfConfirmed(`${t.confirmDeleteGame}\n\n${game.name}`, () => remove())}
          className="text-red-400 hover:text-red-300 text-sm"
        >
          {t.delete}
        </button>
      </td>
    </tr>
  );
}

export default function Dashboard() {
  const t = useT();
  const { data: games, isLoading, isError } = useQuery({
    queryKey: ['games'],
    queryFn: listGames,
  });

  if (isLoading) return <p className="p-6 text-gray-400">{t.loadingGames}</p>;
  if (isError) return <p className="p-6 text-red-400">{t.failedGames}</p>;

  return (
    <div className="p-6">
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-xl font-semibold text-gray-200">{t.navGames}</h1>
        <Link
          to="/new"
          className="bg-blue-600 hover:bg-blue-500 text-white px-4 py-2 rounded text-sm"
        >
          {t.newGame}
        </Link>
      </div>

      {games && games.length === 0 ? (
        <p className="text-gray-500">{t.noGames}</p>
      ) : (
        <table className="w-full text-left text-sm">
          <thead className="text-gray-400 text-xs uppercase">
            <tr>
              <th className="py-2 px-3">{t.colName}</th>
              <th className="py-2 px-3">{t.colStatus}</th>
              <th className="py-2 px-3">{t.colTeam}</th>
              <th className="py-2 px-3">{t.colCreated}</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {games?.map((g) => <GameRow key={g.id} game={g} />)}
          </tbody>
        </table>
      )}
    </div>
  );
}
