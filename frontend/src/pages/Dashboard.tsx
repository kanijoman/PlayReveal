import { useQuery } from '@tanstack/react-query';
import { Clapperboard } from 'lucide-react';
import { Link } from 'react-router-dom';
import { listGames } from '../api/games';
import GameCard from '../components/GameCard';
import { useT } from '../i18n';

export default function Dashboard() {
  const t = useT();
  const { data: games, error } = useQuery({
    queryKey: ['games'],
    queryFn: listGames,
    refetchInterval: (query) => query.state.data?.some((game) => game.status === 'ANALYZING') ? 3000 : false,
  });

  if (!games) return error ? <p className="text-bad-text">{t.failedGames}</p> : <p className="text-ink-muted">{t.loadingGames}</p>;
  if (games.length === 0) {
    return (
      <div className="flex flex-col items-center gap-3 py-24 text-center">
        <Clapperboard className="h-10 w-10 text-ink-faint" aria-hidden="true" />
        <p className="font-display text-lg font-semibold">{t.noGames}</p>
        <p className="max-w-md text-sm text-ink-muted">{t.newGameHint}</p>
        <Link to="/new" className="btn-primary mt-2">{t.analyseFirst}</Link>
      </div>
    );
  }
  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">{t.navGames}</h1>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">{games.map((game) => <GameCard key={game.id} game={game} />)}</div>
    </div>
  );
}
