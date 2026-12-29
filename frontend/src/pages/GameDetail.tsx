import { useQuery } from '@tanstack/react-query';
import { Link, useLocation, useParams } from 'react-router-dom';
import { getGame } from '../api/games';
import type { GameDetailResponse } from '../api/types';
import AnalysisPanel from '../components/AnalysisPanel';
import GameReport from '../components/GameReport';
import MatchSection from '../components/MatchSection';
import Scoreboard from '../components/Scoreboard';
import StartAnalysis from '../components/StartAnalysis';
import StatusBadge from '../components/StatusBadge';
import { useLang, useT } from '../i18n';
import { formatMoment } from '../lib/format';
import { courtCanBeMarked, hasAnalysisToLose } from '../lib/gameFlow';

/** All there is of a game, whatever its analysis has got to: it is started, followed and read here (#225). */
export default function GameDetail() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const state = useLocation().state as { matchError?: string } | null;  // from the page that makes the game
  const { data: game, isLoading } = useQuery({ queryKey: ['games', id], queryFn: () => getGame(id!), enabled: !!id });

  if (isLoading) return <p className="text-ink-muted">{t.loading}</p>;
  if (!id || !game) return <p className="text-bad-text">{t.gameNotFound}</p>;
  return (
    <div className="space-y-6">
      <Heading game={game} />
      {game.status === 'DONE'
        ? <GameReport game={game} />
        : (
          <>
            {!game.video_found && <p className="text-sm text-warn-text">{t.videoMoved} {game.video_filename}</p>}
            <AnalysisPanel gameId={id} status={game.status} />
          </>
        )}
      <MatchSection gameId={id} match={game.match} notSaved={state?.matchError} />
      <Court game={game} />
      {hasAnalysisToLose(game.status) && <StartAnalysis gameId={id} repeat />}
    </div>
  );
}

function Heading({ game }: { game: GameDetailResponse }) {
  const t = useT();
  const { lang } = useLang();
  const { match } = game;
  const about = match && [match.competition.name, match.competition.season, match.competition.group, match.date && formatMoment(match.date, lang)];
  const side = (club: 'home' | 'away') => ({
    name: match![club].name, shirt: match![club].first_kit?.shirt ?? null, points: match![`${club}_points`],
  });
  return (
    <header className="space-y-3">
      <Link to="/" className="text-sm text-secondary-text hover:underline">{t.backToDashboard}</Link>
      <div className="flex flex-wrap items-center gap-3 text-sm text-ink-muted">
        <StatusBadge status={game.status} />
        {about && <span>{about.filter(Boolean).join(' · ')}</span>}
      </div>
      <h1 className={match ? 'sr-only' : 'text-2xl font-bold'}>{game.name}</h1>
      {match && <Scoreboard large home={side('home')} away={side('away')} />}
    </header>
  );
}

/** Before there is a report, which already says it. */
function Court({ game }: { game: GameDetailResponse }) {
  const t = useT();
  const byHand = game.control_point_set;
  if (game.status === 'DONE') return null;
  return (
    <p className="text-sm text-ink-muted">
      {`${t.courtLabel}: ${byHand ? `${t.courtMarkedByHand} ${byHand.reprojection_error?.toFixed(3) ?? '—'} m` : t.courtFoundAlone}. `}
      {courtCanBeMarked(game.status) && (
        <><Link to={`/games/${game.id}/calibrate`} className="text-secondary-text hover:underline">{t.markCourt}</Link>{'. '}{t.markCourtHint}</>
      )}
    </p>
  );
}
