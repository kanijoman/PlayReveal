import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { listCompetitions, listMatches } from '../api/matches';
import type { CompetitionResponse, MatchChoice, SeasonMatchResponse } from '../api/types';
import { useLang, useT } from '../i18n';
import { cn } from '../lib/cn';
import { formatDay } from '../lib/format';
import { clubsOf, levels, matchesOfClub, matchTitle, type Picked } from '../lib/matchPicker';
import Dropdown from './ui/Dropdown';

/** The archive is published every day, and the API asks for its list again every hour. */
const LISTS_STALE_MS = 3600_000;

export type PickedMatch = MatchChoice & Pick<SeasonMatchResponse, 'home' | 'away'>;
type OnPick = (match: PickedMatch | null) => void;

/** Competition, season, club and match (#224). What is chosen goes to `onPick`, and null while there is no match. */
export default function MatchPicker({ onPick }: { onPick: OnPick }) {
  const t = useT();
  const [picked, setPicked] = useState<Picked>({});
  const { data: all, error } = useQuery({ queryKey: ['competitions'], queryFn: listCompetitions, retry: false, staleTime: LISTS_STALE_MS });

  if (error && !all) return <p className="text-sm text-warn-text">{t.matchesUnavailable} {error.message}</p>;
  if (!all) return <p className="text-sm text-ink-muted">{t.loadingCompetitions}</p>;

  const { federations, seasons, season } = levels(all, picked);
  const { federation, name } = picked;
  function pick(next: Picked) {
    setPicked(next);
    onPick(null);
  }
  function pickCompetition(value: string) {
    const [of, ...rest] = value.split('|');
    pick(value ? { federation: of as CompetitionResponse['federation'], name: rest.join('|') } : {});
  }

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="sm:col-span-2">
          <Dropdown label={t.competition} value={name ? `${federation}|${name}` : ''} onChange={pickCompetition}>
            <option value="">{t.pickCompetition}</option>
            {federations.map((one) => (
              <optgroup key={one.federation} label={one.federation.toUpperCase()}>
                {one.names.map((its) => <option key={its} value={`${one.federation}|${its}`}>{its}</option>)}
              </optgroup>
            ))}
          </Dropdown>
        </div>
        {name && (
          <Dropdown label={t.season} value={season} onChange={(value) => pick({ federation, name, season: value })}>
            {seasons.map((one) => <option key={one}>{one}</option>)}
          </Dropdown>
        )}
      </div>
      {federation && name && <MatchOfClub key={`${federation}|${name}|${season}`} {...{ federation, name, season, onPick }} />}
    </div>
  );
}

function MatchOfClub({ onPick, ...asked }: { federation: string; name: string; season: string; onPick: OnPick }) {
  const t = useT();
  const { lang } = useLang();
  const [club, setClub] = useState('');
  const [chosen, setChosen] = useState<SeasonMatchResponse | null>(null);
  const { data: matches, error } = useQuery({
    queryKey: ['matches', asked.federation, asked.name, asked.season], queryFn: () => listMatches(asked), retry: false, staleTime: LISTS_STALE_MS,
  });

  if (error && !matches) return <p className="text-sm text-warn-text">{t.matchesUnavailable} {error.message}</p>;
  if (!matches) return <p className="text-sm text-ink-muted">{t.loadingMatches}</p>;

  function pick(match: SeasonMatchResponse | null) {
    setChosen(match);
    onPick(match && { competition_id: match.competition_id, code: match.code, home: match.home, away: match.away });
  }

  const isChosen = (match: SeasonMatchResponse) => chosen?.competition_id === match.competition_id && chosen.code === match.code;
  return (
    <>
      <Dropdown label={t.club} value={club} onChange={(value) => { setClub(value); pick(null); }}>
        <option value="">{t.pickClub}</option>
        {clubsOf(matches).map((one) => <option key={one}>{one}</option>)}
      </Dropdown>
      {club && (
        <ul aria-label={t.match} className="max-h-72 divide-y divide-line overflow-y-auto rounded border border-line">
          {matchesOfClub(matches, club).map((match) => (
            <li key={`${match.competition_id} ${match.code}`}>
              <button type="button" onClick={() => pick(match)} aria-pressed={isChosen(match)}
                className={cn('w-full px-3 py-2 text-left text-sm hover:bg-surface-raised', isChosen(match) && 'bg-accent/20 hover:bg-accent/20')}>
                <span className="block font-medium">{matchTitle(match)}</span>
                <span className="block text-xs text-ink-muted">
                  {[match.date ? formatDay(match.date, lang) : t.unknownDate, match.stage].filter(Boolean).join(' · ')}
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}
