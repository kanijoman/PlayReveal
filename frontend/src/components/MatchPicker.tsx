import { useQuery } from '@tanstack/react-query';
import { useState, type ReactNode } from 'react';
import { listCompetitions, listMatches } from '../api/matches';
import type { MatchChoice, MatchSummaryResponse } from '../api/types';
import { useLang, useT } from '../i18n';
import { byDay, levels, matchTitle, type Picked } from '../lib/matchPicker';

/** The archive is published every day, and the API asks for its list again every hour. */
const LISTS_STALE_MS = 3600_000;

export type PickedMatch = MatchChoice & Pick<MatchSummaryResponse, 'home' | 'away'>;

function Dropdown({ label, value, onChange, children }: { label: string; value: string; onChange: (value: string) => void; children: ReactNode }) {
  return (
    <label className="block text-xs text-gray-400">
      {label}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="mt-1 w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm text-gray-100 focus:outline-none focus:border-blue-400"
      >
        {children}
      </select>
    </label>
  );
}

/** Competition, season, stage, day and match. What is chosen goes to `onPick`, and null while there is no match. */
export default function MatchPicker({ onPick }: { onPick: (match: PickedMatch | null) => void }) {
  const t = useT();
  const [picked, setPicked] = useState<Picked>({});
  const { data: all, error } = useQuery({ queryKey: ['competitions'], queryFn: listCompetitions, retry: false, staleTime: LISTS_STALE_MS });

  if (error && !all) return <p className="text-amber-400 text-sm">{t.matchesUnavailable} {error.message}</p>;
  if (!all) return <p className="text-gray-400 text-sm">{t.loadingCompetitions}</p>;

  const { federations, name, seasons, season, groups, competitionId } = levels(all, picked);
  function pick(next: Picked) {
    setPicked(next);
    onPick(null);
  }

  return (
    <div className="space-y-3">
      <Dropdown label={t.competition} value={name} onChange={(value) => pick({ name: value })}>
        <option value="">{t.pickCompetition}</option>
        {federations.map(({ federation, names }) => (
          <optgroup key={federation} label={federation.toUpperCase()}>
            {names.map((one) => <option key={one}>{one}</option>)}
          </optgroup>
        ))}
      </Dropdown>
      {name && (
        <div className="grid gap-3 sm:grid-cols-2">
          <Dropdown label={t.season} value={season} onChange={(value) => pick({ name, season: value })}>
            {seasons.map((one) => <option key={one}>{one}</option>)}
          </Dropdown>
          <Dropdown label={t.stage} value={competitionId} onChange={(value) => pick({ name, season, competitionId: value })}>
            {groups.length > 1 && <option value="">{t.pickStage}</option>}
            {groups.map((one) => <option key={one.id} value={one.id}>{one.group || one.name}</option>)}
          </Dropdown>
        </div>
      )}
      {competitionId && <MatchOfGroup key={competitionId} competitionId={competitionId} onPick={onPick} />}
    </div>
  );
}

function MatchOfGroup({ competitionId, onPick }: { competitionId: string; onPick: (match: PickedMatch | null) => void }) {
  const t = useT();
  const { lang } = useLang();
  const [chosenDay, setDay] = useState<string | null>(null);  // '' is that of the matches without a date
  const [code, setCode] = useState('');
  const { data: matches, error } = useQuery({
    queryKey: ['matches', competitionId], queryFn: () => listMatches(competitionId), retry: false, staleTime: LISTS_STALE_MS,
  });

  if (error && !matches) return <p className="text-amber-400 text-sm">{t.matchesUnavailable} {error.message}</p>;
  if (!matches) return <p className="text-gray-400 text-sm">{t.loadingMatches}</p>;

  const days = byDay(matches);
  const day = days.length === 1 ? days[0] : days.find((one) => one.day === chosenDay);
  const dayName = (iso: string) => iso
    ? new Date(`${iso}T00:00:00`).toLocaleDateString(lang === 'es' ? 'es-ES' : 'en-GB', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' })
    : t.unknownDate;

  function pick(value: string) {
    setCode(value);
    const match = matches?.find((one) => one.code === value);
    onPick(match ? { competition_id: competitionId, code: value, home: match.home, away: match.away } : null);
  }

  return (
    <>
      <Dropdown label={t.matchDay} value={day ? day.day || 'unknown' : ''} onChange={(value) => { setDay(value === 'unknown' ? '' : value || null); pick(''); }}>
        {days.length > 1 && <option value="">{t.pickDay}</option>}
        {days.map((one) => <option key={one.day} value={one.day || 'unknown'}>{dayName(one.day)}</option>)}
      </Dropdown>
      {day && (
        <Dropdown label={t.match} value={code} onChange={pick}>
          <option value="">{t.pickMatch}</option>
          {day.matches.map((one) => <option key={one.code} value={one.code}>{matchTitle(one)}</option>)}
        </Dropdown>
      )}
    </>
  );
}
