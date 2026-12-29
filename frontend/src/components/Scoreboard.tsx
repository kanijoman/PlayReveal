import { useT } from '../i18n';
import { cn } from '../lib/cn';
import Swatch from './Swatch';

export interface Side {
  name: string;
  shirt: string | null;
  points: number | null;
}

/** The two clubs of a match, the home one first, and how it ended if it is known. */
export default function Scoreboard({ home, away, large = false }: { home: Side; away: Side; large?: boolean }) {
  const t = useT();
  const other = (side: Side) => (side === home ? away : home).points;
  return (
    <div className={cn('space-y-2', large && 'max-w-xl')}>
      {[home, away].map((side, i) => {
        const won = side.points !== null && side.points > (other(side) ?? Infinity);
        return (
          <div key={i} className={cn('flex items-center gap-3', large && 'text-2xl')}>
            {side.shirt ? <Swatch colour={side.shirt} title={t.firstKit} /> : <span className="h-5 w-5 shrink-0 rounded-full border border-dashed border-line" />}
            <span className={cn('min-w-0 flex-1 font-display', large ? 'break-words' : 'truncate', side.points === null || won ? 'font-semibold' : 'text-ink-muted')}>{side.name}</span>
            <span className={cn('font-display tabular-nums', won ? 'font-bold' : 'text-ink-muted')}>{side.points}</span>
          </div>
        );
      })}
    </div>
  );
}
