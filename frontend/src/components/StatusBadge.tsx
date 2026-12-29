import type { GameStatus } from '../api/types';
import { useT } from '../i18n';
import { cn } from '../lib/cn';
import { gameStatusLabel } from '../lib/enumLabels';

const TONE: Record<GameStatus, string> = {
  UPLOADED: 'border-line bg-line/50 text-ink-muted',
  ANALYZING: 'border-secondary/30 bg-secondary/20 text-secondary-text',
  DONE: 'border-ok/30 bg-ok/15 text-ok-text',
  FAILED: 'border-bad/30 bg-bad/20 text-bad-text',
};

export default function StatusBadge({ status }: { status: GameStatus }) {
  const t = useT();
  return <span className={cn('shrink-0 rounded-full border px-2.5 py-0.5 text-xs font-medium', TONE[status])}>{gameStatusLabel(t, status)}</span>;
}
