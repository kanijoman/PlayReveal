import type { CourtOverlayResponse } from '../api/types';
import { useT } from '../i18n';
import type { Translations } from '../i18n/translations';
import { verdictOf, type CourtVerdict } from '../lib/benchCourt';
import { courtPointLabel } from '../lib/enumLabels';

interface Props {
  /** What is known of the points as they are now; undefined while the server checks them. */
  overlay: CourtOverlayResponse | undefined;
  error: Error | null;
}

// Green: the points checked agree; yellow: it cannot be told; red: some point is off (#185).
const TONE: Record<CourtVerdict, string> = {
  agree: 'text-green-400',
  agreePartly: 'text-green-400',
  agreeUnchecked: 'text-yellow-400',
  exact: 'text-gray-300',
  deviating: 'text-red-400',
  unclear: 'text-yellow-400',
};
const ALERTS: CourtVerdict[] = ['agreeUnchecked', 'deviating', 'unclear'];

function labels(t: Translations, ids: string[]): string {
  return ids.map((id) => courtPointLabel(t, id)).join(', ');
}

function message(t: Translations, overlay: CourtOverlayResponse, verdict: CourtVerdict): string {
  switch (verdict) {
    case 'agree':
      return t.benchCourtAgree;
    case 'agreePartly':
      return t.benchCourtAgreePartly;
    case 'agreeUnchecked':
      return t.benchCourtAgreeUnchecked;
    case 'deviating':
      return `${t.benchCourtDeviating} ${labels(t, overlay.deviating)}`;
    case 'unclear':
      return t.benchCourtUnclear;
    default:
      return t.benchCourtExact;
  }
}

/** Red: off the others; yellow: nothing checks it (#185). */
function rowTone(overlay: CourtOverlayResponse, id: string): string {
  if (overlay.deviating.includes(id)) return 'text-red-400';
  return overlay.unchecked.includes(id) ? 'text-yellow-400' : 'text-gray-300';
}

/** What the court drawn says about the points (#183): whether they fix it, which disagree, which
 * nothing checks (#185), how far each is. */
export default function CourtFitPanel({ overlay, error }: Props) {
  const t = useT();
  if (error) return <p role="alert" className="text-sm text-red-400">{t.benchCourtFitError} {error.message}</p>;
  if (!overlay) return <p className="text-sm text-gray-400">{t.benchCourtChecking}</p>;
  if (overlay.status !== 'ok') {
    return (
      <p className="text-sm text-yellow-400">
        {overlay.status === 'too_few' ? t.benchCourtTooFew : t.benchCourtDegenerate}
      </p>
    );
  }
  const verdict = verdictOf(overlay);
  const rows = Object.entries(overlay.residuals).sort(([, a], [, b]) => b - a);
  return (
    <div className="space-y-2">
      <p role={ALERTS.includes(verdict) ? 'alert' : undefined} className={`text-sm ${TONE[verdict]}`}>
        {message(t, overlay, verdict)}
      </p>
      {overlay.unchecked.length > 0 && (
        <p className="text-sm text-yellow-400">{t.benchCourtUnchecked} {labels(t, overlay.unchecked)}</p>
      )}
      <table className="w-full text-xs">
        <thead className="text-gray-400">
          <tr>
            <th className="text-left font-normal">{t.benchCourtPoint}</th>
            <th className="text-right font-normal">{t.benchCourtResidual}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([id, px]) => (
            <tr key={id} className={rowTone(overlay, id)}>
              <td>{courtPointLabel(t, id)}</td>
              <td className="text-right font-mono">{px.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
