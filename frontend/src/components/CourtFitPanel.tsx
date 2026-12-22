import type { CourtCheck, CourtOverlayResponse } from '../api/types';
import { useT } from '../i18n';
import type { Translations } from '../i18n/translations';
import { courtPointLabel } from '../lib/enumLabels';

interface Props {
  overlay: CourtOverlayResponse | undefined;
  error: Error | null;
}

const TONE: Record<CourtCheck, string> = {
  agree: 'text-green-400',
  exact: 'text-gray-300',
  deviating: 'text-red-400',
  unclear: 'text-red-400',
};

function verdict(t: Translations, overlay: CourtOverlayResponse): string {
  switch (overlay.check) {
    case 'agree':
      return t.benchCourtAgree;
    case 'deviating':
      return `${t.benchCourtDeviating} ${overlay.deviating.map((id) => courtPointLabel(t, id)).join(', ')}`;
    case 'unclear':
      return t.benchCourtUnclear;
    default:
      return t.benchCourtExact;
  }
}

/** What the court drawn says about the points (#183): whether they fix it, which disagree, how far each is. */
export default function CourtFitPanel({ overlay, error }: Props) {
  const t = useT();
  if (error) return <p role="alert" className="text-sm text-red-400">{t.benchCourtFitError} {error.message}</p>;
  if (!overlay) return null;
  if (overlay.status !== 'ok') {
    return (
      <p className="text-sm text-yellow-400">
        {overlay.status === 'too_few' ? t.benchCourtTooFew : t.benchCourtDegenerate}
      </p>
    );
  }
  const check = overlay.check ?? 'exact';
  const rows = Object.entries(overlay.residuals).sort(([, a], [, b]) => b - a);
  return (
    <div className="space-y-2">
      <p role={TONE[check] === 'text-red-400' ? 'alert' : undefined} className={`text-sm ${TONE[check]}`}>
        {verdict(t, overlay)}
      </p>
      <table className="w-full text-xs">
        <thead className="text-gray-400">
          <tr>
            <th className="text-left font-normal">{t.benchCourtPoint}</th>
            <th className="text-right font-normal">{t.benchCourtResidual}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([id, px]) => (
            <tr key={id} className={overlay.deviating.includes(id) ? 'text-red-400' : 'text-gray-300'}>
              <td>{courtPointLabel(t, id)}</td>
              <td className="text-right font-mono">{px.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
