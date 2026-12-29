import type { PlacedPoint } from '../court/placedPoint';
import { GROUP_COLORS, REFERENCE_POINTS } from '../court/referencePoints';
import { useT } from '../i18n';
import { courtPointLabel } from '../lib/enumLabels';

/** The numbered list of the points already placed, in the order the canvas numbers them. */
export default function PlacedPointsLegend({ placed }: { placed: PlacedPoint[] }) {
  const t = useT();
  if (placed.length === 0) return null;
  return (
    <ol className="mt-2 text-xs text-ink-muted space-y-0.5 columns-2">
      {placed.map((p, i) => {
        const ref_pt = REFERENCE_POINTS.find((r) => r.id === p.refId)!;
        return (
          <li key={p.refId}>
            <span style={{ color: GROUP_COLORS[ref_pt.group] }}>●</span>{' '}
            {i + 1}. {courtPointLabel(t, ref_pt.id)}
          </li>
        );
      })}
    </ol>
  );
}
