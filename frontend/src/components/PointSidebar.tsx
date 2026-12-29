import type { PlacedPoint } from '../court/placedPoint';
import { GROUP_COLORS, REFERENCE_POINTS } from '../court/referencePoints';
import { useT } from '../i18n';
import { courtGroupLabel, courtPointLabel } from '../lib/enumLabels';

interface Props {
  placed: PlacedPoint[];
  activeId: string;
  onSelect: (refId: string) => void;
  onRemove: (refId: string) => void;
  onClearAll: () => void;
}

const GROUPS = Array.from(new Set(REFERENCE_POINTS.map((r) => r.group)));

/** The reference points grouped, with which one is active, which are placed and the removal buttons. */
export default function PointSidebar({ placed, activeId, onSelect, onRemove, onClearAll }: Props) {
  const t = useT();
  return (
    <div className="w-72 shrink-0 space-y-3 overflow-y-auto max-h-[80vh] pr-1">
      <p className="text-xs text-ink-muted mb-1">{t.pickerHint}</p>
      <p className="text-xs text-warn-text italic mb-2">{t.pickerPerspectiveNote}</p>
      {GROUPS.map((group) => (
        <div key={group}>
          <p className="text-xs font-semibold uppercase tracking-wide mb-1" style={{ color: GROUP_COLORS[group] }}>
            {courtGroupLabel(t, group)}
          </p>
          <div className="space-y-0.5">
            {REFERENCE_POINTS.filter((r) => r.group === group).map((refPt) => {
              const placedIdx = placed.findIndex((p) => p.refId === refPt.id);
              const isPlaced = placedIdx >= 0;
              const isActive = activeId === refPt.id;
              return (
                <div
                  key={refPt.id}
                  className={`flex items-center justify-between rounded px-2 py-1 text-xs cursor-pointer
                    ${isActive ? 'ring-1 ring-ink bg-surface-raised' : 'hover:bg-line'}
                    ${isPlaced ? 'opacity-100' : 'opacity-70'}`}
                  onClick={() => onSelect(refPt.id)}
                >
                  <span className="flex items-center gap-1.5">
                    <span
                      className="inline-block w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ background: GROUP_COLORS[group] }}
                    />
                    {isPlaced && <span className="text-ink-muted font-mono">{placedIdx + 1}.</span>}
                    <span className={isPlaced ? 'text-ink' : 'text-ink-muted'}>{courtPointLabel(t, refPt.id)}</span>
                  </span>
                  <span className="flex items-center gap-1 shrink-0">
                    {isPlaced && (
                      <button
                        type="button"
                        onClick={(e) => { e.stopPropagation(); onRemove(refPt.id); }}
                        className="text-bad-text hover:text-bad ml-1"
                        title={t.pickerRemove}
                      >
                        ✕
                      </button>
                    )}
                    {isActive && !isPlaced && <span className="text-secondary-text">{t.pickerClickFrame}</span>}
                    {isActive && isPlaced && <span className="text-warn-text">{t.pickerReclickMove}</span>}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      ))}

      <div className="pt-2 border-t border-line text-xs text-ink-muted">
        <strong className={placed.length >= 4 ? 'text-ok-text' : 'text-warn-text'}>
          {placed.length} / {REFERENCE_POINTS.length}
        </strong>
        {placed.length < 4 ? ` ${t.pickerNeedFour}` : ` ${t.pickerReady}`}
      </div>

      {placed.length > 0 && (
        <button type="button" onClick={onClearAll} className="text-bad-text hover:text-bad text-xs">
          {t.pickerClearAll}
        </button>
      )}
    </div>
  );
}
