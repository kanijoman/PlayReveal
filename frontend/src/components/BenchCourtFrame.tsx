import { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { benchCourtImageUrl, getBenchCourtPoints, saveBenchCourtPoints } from '../api/benchCourt';
import type { CourtPointMap } from '../api/types';
import { useT } from '../i18n';
import { samePoints, toPlaced, toPointMap, unsavedAfter } from '../lib/benchCourt';
import CourtFitPanel from './CourtFitPanel';
import CourtPointPicker from './CourtPointPicker';
import { useCourtOverlay } from './useCourtOverlay';

const NO_POINTS: CourtPointMap = {};

interface Props {
  clipId: string;
  frame: number;
  extracted: boolean;
  /** Hears whether the frame has changes not saved yet (the page asks before leaving it). */
  onDirtyChange: (dirty: boolean) => void;
}

/** One frame of the bench (#183): its picture, the points saved, the court they draw and the save. */
export default function BenchCourtFrame({ clipId, frame, extracted, onDirtyChange }: Props) {
  const t = useT();
  const queryClient = useQueryClient();
  const saved = useQuery({
    queryKey: ['bench-court-points', clipId, frame],
    queryFn: () => getBenchCourtPoints(clipId, frame),
    enabled: extracted,
  });
  const [edited, setEdited] = useState<CourtPointMap | null>(null);
  const current = edited ?? saved.data ?? NO_POINTS;
  const overlay = useCourtOverlay(clipId, current);
  const [showCourt, setShowCourt] = useState(true);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [justSaved, setJustSaved] = useState(false);
  const dirty = saved.data !== undefined && !samePoints(current, saved.data);
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);

  const save = useMutation({
    mutationFn: (points: CourtPointMap) => saveBenchCourtPoints(clipId, frame, points),
    onSuccess: (stored, sent) => {
      queryClient.setQueryData(['bench-court-points', clipId, frame], stored);
      queryClient.invalidateQueries({ queryKey: ['bench-court-clips'] });
      setEdited((now) => unsavedAfter(now, sent));
      setSaveError(null);
      setJustSaved(true);
    },
    onError: (err: Error) => setSaveError(err.message),
  });

  if (!extracted) return <p role="alert" className="text-sm text-warn-text">{t.benchCourtNotExtracted}</p>;
  // Only when there is nothing to show: leaving the editor would lose the points not saved yet.
  if (saved.isLoadingError) return <p role="alert" className="text-sm text-bad-text">{t.benchCourtLoadError} {saved.error.message}</p>;
  if (!saved.data) return <p className="text-xs text-ink-muted">{t.loading}</p>;

  return (
    <div className="flex gap-6 items-start">
      <div className="flex-1 min-w-0">
        <CourtPointPicker
          frameUrl={benchCourtImageUrl(clipId, frame)}
          initialPoints={toPlaced(saved.data)}
          onPointsChange={(placed) => {
            setEdited(toPointMap(placed));
            setJustSaved(false);
          }}
          overlay={showCourt ? overlay.lines : undefined}
          markedIds={overlay.check?.deviating}
          uncheckedIds={overlay.check?.unchecked}
        />
      </div>
      <div className="w-72 shrink-0 space-y-3">
        <label className="flex items-center gap-2 text-sm text-ink">
          <input type="checkbox" checked={showCourt} onChange={(e) => setShowCourt(e.target.checked)} />
          {t.benchCourtShowCourt}
        </label>
        <CourtFitPanel overlay={overlay.check} error={overlay.error} />
        <button
          type="button"
          onClick={() => save.mutate(current)}
          disabled={!dirty || save.isPending}
          className="w-full rounded bg-accent-solid px-4 py-2 text-sm font-medium text-accent-ink hover:bg-accent-hover disabled:opacity-40"
        >
          {save.isPending ? t.benchCourtSaving : t.benchCourtSave}
        </button>
        {justSaved && !dirty && <p className="text-sm text-ok-text">{t.benchCourtSaved}</p>}
        {saved.isRefetchError && (
          <p role="alert" className="text-sm text-bad-text">{t.benchCourtLoadError} {saved.error.message}</p>
        )}
        {saveError && <p role="alert" className="text-sm text-bad-text">{saveError}</p>}
      </div>
    </div>
  );
}
