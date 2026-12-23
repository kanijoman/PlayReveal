import { useCallback, useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useBlocker } from 'react-router-dom';
import { listBenchCourtClips } from '../api/benchCourt';
import BenchCourtFrame from '../components/BenchCourtFrame';
import BenchFrameChips from '../components/BenchFrameChips';
import { useT } from '../i18n';
import { annotatedFrames, stepFrame } from '../lib/benchCourt';
import { runIfConfirmed, settleBlocked } from '../lib/confirmAction';

/**
 * Court annotation of the calibration bench (#183): the frames of bench/court-frames.json, one at a
 * time, with the court the points draw. Leaving a frame with changes not saved asks first, whether to
 * another frame, to another page (a link, Back) or closing the tab.
 */
export default function BenchCourt() {
  const t = useT();
  const clips = useQuery({ queryKey: ['bench-court-clips'], queryFn: listBenchCourtClips });
  const [clipId, setClipId] = useState<string | null>(null);
  const [frame, setFrame] = useState<number | null>(null);
  const dirty = useRef(false);
  const onDirtyChange = useCallback((value: boolean) => {
    dirty.current = value;
  }, []);

  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (dirty.current) e.preventDefault();
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, []);
  const leaving = useBlocker(({ currentLocation, nextLocation }) => (
    dirty.current && nextLocation.pathname !== currentLocation.pathname
  ));
  useEffect(() => settleBlocked(leaving, t.benchCourtUnsaved), [leaving, t]);

  if (clips.isLoading) return <p className="p-6 text-sm text-gray-400">{t.loading}</p>;
  // Only when there is nothing to show: leaving the editor would lose the points not saved yet.
  if (clips.isLoadingError) {
    return <p role="alert" className="p-6 text-sm text-red-400">{t.benchCourtLoadError} {clips.error.message}</p>;
  }
  const list = clips.data ?? [];
  if (list.length === 0) return <p className="p-6 text-sm text-gray-400">{t.benchCourtNoClips}</p>;

  const clip = list.find((c) => c.clip_id === clipId) ?? list[0];
  const frames = clip.frames.map((f) => f.frame);
  const current = frame !== null && frames.includes(frame) ? frame : frames[0];
  const status = clip.frames.find((f) => f.frame === current);

  function go(nextClip: string, nextFrame: number | null) {
    const apply = () => {
      setClipId(nextClip);
      setFrame(nextFrame);
    };
    if (dirty.current) runIfConfirmed(t.benchCourtUnsaved, apply);
    else apply();
  }

  const navButton = 'px-3 py-1 rounded border border-gray-600 text-sm text-gray-300 hover:bg-gray-800';
  return (
    <div className="p-6 space-y-4">
      <div>
        <h1 className="text-xl font-bold mb-1">{t.benchCourtTitle}</h1>
        <p className="text-sm text-gray-400">{t.benchCourtHint}</p>
      </div>
      {clips.isRefetchError && (
        <p role="alert" className="text-sm text-red-400">{t.benchCourtLoadError} {clips.error.message}</p>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <label className="text-sm text-gray-400">
          {t.benchCourtClip}
          <select
            value={clip.clip_id}
            onChange={(e) => go(e.target.value, null)}
            className="ml-2 rounded border border-gray-600 bg-gray-800 px-2 py-1 text-sm text-white"
          >
            {list.map((c) => (
              <option key={c.clip_id} value={c.clip_id}>
                {c.clip_id} ({annotatedFrames(c)}/{c.frames.length})
              </option>
            ))}
          </select>
        </label>
        <button type="button" className={navButton} onClick={() => go(clip.clip_id, stepFrame(frames, current, -1))}>
          {t.benchCourtPrev}
        </button>
        <BenchFrameChips frames={clip.frames} selected={current} onSelect={(f) => go(clip.clip_id, f)} />
        <button type="button" className={navButton} onClick={() => go(clip.clip_id, stepFrame(frames, current, 1))}>
          {t.benchCourtNext}
        </button>
      </div>
      {status && (
        <BenchCourtFrame
          key={`${clip.clip_id}:${current}`}
          clipId={clip.clip_id}
          frame={current}
          extracted={status.extracted}
          onDirtyChange={onDirtyChange}
        />
      )}
    </div>
  );
}
