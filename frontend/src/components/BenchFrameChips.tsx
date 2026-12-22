import type { BenchCourtFrameResponse } from '../api/types';
import { useT } from '../i18n';

interface Props {
  frames: BenchCourtFrameResponse[];
  selected: number;
  onSelect: (frame: number) => void;
}

/** The frames to annotate of a clip: the number, how many points it has saved, and whether its picture is there. */
export default function BenchFrameChips({ frames, selected, onSelect }: Props) {
  const t = useT();
  return (
    <div className="flex flex-wrap gap-1">
      {frames.map((f) => (
        <button
          key={f.frame}
          type="button"
          onClick={() => onSelect(f.frame)}
          title={f.extracted ? undefined : t.benchCourtNotExtracted}
          className={`px-2 py-1 rounded border text-xs font-mono
            ${f.frame === selected ? 'border-blue-400 bg-gray-700' : 'border-gray-600 hover:bg-gray-800'}
            ${f.points > 0 ? 'text-green-400' : 'text-gray-400'}
            ${f.extracted ? '' : 'opacity-50'}`}
        >
          {f.frame}
          {f.points > 0 && <span className="text-gray-400"> · {f.points}</span>}
        </button>
      ))}
    </div>
  );
}
