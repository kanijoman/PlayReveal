import type { CandidateFrameResponse } from '../api/types';
import { useT } from '../i18n';

interface Props {
  frames: CandidateFrameResponse[];
  selectedSecond: number | null;
  onSelect: (second: number) => void;
  hint: string;
}

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

export default function FramePicker({ frames, selectedSecond, onSelect, hint }: Props) {
  const t = useT();
  return (
    <div className="mb-5">
      <p className="text-xs text-gray-400 mb-2">{hint}</p>
      <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
        {frames.map((f) => {
          const active = f.second === selectedSecond;
          return (
            <button
              key={f.second}
              onClick={() => onSelect(f.second)}
              className={`relative rounded overflow-hidden border-2 transition-colors focus:outline-none
                ${active
                  ? 'border-blue-400 ring-1 ring-blue-400'
                  : 'border-gray-600 hover:border-gray-400'}`}
            >
              <img
                src={`data:image/jpeg;base64,${f.thumbnail_base64}`}
                alt={`${t.frameAlt} ${formatTime(f.second)}`}
                className="w-full block"
              />
              <span
                className={`absolute bottom-0 left-0 right-0 text-center text-xs py-0.5
                  ${active ? 'bg-blue-600/80 text-white' : 'bg-black/60 text-gray-300'}`}
              >
                {formatTime(f.second)}
              </span>
              {active && (
                <span className="absolute top-1 right-1 w-4 h-4 bg-blue-500 rounded-full flex items-center justify-center">
                  <svg className="w-2.5 h-2.5 text-white" fill="currentColor" viewBox="0 0 20 20">
                    <path fillRule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clipRule="evenodd" />
                  </svg>
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
