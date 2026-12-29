import { useQuery } from '@tanstack/react-query';
import { Film, UploadCloud } from 'lucide-react';
import { useState } from 'react';
import { listLocalVideos } from '../api/games';
import type { LocalVideoResponse } from '../api/types';
import { useLang, useT } from '../i18n';
import { cn } from '../lib/cn';
import { formatBytes, formatDay } from '../lib/format';

/** One that is already in the computer of the server, or a file to upload to it. */
export type PickedVideo = { path: string } | { file: File };

/** The videos of the computer first: they are analysed where they are, without a copy (#223). */
export default function VideoPicker({ onPick }: { onPick: (video: PickedVideo | null) => void }) {
  const t = useT();
  const [upload, setUpload] = useState(false);
  function show(uploading: boolean) {
    if (uploading === upload) return;  // what was chosen is still on screen
    setUpload(uploading);
    onPick(null);
  }
  return (
    <div className="space-y-4">
      <div className="inline-flex rounded border border-line p-0.5 text-sm">
        {([[false, t.videoFromComputer], [true, t.videoFromUpload]] as const).map(([one, label]) => (
          <button key={label} type="button" onClick={() => show(one)} aria-pressed={upload === one}
            className={cn('rounded px-3 py-1.5', upload === one ? 'bg-accent/20 font-medium text-accent-text' : 'text-ink-muted hover:text-ink')}>
            {label}
          </button>
        ))}
      </div>
      {upload ? <Upload onPick={(file) => onPick(file && { file })} /> : <LocalVideos onPick={(video) => onPick({ path: video.path })} />}
    </div>
  );
}

function LocalVideos({ onPick }: { onPick: (video: LocalVideoResponse) => void }) {
  const t = useT();
  const { lang } = useLang();
  const [chosen, setChosen] = useState('');
  const { data: videos, error } = useQuery({ queryKey: ['videos'], queryFn: listLocalVideos, retry: false });
  if (error && !videos) return <p className="text-sm text-warn-text">{t.localVideosFailed} {error.message}</p>;
  if (!videos) return <p className="text-sm text-ink-muted">{t.loading}</p>;
  if (videos.length === 0) return <p className="text-sm text-ink-muted">{t.noLocalVideos}</p>;
  return (
    <div className="space-y-2">
      <ul className="max-h-72 divide-y divide-line overflow-y-auto rounded border border-line">
        {videos.map((video) => (
          <li key={video.path}>
            <button type="button" title={video.path} aria-pressed={chosen === video.path} onClick={() => { setChosen(video.path); onPick(video); }}
              className={cn('flex w-full items-center gap-3 px-3 py-2 text-left text-sm hover:bg-surface-raised', chosen === video.path && 'bg-accent/20 hover:bg-accent/20')}>
              <Film className="h-5 w-5 shrink-0 text-ink-faint" aria-hidden="true" />
              <span className="min-w-0">
                <span className="block truncate font-medium">{video.name}</span>
                <span className="block text-xs text-ink-muted">{[video.folder, formatBytes(video.size_bytes, lang), formatDay(video.modified, lang)].join(' · ')}</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
      <p className="text-xs text-ink-faint">{t.videoNotCopied}</p>
    </div>
  );
}

function Upload({ onPick }: { onPick: (file: File | null) => void }) {
  const t = useT();
  const { lang } = useLang();
  const [file, setFile] = useState<File | null>(null);
  const chosen = file && `${file.name} · ${formatBytes(file.size, lang)}`;
  return (
    <label className="relative flex flex-col items-center gap-2 rounded border-2 border-dashed border-line px-4 py-10 text-center text-sm focus-within:border-accent hover:border-accent">
      <UploadCloud className="h-8 w-8 text-ink-faint" aria-hidden="true" />
      <span className="font-medium">{chosen ?? t.dropVideo}</span>
      <span className="text-xs text-ink-faint">{t.videoIsCopied}</span>
      {/* Over all of it: a file can be dropped on it. */}
      <input type="file" accept="video/*,.ts,.m2ts,.mts" className="absolute inset-0 cursor-pointer opacity-0"
        onChange={(e) => { const one = e.target.files?.[0] ?? null; setFile(one); onPick(one); }} />
    </label>
  );
}
