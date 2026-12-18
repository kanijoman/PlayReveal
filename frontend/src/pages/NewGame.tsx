import { useState, useRef, useEffect } from 'react';
import { describeUpload, formatSeconds, type UploadProgress } from '../lib/uploadProgress';
import { useNavigate } from 'react-router-dom';
import { useMutation } from '@tanstack/react-query';
import { createGame } from '../api/games';
import type { TeamScope } from '../api/types';
import { useT } from '../i18n';

function UploadBar({ progress, startedMs }: { progress: UploadProgress; startedMs: number }) {
  const t = useT();
  const [now, setNow] = useState(() => Date.now());
  // The clock keeps running when no progress event arrives (stalled upload, server checking the video).
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  const d = describeUpload(progress.loaded, progress.total, startedMs, now);
  const mb = (b: number) => (b / 1024 ** 2).toFixed(0);
  return (
    <div className="space-y-1">
      <div className="w-full bg-gray-700 rounded-full h-2.5">
        <div className="bg-blue-500 h-2.5 rounded-full transition-all duration-300" style={{ width: `${d.pct}%` }} />
      </div>
      <p className="text-xs text-gray-400">
        {mb(progress.loaded)} / {mb(progress.total)} MB · {d.pct}% · {t.elapsed} {formatSeconds(d.elapsedS)}
        {d.remainingS !== null && d.pct < 100 && ` · ${t.remaining} ${formatSeconds(d.remainingS)}`}
      </p>
      {d.pct >= 100 && <p className="text-xs text-blue-300">{t.checkingVideo}</p>}
    </div>
  );
}

export default function NewGame() {
  const t = useT();
  const navigate = useNavigate();
  const fileRef = useRef<HTMLInputElement>(null);
  const [name, setName] = useState('');
  const [team, setTeam] = useState<TeamScope>('BOTH');
  const [teamAName, setTeamAName] = useState('');
  const [teamBName, setTeamBName] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const startedMs = useRef(0);

  const { mutate, isPending } = useMutation({
    mutationFn: (vars: { file: File; name: string; team: TeamScope; teamAName: string; teamBName: string }) =>
      createGame(vars.file, vars.name, vars.team, vars.teamAName || undefined, vars.teamBName || undefined, setProgress),
    onSuccess: (game) => navigate(`/games/${game.id}`),
    onError: (err: Error) => {
      setProgress(null);
      setError(err.message);
    },
  });

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const file = fileRef.current?.files?.[0];
    if (!file) return setError(t.selectFileFirst);
    if (!name.trim()) return setError(t.enterName);
    setError(null);
    setProgress(null);
    startedMs.current = Date.now();
    mutate({ file, name: name.trim(), team, teamAName: teamAName.trim(), teamBName: teamBName.trim() });
  }

  return (
    <div className="p-6 max-w-lg">
      <h1 className="text-2xl font-bold mb-6">{t.uploadTitle}</h1>

      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label className="block text-sm font-medium mb-1">{t.gameNameLabel}</label>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={t.gameNamePlaceholder}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm focus:outline-none focus:border-blue-400"
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="block text-sm font-medium mb-1">{t.teamAName}</label>
            <input
              type="text"
              value={teamAName}
              onChange={(e) => setTeamAName(e.target.value)}
              placeholder={t.teamANamePlaceholder}
              className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm focus:outline-none focus:border-blue-400"
            />
          </div>
          <div>
            <label className="block text-sm font-medium mb-1">{t.teamBName}</label>
            <input
              type="text"
              value={teamBName}
              onChange={(e) => setTeamBName(e.target.value)}
              placeholder={t.teamBNamePlaceholder}
              className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm focus:outline-none focus:border-blue-400"
            />
          </div>
        </div>

        <div>
          <label className="block text-sm font-medium mb-1">{t.analyzeTeamLabel}</label>
          <select
            value={team}
            onChange={(e) => setTeam(e.target.value as TeamScope)}
            className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-2 text-sm focus:outline-none focus:border-blue-400"
          >
            <option value="BOTH">{t.bothTeams}</option>
            <option value="TEAM_A">{t.teamAOnly}</option>
            <option value="TEAM_B">{t.teamBOnly}</option>
          </select>
        </div>

        <div>
          <label className="block text-sm font-medium mb-1">{t.videoFileLabel}</label>
          <input
            ref={fileRef}
            type="file"
            accept="video/*,.ts,.m2ts,.mts"
            className="w-full text-sm text-gray-400 file:mr-4 file:py-1.5 file:px-3 file:rounded file:border-0 file:bg-gray-700 file:text-gray-200 file:text-sm hover:file:bg-gray-600"
          />
        </div>

        {error && <p className="text-red-400 text-sm">{error}</p>}

        {isPending && progress && <UploadBar progress={progress} startedMs={startedMs.current} />}

        <div className="flex gap-3 pt-2">
          <button
            type="submit"
            disabled={isPending}
            className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-5 py-2 rounded text-sm"
          >
            {isPending ? t.uploading : t.upload}
          </button>
          <button
            type="button"
            onClick={() => navigate('/')}
            className="text-gray-400 hover:text-white px-4 py-2 text-sm"
          >
            {t.cancel}
          </button>
        </div>
      </form>
    </div>
  );
}
