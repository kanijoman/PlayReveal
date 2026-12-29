import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { createGame, createLocalGame, startAnalysis } from '../api/games';
import { chooseMatch } from '../api/matches';
import MatchPicker, { type PickedMatch } from '../components/MatchPicker';
import Button from '../components/ui/Button';
import Card from '../components/ui/Card';
import UploadBar from '../components/UploadBar';
import VideoPicker, { type PickedVideo } from '../components/VideoPicker';
import { useT } from '../i18n';
import type { UploadProgress } from '../lib/uploadProgress';

interface NewOne {
  video: PickedVideo;
  name: string;
  match: PickedMatch | null;
}

export default function NewGame() {
  const t = useT();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [name, setName] = useState('');
  const [video, setVideo] = useState<PickedVideo | null>(null);
  const [match, setMatch] = useState<PickedMatch | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const startedMs = useRef(0);

  const { mutate, isPending } = useMutation({
    mutationFn: async ({ video, name, match }: NewOne) => {
      const game = 'path' in video ? await createLocalGame(video.path, name) : await createGame(video.file, name, setProgress);
      let matchError: string | undefined;
      if (match) {
        const { competition_id, code } = match;
        await chooseMatch(game.id, { competition_id, code }).catch((err: Error) => { matchError = err.message; });
      }
      // Nothing else is needed. If it cannot start, the game is there all the same, and its page has the button and why.
      await startAnalysis(game.id, false).catch(() => undefined);
      return { game, matchError };
    },
    // A match that could not be saved is chosen again in the page of the game; the analysis does not wait for it.
    onSuccess: ({ game, matchError }) => {
      queryClient.invalidateQueries({ queryKey: ['games'] });
      navigate(`/games/${game.id}`, { state: { matchError } });
    },
    onError: (err: Error) => {
      setProgress(null);
      setError(err.message);
    },
  });

  const title = name.trim() || (match ? `${match.home} - ${match.away}`.slice(0, 255) : '');

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!video) return setError(t.selectFileFirst);
    if (!title) return setError(t.enterName);
    setError(null);
    setProgress(null);
    startedMs.current = Date.now();
    mutate({ video, name: title, match });
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">{t.newGame}</h1>
        <p className="mt-1 text-sm text-ink-muted">{t.newGameHint}</p>
      </div>
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
        <Card title={t.pickVideo}><VideoPicker onPick={setVideo} /></Card>
        <Card title={t.matchTitle}>
          <p className="mb-4 text-sm text-ink-muted">{t.matchOptional}</p>
          <MatchPicker onPick={setMatch} />
          <label className="mt-4 block text-xs font-medium text-ink-muted">
            {t.gameNameLabel}
            <input type="text" value={name} maxLength={255} onChange={(e) => setName(e.target.value)}
              placeholder={match ? title : t.gameNamePlaceholder} className="input mt-1" />
          </label>
        </Card>
      </div>
      {error && <p role="alert" className="text-sm text-bad-text">{error}</p>}
      {isPending && progress && <UploadBar progress={progress} startedMs={startedMs.current} />}
      <div className="flex gap-3">
        <Button type="submit" disabled={isPending || !video}>{isPending ? t.starting : t.analyse}</Button>
        <Button variant="ghost" onClick={() => navigate('/')}>{t.cancel}</Button>
      </div>
    </form>
  );
}
