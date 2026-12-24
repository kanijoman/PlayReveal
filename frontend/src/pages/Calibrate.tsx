import { useRef, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import CourtPointPicker, { CourtPointPickerHandle } from '../components/CourtPointPicker';
import FramePicker from '../components/FramePicker';
import {
  calibrationFrameUrl,
  listCandidateFrames,
  submitControlPoints,
  listCalibrationProfiles,
  saveCalibrationProfile,
  applyCalibrationProfile,
  deleteCalibrationProfile,
} from '../api/games';
import type { HomographyPreviewResponse } from '../api/types';
import { useT } from '../i18n';
import { runIfConfirmed } from '../lib/confirmAction';
import { forgetAnalysis } from '../lib/analysisCache';
import { withConsent, type Discarding } from '../lib/analysisConsent';
import { calibrationVerdict } from '../lib/calibrationVerdict';
import { markingDiscardsAnalysis } from '../lib/gameFlow';

const NO_OUTLIERS: number[] = [];

export default function Calibrate() {
  const t = useT();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const pickerRef = useRef<CourtPointPickerHandle>(null);

  // The backend's answer to the last calculation: preview, error, validated and outliers (#123).
  const [calibration, setCalibration] = useState<HomographyPreviewResponse | null>(null);
  const verdict = calibration ? calibrationVerdict(calibration) : null;
  const [error, setError] = useState<string | null>(null);

  // Frame selector state — null means use the default (first candidate)
  const [selectedSecond, setSelectedSecond] = useState<number | null>(null);

  /** Both ways of calibrating save at once: only with the user's word if that discards a finished analysis. */
  function save(calibrate: Discarding<HomographyPreviewResponse>) {
    return withConsent(queryClient, id!, { loses: markingDiscardsAnalysis, message: t.confirmMarkCourt }, calibrate);
  }

  function onCalibrated(result: HomographyPreviewResponse | null) {
    if (!result) return;  // the user would not lose the analysis
    setCalibration(result);
    forgetAnalysis(queryClient, id!);
    setError(null);
  }

  // Load candidate frames for the frame selector
  const { data: candidateFrames, isLoading: loadingFrames, isError: framesFailed } = useQuery({
    queryKey: ['calibration-frames', id],
    queryFn: () => listCandidateFrames(id!),
    enabled: !!id,
    staleTime: Infinity,
  });

  // When frames arrive for the first time, auto-select the first one
  const resolvedSecond =
    selectedSecond ?? (candidateFrames && candidateFrames.length > 0 ? candidateFrames[0].second : 30);

  // Profile UI state
  const [selectedProfileId, setSelectedProfileId] = useState<number | ''>('');
  const [profileName, setProfileName] = useState('');
  const [profileSavedMsg, setProfileSavedMsg] = useState(false);

  // Load saved profiles
  const { data: profiles } = useQuery({
    queryKey: ['calibration-profiles'],
    queryFn: listCalibrationProfiles,
  });

  // Calculate homography from picked points
  const { mutate: calculate, isPending } = useMutation({
    mutationFn: async () => {
      const pts = pickerRef.current?.getPoints() ?? [];
      if (pts.length < 4) throw new Error(t.needFourPoints);
      return save((discardAnalysis) => submitControlPoints(id!, pts, discardAnalysis));
    },
    onSuccess: onCalibrated,
    onError: (err: Error) => setError(err.message),
  });

  // Apply a saved profile
  const { mutate: applyProfile, isPending: applyingProfile } = useMutation({
    mutationFn: () => save((discardAnalysis) => applyCalibrationProfile(id!, selectedProfileId as number, discardAnalysis)),
    onSuccess: onCalibrated,
    onError: (err: Error) => setError(err.message),
  });

  // Save current calibration as profile
  const { mutate: saveProfile, isPending: savingProfile } = useMutation({
    mutationFn: () => saveCalibrationProfile(profileName.trim(), id!),
    onSuccess: () => {
      setProfileSavedMsg(true);
      setProfileName('');
      queryClient.invalidateQueries({ queryKey: ['calibration-profiles'] });
      setTimeout(() => setProfileSavedMsg(false), 3000);
    },
    onError: (err: Error) => setError(err.message),
  });

  // Delete a profile
  const { mutate: deleteProfile } = useMutation({
    mutationFn: (pid: number) => deleteCalibrationProfile(pid),
    onSuccess: () => {
      setError(null);
      setSelectedProfileId('');
      queryClient.invalidateQueries({ queryKey: ['calibration-profiles'] });
    },
    onError: (err: Error) => setError(err.message),
  });

  if (!id) return null;

  return (
    <div className="p-6">
      <h1 className="text-xl font-bold mb-1">{t.calibrateTitle}</h1>
      <p className="text-sm text-yellow-400 mb-1">{t.markCourtHint}</p>
      <p className="text-sm text-gray-400 mb-4">{t.calibrateHint}</p>

      {/* ── Frame selector ── */}
      {loadingFrames && (
        <p className="text-xs text-gray-400 mb-4">{t.loadingFrames}</p>
      )}
      {framesFailed && (
        <p role="alert" className="text-sm text-red-400 mb-4">{t.framesLoadError}</p>
      )}
      {candidateFrames && candidateFrames.length > 0 && (
        <FramePicker
          frames={candidateFrames}
          selectedSecond={resolvedSecond}
          onSelect={(sec) => {
            setSelectedSecond(sec);
            // Reset picker points and the last result when the frame changes
            pickerRef.current?.clearPoints?.();
            setCalibration(null);
          }}
          hint={t.framePickerHint}
        />
      )}

      <div className="flex gap-6 items-start">
        {/* ── Left: point picker + action buttons ── */}
        <div className="flex-1 min-w-0">
          <CourtPointPicker
            ref={pickerRef}
            frameUrl={calibrationFrameUrl(id, resolvedSecond)}
            outlierIndices={verdict?.outlierIndices ?? NO_OUTLIERS}
          />

          {/* Action buttons — below the picker */}
          {error && <p className="mt-3 text-red-400 text-sm">{error}</p>}
          <div className="mt-4 flex gap-3">
            <button
              onClick={() => calculate()}
              disabled={isPending}
              className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-5 py-2 rounded text-sm"
            >
              {isPending ? t.calculating : t.calcHomography}
            </button>
            {verdict?.canContinue && (
              <button
                onClick={() => navigate(`/games/${id}`)}
                className="bg-green-600 hover:bg-green-500 text-white px-5 py-2 rounded text-sm"
              >
                {t.continue}
              </button>
            )}
            <button
              onClick={() => navigate('/')}
              className="text-gray-400 hover:text-white px-4 py-2 text-sm"
            >
              {t.cancel}
            </button>
          </div>
        </div>

        {/* ── Right: controls panel ── */}
        <div className="w-80 shrink-0 space-y-4">

          {/* Load saved profile */}
          {profiles && profiles.length > 0 && (
            <div className="bg-gray-800 rounded p-3 space-y-2">
              <p className="text-xs font-semibold uppercase tracking-wide text-gray-400">{t.loadProfile}</p>
              <select
                value={selectedProfileId}
                onChange={(e) => setSelectedProfileId(e.target.value === '' ? '' : Number(e.target.value))}
                className="w-full bg-gray-700 border border-gray-600 rounded px-2 py-1 text-sm focus:outline-none"
              >
                <option value="">— {t.selectProfile} —</option>
                {profiles.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.reprojection_error.toFixed(3)} m)
                  </option>
                ))}
              </select>
              <div className="flex gap-2">
                <button
                  onClick={() => applyProfile()}
                  disabled={selectedProfileId === '' || applyingProfile}
                  className="flex-1 bg-blue-600 hover:bg-blue-500 disabled:opacity-40 text-white px-3 py-1.5 rounded text-sm"
                >
                  {applyingProfile ? t.applying : t.applyProfile}
                </button>
                {selectedProfileId !== '' && (
                  <button
                    onClick={() => runIfConfirmed(t.confirmDeleteProfile, () => deleteProfile(selectedProfileId as number))}
                    className="text-red-400 hover:text-red-300 text-xs px-2"
                  >
                    {t.deleteProfile}
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Verdict of the backend: error, validated or not, mis-clicked points */}
          {calibration && verdict && (
            <div className="bg-gray-800 rounded p-3">
              <p className="text-xs font-semibold uppercase tracking-wide text-gray-400 mb-1">
                {t.reprojectionErrorLabel}
              </p>
              <p className="text-lg font-semibold text-green-400">
                {calibration.reprojection_error !== null ? `${calibration.reprojection_error.toFixed(3)} m` : '—'}
              </p>
              <p className="text-xs mt-0.5">
                {verdict.quality === 'verified' && <span className="text-green-400">{t.qualityExcellent}</span>}
                {verdict.quality === 'rejected' && <span className="text-red-400">{t.qualityTooHigh}</span>}
                {verdict.quality === 'notVerifiable' && <span className="text-yellow-400">{t.calibrationNotVerifiable}</span>}
              </p>
              {verdict.outlierIndices.length > 0 && (
                <p className="text-xs text-red-400 mt-1">
                  {t.calibrationOutliers} {verdict.outlierIndices.map((i) => i + 1).join(', ')}
                </p>
              )}
            </div>
          )}

          {/* Bird's-eye preview */}
          {calibration && (
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-gray-400 mb-1">{t.birdEyePreview}</p>
              <img
                src={`data:image/jpeg;base64,${calibration.bird_eye_view_base64}`}
                alt={t.birdEyePreview}
                className="w-full border border-gray-600 rounded"
              />
            </div>
          )}

          {/* Save as reusable profile: only a verified calibration */}
          {verdict?.canSaveProfile && (
            <div className="border-t border-gray-700 pt-4 space-y-2">
              <p className="text-sm text-gray-300">{t.saveAsProfile}</p>
              <input
                type="text"
                value={profileName}
                onChange={(e) => setProfileName(e.target.value)}
                placeholder={t.profileNamePlaceholder}
                className="w-full bg-gray-800 border border-gray-600 rounded px-3 py-1.5 text-sm focus:outline-none focus:border-blue-400"
              />
              <button
                onClick={() => saveProfile()}
                disabled={!profileName.trim() || savingProfile}
                className="w-full bg-purple-600 hover:bg-purple-500 disabled:opacity-40 text-white px-4 py-1.5 rounded text-sm"
              >
                {savingProfile ? t.saving : t.saveProfile}
              </button>
              {profileSavedMsg && (
                <p className="text-xs text-green-400">{t.profileSaved}</p>
              )}
            </div>
          )}

        </div>
      </div>
    </div>
  );
}
