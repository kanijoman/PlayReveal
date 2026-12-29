/** Nobody calibrates before the analysis, which finds the court by itself; when it does not, the report says so (#20). */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import type { ReactElement } from 'react';
import { renderToString } from 'react-dom/server';
import { createMemoryRouter, RouterProvider } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import type { AnalysisStatusResponse, GameDetailResponse, GameStatus } from '../../api/types';
import { TRANSLATIONS } from '../../i18n/translations';
import GameDetail from '../GameDetail';
import Report from '../Report';

const t = TRANSLATIONS.es;
const MARK_COURT = '/games/g1/calibrate';

function game(status: GameStatus, calibrated = false): GameDetailResponse {
  return {
    id: 'g1', name: 'Coruña - Valencia', status, team_a_name: null, team_b_name: null,
    created_at: '2026-12-23T10:00:00Z', timeline_path: null, quality_report_path: null, video_filename: null, match: null,
    control_point_set: calibrated ? { validated: true, reprojection_error: 0.1234 } : null,
  };
}

/** The page of the game g1 with those answers of the server, as text. */
function page(element: ReactElement, answers: Record<string, unknown>): string {
  const client = new QueryClient();
  for (const [key, data] of Object.entries(answers)) client.setQueryData([key, 'g1'], data);
  const router = createMemoryRouter([{ path: '/games/:id', element }], { initialEntries: ['/games/g1'] });
  return renderToString(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
}

describe('the page of a game', () => {
  it('goes straight to the analysis, and the court is optional', () => {
    const html = page(<GameDetail />, { games: game('UPLOADED') });
    expect(html).toContain(t.startAnalysisBtn);
    expect(html).toContain(t.courtFoundAlone);
    expect(html).toContain(MARK_COURT);
  });

  it.each(['ANALYZING', 'DONE'] as const)('does not offer to mark the court of a game in %s', (status) => {
    expect(page(<GameDetail />, { games: game(status) })).not.toContain(MARK_COURT);
  });

  it('offers to repeat only a finished analysis', () => {
    expect(page(<GameDetail />, { games: game('DONE') })).toContain(t.repeatAnalysis);
    expect(page(<GameDetail />, { games: game('UPLOADED') })).not.toContain(t.repeatAnalysis);
  });

  it('says how far off a court marked by hand is', () => {
    const html = page(<GameDetail />, { games: game('UPLOADED', true) });
    expect(html).toContain(t.courtMarkedByHand);
    expect(html).toContain('0.123');
  });
});

describe('the report', () => {
  const status = (errors: string[]): AnalysisStatusResponse => ({
    status: 'DONE', progress_pct: 100, current_step: 'done', elapsed_s: null, remaining_s: null, errors,
  });
  const report = (answers: Record<string, unknown>, errors: string[] = []) =>
    page(<Report />, { games: game('DONE'), 'quality-report': answers, 'analysis-status': status(errors) });

  it('says that the court was not found, why, and where to mark it', () => {
    const why = 'No se ha encontrado la pista en el vídeo: solo el 19% de las líneas queda en su sitio';
    const html = report({ calibration_source: null, court_frames_ratio: 0 }, [why]);
    expect(html).toContain(t.courtNotFound);
    expect(html).toContain(why);
    expect(html).toContain(MARK_COURT);
  });

  it('says in how much of the video the court found in it is known', () => {
    const html = report({ calibration_source: 'automatic', calibration_validated: true, court_frames_ratio: 0.9886 });
    expect(html).toContain(t.courtFoundInVideo);
    expect(html).toContain('98.9%');
    expect(html).not.toContain(t.courtNotFound);
    expect(html).not.toContain(MARK_COURT);
  });

  it.each([[27.29, 14.62, '27.3 × 14.6 m'], [28, 15, '28 × 15 m']])('says what a court of %s × %s measures (#191)', (length, width, text) => {
    const html = report({ calibration_source: 'automatic', court_frames_ratio: 1, court_length_m: length, court_width_m: width });
    expect(html).toContain(`${t.courtSize}: ${text}`);
  });

  it('says nothing of the size of a court that was not measured', () => {
    expect(report({ calibration_source: 'automatic', court_frames_ratio: 1 })).not.toContain(`${t.courtSize}:`);
    expect(report({ calibration_source: 'manual', court_length_m: 28, court_width_m: 15 })).not.toContain(`${t.courtSize}:`);
  });

  it('shows the warnings of an analysis that ended well regression', () => {
    // Symptom: they were stored, but only a failed analysis showed its errors.
    const html = report({ calibration_source: 'manual' }, ['Vídeo incompleto o truncado: faltan 40 fotogramas']);
    expect(html).toContain(t.analysisWarnings);
    expect(html).toContain('faltan 40 fotogramas');
    expect(report({ calibration_source: 'manual' })).not.toContain(t.analysisWarnings);
  });

  it('says how much of the video are replays, which count for nothing (#19)', () => {
    const html = report({ total_frames: 181837, replay_count: 43, replay_seconds: 636.2 });
    expect(html).toContain(`${t.replays}: 43 (10:36), ${t.replaysLeftOut}`);
    const none = report({ total_frames: 1000, replay_count: 0, replay_seconds: 0 });
    expect(none).toContain(`${t.replays}: 0`);
    expect(none).not.toContain(t.replaysLeftOut);
  });

  it('says nothing of the court or the replays of a report from before they were looked for', () => {
    const html = report({ total_frames: 10 });
    expect(html).not.toContain(t.courtNotFound);
    expect(html).not.toContain(t.courtFoundInVideo);
    expect(html).not.toContain(t.replays);
  });
});
