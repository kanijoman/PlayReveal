import { describe, expect, it } from 'vitest';
import { TRANSLATIONS } from '../../i18n/translations';
import {
  analysisStepLabel,
  courtGroupLabel,
  courtPointLabel,
  detectionClassLabel,
  gameStatusLabel,
  teamName,
} from '../enumLabels';

describe('enum labels', () => {
  // Regression (#124): the dashboard showed "TEAM_A" and the report "player" as they come
  // from the API.
  for (const lang of ['es', 'en'] as const) {
    it(`translates every detection class to ${lang} regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const cls of ['PLAYER', 'BALL', 'REFEREE', 'OTHER']) {
        expect(detectionClassLabel(t, cls)).not.toBe(cls);
      }
    });
  }

  it('shows an unknown value as it comes, not nothing', () => {
    expect(detectionClassLabel(TRANSLATIONS.es, 'COACH')).toBe('COACH');
  });
});

describe('analysis step and game status labels', () => {
  // Same keys as playreveal/pipeline/steps.py (AnalysisStep).
  const STEPS = ['queued', 'starting', 'loading_video', 'calibrating', 'detecting', 'tracking', 'teams', 'signals', 'exporting', 'quality', 'done'];

  for (const lang of ['es', 'en'] as const) {
    it(`translates every analysis step to ${lang} regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const step of STEPS) expect(analysisStepLabel(t, step)).not.toBe(step);
    });

    it(`translates every game status to ${lang} regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const status of ['UPLOADED', 'ANALYZING', 'DONE', 'FAILED']) {
        expect(gameStatusLabel(t, status)).not.toBe(status);
      }
    });
  }

  it('shows an unknown step as it comes', () => {
    expect(analysisStepLabel(TRANSLATIONS.en, 'Cargando vídeo')).toBe('Cargando vídeo');
  });
});

describe('the name of a team', () => {
  it('is the one that somebody gave it, or A or B', () => {
    const t = TRANSLATIONS.es;
    expect(teamName(t, 'A', [{ team: 'A', name: 'Zamora' }, { team: 'B', name: null }])).toBe('Zamora');
    expect(teamName(t, 'B', [{ team: 'A', name: 'Zamora' }, { team: 'B', name: null }])).toBe(t.teamB);
    expect(teamName(t, 'A', [])).toBe(t.teamA);
  });
});

describe('court labels', () => {
  it('translate a known group and point and fall back to the id for an unknown one', () => {
    const t = TRANSLATIONS.es;
    expect(courtGroupLabel(t, 'corners')).toBe(t.courtGroups.corners);
    expect(courtPointLabel(t, 'c_bl')).toBe(t.courtPoints.c_bl);
    expect(courtGroupLabel(t, 'nope')).toBe('nope');
    expect(courtPointLabel(t, 'nope')).toBe('nope');
  });
});
