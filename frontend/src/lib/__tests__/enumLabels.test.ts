import { describe, expect, it } from 'vitest';
import { TRANSLATIONS } from '../../i18n/translations';
import {
  analysisStepLabel,
  courtGroupLabel,
  courtPointLabel,
  detectionClassLabel,
  gameStatusLabel,
  teamScopeLabel,
} from '../enumLabels';

describe('enum labels', () => {
  // Regression (#124): the dashboard showed "TEAM_A" and the report "player" as they come
  // from the API.
  for (const lang of ['es', 'en'] as const) {
    it(`translates every team scope to ${lang} regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const scope of ['TEAM_A', 'TEAM_B', 'BOTH']) {
        expect(teamScopeLabel(t, scope)).not.toBe(scope);
      }
    });

    it(`translates every detection class to ${lang} regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const cls of ['PLAYER', 'BALL', 'REFEREE']) {
        expect(detectionClassLabel(t, cls)).not.toBe(cls);
      }
    });
  }

  it('shows an unknown value as it comes, not nothing', () => {
    expect(teamScopeLabel(TRANSLATIONS.es, 'FUTURE_SCOPE')).toBe('FUTURE_SCOPE');
    expect(detectionClassLabel(TRANSLATIONS.es, 'COACH')).toBe('COACH');
  });
});

describe('analysis step and game status labels', () => {
  // Same keys as playreveal/pipeline/steps.py (AnalysisStep).
  const STEPS = ['starting', 'loading_video', 'calibrating', 'detecting', 'tracking', 'signals', 'exporting', 'quality', 'done'];

  for (const lang of ['es', 'en'] as const) {
    it(`translates every analysis step to ${lang} regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const step of STEPS) expect(analysisStepLabel(t, step)).not.toBe(step);
    });

    it(`translates every game status to ${lang} regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const status of ['UPLOADED', 'TEAM_ASSIGNMENT', 'READY', 'ANALYZING', 'DONE', 'FAILED']) {
        expect(gameStatusLabel(t, status)).not.toBe(status);
      }
    });
  }

  it('shows an unknown step as it comes', () => {
    expect(analysisStepLabel(TRANSLATIONS.en, 'Cargando vídeo')).toBe('Cargando vídeo');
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
