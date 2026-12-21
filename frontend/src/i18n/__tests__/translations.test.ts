import { describe, expect, it } from 'vitest';
import { TRANSLATIONS } from '../translations';
import { REFERENCE_POINTS } from '../../court/referencePoints';

/** Dotted paths of every leaf, in declaration order. */
function paths(value: unknown, prefix = ''): string[] {
  if (typeof value !== 'object' || value === null) return [prefix];
  return Object.entries(value).flatMap(([k, v]) => paths(v, prefix ? `${prefix}.${k}` : k));
}

describe('translations', () => {
  // docs/UI.md: the same keys in es and en, in the same order (they are read side by side).
  it('es and en have the same keys in the same order', () => {
    expect(paths(TRANSLATIONS.en)).toEqual(paths(TRANSLATIONS.es));
  });

  it('has no empty text', () => {
    for (const lang of ['es', 'en'] as const) {
      const empty = paths(TRANSLATIONS[lang]).filter((p) => {
        const value = p.split('.').reduce<unknown>((o, k) => (o as Record<string, unknown>)[k], TRANSLATIONS[lang]);
        return typeof value === 'string' && value.trim() === '';
      });
      expect(empty).toEqual([]);
    }
  });
});

// Regression (#124): the labels of the reference points lived in the component, English inside
// REFERENCE_POINTS, so a new point without a Spanish label fell back to English unnoticed.
describe('court reference points', () => {
  for (const lang of ['es', 'en'] as const) {
    it(`every point and group has a ${lang} label regression`, () => {
      const t = TRANSLATIONS[lang];
      for (const p of REFERENCE_POINTS) {
        expect(t.courtPoints[p.id as keyof typeof t.courtPoints], `${lang} label of ${p.id}`).toBeTruthy();
        expect(t.courtGroups[p.group as keyof typeof t.courtGroups], `${lang} group ${p.group}`).toBeTruthy();
      }
    });
  }

  it('has no label for a point that does not exist', () => {
    const ids = new Set(REFERENCE_POINTS.map((p) => p.id));
    expect(Object.keys(TRANSLATIONS.es.courtPoints).filter((id) => !ids.has(id))).toEqual([]);
  });
});
