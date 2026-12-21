import { describe, expect, it } from 'vitest';

// Every component source under src, as text (Vite's glob: no node types needed).
const SOURCES = import.meta.glob('../../**/*.tsx', { query: '?raw', import: 'default', eager: true }) as Record<
  string,
  string
>;

// Words that are not text to translate: the brand, units and symbols.
const ALLOWED = new Set(['PlayReveal', 'HSV', 'FPS']);

// Text between tags (`>Texto<`, expressions in braces removed) and visible attributes written
// as literals (alt="Texto").
const JSX_TEXT = />([^<>\n]+)</g;
const WITHOUT_EXPRESSIONS = /\{[^{}]*\}/g;
const WORD = /[A-Za-zÀ-ÿ]{2,}/;
const ATTRIBUTE = /\b(alt|title|placeholder|aria-label)="([^"{}]*[A-Za-zÀ-ÿ]{2,}[^"{}]*)"/g;

describe('visible text', () => {
  // Regression (#124): "tracks", "HSV:", alt="Homography preview" and title="Remove" were in the
  // JSX, so the web in Spanish showed English. Text goes through useT() (docs/UI.md).
  it('is never a literal in the JSX regression', () => {
    const found: string[] = [];
    for (const [file, source] of Object.entries(SOURCES)) {
      if (file.includes('__tests__')) continue;
      for (const m of source.matchAll(JSX_TEXT)) {
        const text = m[1].replace(WITHOUT_EXPRESSIONS, '').trim();
        if (WORD.test(text) && !ALLOWED.has(text)) found.push(`${file}: ${text}`);
      }
      for (const m of source.matchAll(ATTRIBUTE)) found.push(`${file}: ${m[1]}="${m[2]}"`);
    }
    expect(found).toEqual([]);
  });

  it('reads the sources (the guard is not vacuous)', () => {
    expect(Object.keys(SOURCES).length).toBeGreaterThan(5);
  });
});
