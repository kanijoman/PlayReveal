/** The colours of the web are the tokens of BasketLab, so that the light and the dark theme work everywhere (#51). */
import { describe, expect, it } from 'vitest';

const SOURCES = import.meta.glob('../../**/*.{ts,tsx}', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const OURS = Object.entries(SOURCES).filter(([file]) => !file.includes('__tests__'));
const PALETTE = /(?<![\w-])(?:[\w-]+:)*(?:bg|text|border|ring|from|to|fill|stroke|divide|outline|placeholder)-(?:white|black|(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3})(?![\w-])/g;
const NAMES = /(?<![\w-])(?:[\w-]+:)*(?:bg|text|border|ring|accent|fill|stroke|divide|outline|placeholder)-((?:canvas|surface|line|ink|accent|secondary|focus|ok|bad|warn)(?:-[a-z]+)?)(?:\/\d+)?(?![\w-])/g;
const KNOWN = new Set(['canvas', 'surface', 'surface-raised', 'line', 'ink', 'ink-muted', 'ink-faint', 'accent', 'accent-ink', 'accent-text', 'accent-solid', 'accent-hover',
  'secondary', 'secondary-text', 'secondary-solid', 'secondary-hover', 'focus', 'ok', 'bad', 'warn', 'ok-text', 'bad-text', 'warn-text']);

const found = (pattern: RegExp, wrong: (match: RegExpMatchArray) => boolean) =>
  OURS.flatMap(([file, code]) => [...code.matchAll(pattern)].filter(wrong).map((match) => `${file}: ${match[0]}`));

describe('the colours of the web', () => {
  it('come from the tokens and not from the palette of Tailwind', () => {
    // A video goes on black in both themes.
    expect(found(PALETTE, (match) => match[0] !== 'bg-black')).toEqual([]);
  });

  it('are names that exist: Tailwind drops the others without a word', () => {
    expect(found(NAMES, (match) => !KNOWN.has(match[1]))).toEqual([]);
    expect(found(NAMES, () => true).length).toBeGreaterThan(20);
  });
});

describe('the grids', () => {
  it('say their columns on a phone too: without them a long club name makes the page wider than the screen', () => {
    expect(found(/className="([^"]*\bgrid\b[^"]*)"/g, (match) => !/(?<![\w:-])grid-cols-\d/.test(match[1]))).toEqual([]);
  });
});
