import { useSyncExternalStore } from 'react';
import { createThemeStore, effectiveTheme, type Theme } from '../design/theme';

/** Light until somebody chooses, as in the web of BasketLab. */
export const themeStore = createThemeStore('playreveal_theme', 'light');

export function useTheme(): { theme: Theme; toggle: () => void } {
  const theme = effectiveTheme(useSyncExternalStore(themeStore.subscribe, themeStore.read, () => 'light' as const));
  return { theme, toggle: () => themeStore.set(theme === 'light' ? 'dark' : 'light') };
}
