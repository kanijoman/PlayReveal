import { en } from './en';
import { es, type Translations } from './es';

export type Lang = 'es' | 'en';
export type { Translations };
export const TRANSLATIONS: Record<Lang, Translations> = { es, en };
