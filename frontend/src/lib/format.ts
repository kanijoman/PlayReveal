import type { Lang } from '../i18n/translations';

const LOCALE: Record<Lang, string> = { es: 'es-ES', en: 'en-GB' };

/** Of a file: "10,1 GB", "850 MB". */
export function formatBytes(bytes: number, lang: Lang): string {
  const [size, unit, digits] = bytes >= 1024 ** 3 ? [bytes / 1024 ** 3, 'GB', 1] as const : [bytes / 1024 ** 2, 'MB', 0] as const;
  return `${size.toLocaleString(LOCALE[lang], { minimumFractionDigits: digits, maximumFractionDigits: digits })} ${unit}`;
}

export function formatDay(iso: string, lang: Lang): string {
  return new Date(iso).toLocaleDateString(LOCALE[lang], { day: 'numeric', month: 'short', year: 'numeric' });
}

export function formatMoment(iso: string, lang: Lang): string {
  return new Date(iso).toLocaleString(LOCALE[lang], { dateStyle: 'medium', timeStyle: 'short' });
}
