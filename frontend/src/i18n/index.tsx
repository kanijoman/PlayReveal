import { createContext, useContext, useState, useCallback, useEffect, type ReactNode } from 'react';
import { TRANSLATIONS, type Lang, type Translations } from './translations';

interface LangContextValue {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: Translations;
}

const LangContext = createContext<LangContextValue>({
  lang: 'es',
  setLang: () => {},
  t: TRANSLATIONS.es,
});

function getInitialLang(): Lang {
  try {
    const stored = localStorage.getItem('playreveal_lang');
    if (stored === 'es' || stored === 'en') return stored;
  } catch {
    // localStorage unavailable (private mode or blocked): use the default language
  }
  return 'es';
}

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(getInitialLang);

  useEffect(() => { document.documentElement.lang = lang; }, [lang]);  // screen readers pronounce by it

  const setLang = useCallback((l: Lang) => {
    setLangState(l);
    try {
      localStorage.setItem('playreveal_lang', l);
    } catch {
      // localStorage unavailable: the choice lasts only for this session
    }
  }, []);

  return (
    <LangContext.Provider value={{ lang, setLang, t: TRANSLATIONS[lang] }}>
      {children}
    </LangContext.Provider>
  );
}

export function useLang() {
  return useContext(LangContext);
}

/** Shorthand: just the translations dict. */
export function useT(): Translations {
  return useContext(LangContext).t;
}
