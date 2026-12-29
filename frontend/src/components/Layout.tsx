import { Moon, Plus, Sun } from 'lucide-react';
import { Link, NavLink, Outlet } from 'react-router-dom';
import { useLang, useT } from '../i18n';
import { cn } from '../lib/cn';
import { useTheme } from '../lib/theme';

function LangToggle() {
  const { lang, setLang } = useLang();
  return (
    <div className="flex rounded border border-line text-xs">
      {(['es', 'en'] as const).map((one) => (
        <button key={one} onClick={() => setLang(one)} aria-pressed={lang === one}
          className={cn('px-2 py-1 uppercase', lang === one ? 'bg-surface-raised font-semibold text-ink' : 'text-ink-muted hover:text-ink')}>
          {one}
        </button>
      ))}
    </div>
  );
}

export default function Layout() {
  const t = useT();
  const { theme, toggle } = useTheme();
  const Icon = theme === 'light' ? Moon : Sun;
  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-20 border-b border-line bg-surface/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center gap-2 px-4 sm:gap-4 py-3 sm:px-6">
          <Link to="/" className="flex items-center gap-2 font-display text-lg font-bold tracking-tight">
            <img src="/mark.svg" alt="" className="h-8 w-8" />
            PlayReveal
          </Link>
          <nav className="flex-1">
            <NavLink to="/" end className={({ isActive }) => cn('hidden rounded px-3 py-1.5 text-sm font-medium sm:inline-block',
              isActive ? 'bg-accent/20 text-accent-text' : 'text-ink-muted hover:text-ink')}>
              {t.navGames}
            </NavLink>
          </nav>
          <LangToggle />
          <button onClick={toggle} title={t.changeTheme} aria-label={t.changeTheme} className="btn-ghost p-2">
            <Icon className="h-4 w-4" aria-hidden="true" />
          </button>
          <Link to="/new" aria-label={t.newGame} className="btn-primary px-3 sm:px-4"><Plus className="h-4 w-4" aria-hidden="true" /><span className="hidden sm:inline">{t.newGame}</span></Link>
        </div>
      </header>
      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6"><Outlet /></main>
      <footer className="mx-auto w-full max-w-7xl px-4 py-4 text-xs text-ink-faint sm:px-6">
        {t.tools}{': '}<Link to="/bench/court" className="underline hover:text-ink">{t.navBenchCourt}</Link>
      </footer>
    </div>
  );
}
