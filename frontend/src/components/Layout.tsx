import { Link, Outlet, useLocation } from 'react-router-dom';
import { useT, useLang } from '../i18n';

export default function Layout() {
  const t = useT();
  const { lang, setLang } = useLang();
  const location = useLocation();

  const isHome = location.pathname === '/';

  return (
    <div className="flex h-screen bg-gray-900 text-gray-100 overflow-hidden">
      {/* ── Sidebar ── */}
      <aside className="w-52 shrink-0 bg-gray-800 border-r border-gray-700 flex flex-col">
        {/* Brand */}
        <div className="px-4 py-5 border-b border-gray-700">
          <Link to="/" className="text-lg font-bold tracking-tight text-white hover:text-blue-400 transition-colors">
            PlayReveal
          </Link>
        </div>

        {/* Nav */}
        <nav className="flex-1 px-2 py-3 space-y-0.5">
          <Link
            to="/"
            className={`flex items-center gap-2 px-3 py-2 rounded text-sm transition-colors
              ${isHome
                ? 'bg-blue-600 text-white'
                : 'text-gray-400 hover:text-white hover:bg-gray-700'}`}
          >
            <svg className="w-4 h-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
              <path strokeLinecap="round" strokeLinejoin="round"
                d="M3.75 6.75h16.5M3.75 12h16.5m-16.5 5.25h16.5" />
            </svg>
            {t.navGames}
          </Link>
        </nav>

        {/* Language toggle */}
        <div className="px-4 py-4 border-t border-gray-700 flex gap-1">
          <button
            onClick={() => setLang('es')}
            className={`px-2 py-0.5 rounded text-xs transition-colors
              ${lang === 'es' ? 'bg-blue-600 text-white' : 'text-gray-400 hover:text-white'}`}
          >
            ES
          </button>
          <button
            onClick={() => setLang('en')}
            className={`px-2 py-0.5 rounded text-xs transition-colors
              ${lang === 'en' ? 'bg-blue-600 text-white' : 'text-gray-400 hover:text-white'}`}
          >
            EN
          </button>
        </div>
      </aside>

      {/* ── Main content ── */}
      <main className="flex-1 min-w-0 overflow-y-auto">
        <Outlet />
      </main>
    </div>
  );
}
