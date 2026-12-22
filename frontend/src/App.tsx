import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { LangProvider } from './i18n';
import Layout from './components/Layout';
import Dashboard from './pages/Dashboard';
import NewGame from './pages/NewGame';
import GameDetail from './pages/GameDetail';
import Calibrate from './pages/Calibrate';
import TeamAssign from './pages/TeamAssign';
import Analyze from './pages/Analyze';
import Report from './pages/Report';
import BenchCourt from './pages/BenchCourt';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, staleTime: 5_000 },
  },
});

export default function App() {
  return (
    <LangProvider>
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <Routes>
            <Route element={<Layout />}>
              <Route path="/" element={<Dashboard />} />
              <Route path="/new" element={<NewGame />} />
              <Route path="/games/:id" element={<GameDetail />} />
              <Route path="/games/:id/calibrate" element={<Calibrate />} />
              <Route path="/games/:id/teams" element={<TeamAssign />} />
              <Route path="/games/:id/analyze" element={<Analyze />} />
              <Route path="/games/:id/report" element={<Report />} />
              <Route path="/bench/court" element={<BenchCourt />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </QueryClientProvider>
    </LangProvider>
  );
}

