import { createRoutesFromElements, replace, Route } from 'react-router-dom';
import Layout from './components/Layout';
import BenchCourt from './pages/BenchCourt';
import Calibrate from './pages/Calibrate';
import Dashboard from './pages/Dashboard';
import GameDetail from './pages/GameDetail';
import NewGame from './pages/NewGame';

export const ROUTES = createRoutesFromElements(
  <Route element={<Layout />}>
    <Route path="/" element={<Dashboard />} />
    <Route path="/new" element={<NewGame />} />
    <Route path="/games/:id" element={<GameDetail />} />
    <Route path="/games/:id/calibrate" element={<Calibrate />} />
    {/* The addresses of before, when the progress and the report had a page each: they leave no trace in the history. */}
    {['analyze', 'report'].map((old) => (
      <Route key={old} path={`/games/:id/${old}`} loader={({ params }) => replace(`/games/${params.id}`)} />
    ))}
    <Route path="/bench/court" element={<BenchCourt />} />
  </Route>,
);
