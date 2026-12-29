import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { createBrowserRouter, RouterProvider } from 'react-router-dom';
import { LangProvider } from './i18n';
import { ROUTES } from './routes';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, staleTime: 5_000 },
  },
});

// A data router: only with one can a page hold a navigation (useBlocker) while it has unsaved changes.
const router = createBrowserRouter(ROUTES);

export default function App() {
  return (
    <LangProvider>
      <QueryClientProvider client={queryClient}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </LangProvider>
  );
}
