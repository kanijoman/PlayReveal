import axios, { type AxiosError } from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 30_000,
});

// Extract FastAPI's `detail` field (string or object) from error responses
// so that useMutation's onError receives a human-readable message.
api.interceptors.response.use(
  (res) => res,
  (err: AxiosError<{ detail?: unknown }>) => {
    const detail = err.response?.data?.detail;
    if (detail) {
      const message =
        typeof detail === 'string'
          ? detail
          : Array.isArray(detail)
            ? (detail as { msg?: string }[]).map((d) => d.msg ?? JSON.stringify(d)).join('; ')
            : JSON.stringify(detail);
      return Promise.reject(new Error(message));
    }
    return Promise.reject(err);
  },
);

export default api;
