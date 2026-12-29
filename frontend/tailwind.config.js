import preset from './src/design/tailwind-preset.cjs';

/** @type {import('tailwindcss').Config} */
export default {
  presets: [preset],
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: { extend: { borderRadius: { DEFAULT: '0.5rem', card: '0.75rem' } } },
  plugins: [],
};
