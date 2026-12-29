import { ChevronDown } from 'lucide-react';
import type { ReactNode } from 'react';

interface Props {
  label: string;
  value: string;
  onChange: (value: string) => void;
  children: ReactNode;
}

export default function Dropdown({ label, value, onChange, children }: Props) {
  return (
    <label className="block text-xs font-medium text-ink-muted">
      {label}
      <span className="relative mt-1 block">
        <select value={value} onChange={(e) => onChange(e.target.value)} className="input cursor-pointer appearance-none pr-9">{children}</select>
        <ChevronDown className="pointer-events-none absolute right-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-faint" aria-hidden="true" />
      </span>
    </label>
  );
}
