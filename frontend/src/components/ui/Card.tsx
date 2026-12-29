import type { ReactNode } from 'react';
import { cn } from '../../lib/cn';

/** A panel of the page, with its title and what can be done with it on the right. */
export default function Card({ title, actions, className, children }: { title?: ReactNode; actions?: ReactNode; className?: string; children: ReactNode }) {
  return (
    <section className={cn('card p-5', className)}>
      {(title || actions) && (
        <header className="mb-4 flex flex-wrap items-center gap-3">
          {title && <h2 className="font-semibold">{title}</h2>}
          {actions && <div className="ml-auto flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}
