import type { LucideIcon } from 'lucide-react';
import type { ButtonHTMLAttributes } from 'react';
import { cn } from '../../lib/cn';

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger';
  icon?: LucideIcon;
}

/** Of `type="button"`, so that inside a form it does not send it by accident. A link that looks like one has the class `btn-*` itself. */
export default function Button({ variant = 'primary', icon: Icon, type = 'button', className, children, ...rest }: Props) {
  return (
    <button type={type} className={cn(`btn-${variant}`, className)} {...rest}>
      {Icon && <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />}
      {children}
    </button>
  );
}
