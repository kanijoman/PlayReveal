/** Run *action* only if the user confirms *message*; true if it ran. `confirm` is injectable for tests. */
export function runIfConfirmed(
  message: string,
  action: () => void,
  confirm: (message: string) => boolean = (m) => window.confirm(m),
): boolean {
  if (!confirm(message)) return false;
  action();
  return true;
}

/** A navigation the router may be holding (useBlocker): waiting for an answer only when `blocked`. */
interface HeldNavigation {
  state: 'unblocked' | 'blocked' | 'proceeding';
  proceed?: () => void;
  reset?: () => void;
}

/** Let the navigation held go on only if the user confirms *message*; otherwise stay on the page. */
export function settleBlocked(held: HeldNavigation, message: string, confirm?: (message: string) => boolean): void {
  if (held.state !== 'blocked') return;
  if (!runIfConfirmed(message, () => held.proceed?.(), confirm)) held.reset?.();
}
