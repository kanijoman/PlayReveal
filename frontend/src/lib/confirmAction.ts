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
