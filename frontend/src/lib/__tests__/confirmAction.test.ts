/** A destructive click must not delete anything until the user confirms (#102). */

import { describe, expect, it, vi } from 'vitest';
import { runIfConfirmed, settleBlocked } from '../confirmAction';

describe('runIfConfirmed', () => {
  it('does nothing when the user declines', () => {
    const action = vi.fn();
    const ran = runIfConfirmed('Delete it?', action, () => false);
    expect(ran).toBe(false);
    expect(action).not.toHaveBeenCalled();
  });

  it('runs the action once when the user confirms, showing the message', () => {
    const action = vi.fn();
    const confirm = vi.fn(() => true);
    const ran = runIfConfirmed('Delete it?', action, confirm);
    expect(ran).toBe(true);
    expect(confirm).toHaveBeenCalledWith('Delete it?');
    expect(action).toHaveBeenCalledTimes(1);
  });
});

describe('settleBlocked (leaving the page by a link or Back, #183)', () => {
  const blocked = () => ({ state: 'blocked' as const, proceed: vi.fn(), reset: vi.fn() });

  it('goes on only when the user confirms', () => {
    const leaving = blocked();
    settleBlocked(leaving, 'Discard?', () => true);
    expect(leaving.proceed).toHaveBeenCalledTimes(1);
    expect(leaving.reset).not.toHaveBeenCalled();
  });

  it('stays on the page when the user declines', () => {
    const leaving = blocked();
    settleBlocked(leaving, 'Discard?', () => false);
    expect(leaving.reset).toHaveBeenCalledTimes(1);
    expect(leaving.proceed).not.toHaveBeenCalled();
  });

  it('does not ask when nobody is leaving', () => {
    const confirm = vi.fn(() => true);
    settleBlocked({ state: 'unblocked' }, 'Discard?', confirm);
    expect(confirm).not.toHaveBeenCalled();
  });
});
