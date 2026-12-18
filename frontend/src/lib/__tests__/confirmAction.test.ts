/** A destructive click must not delete anything until the user confirms (#102). */

import { describe, expect, it, vi } from 'vitest';
import { runIfConfirmed } from '../confirmAction';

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
