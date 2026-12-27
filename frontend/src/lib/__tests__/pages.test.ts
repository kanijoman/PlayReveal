import { describe, expect, it } from 'vitest';
import { pageRange, ROWS_PER_PAGE } from '../pages';

describe('pageRange', () => {
  it.each([
    [0, 1200, { first: 1, last: 50, previous: false, next: true }],
    [1, 1200, { first: 51, last: 100, previous: true, next: true }],
    [23, 1200, { first: 1151, last: 1200, previous: true, next: false }],
    [0, 50, { first: 1, last: 50, previous: false, next: false }],
    [1, 51, { first: 51, last: 51, previous: true, next: false }],
    [0, 0, { first: 0, last: 0, previous: false, next: false }],
  ])('says which rows of the list page %i of %i are and where one can go from it', (page, total, range) => {
    expect(ROWS_PER_PAGE).toBe(50);
    expect(pageRange({ page, total })).toEqual(range);
  });
});
