import type { PageResponse } from '../api/types';

/** Rows of a list that are asked for, and drawn, at a time: those of a match have tens of thousands. */
export const ROWS_PER_PAGE = 50;

/** How a list of the analysis of a game is asked for: by the number of the page, from 0. */
export type LoadPage<Row> = (gameId: string, page: number) => Promise<PageResponse<Row>>;

/** Which rows of a list of *total* are in its page number *page* (from 0), and whether there are pages around it. */
export function pageRange(page: number, total: number) {
  const before = page * ROWS_PER_PAGE;
  const last = Math.min(before + ROWS_PER_PAGE, total);
  return { first: Math.min(before + 1, total), last, previous: page > 0, next: last < total };
}
