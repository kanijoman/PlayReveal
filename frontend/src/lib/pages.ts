import type { PageResponse } from '../api/types';

/** Rows of a list that are asked for, and drawn, at a time: those of a match have tens of thousands. */
export const ROWS_PER_PAGE = 50;

/** A page of a list with its number, from 0: until the next one comes, the rows drawn are still those of this one. */
export interface LoadedPage<Row> extends PageResponse<Row> {
  page: number;
}

/** How a list of the analysis of a game is asked for: by the number of the page. */
export type LoadPage<Row> = (gameId: string, page: number) => Promise<LoadedPage<Row>>;

/** Which rows of its list are in a page, and whether there are pages around it. */
export function pageRange({ page, total }: Omit<LoadedPage<unknown>, 'items'>) {
  const before = page * ROWS_PER_PAGE;
  const last = Math.min(before + ROWS_PER_PAGE, total);
  return { first: Math.min(before + 1, total), last, previous: page > 0, next: last < total };
}
