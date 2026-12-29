import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { useT } from '../i18n';
import { type LoadPage, pageRange } from '../lib/pages';

interface Column<Row> {
  title: string;
  text: (row: Row) => string;
}

interface Props<Row> {
  /** Of the list in the cache, where it is forgotten with the analysis (lib/analysisCache.ts). */
  name: 'tracks' | 'proximity';
  gameId: string;
  load: LoadPage<Row>;
  columns: Column<Row>[];
  /** What to say if the list is empty. */
  empty: string;
  /** Where in the video, in ms, a click on a row goes. */
  startOf: (row: Row) => number;
  selectedMs: number | null;
  onSeek: (ms: number) => void;
}

/** A list of the analysis, a page at a time, whose rows go to their moment of the video. */
export default function PagedTable<Row>({
  name, gameId, load, columns, empty, startOf, selectedMs, onSeek,
}: Props<Row>) {
  const t = useT();
  const [page, setPage] = useState(0);
  const { data, isPending, error, refetch } = useQuery({
    queryKey: [name, gameId, page],
    queryFn: () => load(gameId, page),
    placeholderData: keepPreviousData,
    retry: false,
  });
  const range = pageRange(data ?? { page, total: 0 });
  const button = 'btn-secondary px-2.5 py-1 text-xs';

  return (
    <div>
      {isPending && <p className="text-ink-faint text-sm">{t.loading}</p>}
      {error && (
        <p className="flex items-center gap-3 mb-2 text-sm text-bad-text">
          {error.message}
          <button className={`${button} text-xs text-ink`} onClick={() => refetch()}>{t.retry}</button>
        </p>
      )}
      {data?.total === 0 && <p className="text-ink-faint text-sm">{empty}</p>}
      {data && data.total > 0 && (
        <>
          <div className="flex items-center gap-3 mb-2 text-xs text-ink-faint">
            <span>{`${range.first}–${range.last} ${t.rowsOf} ${data.total} · ${t.seekHint}`}</span>
            <button className={button} disabled={!range.previous} onClick={() => setPage(data.page - 1)}>{t.previousPage}</button>
            <button className={button} disabled={!range.next} onClick={() => setPage(data.page + 1)}>{t.nextPage}</button>
          </div>
          <div className="overflow-y-auto max-h-96 rounded border border-line">
            <table className="w-full text-sm text-left">
              <thead className="text-xs text-ink-muted bg-surface-raised sticky top-0">
                <tr>{columns.map((column) => <th key={column.title} className="px-3 py-2">{column.title}</th>)}</tr>
              </thead>
              <tbody>
                {data.items.map((row, i) => (
                  <tr
                    key={i}
                    onClick={() => onSeek(startOf(row))}
                    className={`border-t border-line cursor-pointer transition-colors ${
                      selectedMs === startOf(row) ? 'bg-accent/20 text-ink' : 'hover:bg-line'
                    }`}
                  >
                    {columns.map((column) => <td key={column.title} className="px-3 py-2">{column.text(row)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
