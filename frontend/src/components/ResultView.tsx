import { useState } from "react";
import { Sparkline } from "./Charts";
import { formatScalar, humanise, isNumberArray, isRecord, isTable, tableColumns } from "../lib/values";

const MAX_ROWS = 50;

function TableView({ rows }: { rows: Record<string, unknown>[] }) {
  const [showAll, setShowAll] = useState(false);
  const columns = tableColumns(rows);
  const visible = showAll ? rows : rows.slice(0, MAX_ROWS);
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-ink-100 text-left text-xs uppercase text-ink-400">
            {columns.map((c) => <th key={c} className="py-1 pr-3">{humanise(c)}</th>)}
          </tr>
        </thead>
        <tbody>
          {visible.map((row, i) => (
            <tr key={i} className="border-b border-ink-50 last:border-0">
              {columns.map((c) => {
                const v = row[c];
                const nested = Array.isArray(v) || isRecord(v);
                return (
                  <td key={c} className={`py-1 pr-3 ${typeof v === "number" ? "num text-right" : ""}`}>
                    {nested ? <span className="text-xs text-ink-400">{Array.isArray(v) ? `${v.length} items` : "{…}"}</span> : formatScalar(c, v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > MAX_ROWS && (
        <button className="btn-ghost mt-1 text-xs" onClick={() => setShowAll(!showAll)}>
          {showAll ? "Show fewer rows" : `Show all ${rows.length} rows`}
        </button>
      )}
    </div>
  );
}

function ScalarGrid({ entries }: { entries: [string, unknown][] }) {
  return (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-2 md:grid-cols-3 xl:grid-cols-4">
      {entries.map(([k, v]) => (
        <div key={k} className="rounded-md bg-ink-50 px-3 py-2">
          <dt className="label">{humanise(k)}</dt>
          <dd className="num text-sm text-ink-900">{formatScalar(k, v)}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Render any JSON result: scalars as tiles, arrays of objects as tables, number series as sparklines. */
export default function ResultView({ value, name = "result", depth = 0 }: { value: unknown; name?: string; depth?: number }) {
  if (depth > 5) return <pre className="overflow-x-auto text-xs">{JSON.stringify(value, null, 2)}</pre>;
  if (isTable(value)) return <TableView rows={value} />;
  if (isNumberArray(value)) {
    return (
      <div>
        <Sparkline values={value} />
        <p className="text-xs text-ink-400">{value.length} values, last {formatScalar(name, value[value.length - 1])}</p>
      </div>
    );
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return <p className="text-sm text-ink-400">None</p>;
    if (value.every((v) => typeof v === "string")) {
      return <ul className="list-disc space-y-1 pl-5 text-sm text-ink-700">{value.map((v, i) => <li key={i}>{v as string}</li>)}</ul>;
    }
    return <pre className="overflow-x-auto rounded bg-ink-50 p-2 text-xs">{JSON.stringify(value, null, 2)}</pre>;
  }
  if (isRecord(value)) {
    const entries = Object.entries(value);
    const scalars = entries.filter(([, v]) => !Array.isArray(v) && !isRecord(v));
    const nested = entries.filter(([, v]) => Array.isArray(v) || isRecord(v));
    return (
      <div className="space-y-3">
        {scalars.length > 0 && <ScalarGrid entries={scalars} />}
        {nested.map(([k, v]) => (
          <details key={k} open={depth < 1} className="rounded-md border border-ink-100 p-3">
            <summary className="cursor-pointer text-sm font-medium text-ink-800">{humanise(k)}</summary>
            <div className="mt-2">
              <ResultView value={v} name={k} depth={depth + 1} />
            </div>
          </details>
        ))}
      </div>
    );
  }
  return <p className="num text-lg text-ink-900">{formatScalar(name, value)}</p>;
}
