import type { ReactNode } from "react";
import { changeClass } from "../lib/format";

export function StatTile({ label, value, change, hint }: { label: string; value: string; change?: number | null; hint?: string }) {
  return (
    <div className="card">
      <div className="label">{label}</div>
      <div className="num text-2xl font-semibold text-ink-900">{value}</div>
      {change !== undefined && change !== null && (
        <div className={`num text-sm ${changeClass(change)}`}>{`${change > 0 ? "+" : ""}${(change * 100).toFixed(2)}%`}</div>
      )}
      {hint && <div className="mt-1 text-xs text-ink-400">{hint}</div>}
    </div>
  );
}

export function Section({ title, actions, children }: { title: string; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className="card">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-ink-800">{title}</h2>
        {actions}
      </div>
      {children}
    </section>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 p-4 text-sm text-ink-400">
      <span className="h-3 w-3 animate-spin rounded-full border-2 border-brand-500 border-t-transparent" />
      {label}…
    </div>
  );
}

export function ErrorMessage({ error }: { error: unknown }) {
  if (!error) return null;
  const e = error as { message?: string; details?: unknown };
  return (
    <div role="alert" className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-loss">
      {e.message ?? "Something went wrong"}
    </div>
  );
}

export interface Column<T> {
  key: keyof T | string;
  label: string;
  render?: (row: T) => ReactNode;
  align?: "left" | "right";
}

export function DataTable<T extends Record<string, unknown>>({ rows, columns, empty = "No data" }: { rows: T[]; columns: Column<T>[]; empty?: string }) {
  if (!rows.length) return <p className="text-sm text-ink-400">{empty}</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-ink-100 text-left text-xs uppercase text-ink-400">
            {columns.map((c) => (
              <th key={String(c.key)} className={`py-2 pr-3 ${c.align === "right" ? "text-right" : ""}`}>{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-b border-ink-50 last:border-0">
              {columns.map((c) => (
                <td key={String(c.key)} className={`py-2 pr-3 ${c.align === "right" ? "num text-right" : ""}`}>
                  {c.render ? c.render(row) : String(row[c.key as keyof T] ?? "")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
