import { useMemo, useState } from "react";
import OperationForm from "../components/OperationForm";
import { ErrorMessage, Spinner } from "../components/ui";
import { useOperationCatalogue } from "../hooks/queries";
import type { OperationSpec } from "../api/types";

export const CATEGORY_LABELS: Record<string, string> = {
  financial: "Financial statements",
  valuation: "Valuation",
  quant: "Quantitative research",
  portfolio: "Portfolio",
  risk: "Risk",
  market: "Markets",
  ai: "Research assistant",
  planning: "Personal planning",
  corporate: "Corporate finance",
  system: "System",
};

/** Group operations by category and filter them by a free-text query over name and description. */
export function groupOperations(specs: OperationSpec[], query: string): [string, OperationSpec[]][] {
  const q = query.trim().toLowerCase();
  const filtered = q
    ? specs.filter((s) => s.name.toLowerCase().includes(q) || s.description.toLowerCase().includes(q))
    : specs;
  const groups = new Map<string, OperationSpec[]>();
  for (const spec of filtered) {
    groups.set(spec.category, [...(groups.get(spec.category) ?? []), spec]);
  }
  const order = Object.keys(CATEGORY_LABELS);
  return [...groups.entries()]
    .map(([cat, list]) => [cat, [...list].sort((a, b) => a.name.localeCompare(b.name))] as [string, OperationSpec[]])
    .sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0]));
}

export default function ExplorerPage() {
  const catalogue = useOperationCatalogue();
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const groups = useMemo(() => groupOperations(catalogue.data ?? [], query), [catalogue.data, query]);
  const spec = catalogue.data?.find((s) => s.name === selected) ?? null;

  if (catalogue.isLoading) return <Spinner label="Loading operations" />;
  if (catalogue.error) return <ErrorMessage error={catalogue.error} />;

  return (
    <>
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-xl font-semibold text-ink-900">Operations explorer</h1>
          <p className="text-sm text-ink-400">{catalogue.data?.length ?? 0} engine operations, each runnable with a generated form.</p>
        </div>
        <input aria-label="Search operations" className="input w-72" placeholder="Search, e.g. var, tax, waterfall"
          value={query} onChange={(e) => setQuery(e.target.value)} />
      </div>
      <div className="grid gap-4 lg:grid-cols-[18rem_1fr]">
        <nav className="card max-h-[75vh] overflow-y-auto p-2" aria-label="Operations">
          {groups.length === 0 && <p className="p-2 text-sm text-ink-400">No operations match.</p>}
          {groups.map(([cat, specs]) => (
            <div key={cat} className="mb-2">
              <div className="px-2 py-1 text-xs font-semibold uppercase tracking-wide text-ink-400">
                {CATEGORY_LABELS[cat] ?? cat} <span className="font-normal">({specs.length})</span>
              </div>
              {specs.map((s) => (
                <button key={s.name} onClick={() => setSelected(s.name)} title={s.description}
                  className={`block w-full truncate rounded px-2 py-1 text-left font-mono text-xs ${selected === s.name ? "bg-brand-500/10 text-brand-700" : "text-ink-600 hover:bg-ink-50"}`}>
                  {s.name.split(".").slice(1).join(".")}
                </button>
              ))}
            </div>
          ))}
        </nav>
        <div>
          {spec ? <OperationForm spec={spec} /> : (
            <div className="card text-sm text-ink-400">Pick an operation on the left to see its parameters and run it.</div>
          )}
        </div>
      </div>
    </>
  );
}
