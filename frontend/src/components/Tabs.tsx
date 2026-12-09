import type { ReactNode } from "react";

export interface TabDef {
  id: string;
  label: string;
  render: () => ReactNode;
}

export default function Tabs({ tabs, active, onChange }: { tabs: TabDef[]; active: string; onChange: (id: string) => void }) {
  const current = tabs.find((t) => t.id === active) ?? tabs[0];
  return (
    <div>
      <div role="tablist" className="mb-4 flex flex-wrap gap-1 border-b border-ink-100">
        {tabs.map((t) => (
          <button key={t.id} role="tab" aria-selected={t.id === current.id} onClick={() => onChange(t.id)}
            className={`-mb-px border-b-2 px-3 py-2 text-sm ${t.id === current.id ? "border-brand-600 font-medium text-brand-700" : "border-transparent text-ink-600 hover:text-ink-900"}`}>
            {t.label}
          </button>
        ))}
      </div>
      <div role="tabpanel">{current.render()}</div>
    </div>
  );
}
