import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { DataTable, ErrorMessage, Section, Spinner } from "../components/ui";
import { useCreatePortfolio, useDeletePortfolio, usePortfolios } from "../hooks/queries";
import { formatMoney } from "../lib/format";
import type { Holding, Portfolio } from "../api/types";

export function parseHoldings(text: string): Omit<Holding, "id">[] {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  return lines.map((line, i) => {
    const [symbol, quantity, price, cost, sector, assetClass] = line.split(/[,\s]+/);
    const q = Number(quantity);
    const p = Number(price);
    if (!symbol || !Number.isFinite(q) || !Number.isFinite(p) || p <= 0) throw new Error(`line ${i + 1}: expected SYMBOL, QUANTITY, PRICE`);
    return {
      symbol: symbol.toUpperCase(), quantity: q, price: p, cost_basis: cost ? Number(cost) : null,
      sector: sector ?? "unclassified", asset_class: assetClass ?? "equity", country: "US", currency: "USD",
    };
  });
}

export const portfolioValue = (p: Portfolio) => p.cash + p.holdings.reduce((s, h) => s + h.quantity * h.price, 0);

export default function PortfoliosPage() {
  const portfolios = usePortfolios();
  const create = useCreatePortfolio();
  const remove = useDeletePortfolio();
  const [name, setName] = useState("");
  const [cash, setCash] = useState("0");
  const [text, setText] = useState("AAPL, 50, 190, 150, Technology\nJPM, 40, 200, 170, Financials\nXOM, 60, 110, 95, Energy");
  const [error, setError] = useState<unknown>(null);

  function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      create.mutate({ name, cash: Number(cash) || 0, holdings: parseHoldings(text) }, { onSuccess: () => setName(""), onError: setError });
    } catch (err) {
      setError({ message: (err as Error).message });
    }
  }

  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Portfolios</h1>
      <Section title="Your portfolios">
        {portfolios.isLoading ? <Spinner /> : (
          <DataTable<Portfolio & Record<string, unknown>>
            rows={(portfolios.data ?? []) as (Portfolio & Record<string, unknown>)[]}
            empty="No portfolios yet. Create one below."
            columns={[
              { key: "name", label: "Name", render: (p) => <Link className="text-brand-600 hover:underline" to={`/portfolios/${p.id}`}>{p.name}</Link> },
              { key: "holdings", label: "Positions", align: "right", render: (p) => p.holdings.length },
              { key: "benchmark", label: "Benchmark" },
              { key: "value", label: "Value", align: "right", render: (p) => formatMoney(portfolioValue(p), p.base_currency) },
              { key: "actions", label: "", render: (p) => (
                <button className="text-xs text-loss hover:underline" onClick={() => remove.mutate(p.id)}>Delete</button>) },
            ]}
          />
        )}
      </Section>
      <Section title="New portfolio">
        <form onSubmit={submit} className="grid gap-3 md:grid-cols-3">
          <label><span className="label">Name</span><input className="input" value={name} onChange={(e) => setName(e.target.value)} required /></label>
          <label><span className="label">Cash</span><input className="input" type="number" min="0" value={cash} onChange={(e) => setCash(e.target.value)} /></label>
          <div />
          <label className="md:col-span-3">
            <span className="label">Holdings: symbol, quantity, price, cost basis, sector, asset class</span>
            <textarea className="input h-32 font-mono" value={text} onChange={(e) => setText(e.target.value)} />
          </label>
          <div className="md:col-span-3"><ErrorMessage error={error} /></div>
          <div><button className="btn" disabled={create.isPending}>Create portfolio</button></div>
        </form>
      </Section>
    </>
  );
}
