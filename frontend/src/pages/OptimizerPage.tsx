import { useState } from "react";
import { AllocationPie, FrontierChart } from "../components/Charts";
import { DataTable, ErrorMessage, Section, StatTile } from "../components/ui";
import { useOperation } from "../hooks/queries";
import { formatNumber, formatPercent } from "../lib/format";
import type { FrontierPoint, MethodComparison, OptimizationResult } from "../api/types";

const METHODS = [
  ["maximum_sharpe", "Maximum Sharpe"],
  ["minimum_variance", "Minimum variance"],
  ["risk_parity", "Risk parity"],
  ["hrp", "Hierarchical risk parity"],
  ["maximum_diversification", "Maximum diversification"],
] as const;

export function parseSymbols(text: string): string[] {
  return Array.from(new Set(text.split(/[\s,;]+/).map((s) => s.trim().toUpperCase()).filter(Boolean)));
}

interface FrontierOut { points: FrontierPoint[]; asset_points: { name: string; volatility: number; expected_return: number }[];
  maximum_sharpe: FrontierPoint; minimum_variance: FrontierPoint }

export default function OptimizerPage() {
  const [symbols, setSymbols] = useState("AAPL, MSFT, JPM, XOM, JNJ, GLD, TLT");
  const [method, setMethod] = useState<string>(METHODS[0][0]);
  const [maxWeight, setMaxWeight] = useState("40");
  const optimize = useOperation<{ result: OptimizationResult; explanation: string }>("portfolio.optimize");
  const frontier = useOperation<FrontierOut>("portfolio.frontier");
  const compare = useOperation<MethodComparison[]>("portfolio.compare_methods");

  function run() {
    const list = parseSymbols(symbols);
    optimize.mutate({ symbols: list, method, max_weight: Number(maxWeight) / 100 });
    frontier.mutate({ symbols: list });
    compare.mutate({ symbols: list });
  }

  const opt = optimize.data?.result;
  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Portfolio optimizer</h1>
      <Section title="Universe and objective" actions={<button className="btn" onClick={run} disabled={optimize.isPending}>Optimize</button>}>
        <div className="grid gap-3 md:grid-cols-4">
          <label className="md:col-span-2"><span className="label">Symbols</span>
            <input className="input" value={symbols} onChange={(e) => setSymbols(e.target.value)} /></label>
          <label><span className="label">Method</span>
            <select className="input" value={method} onChange={(e) => setMethod(e.target.value)}>
              {METHODS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
            </select></label>
          <label><span className="label">Max weight %</span>
            <input className="input num" type="number" min="1" max="100" value={maxWeight} onChange={(e) => setMaxWeight(e.target.value)} /></label>
        </div>
        <div className="mt-3"><ErrorMessage error={optimize.error ?? frontier.error} /></div>
      </Section>
      {opt && (
        <div className="grid gap-4 lg:grid-cols-3">
          <Section title="Optimal weights"><AllocationPie weights={opt.weights} /></Section>
          <div className="space-y-3 lg:col-span-2">
            <div className="grid grid-cols-3 gap-3">
              <StatTile label="Expected return" value={formatPercent(opt.expected_return)} />
              <StatTile label="Volatility" value={formatPercent(opt.volatility)} />
              <StatTile label="Sharpe" value={formatNumber(opt.sharpe_ratio)} />
            </div>
            <p className="card text-sm text-ink-600">{optimize.data!.explanation}</p>
          </div>
        </div>
      )}
      {frontier.data && (
        <Section title="Efficient frontier">
          <FrontierChart points={frontier.data.points} assets={frontier.data.asset_points} tangency={frontier.data.maximum_sharpe} />
        </Section>
      )}
      {compare.data && (
        <Section title="Method comparison">
          <DataTable<MethodComparison & Record<string, unknown>>
            rows={compare.data as (MethodComparison & Record<string, unknown>)[]}
            columns={[
              { key: "method", label: "Method", render: (r) => r.method.replace(/_/g, " ") },
              { key: "expected_return", label: "Return", align: "right", render: (r) => formatPercent(r.expected_return) },
              { key: "volatility", label: "Volatility", align: "right", render: (r) => formatPercent(r.volatility) },
              { key: "sharpe_ratio", label: "Sharpe", align: "right", render: (r) => formatNumber(r.sharpe_ratio) },
              { key: "max_weight", label: "Max weight", align: "right", render: (r) => formatPercent(r.max_weight) },
              { key: "effective_n", label: "Effective N", align: "right", render: (r) => formatNumber(r.effective_n, 1) },
            ]}
          />
        </Section>
      )}
    </>
  );
}
