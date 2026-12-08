import { useParams } from "react-router-dom";
import { AllocationPie, BarList, SeriesChart } from "../components/Charts";
import { DataTable, ErrorMessage, Section, Spinner, StatTile } from "../components/ui";
import { usePortfolio, usePortfolioDashboard, usePortfolioHealth, usePortfolioRisk, usePortfolioStress } from "../hooks/queries";
import { formatMoney, formatNumber, formatPercent } from "../lib/format";
import type { Holding, StressResult, VaRResult } from "../api/types";

export function rebaseCurves(dates: string[], portfolio: number[], benchmark: number[]) {
  const p0 = portfolio[0] || 1;
  const b0 = benchmark[0] || 1;
  return dates.map((x, i) => ({ x, portfolio: portfolio[i] / p0, benchmark: benchmark[i] !== undefined ? benchmark[i] / b0 : null }));
}

export default function PortfolioPage() {
  const { id = "" } = useParams();
  const portfolio = usePortfolio(id);
  const dashboard = usePortfolioDashboard(id);
  const risk = usePortfolioRisk(id);
  const stress = usePortfolioStress(id);
  const health = usePortfolioHealth(id);

  if (portfolio.isLoading || dashboard.isLoading) return <Spinner label="Loading portfolio" />;
  if (portfolio.error || dashboard.error) return <ErrorMessage error={portfolio.error ?? dashboard.error} />;
  const p = portfolio.data!;
  const d = dashboard.data!;
  const perf = d.performance;
  const curve = rebaseCurves(d.equity_curve.dates, d.equity_curve.values, d.benchmark_curve);
  const varRows = Object.values((risk.data?.report?.var ?? {}) as Record<string, VaRResult>);

  return (
    <>
      <div>
        <h1 className="text-xl font-semibold text-ink-900">{p.name}</h1>
        <p className="text-sm text-ink-400">Benchmark {p.benchmark} · {p.holdings.length} positions</p>
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatTile label="Total value" value={formatMoney(d.summary.total_value, p.base_currency)} />
        <StatTile label="Unrealized P&L" value={formatMoney(d.summary.unrealized_pnl, p.base_currency)} />
        <StatTile label="Annual return" value={formatPercent(perf.annual_return)} change={perf.annual_return} />
        <StatTile label="Sharpe" value={formatNumber(perf.sharpe_ratio)} hint={`Sortino ${formatNumber(perf.sortino_ratio)}`} />
        <StatTile label="Risk rating" value={d.risk.headline.risk_rating} hint={`Score ${formatNumber(d.risk.headline.risk_score, 0)} / 100`} />
      </div>
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <Section title="Growth of 1 versus benchmark">
            <SeriesChart data={curve} series={[{ key: "portfolio", label: p.name }, { key: "benchmark", label: p.benchmark }]} />
          </Section>
        </div>
        <Section title="Allocation">
          <AllocationPie weights={d.allocation.by_symbol} />
        </Section>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Section title="Value at Risk (1 day)">
          {risk.isLoading ? <Spinner /> : (
            <DataTable<VaRResult & Record<string, unknown>>
              rows={varRows as (VaRResult & Record<string, unknown>)[]}
              columns={[
                { key: "method", label: "Method" },
                { key: "confidence", label: "Confidence", align: "right", render: (r) => formatPercent(r.confidence, 0) },
                { key: "var", label: "VaR", align: "right", render: (r) => formatPercent(r.var, 2) },
                { key: "expected_shortfall", label: "ES", align: "right", render: (r) => formatPercent(r.expected_shortfall, 2) },
                { key: "var_amount", label: "VaR amount", align: "right", render: (r) => formatMoney(r.var_amount) },
              ]}
            />
          )}
        </Section>
        <Section title="Risk contributions">
          <BarList data={d.risk.risk_contributions} valueKey="share" labelKey="symbol" />
        </Section>
      </div>
      <Section title="Historical stress scenarios">
        {stress.isLoading ? <Spinner /> : (
          <BarList data={(stress.data ?? []).map((s: StressResult) => ({ scenario: s.scenario, return: s.return }))} valueKey="return" labelKey="scenario" />
        )}
      </Section>
      {d.risk.breaches.length > 0 && (
        <Section title="Limit breaches">
          <ul className="space-y-1 text-sm text-loss">
            {d.risk.breaches.map((b, i) => <li key={i}>{b.type} limit on {b.name}: {formatPercent(b.weight)} versus {formatPercent(b.limit)}</li>)}
          </ul>
        </Section>
      )}
      {health.data && (
        <Section title={`Portfolio health · ${formatNumber(health.data.score, 0)} / 100`}>
          <div className="mb-3 grid grid-cols-2 gap-2 md:grid-cols-4">
            {Object.entries(health.data.components).map(([k, v]) => (
              <div key={k} className="rounded-md bg-ink-50 p-2 text-sm"><div className="label">{k.replace("_", " ")}</div><div className="num">{v}</div></div>
            ))}
          </div>
          <ul className="list-disc space-y-1 pl-5 text-sm text-ink-600">{health.data.tips.map((t) => <li key={t}>{t}</li>)}</ul>
        </Section>
      )}
      <Section title="Holdings">
        <DataTable<Holding & Record<string, unknown>>
          rows={p.holdings as (Holding & Record<string, unknown>)[]}
          columns={[
            { key: "symbol", label: "Symbol" },
            { key: "sector", label: "Sector" },
            { key: "quantity", label: "Quantity", align: "right", render: (h) => formatNumber(h.quantity, 0) },
            { key: "price", label: "Price", align: "right", render: (h) => formatNumber(h.price) },
            { key: "value", label: "Value", align: "right", render: (h) => formatMoney(h.quantity * h.price) },
            { key: "pnl", label: "P&L", align: "right", render: (h) => h.cost_basis === null ? "n/a" : formatMoney((h.price - h.cost_basis) * h.quantity) },
          ]}
        />
      </Section>
    </>
  );
}
