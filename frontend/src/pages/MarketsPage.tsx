import { useState } from "react";
import { SeriesChart, Sparkline } from "../components/Charts";
import { DataTable, ErrorMessage, Section, Spinner } from "../components/ui";
import { useMarketOverview, usePriceHistory } from "../hooks/queries";
import { changeClass, formatNumber, formatPercent } from "../lib/format";
import type { VolatilityRow } from "../api/types";

const MOOD_STYLE: Record<string, string> = {
  "risk-on": "bg-green-100 text-gain",
  neutral: "bg-ink-100 text-ink-600",
  "risk-off": "bg-red-100 text-loss",
};

export default function MarketsPage() {
  const overview = useMarketOverview();
  const [symbol, setSymbol] = useState("SPY");
  const history = usePriceHistory(symbol);

  if (overview.isLoading) return <Spinner label="Loading markets" />;
  if (overview.error) return <ErrorMessage error={overview.error} />;
  const data = overview.data!;
  const chartData = history.data ? history.data.dates.map((d, i) => ({ x: d, close: history.data!.close[i] })) : [];

  return (
    <>
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold text-ink-900">Market overview</h1>
        <span className={`rounded-full px-3 py-1 text-xs font-medium ${MOOD_STYLE[data.risk_mood] ?? MOOD_STYLE.neutral}`}>
          Risk mood: {data.risk_mood}
        </span>
      </div>
      <p className="text-sm text-ink-600">{data.commentary}</p>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-6">
        {data.tiles.map((t) => (
          <button key={t.symbol} onClick={() => setSymbol(t.symbol)}
            className={`card text-left transition hover:border-brand-500 ${symbol === t.symbol ? "border-brand-500" : ""}`}>
            <div className="flex justify-between text-xs text-ink-400"><span>{t.symbol}</span><span>30d vol {formatPercent(t.volatility_30d, 0)}</span></div>
            <div className="num text-lg font-semibold">{formatNumber(t.price)}</div>
            <div className={`num text-xs ${changeClass(t.change_1d)}`}>{formatPercent(t.change_1d, 2, true)} today</div>
            <Sparkline values={t.sparkline} />
          </button>
        ))}
      </div>
      <Section title={`${symbol} price history`}>
        {history.isLoading ? <Spinner /> : <SeriesChart data={chartData} series={[{ key: "close", label: "Close" }]} />}
      </Section>
      <Section title="Volatility regimes">
        <DataTable<VolatilityRow & Record<string, unknown>>
          rows={data.volatility as (VolatilityRow & Record<string, unknown>)[]}
          columns={[
            { key: "symbol", label: "Symbol" },
            { key: "current_vol", label: "Current vol", align: "right", render: (r) => formatPercent(r.current_vol) },
            { key: "long_run_vol", label: "Long-run vol", align: "right", render: (r) => formatPercent(r.long_run_vol) },
            { key: "ratio", label: "Ratio", align: "right", render: (r) => formatNumber(r.ratio) },
            { key: "vol_percentile", label: "Percentile", align: "right", render: (r) => formatNumber(r.vol_percentile, 0) },
            { key: "regime", label: "Regime", render: (r) => <span className={r.regime === "elevated" ? "text-loss" : "text-ink-600"}>{r.regime}</span> },
          ]}
        />
      </Section>
    </>
  );
}
