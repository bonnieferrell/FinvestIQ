import { useState } from "react";
import { FanChart, SeriesChart } from "../components/Charts";
import { ErrorMessage, Section, Spinner, StatTile } from "../components/ui";
import { useOperation } from "../hooks/queries";
import { formatNumber, formatPercent } from "../lib/format";

interface TestResult { test: string; statistic: number; p_value: number; reject_null: boolean; conclusion: string }
interface DescribeOut { statistics: Record<string, number>; normality: TestResult; autocorrelation: TestResult; arch_effects: TestResult }
interface MonteCarloOut {
  summary: { mean_terminal: number; median_terminal: number; probability_of_loss: number; var_95: number; cvar_95: number; percentiles: Record<string, number> };
  fan_chart: Record<string, number[]>;
}
interface BacktestOut {
  metrics: Record<string, number>;
  equity_curve: { dates: string[]; values: number[] };
  benchmark_metrics?: Record<string, number>;
}
interface IndicatorsOut { dates: string[]; close: number[]; indicators: Record<string, (number | null)[]> }

const STRATEGIES = ["ma_crossover", "ts_momentum", "mean_reversion", "breakout", "buy_and_hold"];

export function lastN<T>(values: T[], n: number): T[] {
  return values.slice(Math.max(0, values.length - n));
}

export default function QuantPage() {
  const [symbol, setSymbol] = useState("AAPL");
  const [strategy, setStrategy] = useState(STRATEGIES[0]);
  const [mc, setMc] = useState({ s0: "100", mu: "7", sigma: "20", years: "1" });
  const describe = useOperation<DescribeOut>("quant.describe");
  const indicators = useOperation<IndicatorsOut>("market.indicators");
  const backtest = useOperation<BacktestOut>("quant.backtest");
  const monteCarlo = useOperation<MonteCarloOut>("quant.monte_carlo");

  function analyse() {
    describe.mutate({ symbol });
    indicators.mutate({ symbol });
  }

  const ind = indicators.data;
  const window = 180;
  const priceData = ind ? lastN(ind.dates, window).map((x, i) => {
    const off = ind.dates.length - Math.min(window, ind.dates.length) + i;
    return { x, close: ind.close[off], sma: ind.indicators.sma_20[off], upper: ind.indicators.bb_upper[off], lower: ind.indicators.bb_lower[off] };
  }) : [];
  const rsiData = ind ? lastN(ind.dates, window).map((x, i) => ({ x, rsi: ind.indicators.rsi[ind.dates.length - Math.min(window, ind.dates.length) + i] })) : [];
  const btCurve = backtest.data ? backtest.data.equity_curve.dates.map((x, i) => ({ x, equity: backtest.data!.equity_curve.values[i] })) : [];

  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Quant research lab</h1>
      <Section title="Return diagnostics and technicals" actions={
        <div className="flex gap-2">
          <input aria-label="Symbol" className="input w-28 uppercase" value={symbol} onChange={(e) => setSymbol(e.target.value.toUpperCase())} />
          <button className="btn" onClick={analyse} disabled={describe.isPending}>Analyse</button>
        </div>}>
        <ErrorMessage error={describe.error ?? indicators.error} />
        {describe.isPending && <Spinner />}
        {describe.data && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
              <StatTile label="Mean daily" value={formatPercent(describe.data.statistics.mean, 3)} />
              <StatTile label="Daily std" value={formatPercent(describe.data.statistics.std, 2)} />
              <StatTile label="Skewness" value={formatNumber(describe.data.statistics.skewness)} />
              <StatTile label="Excess kurtosis" value={formatNumber(describe.data.statistics.excess_kurtosis)} />
              <StatTile label="Positive days" value={formatPercent(describe.data.statistics.positive_share)} />
            </div>
            <ul className="space-y-1 text-sm text-ink-600">
              {[describe.data.normality, describe.data.autocorrelation, describe.data.arch_effects].map((t) => (
                <li key={t.test}><span className="font-medium">{t.test}</span> (p = {formatNumber(t.p_value, 4)}): {t.conclusion}</li>
              ))}
            </ul>
          </div>
        )}
        {ind && (
          <div className="mt-4 space-y-2">
            <SeriesChart data={priceData} series={[{ key: "close", label: "Close" }, { key: "sma", label: "SMA 20" },
              { key: "upper", label: "Bollinger upper" }, { key: "lower", label: "Bollinger lower" }]} />
            <SeriesChart data={rsiData} series={[{ key: "rsi", label: "RSI 14" }]} height={140} />
          </div>
        )}
      </Section>
      <Section title="Strategy backtest" actions={
        <div className="flex gap-2">
          <select aria-label="Strategy" className="input w-44" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            {STRATEGIES.map((s) => <option key={s} value={s}>{s.replace(/_/g, " ")}</option>)}
          </select>
          <button className="btn" onClick={() => backtest.mutate({ strategy, symbols: [symbol] })} disabled={backtest.isPending}>Run</button>
        </div>}>
        <ErrorMessage error={backtest.error} />
        {backtest.data && (
          <>
            <div className="mb-3 grid grid-cols-2 gap-3 md:grid-cols-5">
              <StatTile label="Annual return" value={formatPercent(backtest.data.metrics.annual_return)} change={backtest.data.metrics.annual_return} />
              <StatTile label="Volatility" value={formatPercent(backtest.data.metrics.annual_volatility)} />
              <StatTile label="Sharpe" value={formatNumber(backtest.data.metrics.sharpe_ratio)}
                hint={backtest.data.benchmark_metrics ? `Benchmark ${formatNumber(backtest.data.benchmark_metrics.sharpe_ratio)}` : undefined} />
              <StatTile label="Max drawdown" value={formatPercent(backtest.data.metrics.max_drawdown)} />
              <StatTile label="Trades" value={formatNumber(backtest.data.metrics.number_of_trades, 0)} />
            </div>
            <SeriesChart data={btCurve} series={[{ key: "equity", label: "Equity" }]} />
          </>
        )}
      </Section>
      <Section title="Monte Carlo price simulation (GBM)" actions={
        <button className="btn" disabled={monteCarlo.isPending} onClick={() => monteCarlo.mutate({
          s0: Number(mc.s0), mu: Number(mc.mu) / 100, sigma: Number(mc.sigma) / 100, horizon_years: Number(mc.years) })}>Simulate</button>}>
        <div className="mb-3 grid grid-cols-2 gap-3 md:grid-cols-4">
          {([["s0", "Start price"], ["mu", "Drift %"], ["sigma", "Volatility %"], ["years", "Horizon (years)"]] as const).map(([k, label]) => (
            <label key={k}><span className="label">{label}</span>
              <input className="input num" type="number" value={mc[k]} onChange={(e) => setMc({ ...mc, [k]: e.target.value })} /></label>
          ))}
        </div>
        <ErrorMessage error={monteCarlo.error} />
        {monteCarlo.data && (
          <>
            <div className="mb-3 grid grid-cols-2 gap-3 md:grid-cols-4">
              <StatTile label="Median terminal" value={formatNumber(monteCarlo.data.summary.median_terminal)} />
              <StatTile label="P(loss)" value={formatPercent(monteCarlo.data.summary.probability_of_loss)} />
              <StatTile label="VaR 95%" value={formatPercent(monteCarlo.data.summary.var_95)} />
              <StatTile label="CVaR 95%" value={formatPercent(monteCarlo.data.summary.cvar_95)} />
            </div>
            <FanChart bands={monteCarlo.data.fan_chart} />
          </>
        )}
      </Section>
    </>
  );
}
