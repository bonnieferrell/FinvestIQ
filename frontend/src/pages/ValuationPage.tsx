import { useState } from "react";
import { DataTable, ErrorMessage, Section, StatTile } from "../components/ui";
import { useOperation } from "../hooks/queries";
import { formatMoney, formatNumber, formatPercent } from "../lib/format";

interface DCFProjection { year: number; revenue: number; ebit: number; nopat: number; fcff: number; present_value: number }
interface DCFOutput {
  result: { projections: DCFProjection[]; enterprise_value: number; equity_value: number; value_per_share: number; terminal_value_share: number;
    implied_exit_multiple: number };
  explanation: string;
  sensitivity?: Record<string, number>[];
}
interface Greeks { price: number; delta: number; gamma: number; vega: number; theta: number; rho: number }
interface OptionOutput { black_scholes: Greeks; put?: Greeks; [k: string]: unknown }

function NumberField({ label, value, onChange, step = "any" }: { label: string; value: string; onChange: (v: string) => void; step?: string }) {
  return (
    <label>
      <span className="label">{label}</span>
      <input className="input num" type="number" step={step} value={value} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

export function growthPath(start: number, end: number, years: number): number[] {
  if (years <= 1) return [start];
  return Array.from({ length: years }, (_, i) => start + ((end - start) * i) / (years - 1));
}

export default function ValuationPage() {
  const dcf = useOperation<DCFOutput>("valuation.dcf");
  const option = useOperation<OptionOutput>("valuation.option");
  const [f, setF] = useState({ revenue: "1000", g0: "12", g1: "4", years: "5", margin: "22", tax: "21", wacc: "9", tg: "2.5", netDebt: "250", shares: "100" });
  const [o, setO] = useState({ spot: "100", strike: "105", t: "0.5", rate: "4", vol: "25" });
  const set = (k: keyof typeof f) => (v: string) => setF({ ...f, [k]: v });
  const setOpt = (k: keyof typeof o) => (v: string) => setO({ ...o, [k]: v });

  function runDcf() {
    const years = Math.max(1, Math.min(15, Number(f.years)));
    dcf.mutate({
      base_revenue: Number(f.revenue), revenue_growth: growthPath(Number(f.g0) / 100, Number(f.g1) / 100, years),
      ebit_margin: Number(f.margin) / 100, tax_rate: Number(f.tax) / 100, wacc: Number(f.wacc) / 100, terminal_growth: Number(f.tg) / 100,
      net_debt: Number(f.netDebt), shares_outstanding: Number(f.shares), sensitivity: true,
    });
  }

  function runOption() {
    option.mutate({ spot: Number(o.spot), strike: Number(o.strike), t: Number(o.t), rate: Number(o.rate) / 100, vol: Number(o.vol) / 100 });
  }

  const r = dcf.data?.result;
  const sens = dcf.data?.sensitivity ?? [];
  const growthCols = sens.length ? Object.keys(sens[0]).filter((k) => k !== "wacc") : [];

  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Valuation workbench</h1>
      <Section title="Discounted cash flow (FCFF)" actions={<button className="btn" onClick={runDcf} disabled={dcf.isPending}>Value</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <NumberField label="Base revenue" value={f.revenue} onChange={set("revenue")} />
          <NumberField label="Growth yr 1 %" value={f.g0} onChange={set("g0")} />
          <NumberField label="Growth final yr %" value={f.g1} onChange={set("g1")} />
          <NumberField label="Forecast years" value={f.years} onChange={set("years")} step="1" />
          <NumberField label="EBIT margin %" value={f.margin} onChange={set("margin")} />
          <NumberField label="Tax rate %" value={f.tax} onChange={set("tax")} />
          <NumberField label="WACC %" value={f.wacc} onChange={set("wacc")} />
          <NumberField label="Terminal growth %" value={f.tg} onChange={set("tg")} />
          <NumberField label="Net debt" value={f.netDebt} onChange={set("netDebt")} />
          <NumberField label="Shares outstanding" value={f.shares} onChange={set("shares")} />
        </div>
        <div className="mt-3"><ErrorMessage error={dcf.error} /></div>
        {r && (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <StatTile label="Enterprise value" value={formatMoney(r.enterprise_value, "USD", true)} />
              <StatTile label="Equity value" value={formatMoney(r.equity_value, "USD", true)} />
              <StatTile label="Value per share" value={formatMoney(r.value_per_share)} />
              <StatTile label="Terminal value share" value={formatPercent(r.terminal_value_share)} hint={`Implied exit ${formatNumber(r.implied_exit_multiple, 1)}x`} />
            </div>
            <p className="text-sm text-ink-600">{dcf.data!.explanation}</p>
            <DataTable<DCFProjection & Record<string, unknown>>
              rows={r.projections as (DCFProjection & Record<string, unknown>)[]}
              columns={[
                { key: "year", label: "Year" },
                { key: "revenue", label: "Revenue", align: "right", render: (x) => formatNumber(x.revenue, 1) },
                { key: "ebit", label: "EBIT", align: "right", render: (x) => formatNumber(x.ebit, 1) },
                { key: "nopat", label: "NOPAT", align: "right", render: (x) => formatNumber(x.nopat, 1) },
                { key: "fcff", label: "FCFF", align: "right", render: (x) => formatNumber(x.fcff, 1) },
                { key: "present_value", label: "PV", align: "right", render: (x) => formatNumber(x.present_value, 1) },
              ]}
            />
            {sens.length > 0 && (
              <div>
                <div className="label">Value per share: WACC (rows) × terminal growth (columns)</div>
                <table className="num w-full text-right text-sm">
                  <thead><tr><th />{growthCols.map((g) => <th key={g} className="py-1">{formatPercent(Number(g), 1)}</th>)}</tr></thead>
                  <tbody>
                    {sens.map((row) => (
                      <tr key={row.wacc}>
                        <th className="py-1 text-left">{formatPercent(row.wacc, 1)}</th>
                        {growthCols.map((g) => <td key={g}>{formatNumber(row[g])}</td>)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </Section>
      <Section title="European option pricing" actions={<button className="btn" onClick={runOption} disabled={option.isPending}>Price</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <NumberField label="Spot" value={o.spot} onChange={setOpt("spot")} />
          <NumberField label="Strike" value={o.strike} onChange={setOpt("strike")} />
          <NumberField label="Years to expiry" value={o.t} onChange={setOpt("t")} />
          <NumberField label="Rate %" value={o.rate} onChange={setOpt("rate")} />
          <NumberField label="Volatility %" value={o.vol} onChange={setOpt("vol")} />
        </div>
        <div className="mt-3"><ErrorMessage error={option.error} /></div>
        {option.data && (
          <div className="mt-4 grid grid-cols-3 gap-3 md:grid-cols-6">
            {(["price", "delta", "gamma", "vega", "theta", "rho"] as const).map((k) => (
              <StatTile key={k} label={k} value={formatNumber(option.data!.black_scholes[k], 4)} />
            ))}
          </div>
        )}
      </Section>
    </>
  );
}
