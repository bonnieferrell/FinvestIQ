import { useState } from "react";
import { runOperation } from "../api/client";
import { BarList, MultiBarChart, SeriesChart } from "../components/Charts";
import ResultView from "../components/ResultView";
import Tabs from "../components/Tabs";
import { DataTable, ErrorMessage, Section, StatTile } from "../components/ui";
import { useOperation } from "../hooks/queries";
import { formatMoney, formatNumber, formatPercent } from "../lib/format";
import { exitGrid, parseInvoicesCsv, profitCurve } from "../lib/planning";

function NumberInput({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  return (
    <label><span className="label">{label}</span>
      <input className="input num" type="number" value={value} onChange={(e) => onChange(e.target.value)} /></label>
  );
}

interface CvpOut {
  contribution_margin: number;
  contribution_margin_ratio: number;
  breakeven_units: number;
  breakeven_revenue: number;
  target_units: number;
  margin_of_safety_ratio?: number;
  degree_of_operating_leverage?: number;
  operating_income?: number;
}

function BreakEvenTab() {
  const op = useOperation<CvpOut>("corporate.cvp");
  const [f, setF] = useState({ price: "45", variable: "27", fixed: "180000", volume: "14000", target: "60000" });
  const set = (k: keyof typeof f) => (v: string) => setF({ ...f, [k]: v });
  const run = () => op.mutate({ price: Number(f.price), variable_cost: Number(f.variable), fixed_costs: Number(f.fixed),
    volume: Number(f.volume), target_profit: Number(f.target) });
  const r = op.data;
  const curve = r ? profitCurve(Number(f.price), Number(f.variable), Number(f.fixed), Math.max(Number(f.volume), r.target_units) * 1.4) : [];
  return (
    <div className="space-y-4">
      <Section title="Cost-volume-profit" actions={<button className="btn" onClick={run} disabled={op.isPending}>Analyse</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <NumberInput label="Price per unit" value={f.price} onChange={set("price")} />
          <NumberInput label="Variable cost per unit" value={f.variable} onChange={set("variable")} />
          <NumberInput label="Fixed costs" value={f.fixed} onChange={set("fixed")} />
          <NumberInput label="Planned volume" value={f.volume} onChange={set("volume")} />
          <NumberInput label="Target profit" value={f.target} onChange={set("target")} />
        </div>
        <div className="mt-2"><ErrorMessage error={op.error} /></div>
      </Section>
      {r && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <StatTile label="Break-even units" value={formatNumber(r.breakeven_units, 0)} hint={formatMoney(r.breakeven_revenue) + " revenue"} />
            <StatTile label="Units for target" value={formatNumber(r.target_units, 0)} />
            <StatTile label="Contribution margin" value={formatPercent(r.contribution_margin_ratio)} hint={formatMoney(r.contribution_margin) + " a unit"} />
            <StatTile label="Margin of safety" value={formatPercent(r.margin_of_safety_ratio ?? null)} />
            <StatTile label="Operating leverage" value={formatNumber(r.degree_of_operating_leverage ?? null)} hint="% change in profit per 1% of sales" />
          </div>
          <Section title="Revenue, cost and profit by volume">
            <SeriesChart data={curve} series={[{ key: "revenue", label: "Revenue" }, { key: "totalCost", label: "Total cost" }, { key: "profit", label: "Profit" }]} />
          </Section>
        </>
      )}
    </div>
  );
}

interface RunwayOut {
  months: { month: number; mrr: number; cash: number; net_burn: number }[];
  cash_out_month: number | null;
  breakeven_month: number | null;
  default_alive: boolean;
  initial_runway_months: number;
  required_growth?: { required_monthly_growth: number; annualised: number };
}

function RunwayTab() {
  const op = useOperation<RunwayOut>("corporate.runway");
  const [f, setF] = useState({ cash: "1500000", mrr: "40000", growth: "6", margin: "78", costs: "120000", costGrowth: "1", months: "36" });
  const set = (k: keyof typeof f) => (v: string) => setF({ ...f, [k]: v });
  const run = () => op.mutate({ cash: Number(f.cash), starting_mrr: Number(f.mrr), mrr_growth: Number(f.growth) / 100,
    gross_margin: Number(f.margin) / 100, fixed_costs: Number(f.costs), cost_growth: Number(f.costGrowth) / 100, months: Number(f.months) });
  const r = op.data;
  return (
    <div className="space-y-4">
      <Section title="Cash runway" actions={<button className="btn" onClick={run} disabled={op.isPending}>Model</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <NumberInput label="Cash in bank" value={f.cash} onChange={set("cash")} />
          <NumberInput label="Current MRR" value={f.mrr} onChange={set("mrr")} />
          <NumberInput label="MRR growth % a month" value={f.growth} onChange={set("growth")} />
          <NumberInput label="Gross margin %" value={f.margin} onChange={set("margin")} />
          <NumberInput label="Monthly operating costs" value={f.costs} onChange={set("costs")} />
          <NumberInput label="Cost growth % a month" value={f.costGrowth} onChange={set("costGrowth")} />
          <NumberInput label="Months to model" value={f.months} onChange={set("months")} />
        </div>
        <div className="mt-2"><ErrorMessage error={op.error} /></div>
      </Section>
      {r && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <StatTile label="Status" value={r.default_alive ? "Default alive" : "Default dead"}
              hint={r.default_alive ? "reaches break-even before cash runs out" : "cash runs out first"} />
            <StatTile label="Break-even month" value={r.breakeven_month ? String(r.breakeven_month) : "not reached"} />
            <StatTile label="Cash runs out" value={r.cash_out_month ? `month ${r.cash_out_month}` : "not in horizon"} />
            <StatTile label="Runway at today's burn" value={Number.isFinite(r.initial_runway_months) ? `${formatNumber(r.initial_runway_months, 1)} months` : "profitable"} />
          </div>
          {r.required_growth && (
            <p className="card text-sm text-ink-600">
              To break even before the money runs out, MRR needs to grow about <strong>{formatPercent(r.required_growth.required_monthly_growth, 1)}</strong> a
              month ({formatPercent(r.required_growth.annualised, 0)} a year).
            </p>
          )}
          <Section title="Cash and MRR">
            <SeriesChart data={r.months.map((m) => ({ x: m.month, cash: m.cash, mrr: m.mrr }))}
              series={[{ key: "cash", label: "Cash" }, { key: "mrr", label: "MRR" }]} />
          </Section>
        </>
      )}
    </div>
  );
}

interface RoundOut {
  price_per_share: number;
  post_money: number;
  pool_top_up: number;
  ownership: Record<string, number>;
  shares: Record<string, number>;
}
interface WaterfallOut { distributions: { class: string; payout: number; converted: boolean | null }[] }

function FundingTab() {
  const round = useOperation<RoundOut>("corporate.financing_round");
  const [f, setF] = useState({ founders: "8000000", pre: "16000000", raise: "4000000", pool: "10", safe: "500000", cap: "8000000",
    liqPref: "1", participating: "no" });
  const set = (k: keyof typeof f) => (v: string) => setF({ ...f, [k]: v });
  const [payoff, setPayoff] = useState<Record<string, number | string>[] | null>(null);
  const [payoffError, setPayoffError] = useState<unknown>(null);

  async function run() {
    setPayoff(null);
    setPayoffError(null);
    const safes = Number(f.safe) > 0 ? [{ holder: "safe_investors", investment: Number(f.safe), valuation_cap: Number(f.cap) }] : [];
    round.mutate({ common_shares: { founders: Number(f.founders) }, pre_money: Number(f.pre), new_money: Number(f.raise),
      target_pool: Number(f.pool) / 100, safes, investor: "series_a" }, {
      onSuccess: async (res) => {
        const preferred = (name: string, invested: number) => ({ name, shares: res.shares[name] ?? 0, invested,
          liquidation_multiple: Number(f.liqPref), participating: f.participating === "yes" });
        const classes = [
          { name: "common", shares: (res.shares.founders ?? 0) + (res.shares.option_pool ?? 0), is_preferred: false },
          preferred("series_a", Number(f.raise)),
          ...(safes.length ? [preferred("safe_investors", Number(f.safe))] : []),
        ];
        try {
          const exits = exitGrid(res.post_money * 4, 8);
          const results = await Promise.all(exits.map((v) => runOperation<WaterfallOut>("corporate.exit_waterfall", { exit_value: v, classes })));
          setPayoff(exits.map((v, i) => ({ x: v, ...Object.fromEntries(results[i].result.distributions.map((d) => [d.class, d.payout])) })));
        } catch (err) {
          setPayoffError(err);
        }
      },
    });
  }

  const r = round.data;
  return (
    <div className="space-y-4">
      <Section title="Priced round" actions={<button className="btn" onClick={() => void run()} disabled={round.isPending}>Model round</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <NumberInput label="Founder shares" value={f.founders} onChange={set("founders")} />
          <NumberInput label="Pre-money valuation" value={f.pre} onChange={set("pre")} />
          <NumberInput label="New money raised" value={f.raise} onChange={set("raise")} />
          <NumberInput label="Post-money option pool %" value={f.pool} onChange={set("pool")} />
          <NumberInput label="Post-money SAFE amount" value={f.safe} onChange={set("safe")} />
          <NumberInput label="SAFE valuation cap" value={f.cap} onChange={set("cap")} />
          <NumberInput label="Liquidation preference (x)" value={f.liqPref} onChange={set("liqPref")} />
          <label><span className="label">Participating preferred</span>
            <select className="input" value={f.participating} onChange={(e) => set("participating")(e.target.value)}>
              <option value="no">No</option><option value="yes">Yes</option>
            </select></label>
        </div>
        <div className="mt-2"><ErrorMessage error={round.error ?? payoffError} /></div>
      </Section>
      {r && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Section title="Cap table after the round">
            <div className="mb-3 grid grid-cols-3 gap-3">
              <StatTile label="Price per share" value={formatMoney(r.price_per_share)} />
              <StatTile label="Post-money" value={formatMoney(r.post_money, "USD", true)} />
              <StatTile label="Pool top-up" value={formatNumber(r.pool_top_up, 0)} hint="shares" />
            </div>
            <BarList data={Object.entries(r.ownership).map(([holder, share]) => ({ holder, share }))} valueKey="share" labelKey="holder" />
          </Section>
          <Section title="Who gets what at exit">
            {payoff ? (
              <MultiBarChart data={payoff} stacked bars={Object.keys(payoff[0]).filter((k) => k !== "x").map((k) => ({ key: k, label: k.replace(/_/g, " ") }))} />
            ) : <p className="text-sm text-ink-400">Computing the waterfall…</p>}
          </Section>
        </div>
      )}
    </div>
  );
}

const SAMPLE_INVOICES = `invoice_id,counterparty,issue_date,due_date,amount,paid
INV-1001,Kilimo Traders,2026-08-01,2026-08-31,12500,
INV-1002,Kilimo Traders,2026-10-05,2026-11-04,8000,2000
INV-1003,Pwani Logistics,2026-09-10,2026-10-10,22000,
INV-1004,Mara Foods,2026-11-15,2026-12-15,6400,
INV-1005,Pwani Logistics,2026-07-01,2026-07-31,5100,`;

interface AgingOut {
  total_outstanding: number;
  buckets: Record<string, number>;
  weighted_days_past_due: number;
  counterparties: { counterparty: string; total: number; overdue: number; overdue_share: number }[];
  expected_credit_loss?: { total_ecl: number; coverage_ratio: number };
}

function ReceivablesTab() {
  const op = useOperation<AgingOut>("corporate.receivables_aging");
  const [csv, setCsv] = useState(SAMPLE_INVOICES);
  const [asOf, setAsOf] = useState("2026-12-09");
  const [error, setError] = useState<unknown>(null);
  function run() {
    setError(null);
    try {
      op.mutate({ invoices: parseInvoicesCsv(csv), as_of: asOf,
        loss_rates: { current: 0.005, "1-30": 0.02, "31-60": 0.06, "61-90": 0.15, "91-120": 0.3, "120+": 0.6 } });
    } catch (err) {
      setError({ message: (err as Error).message });
    }
  }
  const r = op.data;
  return (
    <div className="space-y-4">
      <Section title="Open invoices (CSV)" actions={<button className="btn" onClick={run} disabled={op.isPending}>Age</button>}>
        <label className="mb-2 block w-48"><span className="label">As of</span>
          <input className="input" type="date" value={asOf} onChange={(e) => setAsOf(e.target.value)} /></label>
        <textarea aria-label="Invoices CSV" className="input h-36 font-mono text-xs" value={csv} onChange={(e) => setCsv(e.target.value)} />
        <div className="mt-2"><ErrorMessage error={error ?? op.error} /></div>
      </Section>
      {r && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <StatTile label="Outstanding" value={formatMoney(r.total_outstanding)} />
            <StatTile label="Overdue" value={formatMoney(r.total_outstanding - (r.buckets.current ?? 0))} />
            <StatTile label="Weighted days past due" value={formatNumber(r.weighted_days_past_due, 0)} />
            <StatTile label="Expected credit loss" value={formatMoney(r.expected_credit_loss?.total_ecl ?? null)}
              hint={r.expected_credit_loss ? formatPercent(r.expected_credit_loss.coverage_ratio, 1) + " coverage" : undefined} />
          </div>
          <Section title="Aging buckets">
            <MultiBarChart data={Object.entries(r.buckets).map(([x, amount]) => ({ x, amount }))} bars={[{ key: "amount", label: "Outstanding" }]} height={220} />
          </Section>
          <Section title="By customer">
            <DataTable<AgingOut["counterparties"][number] & Record<string, unknown>>
              rows={r.counterparties as (AgingOut["counterparties"][number] & Record<string, unknown>)[]}
              columns={[
                { key: "counterparty", label: "Customer" },
                { key: "total", label: "Outstanding", align: "right", render: (c) => formatMoney(c.total) },
                { key: "overdue", label: "Overdue", align: "right", render: (c) => formatMoney(c.overdue) },
                { key: "overdue_share", label: "Overdue share", align: "right", render: (c) => formatPercent(c.overdue_share) },
              ]}
            />
          </Section>
        </>
      )}
    </div>
  );
}

function InventoryTab() {
  const op = useOperation<Record<string, unknown>>("corporate.inventory_policy");
  const [f, setF] = useState({ demand: "12000", orderCost: "150", holding: "4", std: "60", lead: "2", mean: "230", service: "95" });
  const set = (k: keyof typeof f) => (v: string) => setF({ ...f, [k]: v });
  const run = () => op.mutate({ annual_demand: Number(f.demand), order_cost: Number(f.orderCost), holding_cost_per_unit: Number(f.holding),
    demand_std_per_period: Number(f.std), lead_time_periods: Number(f.lead), mean_demand_per_period: Number(f.mean),
    service_level: Number(f.service) / 100 });
  return (
    <div className="space-y-4">
      <Section title="Reorder policy" actions={<button className="btn" onClick={run} disabled={op.isPending}>Calculate</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <NumberInput label="Annual demand (units)" value={f.demand} onChange={set("demand")} />
          <NumberInput label="Cost per order" value={f.orderCost} onChange={set("orderCost")} />
          <NumberInput label="Holding cost per unit a year" value={f.holding} onChange={set("holding")} />
          <NumberInput label="Service level %" value={f.service} onChange={set("service")} />
          <NumberInput label="Weekly demand (average)" value={f.mean} onChange={set("mean")} />
          <NumberInput label="Weekly demand (std dev)" value={f.std} onChange={set("std")} />
          <NumberInput label="Lead time (weeks)" value={f.lead} onChange={set("lead")} />
        </div>
        <div className="mt-2"><ErrorMessage error={op.error} /></div>
      </Section>
      {op.data && <Section title="Policy"><ResultView value={op.data} /></Section>}
    </div>
  );
}

interface SolarOut { capex: number; payback_years: number | null; npv: number; irr: number; lcoe: number; cheaper_than_grid: boolean;
  years: { year: number; savings: number; net: number }[] }

function SolarTab() {
  const op = useOperation<SolarOut>("valuation.solar_appraisal");
  const [f, setF] = useState({ kw: "10", cost: "750", yieldKwh: "1600", tariff: "0.22", selfUse: "70", maintenance: "150", generator: "0" });
  const set = (k: keyof typeof f) => (v: string) => setF({ ...f, [k]: v });
  const run = () => op.mutate({ system_kw: Number(f.kw), cost_per_kw: Number(f.cost), yield_kwh_per_kw: Number(f.yieldKwh),
    tariff: Number(f.tariff), self_consumption: Number(f.selfUse) / 100, annual_maintenance: Number(f.maintenance),
    generator_fuel_saving: Number(f.generator) });
  const r = op.data;
  return (
    <div className="space-y-4">
      <Section title="Solar installation" actions={<button className="btn" onClick={run} disabled={op.isPending}>Appraise</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <NumberInput label="System size (kW)" value={f.kw} onChange={set("kw")} />
          <NumberInput label="Installed cost per kW" value={f.cost} onChange={set("cost")} />
          <NumberInput label="Yield (kWh per kW a year)" value={f.yieldKwh} onChange={set("yieldKwh")} />
          <NumberInput label="Grid tariff per kWh" value={f.tariff} onChange={set("tariff")} />
          <NumberInput label="Self-consumed share %" value={f.selfUse} onChange={set("selfUse")} />
          <NumberInput label="Maintenance a year" value={f.maintenance} onChange={set("maintenance")} />
          <NumberInput label="Generator fuel saved a year" value={f.generator} onChange={set("generator")} />
        </div>
        <div className="mt-2"><ErrorMessage error={op.error} /></div>
      </Section>
      {r && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <StatTile label="Investment" value={formatMoney(r.capex)} />
            <StatTile label="Payback" value={r.payback_years ? `${formatNumber(r.payback_years, 1)} years` : "beyond life"} />
            <StatTile label="NPV at 8%" value={formatMoney(r.npv)} />
            <StatTile label="IRR" value={formatPercent(r.irr)} />
            <StatTile label="Cost per kWh" value={formatNumber(r.lcoe, 3)} hint={r.cheaper_than_grid ? "cheaper than the grid" : "dearer than the grid"} />
          </div>
          <Section title="Yearly savings">
            <MultiBarChart data={r.years.map((y) => ({ x: y.year, savings: y.savings, net: y.net }))}
              bars={[{ key: "savings", label: "Savings" }, { key: "net", label: "Net of costs" }]} />
          </Section>
        </>
      )}
    </div>
  );
}

export default function BusinessPage() {
  const [tab, setTab] = useState("breakeven");
  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Business finance</h1>
      <Tabs active={tab} onChange={setTab} tabs={[
        { id: "breakeven", label: "Break-even", render: () => <BreakEvenTab /> },
        { id: "runway", label: "Runway", render: () => <RunwayTab /> },
        { id: "funding", label: "Funding and exits", render: () => <FundingTab /> },
        { id: "receivables", label: "Receivables", render: () => <ReceivablesTab /> },
        { id: "inventory", label: "Inventory", render: () => <InventoryTab /> },
        { id: "solar", label: "Solar", render: () => <SolarTab /> },
      ]} />
    </>
  );
}

