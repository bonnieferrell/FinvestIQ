import { useState } from "react";
import { BandChart, BarList, MultiBarChart } from "../components/Charts";
import ResultView from "../components/ResultView";
import Tabs from "../components/Tabs";
import { DataTable, ErrorMessage, Section, StatTile } from "../components/ui";
import { useOperation } from "../hooks/queries";
import { formatMoney, formatNumber, formatPercent } from "../lib/format";
import { fanRows, parseBrackets, parseTransactionsCsv } from "../lib/planning";

const SAMPLE_TRANSACTIONS = `date,description,amount
2026-09-01,ACME PAYROLL DIRECT DEP,5200
2026-09-02,LANDLORD RENT,-1650
2026-09-04,NETFLIX.COM,-15.99
2026-09-06,WHOLE FOODS #123,-142.30
2026-09-12,SHELL FUEL 0042,-58.10
2026-09-18,STARBUCKS 99,-6.40
2026-09-20,TRANSFER TO SAVINGS,-600
2026-10-01,ACME PAYROLL DIRECT DEP,5200
2026-10-02,LANDLORD RENT,-1650
2026-10-04,NETFLIX.COM,-15.99
2026-10-07,WHOLE FOODS #123,-188.75
2026-10-15,UBER TRIP,-24.20
2026-10-20,TRANSFER TO SAVINGS,-600
2026-11-01,ACME PAYROLL DIRECT DEP,5200
2026-11-02,LANDLORD RENT,-1650
2026-11-04,NETFLIX.COM,-15.99
2026-11-09,WHOLE FOODS #123,-161.05
2026-11-21,AMAZON MKTPLACE,-89.99`;

const US_2025_SINGLE = `0, 10%
11925, 12%
48475, 22%
103350, 24%
197300, 32%
250525, 35%
626350, 37%`;

interface Summary {
  average_monthly_income: number;
  average_monthly_spending: number;
  savings_rate: number;
  by_category: { category: string; total: number; monthly_average: number; share: number }[];
  months: { month: string; income: number; spending: number; net: number }[];
}
interface Recurring { merchant: string; cadence: string; typical_amount: number; annual_cost: number; next_expected: string }
interface TransactionsOut { summary: Summary; recurring: Recurring[]; needs_wants_savings?: { actual: Record<string, number>; advice: string[] } }

function BudgetTab() {
  const op = useOperation<TransactionsOut>("planning.transactions");
  const [csv, setCsv] = useState(SAMPLE_TRANSACTIONS);
  const [parseError, setParseError] = useState<unknown>(null);

  function run() {
    setParseError(null);
    try {
      op.mutate({ transactions: parseTransactionsCsv(csv) });
    } catch (err) {
      setParseError({ message: (err as Error).message });
    }
  }

  const s = op.data?.summary;
  return (
    <div className="space-y-4">
      <Section title="Bank transactions (CSV)" actions={<button className="btn" onClick={run} disabled={op.isPending}>Analyse</button>}>
        <p className="mb-2 text-xs text-ink-400">Columns: date, description and amount (negative for spending), or separate debit and credit columns.</p>
        <textarea aria-label="Transactions CSV" className="input h-48 font-mono text-xs" value={csv} onChange={(e) => setCsv(e.target.value)} />
        <div className="mt-2"><ErrorMessage error={parseError ?? op.error} /></div>
      </Section>
      {s && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <StatTile label="Monthly income" value={formatMoney(s.average_monthly_income)} />
            <StatTile label="Monthly spending" value={formatMoney(s.average_monthly_spending)} />
            <StatTile label="Savings rate" value={formatPercent(s.savings_rate)} />
            <StatTile label="Recurring bills" value={String(op.data!.recurring.length)}
              hint={formatMoney(op.data!.recurring.reduce((t, r) => t + r.annual_cost, 0)) + " a year"} />
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <Section title="Income and spending by month">
              <MultiBarChart data={s.months.map((m) => ({ x: m.month, income: m.income, spending: m.spending }))}
                bars={[{ key: "income", label: "Income" }, { key: "spending", label: "Spending" }]} />
            </Section>
            <Section title="Where the money goes">
              <BarList data={s.by_category.map((c) => ({ category: c.category, share: c.share }))} valueKey="share" labelKey="category" />
            </Section>
          </div>
          <Section title="Recurring bills and subscriptions">
            <DataTable<Recurring & Record<string, unknown>>
              rows={op.data!.recurring as (Recurring & Record<string, unknown>)[]}
              empty="No recurring payments found (three or more similar payments are needed)."
              columns={[
                { key: "merchant", label: "Merchant" },
                { key: "cadence", label: "Cadence" },
                { key: "typical_amount", label: "Typical", align: "right", render: (r) => formatMoney(r.typical_amount) },
                { key: "annual_cost", label: "Per year", align: "right", render: (r) => formatMoney(r.annual_cost) },
                { key: "next_expected", label: "Next expected" },
              ]}
            />
          </Section>
          {op.data!.needs_wants_savings && (
            <Section title="Needs, wants and savings (50/30/20)">
              <div className="mb-2 grid grid-cols-3 gap-3">
                {Object.entries(op.data!.needs_wants_savings.actual).map(([k, v]) => (
                  <StatTile key={k} label={k} value={formatPercent(v)} />
                ))}
              </div>
              <ul className="list-disc pl-5 text-sm text-ink-600">{op.data!.needs_wants_savings.advice.map((a) => <li key={a}>{a}</li>)}</ul>
            </Section>
          )}
        </>
      )}
    </div>
  );
}

interface TaxOut {
  taxable_income: number;
  income_tax: number;
  social_contributions: number;
  net_income: number;
  effective_rate: number;
  marginal_income_tax_rate: number;
  brackets: { from: number; to: number | null; rate: number; taxable: number; tax: number }[];
  gross_up?: { gross_income: number; net_income: number };
}

function TaxTab() {
  const op = useOperation<TaxOut>("planning.income_tax");
  const [gross, setGross] = useState("100000");
  const [deduction, setDeduction] = useState("15000");
  const [social, setSocial] = useState("0");
  const [brackets, setBrackets] = useState(US_2025_SINGLE);
  const [targetNet, setTargetNet] = useState("");
  const [error, setError] = useState<unknown>(null);

  function run() {
    setError(null);
    try {
      op.mutate({
        gross_income: Number(gross),
        schedule: { brackets: parseBrackets(brackets), standard_deduction: Number(deduction) || 0, social_contribution_rate: (Number(social) || 0) / 100 },
        ...(targetNet ? { target_net: Number(targetNet) } : {}),
      });
    } catch (err) {
      setError({ message: (err as Error).message });
    }
  }

  const r = op.data;
  return (
    <div className="space-y-4">
      <Section title="Income tax" actions={<button className="btn" onClick={run} disabled={op.isPending}>Calculate</button>}>
        <div className="grid gap-3 md:grid-cols-4">
          <label><span className="label">Gross income</span><input className="input num" type="number" value={gross} onChange={(e) => setGross(e.target.value)} /></label>
          <label><span className="label">Standard deduction</span><input className="input num" type="number" value={deduction} onChange={(e) => setDeduction(e.target.value)} /></label>
          <label><span className="label">Social contributions %</span><input className="input num" type="number" value={social} onChange={(e) => setSocial(e.target.value)} /></label>
          <label><span className="label">Gross-up: target take-home</span><input className="input num" type="number" placeholder="optional" value={targetNet} onChange={(e) => setTargetNet(e.target.value)} /></label>
          <label className="md:col-span-4">
            <span className="label">Brackets: lower bound, marginal rate (one per line; US 2025 single filer shown)</span>
            <textarea aria-label="Tax brackets" className="input h-36 font-mono text-xs" value={brackets} onChange={(e) => setBrackets(e.target.value)} />
          </label>
        </div>
        <div className="mt-2"><ErrorMessage error={error ?? op.error} /></div>
      </Section>
      {r && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <StatTile label="Taxable income" value={formatMoney(r.taxable_income)} />
            <StatTile label="Income tax" value={formatMoney(r.income_tax)} />
            <StatTile label="Take-home" value={formatMoney(r.net_income)} />
            <StatTile label="Effective rate" value={formatPercent(r.effective_rate)} />
            <StatTile label="Marginal rate" value={formatPercent(r.marginal_income_tax_rate, 0)} />
          </div>
          {r.gross_up && (
            <p className="card text-sm text-ink-600">
              To take home {formatMoney(r.gross_up.net_income)} you need a gross income of <strong>{formatMoney(r.gross_up.gross_income)}</strong>.
            </p>
          )}
          <Section title="Tax by bracket">
            <DataTable<TaxOut["brackets"][number] & Record<string, unknown>>
              rows={r.brackets as (TaxOut["brackets"][number] & Record<string, unknown>)[]}
              columns={[
                { key: "from", label: "From", align: "right", render: (b) => formatMoney(b.from) },
                { key: "to", label: "To", align: "right", render: (b) => (b.to !== null && Number.isFinite(b.to) ? formatMoney(b.to) : "and above") },
                { key: "rate", label: "Rate", align: "right", render: (b) => formatPercent(b.rate, 0) },
                { key: "taxable", label: "Taxed here", align: "right", render: (b) => formatMoney(b.taxable) },
                { key: "tax", label: "Tax", align: "right", render: (b) => formatMoney(b.tax) },
              ]}
            />
          </Section>
        </>
      )}
    </div>
  );
}

interface HouseholdOut {
  monte_carlo: {
    success_probability: number;
    median_final_assets: number;
    median_depletion_age: number | null;
    verdict: string;
    real_assets_fan: { ages: number[]; p10: number[]; p50: number[]; p90: number[] };
  };
  retirement_age_sensitivity?: { retirement_age: number; success_probability: number }[];
}

const RETIREMENT_FIELDS = [
  ["current_age", "Current age", "40"],
  ["retirement_age", "Retirement age", "65"],
  ["life_expectancy", "Plan to age", "92"],
  ["salary", "Salary", "90000"],
  ["savings_rate", "Savings rate %", "15"],
  ["employer_match", "Employer match %", "3"],
  ["tax_deferred_assets", "Retirement savings", "150000"],
  ["taxable_assets", "Other investments", "20000"],
  ["retirement_spending", "Spending in retirement (today's money)", "55000"],
  ["social_security_at_fra", "State pension a month (today's money)", "2000"],
  ["expected_return", "Expected return %", "6"],
  ["volatility", "Volatility %", "12"],
] as const;

const PERCENT_FIELDS = new Set(["savings_rate", "employer_match", "expected_return", "volatility"]);

function RetirementTab() {
  const op = useOperation<HouseholdOut>("planning.household_simulation");
  const [form, setForm] = useState<Record<string, string>>(Object.fromEntries(RETIREMENT_FIELDS.map(([k, , v]) => [k, v])));

  function run() {
    const plan: Record<string, number> = {};
    for (const [k] of RETIREMENT_FIELDS) {
      const v = Number(form[k]);
      plan[k] = PERCENT_FIELDS.has(k) ? v / 100 : v;
    }
    const ra = plan.retirement_age;
    op.mutate({ plan, paths: 1000, retirement_ages: [ra - 3, ra, ra + 3] });
  }

  const mc = op.data?.monte_carlo;
  return (
    <div className="space-y-4">
      <Section title="Household plan" actions={<button className="btn" onClick={run} disabled={op.isPending}>{op.isPending ? "Simulating…" : "Simulate 1,000 paths"}</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {RETIREMENT_FIELDS.map(([k, label]) => (
            <label key={k}><span className="label">{label}</span>
              <input className="input num" type="number" value={form[k]} onChange={(e) => setForm({ ...form, [k]: e.target.value })} /></label>
          ))}
        </div>
        <div className="mt-2"><ErrorMessage error={op.error} /></div>
      </Section>
      {mc && (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <StatTile label="Probability of success" value={formatPercent(mc.success_probability, 0)} hint={mc.verdict} />
            <StatTile label="Median assets at the end" value={formatMoney(mc.median_final_assets, "USD", true)} hint="nominal" />
            <StatTile label="Median depletion age" value={mc.median_depletion_age ? formatNumber(mc.median_depletion_age, 0) : "never"} hint="in failing paths" />
            <StatTile label="Paths" value="1,000" />
          </div>
          <Section title="Assets in today's money: 10th, 50th and 90th percentile">
            <BandChart data={fanRows(mc.real_assets_fan)} />
          </Section>
          {op.data!.retirement_age_sensitivity && (
            <Section title="Retiring earlier or later">
              <BarList data={op.data!.retirement_age_sensitivity.map((r) => ({ age: `Retire at ${r.retirement_age}`, p: r.success_probability }))}
                valueKey="p" labelKey="age" />
            </Section>
          )}
        </>
      )}
    </div>
  );
}

function InsuranceTab() {
  const op = useOperation<Record<string, unknown>>("planning.insurance_needs");
  const [p, setP] = useState({ age: "35", annual_income: "80000", spouse_income: "30000", dependants: "2", youngest_child_age: "4",
    mortgage_balance: "250000", other_debts: "10000", liquid_assets: "30000", existing_life_cover: "100000",
    annual_expenses: "60000", education_goal_per_child: "60000" });
  const run = () => op.mutate({ profile: Object.fromEntries(Object.entries(p).map(([k, v]) => [k, Number(v)])) });
  return (
    <div className="space-y-4">
      <Section title="Household" actions={<button className="btn" onClick={run} disabled={op.isPending}>Review cover</button>}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {Object.entries(p).map(([k, v]) => (
            <label key={k}><span className="label">{k.replace(/_/g, " ")}</span>
              <input className="input num" type="number" value={v} onChange={(e) => setP({ ...p, [k]: e.target.value })} /></label>
          ))}
        </div>
        <div className="mt-2"><ErrorMessage error={op.error} /></div>
      </Section>
      {op.data && <Section title="Insurance review"><ResultView value={op.data} /></Section>}
    </div>
  );
}

function NetWorthTab() {
  const op = useOperation<Record<string, unknown>>("planning.net_worth");
  const [assets, setAssets] = useState("cash, 15000\ninvestments, 60000\nretirement, 140000\nproperty, 380000");
  const [debts, setDebts] = useState("mortgage, 240000, 1650\ncredit_card, 2500, 120");
  const [income, setIncome] = useState("95000");
  const [error, setError] = useState<unknown>(null);

  function run() {
    setError(null);
    try {
      const parse = (text: string) => text.split(/\r?\n/).filter((l) => l.trim()).map((l) => l.split(",").map((s) => s.trim()));
      const a = parse(assets).map(([type, value]) => ({ type, value: Number(value) }));
      const d = parse(debts).map(([type, balance, payment]) => ({ type, balance: Number(balance), monthly_payment: Number(payment ?? 0) }));
      if ([...a.map((x) => x.value), ...d.map((x) => x.balance)].some((n) => !Number.isFinite(n))) throw new Error("every line needs a number");
      op.mutate({ assets: a, liabilities: d, annual_income: Number(income) || null });
    } catch (err) {
      setError({ message: (err as Error).message });
    }
  }

  return (
    <div className="space-y-4">
      <Section title="Balance sheet" actions={<button className="btn" onClick={run} disabled={op.isPending}>Calculate</button>}>
        <div className="grid gap-3 md:grid-cols-3">
          <label><span className="label">Assets: type, value</span>
            <textarea className="input h-32 font-mono text-xs" value={assets} onChange={(e) => setAssets(e.target.value)} /></label>
          <label><span className="label">Debts: type, balance, monthly payment</span>
            <textarea className="input h-32 font-mono text-xs" value={debts} onChange={(e) => setDebts(e.target.value)} /></label>
          <label><span className="label">Annual income</span>
            <input className="input num" type="number" value={income} onChange={(e) => setIncome(e.target.value)} /></label>
        </div>
        <div className="mt-2"><ErrorMessage error={error ?? op.error} /></div>
      </Section>
      {op.data && <Section title="Net worth"><ResultView value={op.data} /></Section>}
    </div>
  );
}

export default function PlanningPage() {
  const [tab, setTab] = useState("budget");
  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Personal planning</h1>
      <Tabs active={tab} onChange={setTab} tabs={[
        { id: "budget", label: "Budget", render: () => <BudgetTab /> },
        { id: "tax", label: "Income tax", render: () => <TaxTab /> },
        { id: "retirement", label: "Retirement", render: () => <RetirementTab /> },
        { id: "insurance", label: "Insurance", render: () => <InsuranceTab /> },
        { id: "networth", label: "Net worth", render: () => <NetWorthTab /> },
      ]} />
    </>
  );
}
