import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api/client";
import Tabs from "../components/Tabs";
import { DataTable, ErrorMessage, Section, Spinner } from "../components/ui";
import {
  useAlerts, useCreateAlert, useCreateSchedule, useCreateWatchlist, useDeleteAlert, useEvaluateAlerts, useMarkAllRead, useNotifications,
  usePortfolios, useSchedules, useWatchlistOverview, useWatchlists,
} from "../hooks/queries";
import { changeClass, formatNumber, formatPercent } from "../lib/format";
import { ALERT_METRICS, ALERT_OPERATORS, CRON_PRESETS, describeAlert, parseSymbolList, rsiZone, timeAgo, validateCron } from "../lib/workspace";
import type { AlertRuleRecord, ReportSchedule, WatchlistRow } from "../api/types";

const ZONE_STYLE = { overbought: "text-loss", oversold: "text-gain", neutral: "text-ink-600", unknown: "text-ink-400" };

function WatchlistsTab() {
  const lists = useWatchlists();
  const create = useCreateWatchlist();
  const [selected, setSelected] = useState<string | null>(null);
  const overview = useWatchlistOverview(selected);
  const [name, setName] = useState("");
  const [symbols, setSymbols] = useState("AAPL MSFT NVDA JPM XOM");
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    if (!selected && lists.data?.length) setSelected(lists.data[0].id);
  }, [lists.data, selected]);

  function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    const parsed = parseSymbolList(symbols);
    if (parsed.invalid.length) {
      setError({ message: `Not valid tickers: ${parsed.invalid.join(", ")}` });
      return;
    }
    create.mutate({ name, symbols: parsed.symbols }, { onSuccess: (w) => { setSelected(w.id); setName(""); }, onError: setError });
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[16rem_1fr]">
      <div className="space-y-4">
        <Section title="Watchlists">
          {lists.isLoading ? <Spinner /> : lists.data?.length ? (
            <ul className="space-y-1">
              {lists.data.map((w) => (
                <li key={w.id}>
                  <button onClick={() => setSelected(w.id)}
                    className={`w-full rounded px-2 py-1 text-left text-sm ${selected === w.id ? "bg-brand-500/10 text-brand-700" : "hover:bg-ink-50"}`}>
                    {w.name} <span className="text-xs text-ink-400">({w.symbols.length})</span>
                  </button>
                </li>
              ))}
            </ul>
          ) : <p className="text-sm text-ink-400">No watchlists yet.</p>}
        </Section>
        <Section title="New watchlist">
          <form onSubmit={submit} className="space-y-2">
            <input aria-label="Watchlist name" className="input" placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} required />
            <textarea aria-label="Watchlist symbols" className="input h-20 font-mono text-xs" value={symbols} onChange={(e) => setSymbols(e.target.value)} />
            <ErrorMessage error={error} />
            <button className="btn" disabled={create.isPending}>Create</button>
          </form>
        </Section>
      </div>
      <Section title="Overview">
        {!selected ? <p className="text-sm text-ink-400">Create or pick a watchlist.</p> : overview.isLoading ? <Spinner /> : (
          <>
            <ErrorMessage error={overview.error} />
            <DataTable<WatchlistRow & Record<string, unknown>>
              rows={(overview.data ?? []) as (WatchlistRow & Record<string, unknown>)[]}
              columns={[
                { key: "symbol", label: "Symbol" },
                { key: "price", label: "Price", align: "right", render: (r) => (r.error ? "n/a" : formatNumber(r.price)) },
                { key: "change_1d", label: "1 day", align: "right",
                  render: (r) => <span className={changeClass(r.change_1d)}>{formatPercent(r.change_1d, 2, true)}</span> },
                { key: "change_1m", label: "1 month", align: "right",
                  render: (r) => <span className={changeClass(r.change_1m)}>{formatPercent(r.change_1m, 1, true)}</span> },
                { key: "rsi_14", label: "RSI", align: "right",
                  render: (r) => <span className={ZONE_STYLE[rsiZone(r.rsi_14)]}>{formatNumber(r.rsi_14, 0)}</span> },
                { key: "trend", label: "Trend", render: (r) => r.trend ?? r.error ?? "" },
                { key: "signals", label: "Signals", render: (r) => <span className="text-xs">{(r.signals ?? []).join("; ")}</span> },
              ]}
            />
          </>
        )}
      </Section>
    </div>
  );
}

function AlertsTab() {
  const alerts = useAlerts();
  const create = useCreateAlert();
  const remove = useDeleteAlert();
  const evaluate = useEvaluateAlerts();
  const [form, setForm] = useState({ symbol: "AAPL", metric: "rsi_14", operator: "<", threshold: "30", note: "" });

  function submit(e: FormEvent) {
    e.preventDefault();
    create.mutate({ symbol: form.symbol.toUpperCase(), metric: form.metric, operator: form.operator, threshold: Number(form.threshold),
      note: form.note });
  }

  return (
    <div className="space-y-4">
      <Section title="New alert">
        <form onSubmit={submit} className="grid gap-3 md:grid-cols-6">
          <label><span className="label">Symbol</span>
            <input className="input uppercase" value={form.symbol} onChange={(e) => setForm({ ...form, symbol: e.target.value })} required /></label>
          <label><span className="label">Metric</span>
            <select className="input" value={form.metric} onChange={(e) => setForm({ ...form, metric: e.target.value })}>
              {ALERT_METRICS.map((m) => <option key={m} value={m}>{m.replace(/_/g, " ")}</option>)}
            </select></label>
          <label><span className="label">Condition</span>
            <select className="input" value={form.operator} onChange={(e) => setForm({ ...form, operator: e.target.value })}>
              {ALERT_OPERATORS.map((o) => <option key={o} value={o}>{o.replace(/_/g, " ")}</option>)}
            </select></label>
          <label><span className="label">Threshold</span>
            <input className="input num" type="number" step="any" value={form.threshold} onChange={(e) => setForm({ ...form, threshold: e.target.value })} /></label>
          <label className="md:col-span-2"><span className="label">Note</span>
            <input className="input" maxLength={280} value={form.note} onChange={(e) => setForm({ ...form, note: e.target.value })} /></label>
          <div className="md:col-span-6 flex items-center gap-3">
            <button className="btn" disabled={create.isPending}>Add alert</button>
            <span className="text-sm text-ink-400">{describeAlert({ ...form, symbol: form.symbol.toUpperCase(), threshold: Number(form.threshold) })}</span>
          </div>
          <div className="md:col-span-6"><ErrorMessage error={create.error} /></div>
        </form>
      </Section>
      <Section title="Your alerts" actions={
        <button className="btn-ghost" onClick={() => evaluate.mutate()} disabled={evaluate.isPending}>
          {evaluate.isPending ? "Checking…" : "Check now"}
        </button>}>
        {evaluate.data && (
          <p className="mb-2 text-sm text-ink-600">
            {evaluate.data.length ? `${evaluate.data.length} alert(s) triggered; see Notifications.` : "No alerts triggered right now."}
          </p>
        )}
        {alerts.isLoading ? <Spinner /> : (
          <DataTable<AlertRuleRecord & Record<string, unknown>>
            rows={(alerts.data ?? []) as (AlertRuleRecord & Record<string, unknown>)[]}
            empty="No alerts yet."
            columns={[
              { key: "rule", label: "Rule", render: (a) => describeAlert(a) },
              { key: "note", label: "Note" },
              { key: "last_triggered", label: "Last triggered", render: (a) => (a.last_triggered ? timeAgo(a.last_triggered) : "never") },
              { key: "actions", label: "", render: (a) => (
                <button className="text-xs text-loss hover:underline" onClick={() => remove.mutate(a.id)}>Delete</button>) },
            ]}
          />
        )}
      </Section>
    </div>
  );
}

function NotificationsTab() {
  const notes = useNotifications();
  const markAll = useMarkAllRead();
  const unread = (notes.data ?? []).filter((n) => !n.read).length;
  return (
    <Section title={`Notifications${unread ? ` (${unread} unread)` : ""}`} actions={
      <button className="btn-ghost" onClick={() => markAll.mutate()} disabled={!unread || markAll.isPending}>Mark all read</button>}>
      {notes.isLoading ? <Spinner /> : notes.data?.length ? (
        <ul className="divide-y divide-ink-100">
          {notes.data.map((n) => (
            <li key={n.id} className={`flex items-start justify-between gap-4 py-2 ${n.read ? "opacity-60" : ""}`}>
              <div>
                <div className="text-sm font-medium text-ink-900">
                  {!n.read && <span className="mr-2 inline-block h-2 w-2 rounded-full bg-brand-600" aria-label="unread" />}
                  {n.title}
                </div>
                <div className="text-sm text-ink-600">{n.message}</div>
              </div>
              <span className="shrink-0 text-xs text-ink-400">{timeAgo(n.created_at)}</span>
            </li>
          ))}
        </ul>
      ) : <p className="text-sm text-ink-400">Nothing yet. Triggered alerts and finished jobs appear here.</p>}
    </Section>
  );
}

function ReportsTab() {
  const portfolios = usePortfolios();
  const schedules = useSchedules();
  const createSchedule = useCreateSchedule();
  const [kind, setKind] = useState<"market" | "portfolio">("market");
  const [symbol, setSymbol] = useState("AAPL");
  const [portfolioId, setPortfolioId] = useState("");
  const [html, setHtml] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [cron, setCron] = useState(CRON_PRESETS["Weekdays at 07:00"]);
  const [recipients, setRecipients] = useState("");
  const cronError = validateCron(cron);

  async function generate(format: "html" | "markdown" | "csv") {
    setError(null);
    setBusy(true);
    try {
      const body = { report_type: kind, format, ...(kind === "market" ? { symbol: symbol.toUpperCase() } : { portfolio_id: portfolioId }) };
      const text = await api<string>("/reports", { method: "POST", body: JSON.stringify(body) });
      if (format === "html") setHtml(text);
      else download(text, `${kind}-report.${format === "markdown" ? "md" : "csv"}`, format === "csv" ? "text/csv" : "text/markdown");
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  function schedule() {
    const emails = recipients.split(/[\s,;]+/).filter(Boolean);
    const parameters = kind === "market" ? { symbol: symbol.toUpperCase() } : { portfolio_id: portfolioId };
    createSchedule.mutate({ report_type: kind, cron, parameters, recipients: emails, format: "html" });
  }

  return (
    <div className="space-y-4">
      <Section title="Generate a report">
        <div className="grid gap-3 md:grid-cols-4">
          <label><span className="label">Report</span>
            <select className="input" value={kind} onChange={(e) => setKind(e.target.value as "market" | "portfolio")}>
              <option value="market">Market research (one symbol)</option>
              <option value="portfolio">Portfolio review</option>
            </select></label>
          {kind === "market" ? (
            <label><span className="label">Symbol</span>
              <input className="input uppercase" value={symbol} onChange={(e) => setSymbol(e.target.value)} /></label>
          ) : (
            <label><span className="label">Portfolio</span>
              <select className="input" value={portfolioId} onChange={(e) => setPortfolioId(e.target.value)}>
                <option value="">Choose…</option>
                {(portfolios.data ?? []).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
              </select></label>
          )}
        </div>
        <div className="mt-3 flex gap-2">
          <button className="btn" disabled={busy || (kind === "portfolio" && !portfolioId)} onClick={() => void generate("html")}>Preview</button>
          <button className="btn-ghost" disabled={busy} onClick={() => void generate("markdown")}>Download Markdown</button>
          <button className="btn-ghost" disabled={busy} onClick={() => void generate("csv")}>Download CSV</button>
        </div>
        <div className="mt-2"><ErrorMessage error={error} /></div>
      </Section>
      {html && (
        <Section title="Preview">
          <iframe title="Report preview" sandbox="" srcDoc={html} className="h-[600px] w-full rounded border border-ink-100 bg-white" />
        </Section>
      )}
      <Section title="Schedule this report">
        <div className="grid gap-3 md:grid-cols-3">
          <label><span className="label">When (cron)</span>
            <input className="input font-mono" value={cron} onChange={(e) => setCron(e.target.value)} /></label>
          <label><span className="label">Preset</span>
            <select className="input" value="" onChange={(e) => e.target.value && setCron(e.target.value)}>
              <option value="">Pick a preset…</option>
              {Object.entries(CRON_PRESETS).map(([label, value]) => <option key={value} value={value}>{label}</option>)}
            </select></label>
          <label><span className="label">E-mail recipients</span>
            <input className="input" placeholder="a@example.com, b@example.com" value={recipients} onChange={(e) => setRecipients(e.target.value)} /></label>
        </div>
        {cronError && <p className="mt-1 text-xs text-loss">{cronError}</p>}
        <button className="btn mt-3" disabled={!!cronError || createSchedule.isPending} onClick={schedule}>Save schedule</button>
        <div className="mt-2"><ErrorMessage error={createSchedule.error} /></div>
        <div className="mt-4">
          <DataTable<ReportSchedule & Record<string, unknown>>
            rows={(schedules.data ?? []) as (ReportSchedule & Record<string, unknown>)[]}
            empty="No scheduled reports."
            columns={[
              { key: "report_type", label: "Report" },
              { key: "cron", label: "Cron", render: (s) => <code className="text-xs">{s.cron}</code> },
              { key: "format", label: "Format" },
              { key: "active", label: "Status", render: (s) => (s.active ? "active" : "paused") },
            ]}
          />
        </div>
      </Section>
    </div>
  );
}

function download(text: string, filename: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function WorkspacePage() {
  const [tab, setTab] = useState("watchlists");
  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Workspace</h1>
      <Tabs active={tab} onChange={setTab} tabs={[
        { id: "watchlists", label: "Watchlists", render: () => <WatchlistsTab /> },
        { id: "alerts", label: "Alerts", render: () => <AlertsTab /> },
        { id: "notifications", label: "Notifications", render: () => <NotificationsTab /> },
        { id: "reports", label: "Reports", render: () => <ReportsTab /> },
      ]} />
    </>
  );
}
