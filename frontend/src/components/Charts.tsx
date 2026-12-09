import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart, ResponsiveContainer,
  Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";

const PALETTE = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#db2777", "#4b5563", "#65a30d", "#0891b2"];

export function Sparkline({ values }: { values: number[] }) {
  const data = values.map((v, i) => ({ i, v }));
  const up = values.length > 1 && values[values.length - 1] >= values[0];
  return (
    <ResponsiveContainer width="100%" height={40}>
      <LineChart data={data}>
        <Line type="monotone" dataKey="v" dot={false} strokeWidth={1.5} stroke={up ? "#15803d" : "#b91c1c"} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function SeriesChart({ data, series, height = 260, percent = false }: {
  data: Record<string, unknown>[]; series: { key: string; label: string }[]; height?: number; percent?: boolean;
}) {
  const fmt = (v: number) => (percent ? `${(v * 100).toFixed(1)}%` : v.toLocaleString("en-US", { maximumFractionDigits: 2 }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ left: 8, right: 8 }}>
        <CartesianGrid stroke="#eef1f5" vertical={false} />
        <XAxis dataKey="x" tick={{ fontSize: 11 }} minTickGap={40} />
        <YAxis tick={{ fontSize: 11 }} tickFormatter={fmt} width={64} domain={["auto", "auto"]} />
        <Tooltip formatter={(v: number) => fmt(v)} />
        {series.length > 1 && <Legend />}
        {series.map((s, i) => (
          <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} dot={false} stroke={PALETTE[i % PALETTE.length]}
            strokeWidth={1.8} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function FanChart({ bands }: { bands: Record<string, number[]> }) {
  const n = bands.p50?.length ?? 0;
  const data = Array.from({ length: n }, (_, i) => ({
    x: i, outer: [bands.p5[i], bands.p95[i]], inner: [bands.p25[i], bands.p75[i]], median: bands.p50[i],
  }));
  return (
    <ResponsiveContainer width="100%" height={280}>
      <AreaChart data={data}>
        <CartesianGrid stroke="#eef1f5" vertical={false} />
        <XAxis dataKey="x" tick={{ fontSize: 11 }} />
        <YAxis tick={{ fontSize: 11 }} width={64} domain={["auto", "auto"]} />
        <Tooltip />
        <Area dataKey="outer" stroke="none" fill="#bfdbfe" fillOpacity={0.5} isAnimationActive={false} />
        <Area dataKey="inner" stroke="none" fill="#60a5fa" fillOpacity={0.5} isAnimationActive={false} />
        <Area dataKey="median" stroke="#1d4ed8" fill="none" isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function AllocationPie({ weights }: { weights: Record<string, number> }) {
  const data = Object.entries(weights).filter(([, v]) => v > 0.0005).map(([name, value]) => ({ name, value }));
  return (
    <ResponsiveContainer width="100%" height={240}>
      <PieChart>
        <Pie data={data} dataKey="value" nameKey="name" innerRadius={55} outerRadius={90} isAnimationActive={false}>
          {data.map((_, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
        </Pie>
        <Tooltip formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
        <Legend />
      </PieChart>
    </ResponsiveContainer>
  );
}

export function BarList({ data, valueKey, labelKey, percent = true }: {
  data: Record<string, unknown>[]; valueKey: string; labelKey: string; percent?: boolean;
}) {
  return (
    <ResponsiveContainer width="100%" height={Math.max(160, data.length * 28)}>
      <BarChart data={data} layout="vertical" margin={{ left: 24 }}>
        <XAxis type="number" tick={{ fontSize: 11 }} tickFormatter={(v: number) => (percent ? `${(v * 100).toFixed(0)}%` : String(v))} />
        <YAxis type="category" dataKey={labelKey} tick={{ fontSize: 11 }} width={170} />
        <Tooltip formatter={(v: number) => (percent ? `${(v * 100).toFixed(2)}%` : v)} />
        <Bar dataKey={valueKey} isAnimationActive={false}>
          {data.map((d, i) => <Cell key={i} fill={(d[valueKey] as number) < 0 ? "#b91c1c" : "#2563eb"} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function FrontierChart({ points, assets, tangency }: {
  points: { volatility: number; expected_return: number }[];
  assets: { name: string; volatility: number; expected_return: number }[];
  tangency?: { volatility: number; expected_return: number };
}) {
  return (
    <ResponsiveContainer width="100%" height={300}>
      <ScatterChart margin={{ left: 8 }}>
        <CartesianGrid stroke="#eef1f5" />
        <XAxis type="number" dataKey="volatility" name="Volatility" tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11 }} />
        <YAxis type="number" dataKey="expected_return" name="Return" tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11 }} />
        <ZAxis range={[40, 40]} />
        <Tooltip formatter={(v: number) => `${(v * 100).toFixed(2)}%`} />
        <Legend />
        <Scatter name="Frontier" data={points} fill="#2563eb" line isAnimationActive={false} />
        <Scatter name="Assets" data={assets} fill="#d97706" isAnimationActive={false} />
        {tangency && <Scatter name="Max Sharpe" data={[tangency]} fill="#15803d" isAnimationActive={false} />}
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export function BandChart({ data, height = 280, money = true }: {
  data: { x: number | string; band: [number, number]; median: number }[]; height?: number; money?: boolean;
}) {
  const fmt = (v: number) => (money ? v.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 }) : String(v));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={data} margin={{ left: 8, right: 8 }}>
        <CartesianGrid stroke="#eef1f5" vertical={false} />
        <XAxis dataKey="x" tick={{ fontSize: 11 }} />
        <YAxis tick={{ fontSize: 11 }} tickFormatter={fmt} width={64} />
        <Tooltip formatter={(v: number | number[]) => (Array.isArray(v) ? v.map(fmt).join(" to ") : fmt(v))} />
        <Area dataKey="band" name="10th to 90th percentile" stroke="none" fill="#93c5fd" fillOpacity={0.5} isAnimationActive={false} />
        <Area dataKey="median" name="Median" stroke="#1d4ed8" fill="none" strokeWidth={2} isAnimationActive={false} />
        <Legend />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function MultiBarChart({ data, bars, height = 260, stacked = false }: {
  data: Record<string, unknown>[]; bars: { key: string; label: string }[]; height?: number; stacked?: boolean;
}) {
  const fmt = (v: number) => v.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 });
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ left: 8, right: 8 }}>
        <CartesianGrid stroke="#eef1f5" vertical={false} />
        <XAxis dataKey="x" tick={{ fontSize: 11 }} tickFormatter={(v) => (typeof v === "number" ? fmt(v) : String(v))} />
        <YAxis tick={{ fontSize: 11 }} tickFormatter={fmt} width={64} />
        <Tooltip formatter={(v: number) => fmt(v)} />
        <Legend />
        {bars.map((b, i) => (
          <Bar key={b.key} dataKey={b.key} name={b.label} fill={PALETTE[i % PALETTE.length]} stackId={stacked ? "s" : undefined} isAnimationActive={false} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}
