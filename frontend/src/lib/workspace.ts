/** Helpers for watchlists, alerts and report schedules. */

export const ALERT_METRICS = ["price", "change_1d", "rsi_14", "volatility_30d", "volume_ratio", "distance_from_high", "sma_50", "sma_200",
  "drawdown"] as const;

export const ALERT_OPERATORS = [">", ">=", "<", "<=", "crosses_above", "crosses_below", "pct_change_above", "pct_change_below"] as const;

const OPERATOR_WORDS: Record<string, string> = {
  ">": "rises above", ">=": "reaches", "<": "falls below", "<=": "drops to", crosses_above: "crosses above",
  crosses_below: "crosses below", pct_change_above: "changes by more than", pct_change_below: "changes by less than",
};

/** Plain-English description of an alert rule, e.g. "AAPL RSI 14 falls below 30". */
export function describeAlert(rule: { symbol: string; metric: string; operator: string; threshold: number }): string {
  const metric = rule.metric.replace(/_/g, " ").replace(/\brsi\b/, "RSI").replace(/\bsma\b/, "SMA");
  return `${rule.symbol} ${metric} ${OPERATOR_WORDS[rule.operator] ?? rule.operator} ${rule.threshold}`;
}

/** Split a typed symbol list ("aapl msft, jpm") into unique, valid upper-case tickers. */
export function parseSymbolList(text: string): { symbols: string[]; invalid: string[] } {
  const tokens = text.split(/[\s,;]+/).map((t) => t.trim().toUpperCase()).filter(Boolean);
  const valid = /^[A-Z0-9][A-Z0-9.\-=^]{0,19}$/;
  const symbols: string[] = [];
  const invalid: string[] = [];
  for (const t of tokens) {
    if (!valid.test(t)) invalid.push(t);
    else if (!symbols.includes(t)) symbols.push(t);
  }
  return { symbols, invalid };
}

const CRON_FIELD_LIMITS: [number, number][] = [[0, 59], [0, 23], [1, 31], [1, 12], [0, 6]];

/** Validate a five-field cron expression (numbers, *, ranges, lists and steps). */
export function validateCron(expr: string): string | null {
  const fields = expr.trim().split(/\s+/);
  if (fields.length !== 5) return "use five fields: minute hour day month weekday";
  for (let i = 0; i < 5; i++) {
    const [lo, hi] = CRON_FIELD_LIMITS[i];
    for (const part of fields[i].split(",")) {
      const [range, step] = part.split("/");
      if (step !== undefined && !/^\d+$/.test(step)) return `invalid step in field ${i + 1}`;
      if (range === "*") continue;
      const bounds = range.split("-").map(Number);
      if (bounds.some((b) => !Number.isInteger(b) || b < lo || b > hi) || bounds.length > 2) return `field ${i + 1} must be between ${lo} and ${hi}`;
      if (bounds.length === 2 && bounds[0] > bounds[1]) return `range in field ${i + 1} is reversed`;
    }
  }
  return null;
}

export const CRON_PRESETS: Record<string, string> = {
  "Weekdays at 07:00": "0 7 * * 1-5",
  "Every Monday at 08:00": "0 8 * * 1",
  "First of the month at 06:00": "0 6 1 * *",
};

/** RSI band label used to colour watchlist rows. */
export function rsiZone(rsi: number | undefined): "overbought" | "oversold" | "neutral" | "unknown" {
  if (rsi === undefined || !Number.isFinite(rsi)) return "unknown";
  if (rsi >= 70) return "overbought";
  if (rsi <= 30) return "oversold";
  return "neutral";
}

/** Relative time such as "5 min ago" for notification lists. */
export function timeAgo(iso: string, now: Date = new Date()): string {
  const seconds = Math.max(0, Math.round((now.getTime() - new Date(iso).getTime()) / 1000));
  if (seconds < 60) return "just now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return `${Math.round(hours / 24)} d ago`;
}
