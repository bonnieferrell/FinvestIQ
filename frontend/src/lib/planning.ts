/** Pure helpers behind the planning and business pages (kept separate so they are unit-tested). */

export interface TransactionRow {
  date: string;
  description: string;
  amount: number;
}

function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        quoted = !quoted;
      }
    } else if (ch === "," && !quoted) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

/** Parse a CSV string into header-keyed rows; quoted fields may contain commas. */
export function parseCsv(text: string): Record<string, string>[] {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== "");
  if (lines.length < 2) return [];
  const header = splitCsvLine(lines[0]).map((h) => h.toLowerCase());
  return lines.slice(1).map((line) => {
    const cells = splitCsvLine(line);
    return Object.fromEntries(header.map((h, i) => [h, cells[i] ?? ""]));
  });
}

/** Parse a money amount such as "1,234.50", "(45.00)" or "-$12". */
export function parseAmount(raw: string): number {
  const text = raw.trim();
  const negative = /^\(.*\)$/.test(text) || text.startsWith("-");
  const digits = text.replace(/[^\d.]/g, "");
  if (digits === "" || Number.isNaN(Number(digits))) throw new Error(`not an amount: "${raw}"`);
  return negative ? -Number(digits) : Number(digits);
}

/**
 * Bank exports differ: some use one signed amount column, others separate debit and credit
 * columns. Both are accepted; debits become negative amounts.
 */
export function parseTransactionsCsv(text: string): TransactionRow[] {
  return parseCsv(text).map((row, i) => {
    const date = row.date ?? row["transaction date"] ?? row["posted date"];
    const description = row.description ?? row.details ?? row.narrative ?? row.memo ?? "";
    if (!date) throw new Error(`row ${i + 1}: missing date`);
    let amount: number;
    if (row.amount !== undefined && row.amount !== "") {
      amount = parseAmount(row.amount);
    } else {
      const debit = row.debit ? parseAmount(row.debit) : 0;
      const credit = row.credit ? parseAmount(row.credit) : 0;
      amount = credit - Math.abs(debit);
    }
    return { date, description, amount };
  });
}

/** Tax brackets typed one per line as "lower bound, rate" (rate as 0.22 or 22%). */
export function parseBrackets(text: string): [number, number][] {
  const rows = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#"))
    .map((line, i) => {
      const [lowRaw, rateRaw] = line.split(/[,;\t]+/).map((s) => s.trim());
      const low = Number((lowRaw ?? "").replace(/[_,\s]/g, ""));
      const rate = rateRaw?.endsWith("%") ? Number(rateRaw.slice(0, -1)) / 100 : Number(rateRaw);
      if (!Number.isFinite(low) || !Number.isFinite(rate)) throw new Error(`bracket ${i + 1}: expected "lower bound, rate"`);
      if (rate < 0 || rate >= 1) throw new Error(`bracket ${i + 1}: rate must be between 0 and 100%`);
      return [low, rate] as [number, number];
    })
    .sort((a, b) => a[0] - b[0]);
  if (rows.length === 0) throw new Error("enter at least one bracket");
  if (rows[0][0] !== 0) throw new Error("the first bracket must start at 0");
  return rows;
}

/** Band rows for a percentile fan chart from {ages, p10, p50, p90}. */
export function fanRows(fan: { ages: number[]; p10: number[]; p50: number[]; p90: number[] }) {
  return fan.ages.map((age, i) => ({ x: age, band: [fan.p10[i], fan.p90[i]] as [number, number], median: fan.p50[i] }));
}

/** Operating profit across volumes for a break-even chart. */
export function profitCurve(price: number, variableCost: number, fixedCosts: number, maxVolume: number, points = 25) {
  const step = maxVolume / (points - 1);
  return Array.from({ length: points }, (_, i) => {
    const volume = Math.round(i * step);
    const revenue = price * volume;
    const totalCost = fixedCosts + variableCost * volume;
    return { x: volume, revenue, totalCost, profit: revenue - totalCost };
  });
}

/** Evenly spaced exit values for a waterfall payoff chart. */
export function exitGrid(maxExit: number, steps = 8): number[] {
  return Array.from({ length: steps }, (_, i) => Math.round((maxExit * (i + 1)) / steps));
}

export interface InvoiceRow {
  invoice_id: string;
  counterparty: string;
  issue_date: string;
  due_date: string;
  amount: number;
  paid: number;
}

export function parseInvoicesCsv(text: string): InvoiceRow[] {
  return parseCsv(text).map((row, i) => {
    for (const key of ["invoice_id", "counterparty", "issue_date", "due_date", "amount"]) {
      if (!row[key]) throw new Error(`row ${i + 1}: missing ${key}`);
    }
    return {
      invoice_id: row.invoice_id, counterparty: row.counterparty, issue_date: row.issue_date, due_date: row.due_date,
      amount: parseAmount(row.amount), paid: row.paid ? parseAmount(row.paid) : 0,
    };
  });
}

/** Sum of a record's values. */
export const total = (values: Record<string, number>) => Object.values(values).reduce((s, v) => s + v, 0);
