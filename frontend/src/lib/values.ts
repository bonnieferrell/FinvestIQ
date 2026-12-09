import type { JsonValue } from "../api/types";

/**
 * Turn the text a user typed into a form field into a JSON value.
 *
 * Numbers, booleans and null are recognised; text that looks like JSON (an object or an
 * array) is parsed; comma-separated numbers become a number array; everything else stays
 * a string. Percent signs are converted to fractions ("5%" -> 0.05).
 */
export function parseFieldValue(raw: string): JsonValue | undefined {
  const text = raw.trim();
  if (text === "") return undefined;
  if (text === "true" || text === "false") return text === "true";
  if (text === "null") return null;
  if (/^[[{]/.test(text)) {
    try {
      return JSON.parse(text) as JsonValue;
    } catch {
      throw new Error(`invalid JSON: ${text.slice(0, 40)}`);
    }
  }
  const pct = /^(-?\d+(?:\.\d+)?)\s*%$/.exec(text);
  if (pct) return Number(pct[1]) / 100;
  const num = Number(text.replace(/_/g, ""));
  if (!Number.isNaN(num) && /^-?[\d_.]+(e-?\d+)?$/i.test(text)) return num;
  if (/^-?\d+(\.\d+)?(\s*,\s*-?\d+(\.\d+)?)+$/.test(text)) return text.split(",").map((t) => Number(t.trim()));
  return text;
}

/** Build an operation payload from field text, dropping empty fields. */
export function buildPayload(fields: Record<string, string>): Record<string, JsonValue> {
  const out: Record<string, JsonValue> = {};
  for (const [key, raw] of Object.entries(fields)) {
    const value = parseFieldValue(raw);
    if (value !== undefined) out[key] = value;
  }
  return out;
}

/** Fields that are required but empty. */
export function missingRequired(required: string[], fields: Record<string, string>): string[] {
  return required.filter((key) => !fields[key] || fields[key].trim() === "");
}

/** A shell command reproducing an operation call, for scripts and notebooks. */
export function curlSnippet(name: string, payload: Record<string, JsonValue>, base = "http://localhost:8000/api/v1"): string {
  const body = JSON.stringify({ payload });
  return `curl -X POST ${base}/operations/${name} \\\n  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \\\n  -d '${body.replace(/'/g, "'\\''")}'`;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** True for a non-empty array of plain objects sharing at least one key (renders as a table). */
export function isTable(value: unknown): value is Record<string, unknown>[] {
  return Array.isArray(value) && value.length > 0 && value.every(isRecord);
}

export function isNumberArray(value: unknown): value is number[] {
  return Array.isArray(value) && value.length > 1 && value.every((v) => typeof v === "number");
}

/** Union of keys across table rows, in first-seen order. */
export function tableColumns(rows: Record<string, unknown>[], limit = 12): string[] {
  const seen: string[] = [];
  for (const row of rows) {
    for (const key of Object.keys(row)) {
      if (!seen.includes(key)) seen.push(key);
    }
  }
  return seen.slice(0, limit);
}

/** Human label for snake_case keys. */
export function humanise(key: string): string {
  const spaced = key.replace(/_/g, " ").replace(/\s+/g, " ").trim();
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

const PERCENT_HINTS = ["rate", "return", "yield", "margin", "ratio_pct", "share", "probability", "volatility", "growth", "weight", "coverage"];

/** Format a scalar for display, using the key to decide between percent and plain numbers. */
export function formatScalar(key: string, value: unknown): string {
  if (value === null || value === undefined) return "n/a";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value !== "number") return String(value);
  if (!Number.isFinite(value)) return value > 0 ? "∞" : value < 0 ? "-∞" : "n/a";
  const lower = key.toLowerCase();
  if (PERCENT_HINTS.some((h) => lower.includes(h)) && Math.abs(value) <= 5) return `${(value * 100).toFixed(2)}%`;
  if (Number.isInteger(value)) return value.toLocaleString("en-US");
  const digits = Math.abs(value) >= 1000 ? 0 : Math.abs(value) >= 1 ? 2 : 4;
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
