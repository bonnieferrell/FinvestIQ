import { useEffect, useMemo, useState, type FormEvent } from "react";
import { runOperation } from "../api/client";
import type { OperationSpec } from "../api/types";
import { buildPayload, curlSnippet, humanise, missingRequired } from "../lib/values";
import { ErrorMessage, Section } from "./ui";
import ResultView from "./ResultView";

interface Props {
  spec: OperationSpec;
  initial?: Record<string, string>;
}

/** A form generated from an operation's parameter list, with the result rendered below it. */
export default function OperationForm({ spec, initial }: Props) {
  const [fields, setFields] = useState<Record<string, string>>(initial ?? {});
  const [result, setResult] = useState<unknown>(undefined);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState<number | null>(null);
  const [showCurl, setShowCurl] = useState(false);

  useEffect(() => {
    setFields(initial ?? {});
    setResult(undefined);
    setError(null);
    setElapsed(null);
  }, [spec.name, initial]);

  const payloadPreview = useMemo(() => {
    try {
      return buildPayload(fields);
    } catch {
      return null;
    }
  }, [fields]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    const missing = missingRequired(spec.required, fields);
    if (missing.length) {
      setError({ message: `Fill in: ${missing.map(humanise).join(", ")}` });
      return;
    }
    let payload;
    try {
      payload = buildPayload(fields);
    } catch (err) {
      setError({ message: (err as Error).message });
      return;
    }
    setBusy(true);
    try {
      const res = await runOperation(spec.name, payload);
      setResult(res.result);
      setElapsed(res.duration_ms);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  const params = [...spec.required.map((p) => ({ p, required: true })), ...spec.optional.map((p) => ({ p, required: false }))];

  return (
    <div className="space-y-4">
      <Section title={spec.name} actions={<span className="text-xs text-ink-400">{spec.permission}{spec.heavy ? " · heavy" : ""}</span>}>
        <p className="mb-3 text-sm text-ink-600">{spec.description}</p>
        <form onSubmit={submit} className="space-y-3">
          {params.length === 0 && <p className="text-sm text-ink-400">This operation takes no parameters.</p>}
          <div className="grid gap-3 md:grid-cols-2">
            {params.map(({ p, required }) => (
              <label key={p} className="block">
                <span className="label">{humanise(p)}{required ? " *" : ""}</span>
                <input className="input font-mono" value={fields[p] ?? ""} placeholder={required ? "required" : "optional"}
                  onChange={(e) => setFields({ ...fields, [p]: e.target.value })} />
              </label>
            ))}
          </div>
          <p className="text-xs text-ink-400">
            Numbers, percentages (5%), comma-separated lists (1, 2, 3) and JSON objects or arrays are accepted.
          </p>
          <ErrorMessage error={error} />
          <div className="flex items-center gap-2">
            <button className="btn" disabled={busy}>{busy ? "Running…" : "Run"}</button>
            <button type="button" className="btn-ghost" onClick={() => setShowCurl(!showCurl)}>{showCurl ? "Hide" : "Show"} API call</button>
            {elapsed !== null && <span className="text-xs text-ink-400">{elapsed.toFixed(1)} ms</span>}
          </div>
          {showCurl && payloadPreview && (
            <pre className="overflow-x-auto rounded bg-ink-900 p-3 text-xs text-ink-50">{curlSnippet(spec.name, payloadPreview)}</pre>
          )}
        </form>
      </Section>
      {result !== undefined && (
        <Section title="Result">
          <ResultView value={result} />
        </Section>
      )}
    </div>
  );
}
