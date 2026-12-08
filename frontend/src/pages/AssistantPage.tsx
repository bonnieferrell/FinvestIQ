import { useEffect, useRef, useState, type FormEvent } from "react";
import { post } from "../api/client";
import { ErrorMessage, Section } from "../components/ui";
import type { AssistantAnswer } from "../api/types";

interface Turn {
  question: string;
  answer?: AssistantAnswer;
  error?: unknown;
}

const STARTERS = [
  "How volatile has NVDA been over the last 3 months?",
  "Compare AAPL and MSFT",
  "What is the RSI of TSLA?",
  "Explain the Sharpe ratio",
];

interface Summary {
  headline: string;
  key_points: string[];
  metrics: Record<string, number>;
  sentiment: { label: string; score: number };
  forward_looking: string[];
  risks: string[];
}

export default function AssistantPage() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [doc, setDoc] = useState("");
  const [summary, setSummary] = useState<Summary | null>(null);
  const [summaryError, setSummaryError] = useState<unknown>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => endRef.current?.scrollIntoView?.({ behavior: "smooth" }), [turns]);

  async function ask(text: string) {
    const q = text.trim();
    if (!q || busy) return;
    setBusy(true);
    setQuestion("");
    setTurns((t) => [...t, { question: q }]);
    try {
      const answer = await post<AssistantAnswer>("/ai/query", { question: q });
      setTurns((t) => t.map((turn, i) => (i === t.length - 1 ? { ...turn, answer } : turn)));
    } catch (error) {
      setTurns((t) => t.map((turn, i) => (i === t.length - 1 ? { ...turn, error } : turn)));
    } finally {
      setBusy(false);
    }
  }

  async function summarize(e: FormEvent) {
    e.preventDefault();
    setSummaryError(null);
    try {
      setSummary(await post<Summary>("/ai/summarize", { text: doc }));
    } catch (err) {
      setSummaryError(err);
    }
  }

  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">AI research assistant</h1>
      <p className="text-sm text-ink-400">Answers are computed from platform data and models. They are research aids, not investment advice.</p>
      <Section title="Ask a question">
        <div className="mb-3 max-h-[420px] space-y-3 overflow-y-auto" aria-live="polite">
          {turns.length === 0 && (
            <div className="flex flex-wrap gap-2">
              {STARTERS.map((s) => <button key={s} className="rounded-full border border-ink-100 px-3 py-1 text-xs hover:bg-ink-50" onClick={() => ask(s)}>{s}</button>)}
            </div>
          )}
          {turns.map((t, i) => (
            <div key={i} className="space-y-1">
              <div className="ml-auto w-fit max-w-[80%] rounded-lg bg-brand-600 px-3 py-2 text-sm text-white">{t.question}</div>
              {t.answer && (
                <div className="w-fit max-w-[85%] rounded-lg bg-ink-50 px-3 py-2 text-sm text-ink-800">
                  <p>{t.answer.answer}</p>
                  <p className="mt-1 text-xs text-ink-400">intent: {t.answer.query.intent} · confidence {Math.round(t.answer.query.confidence * 100)}%</p>
                  {t.answer.follow_ups.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1">
                      {t.answer.follow_ups.map((f) => <button key={f} className="rounded-full border border-ink-100 bg-white px-2 py-0.5 text-xs" onClick={() => ask(f)}>{f}</button>)}
                    </div>
                  )}
                </div>
              )}
              {!!t.error && <ErrorMessage error={t.error} />}
            </div>
          ))}
          <div ref={endRef} />
        </div>
        <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); void ask(question); }}>
          <input className="input" placeholder="Ask about a stock, a metric or a concept" value={question} onChange={(e) => setQuestion(e.target.value)} />
          <button className="btn" disabled={busy || !question.trim()}>Ask</button>
        </form>
      </Section>
      <Section title="Summarize a filing or report">
        <form onSubmit={summarize} className="space-y-2">
          <textarea className="input h-40" placeholder="Paste an earnings release, MD&A section or research note" value={doc} onChange={(e) => setDoc(e.target.value)} />
          <button className="btn" disabled={doc.trim().length < 40}>Summarize</button>
        </form>
        <div className="mt-3"><ErrorMessage error={summaryError} /></div>
        {summary && (
          <div className="mt-3 space-y-2 text-sm text-ink-700">
            <p className="font-medium">{summary.headline}</p>
            <p className="text-xs text-ink-400">Sentiment: {summary.sentiment.label} ({summary.sentiment.score.toFixed(2)})</p>
            <ul className="list-disc pl-5">{summary.key_points.map((k) => <li key={k}>{k}</li>)}</ul>
            {summary.risks.length > 0 && (
              <div><div className="label">Risks flagged</div><ul className="list-disc pl-5">{summary.risks.map((r) => <li key={r}>{r}</li>)}</ul></div>
            )}
          </div>
        )}
      </Section>
    </>
  );
}
