import { useEffect, useState, type FormEvent } from "react";
import { api, post } from "../api/client";
import { ErrorMessage, Section } from "../components/ui";
import { useAuth } from "../hooks/useAuth";
import { passwordAcceptable, passwordChecks, passwordStrength } from "../lib/password";

const STRENGTH = ["Too short", "Weak", "Fair", "Good", "Strong"];
const STRENGTH_COLOUR = ["bg-ink-100", "bg-red-400", "bg-amber-400", "bg-lime-500", "bg-green-600"];

interface Preferences {
  benchmark: string;
  currency: string;
  risk_profile: string;
}

const DEFAULT_PREFS: Preferences = { benchmark: "SPY", currency: "USD", risk_profile: "balanced" };

function ProfileSection() {
  const { user, refresh } = useAuth();
  const [fullName, setFullName] = useState(user?.full_name ?? "");
  const [title, setTitle] = useState(user?.title ?? "");
  const [prefs, setPrefs] = useState<Preferences>({ ...DEFAULT_PREFS, ...(user?.preferences as Partial<Preferences> | undefined) });
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    setFullName(user?.full_name ?? "");
    setTitle(user?.title ?? "");
  }, [user]);

  async function save(e: FormEvent) {
    e.preventDefault();
    setStatus(null);
    setError(null);
    try {
      await api("/users/me", { method: "PATCH", body: JSON.stringify({ full_name: fullName, title, preferences: prefs }) });
      await refresh();
      setStatus("Saved.");
    } catch (err) {
      setError(err);
    }
  }

  return (
    <Section title="Profile">
      <form onSubmit={save} className="grid gap-3 md:grid-cols-2">
        <label><span className="label">E-mail</span><input className="input bg-ink-50" value={user?.email ?? ""} disabled /></label>
        <label><span className="label">Role</span><input className="input bg-ink-50" value={user?.role.replace(/_/g, " ") ?? ""} disabled /></label>
        <label><span className="label">Full name</span>
          <input className="input" value={fullName} onChange={(e) => setFullName(e.target.value)} required maxLength={120} /></label>
        <label><span className="label">Job title</span>
          <input className="input" value={title} onChange={(e) => setTitle(e.target.value)} maxLength={120} /></label>
        <label><span className="label">Default benchmark</span>
          <input className="input uppercase" value={prefs.benchmark} onChange={(e) => setPrefs({ ...prefs, benchmark: e.target.value.toUpperCase() })} /></label>
        <label><span className="label">Reporting currency</span>
          <select className="input" value={prefs.currency} onChange={(e) => setPrefs({ ...prefs, currency: e.target.value })}>
            {["USD", "EUR", "GBP", "KES", "JPY", "CHF", "ZAR"].map((c) => <option key={c}>{c}</option>)}
          </select></label>
        <label><span className="label">Risk profile</span>
          <select className="input" value={prefs.risk_profile} onChange={(e) => setPrefs({ ...prefs, risk_profile: e.target.value })}>
            {["conservative", "moderate", "balanced", "growth", "aggressive"].map((r) => <option key={r}>{r}</option>)}
          </select></label>
        <div className="md:col-span-2 flex items-center gap-3">
          <button className="btn">Save profile</button>
          {status && <span className="text-sm text-gain">{status}</span>}
        </div>
        <div className="md:col-span-2"><ErrorMessage error={error} /></div>
      </form>
    </Section>
  );
}

function PasswordSection() {
  const { user } = useAuth();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const inputs = [user?.email ?? "", user?.full_name ?? ""];
  const checks = passwordChecks(next, inputs);
  const strength = passwordStrength(next);
  const ready = current.length > 0 && passwordAcceptable(next, inputs) && next === confirm && next !== current;

  async function submit(e: FormEvent) {
    e.preventDefault();
    setStatus(null);
    setError(null);
    try {
      await post("/auth/change-password", { current_password: current, new_password: next });
      setCurrent("");
      setNext("");
      setConfirm("");
      setStatus("Password changed.");
    } catch (err) {
      setError(err);
    }
  }

  return (
    <Section title="Change password">
      <form onSubmit={submit} className="grid gap-4 md:grid-cols-2" aria-label="Change password">
        <div className="space-y-3">
          <label className="block"><span className="label">Current password</span>
            <input className="input" type="password" autoComplete="current-password" value={current} onChange={(e) => setCurrent(e.target.value)} /></label>
          <label className="block"><span className="label">New password</span>
            <input className="input" type="password" autoComplete="new-password" value={next} onChange={(e) => setNext(e.target.value)} /></label>
          <div aria-label="Password strength" className="flex items-center gap-2">
            <div className="flex flex-1 gap-1">
              {[1, 2, 3, 4].map((i) => <div key={i} className={`h-1.5 flex-1 rounded ${i <= strength ? STRENGTH_COLOUR[strength] : "bg-ink-100"}`} />)}
            </div>
            <span className="w-16 text-right text-xs text-ink-400">{next ? STRENGTH[strength] : ""}</span>
          </div>
          <label className="block"><span className="label">Confirm new password</span>
            <input className="input" type="password" autoComplete="new-password" value={confirm} onChange={(e) => setConfirm(e.target.value)} /></label>
          {confirm && confirm !== next && <p className="text-xs text-loss">The passwords do not match.</p>}
          {next && next === current && <p className="text-xs text-loss">Choose a password different from the current one.</p>}
          <div className="flex items-center gap-3">
            <button className="btn" disabled={!ready}>Change password</button>
            {status && <span className="text-sm text-gain">{status}</span>}
          </div>
          <ErrorMessage error={error} />
        </div>
        <ul className="space-y-1 text-sm" aria-label="Password requirements">
          {checks.map((c) => (
            <li key={c.label} className={c.ok ? "text-gain" : "text-ink-400"}>{c.ok ? "✓" : "○"} {c.label}</li>
          ))}
        </ul>
      </form>
    </Section>
  );
}

export default function SettingsPage() {
  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Settings</h1>
      <ProfileSection />
      <PasswordSection />
    </>
  );
}
