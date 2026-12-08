import { useState, type FormEvent } from "react";
import { ErrorMessage } from "../components/ui";
import { useAuth } from "../hooks/useAuth";

export default function LoginPage() {
  const { login, register } = useAuth();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [organization, setOrganization] = useState("");
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (mode === "login") await login(email, password);
      else await register(email, fullName, password, organization);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center p-6">
      <form onSubmit={submit} className="card w-full max-w-sm space-y-4" aria-label={mode === "login" ? "Sign in" : "Create account"}>
        <div>
          <h1 className="text-xl font-bold text-ink-900">Finvest<span className="text-brand-600">IQ</span></h1>
          <p className="text-sm text-ink-400">{mode === "login" ? "Sign in to your workspace" : "Create your analyst workspace"}</p>
        </div>
        {mode === "register" && (
          <>
            <label className="block">
              <span className="label">Full name</span>
              <input className="input" value={fullName} onChange={(e) => setFullName(e.target.value)} required minLength={2} />
            </label>
            <label className="block">
              <span className="label">Organization (optional)</span>
              <input className="input" value={organization} onChange={(e) => setOrganization(e.target.value)} />
            </label>
          </>
        )}
        <label className="block">
          <span className="label">Email</span>
          <input className="input" type="email" value={email} onChange={(e) => setEmail(e.target.value)} required autoComplete="email" />
        </label>
        <label className="block">
          <span className="label">Password</span>
          <input className="input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required
            autoComplete={mode === "login" ? "current-password" : "new-password"} minLength={mode === "register" ? 12 : 1} />
        </label>
        {mode === "register" && (
          <p className="text-xs text-ink-400">At least 12 characters with upper and lower case letters, a digit and a symbol.</p>
        )}
        <ErrorMessage error={error} />
        <button className="btn w-full justify-center" disabled={busy}>{mode === "login" ? "Sign in" : "Create account"}</button>
        <button type="button" className="btn-ghost w-full justify-center" onClick={() => setMode(mode === "login" ? "register" : "login")}>
          {mode === "login" ? "New here? Create an account" : "Already registered? Sign in"}
        </button>
      </form>
    </div>
  );
}
