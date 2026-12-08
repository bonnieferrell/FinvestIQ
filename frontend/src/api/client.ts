export interface Tokens {
  access_token: string;
  refresh_token: string;
  expires_in: number;
}

export interface ApiError {
  code: string;
  message: string;
  details?: Record<string, unknown>;
  status: number;
}

const BASE = (import.meta.env.VITE_API_URL as string | undefined) ?? "/api/v1";
const STORAGE_KEY = "finvestiq.tokens";

export const tokenStore = {
  get(): Tokens | null {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      return raw ? (JSON.parse(raw) as Tokens) : null;
    } catch {
      return null;
    }
  },
  set(tokens: Tokens | null) {
    try {
      if (tokens) sessionStorage.setItem(STORAGE_KEY, JSON.stringify(tokens));
      else sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      /* storage unavailable: keep tokens in memory only */
    }
  },
};

async function refreshTokens(): Promise<boolean> {
  const tokens = tokenStore.get();
  if (!tokens) return false;
  const res = await fetch(`${BASE}/auth/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: tokens.refresh_token }),
  });
  if (!res.ok) {
    tokenStore.set(null);
    return false;
  }
  tokenStore.set((await res.json()) as Tokens);
  return true;
}

export async function api<T>(path: string, init: RequestInit = {}, retry = true): Promise<T> {
  const tokens = tokenStore.get();
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  if (tokens) headers.set("Authorization", `Bearer ${tokens.access_token}`);
  const res = await fetch(`${BASE}${path}`, { ...init, headers });
  if (res.status === 401 && retry && (await refreshTokens())) return api<T>(path, init, false);
  if (!res.ok) {
    let body: Partial<ApiError> = {};
    try {
      body = await res.json();
    } catch {
      /* non-JSON error */
    }
    throw { code: body.code ?? "http_error", message: body.message ?? res.statusText, details: body.details, status: res.status } as ApiError;
  }
  if (res.status === 204) return undefined as T;
  const type = res.headers.get("content-type") ?? "";
  return (type.includes("application/json") ? res.json() : res.text()) as Promise<T>;
}

export const post = <T,>(path: string, body: unknown) => api<T>(path, { method: "POST", body: JSON.stringify(body) });

export interface OperationResult<T = unknown> {
  operation: string;
  result: T;
  cached: boolean;
  duration_ms: number;
}

export const runOperation = <T,>(name: string, payload: Record<string, unknown>) =>
  post<OperationResult<T>>(`/operations/${name}`, { payload });
