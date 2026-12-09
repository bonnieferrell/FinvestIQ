import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, post, runOperation } from "../api/client";
import type { AdminDashboard, AuditEvent, HealthCheck, Holding, MarketOverview, Member, OperationSpec, Portfolio, PortfolioDashboard,
  PriceHistory,
  StressResult } from "../api/types";

export const keys = {
  overview: ["market", "overview"] as const,
  history: (symbol: string) => ["market", "history", symbol] as const,
  portfolios: ["portfolios"] as const,
  portfolio: (id: string) => ["portfolios", id] as const,
  dashboard: (id: string) => ["portfolios", id, "dashboard"] as const,
  risk: (id: string) => ["portfolios", id, "risk"] as const,
  stress: (id: string) => ["portfolios", id, "stress"] as const,
  health: (id: string) => ["portfolios", id, "health"] as const,
};

interface Wrapped<T> {
  result: T;
}

export const useMarketOverview = () => useQuery({ queryKey: keys.overview, queryFn: () => api<MarketOverview>("/market/overview") });

export const usePriceHistory = (symbol: string) =>
  useQuery({ queryKey: keys.history(symbol), queryFn: () => api<PriceHistory>(`/market/history/${encodeURIComponent(symbol)}`), enabled: !!symbol });

export const usePortfolios = () => useQuery({ queryKey: keys.portfolios, queryFn: () => api<Portfolio[]>("/portfolios") });

export const usePortfolio = (id: string) => useQuery({ queryKey: keys.portfolio(id), queryFn: () => api<Portfolio>(`/portfolios/${id}`) });

export const usePortfolioDashboard = (id: string) =>
  useQuery({ queryKey: keys.dashboard(id), queryFn: async () => (await api<Wrapped<PortfolioDashboard>>(`/portfolios/${id}/dashboard`)).result });

export const usePortfolioRisk = (id: string) =>
  useQuery({ queryKey: keys.risk(id), queryFn: async () => (await api<Wrapped<{ report: Record<string, unknown> }>>(`/portfolios/${id}/risk`)).result });

export const usePortfolioStress = (id: string) =>
  useQuery({ queryKey: keys.stress(id), queryFn: async () => (await api<Wrapped<StressResult[]>>(`/portfolios/${id}/stress`)).result });

export const usePortfolioHealth = (id: string) =>
  useQuery({ queryKey: keys.health(id), queryFn: async () => (await api<Wrapped<HealthCheck>>(`/portfolios/${id}/health`)).result });

export function useCreatePortfolio() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: { name: string; description?: string; cash?: number; benchmark?: string; holdings: Omit<Holding, "id">[] }) =>
      post<Portfolio>("/portfolios", body),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.portfolios }),
  });
}

export function useDeletePortfolio() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api<void>(`/portfolios/${id}`, { method: "DELETE" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: keys.portfolios }),
  });
}

export function useReplaceHoldings(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (holdings: Omit<Holding, "id">[]) => api<Portfolio>(`/portfolios/${id}/holdings`, { method: "PUT", body: JSON.stringify(holdings) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["portfolios", id] }),
  });
}

export function useOperation<T>(name: string) {
  return useMutation({ mutationFn: async (payload: Record<string, unknown>) => (await runOperation<T>(name, payload)).result });
}

export const useAdminDashboard = () => useQuery({ queryKey: ["admin", "dashboard"], queryFn: () => api<AdminDashboard>("/admin/dashboard") });
export const useAuditLogs = () => useQuery({ queryKey: ["admin", "audit"], queryFn: () => api<AuditEvent[]>("/admin/audit-logs") });
export const useMembers = () => useQuery({ queryKey: ["org", "members"], queryFn: () => api<Member[]>("/organizations/me/members") });

export function useChangeRole() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ userId, role }: { userId: string; role: string }) =>
      api<Member>(`/organizations/me/members/${userId}/role`, { method: "PUT", body: JSON.stringify({ role }) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["org", "members"] }),
  });
}

export const useOperationCatalogue = () =>
  useQuery({ queryKey: ["operations"], queryFn: () => api<OperationSpec[]>("/operations"), staleTime: 10 * 60_000 });
