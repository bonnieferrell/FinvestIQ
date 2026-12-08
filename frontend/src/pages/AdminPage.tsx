import { DataTable, ErrorMessage, Section, Spinner, StatTile } from "../components/ui";
import { useAdminDashboard, useAuditLogs, useChangeRole, useMembers } from "../hooks/queries";
import { useAuth } from "../hooks/useAuth";
import { formatNumber } from "../lib/format";
import type { AuditEvent, Member } from "../api/types";

export const ROLES = ["viewer", "analyst", "portfolio_manager", "risk_manager", "org_admin"];

export function formatUptime(seconds: number): string {
  const d = Math.floor(seconds / 86400);
  const h = Math.floor((seconds % 86400) / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return d ? `${d}d ${h}h` : h ? `${h}h ${m}m` : `${m}m`;
}

export default function AdminPage() {
  const { user } = useAuth();
  const dashboard = useAdminDashboard();
  const members = useMembers();
  const audit = useAuditLogs();
  const changeRole = useChangeRole();

  if (dashboard.isLoading) return <Spinner label="Loading admin console" />;
  if (dashboard.error) return <ErrorMessage error={dashboard.error} />;
  const d = dashboard.data!;
  const topOps = Object.entries(d.metrics.calls).sort((a, b) => b[1] - a[1]).slice(0, 8);

  return (
    <>
      <h1 className="text-xl font-semibold text-ink-900">Administration</h1>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <StatTile label="Users" value={String(d.users.total)} hint={`${d.users.active} active`} />
        <StatTile label="Portfolios" value={String(d.portfolios)} />
        <StatTile label="Operations" value={String(d.platform.operations)} hint={`v${d.platform.version}`} />
        <StatTile label="Uptime" value={formatUptime(d.platform.uptime_seconds)} />
        <StatTile label="Audit chain" value={d.platform.audit_chain_valid ? "Valid" : "BROKEN"} hint={`${d.platform.audit_events} events`} />
      </div>
      <Section title="Members">
        <ErrorMessage error={changeRole.error} />
        <DataTable<Member & Record<string, unknown>>
          rows={(members.data ?? []) as (Member & Record<string, unknown>)[]}
          columns={[
            { key: "full_name", label: "Name" },
            { key: "email", label: "Email" },
            { key: "role", label: "Role", render: (m) => m.id === user?.id ? m.role : (
              <select aria-label={`Role for ${m.email}`} className="input w-44" value={m.role}
                onChange={(e) => changeRole.mutate({ userId: m.id, role: e.target.value })}>
                {ROLES.map((r) => <option key={r} value={r}>{r.replace("_", " ")}</option>)}
              </select>) },
            { key: "is_active", label: "Status", render: (m) => (m.is_active ? "active" : "disabled") },
          ]}
        />
      </Section>
      <div className="grid gap-4 lg:grid-cols-2">
        <Section title="Most used operations">
          <ul className="space-y-1 text-sm">
            {topOps.map(([op, n]) => <li key={op} className="flex justify-between"><span className="font-mono">{op}</span><span className="num">{formatNumber(n, 0)}</span></li>)}
          </ul>
        </Section>
        <Section title="Recent audit events">
          <DataTable<AuditEvent & Record<string, unknown>>
            rows={(audit.data ?? []).slice(0, 15) as (AuditEvent & Record<string, unknown>)[]}
            columns={[
              { key: "timestamp", label: "Time", render: (e) => new Date(e.timestamp).toLocaleTimeString() },
              { key: "action", label: "Action", render: (e) => <span className="font-mono text-xs">{e.action}</span> },
              { key: "outcome", label: "Outcome", render: (e) => <span className={e.outcome === "success" ? "text-gain" : "text-loss"}>{e.outcome}</span> },
            ]}
          />
        </Section>
      </div>
    </>
  );
}
