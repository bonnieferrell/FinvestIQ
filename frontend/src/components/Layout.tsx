import { NavLink, Outlet } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";

const NAV = [
  { to: "/", label: "Markets" },
  { to: "/portfolios", label: "Portfolios" },
  { to: "/valuation", label: "Valuation" },
  { to: "/quant", label: "Quant Lab" },
  { to: "/optimizer", label: "Optimizer" },
  { to: "/planning", label: "Planning" },
  { to: "/business", label: "Business" },
  { to: "/workspace", label: "Workspace" },
  { to: "/explorer", label: "Explorer" },
  { to: "/assistant", label: "AI Assistant" },
  { to: "/admin", label: "Admin" },
];

export default function Layout() {
  const { user, logout } = useAuth();
  return (
    <div className="flex min-h-screen">
      <aside className="w-56 shrink-0 border-r border-ink-100 bg-white">
        <div className="px-5 py-5 text-lg font-bold text-ink-900">Finvest<span className="text-brand-600">IQ</span></div>
        <nav className="flex flex-col gap-1 px-3">
          {NAV.filter((n) => n.to !== "/admin" || user?.role === "org_admin" || user?.role === "super_admin").map((n) => (
            <NavLink key={n.to} to={n.to} end={n.to === "/"}
              className={({ isActive }) => `rounded-md px-3 py-2 text-sm ${isActive ? "bg-brand-500/10 font-medium text-brand-700" : "text-ink-600 hover:bg-ink-50"}`}>
              {n.label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="flex flex-1 flex-col">
        <header className="flex items-center justify-end gap-3 border-b border-ink-100 bg-white px-6 py-3 text-sm">
          <NavLink to="/settings" className="text-ink-600 hover:text-ink-900">{user?.full_name}</NavLink>
          <span className="rounded bg-ink-100 px-2 py-0.5 text-xs text-ink-600">{user?.role.replace("_", " ")}</span>
          <button className="btn-ghost" onClick={logout}>Sign out</button>
        </header>
        <main className="flex-1 space-y-4 p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
