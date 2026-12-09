import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { Spinner } from "./components/ui";
import { useAuth } from "./hooks/useAuth";
import AdminPage from "./pages/AdminPage";
import AssistantPage from "./pages/AssistantPage";
import BusinessPage from "./pages/BusinessPage";
import ExplorerPage from "./pages/ExplorerPage";
import LoginPage from "./pages/LoginPage";
import MarketsPage from "./pages/MarketsPage";
import OptimizerPage from "./pages/OptimizerPage";
import PlanningPage from "./pages/PlanningPage";
import PortfolioPage from "./pages/PortfolioPage";
import PortfoliosPage from "./pages/PortfoliosPage";
import QuantPage from "./pages/QuantPage";
import SettingsPage from "./pages/SettingsPage";
import ValuationPage from "./pages/ValuationPage";
import WorkspacePage from "./pages/WorkspacePage";

export default function App() {
  const { user, loading } = useAuth();
  if (loading) return <Spinner label="Starting FinvestIQ" />;
  if (!user) {
    return (
      <Routes>
        <Route path="*" element={<LoginPage />} />
      </Routes>
    );
  }
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<MarketsPage />} />
        <Route path="portfolios" element={<PortfoliosPage />} />
        <Route path="portfolios/:id" element={<PortfolioPage />} />
        <Route path="valuation" element={<ValuationPage />} />
        <Route path="quant" element={<QuantPage />} />
        <Route path="optimizer" element={<OptimizerPage />} />
        <Route path="planning" element={<PlanningPage />} />
        <Route path="business" element={<BusinessPage />} />
        <Route path="workspace" element={<WorkspacePage />} />
        <Route path="explorer" element={<ExplorerPage />} />
        <Route path="assistant" element={<AssistantPage />} />
        <Route path="admin" element={<AdminPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
