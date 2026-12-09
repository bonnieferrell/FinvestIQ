export interface Holding {
  id?: string;
  symbol: string;
  quantity: number;
  price: number;
  cost_basis: number | null;
  asset_class: string;
  sector: string;
  country: string;
  currency: string;
}

export interface Portfolio {
  id: string;
  name: string;
  description: string;
  base_currency: string;
  cash: number;
  benchmark: string;
  holdings: Holding[];
  created_at: string;
  updated_at: string;
}

export interface MarketTile {
  symbol: string;
  price: number;
  change_1d: number;
  change_1m: number;
  change_ytd: number;
  volatility_30d: number;
  sparkline: number[];
}

export interface VolatilityRow {
  symbol: string;
  current_vol: number;
  long_run_vol: number;
  ratio: number;
  regime: string;
  vol_percentile: number;
}

export interface MarketOverview {
  tiles: MarketTile[];
  volatility: VolatilityRow[];
  average_vol_ratio: number;
  risk_mood: string;
  commentary: string;
}

export interface PriceHistory {
  symbol: string;
  dates: string[];
  open: number[];
  high: number[];
  low: number[];
  close: number[];
  volume: number[];
}

export interface PerformanceMetrics {
  annual_return: number;
  cumulative_return: number;
  annual_volatility: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  max_drawdown: number;
  beta: number;
  tracking_error: number;
  information_ratio: number;
  [key: string]: number;
}

export interface PortfolioDashboard {
  summary: {
    name: string;
    holdings: number;
    invested_value: number;
    cash: number;
    total_value: number;
    unrealized_pnl: number;
    weights: Record<string, number>;
  };
  allocation: { by_symbol: Record<string, number>; by_sector: Record<string, number>; by_asset_class: Record<string, number> };
  performance: PerformanceMetrics;
  equity_curve: { dates: string[]; values: number[] };
  benchmark_curve: number[];
  risk: {
    headline: { nav: number; volatility: number; var_99: number; es_99: number; max_drawdown: number; risk_score: number; risk_rating: string };
    risk_contributions: { symbol: string; share: number }[];
    stress: { scenario: string; return: number }[];
    breaches: { type: string; name: string; weight: number; limit: number }[];
  };
}

export interface VaRResult {
  method: string;
  confidence: number;
  horizon_days: number;
  var: number;
  expected_shortfall: number;
  var_amount: number | null;
  es_amount: number | null;
}

export interface StressResult {
  scenario: string;
  description: string;
  pnl: number;
  return: number;
  post_stress_value: number;
}

export interface HealthCheck {
  score: number;
  components: Record<string, number>;
  volatility: number;
  target_volatility: number;
  tips: string[];
}

export interface OptimizationResult {
  method: string;
  weights: Record<string, number>;
  expected_return: number;
  volatility: number;
  sharpe_ratio: number;
  risk_contributions: Record<string, number>;
}

export interface FrontierPoint {
  expected_return: number;
  volatility: number;
  sharpe_ratio: number;
  weights: Record<string, number>;
}

export interface MethodComparison {
  method: string;
  expected_return: number;
  volatility: number;
  sharpe_ratio: number;
  max_weight: number;
  effective_n: number;
  weights: Record<string, number>;
}

export interface AssistantAnswer {
  query: { text: string; intent: string; symbols: string[]; confidence: number };
  answer: string;
  data: unknown;
  follow_ups: string[];
}

export interface AuditEvent {
  event_id: string;
  timestamp: string;
  actor_id: string | null;
  action: string;
  resource_type: string;
  outcome: string;
  ip_address: string | null;
}

export interface AdminDashboard {
  users: { total: number; active: number; by_role: Record<string, number> };
  portfolios: number;
  platform: { status: string; version: string; operations: number; uptime_seconds: number; cache_entries: number; audit_events: number; audit_chain_valid: boolean };
  metrics: { calls: Record<string, number> };
}

export interface Member {
  id: string;
  email: string;
  full_name: string;
  role: string;
  is_active: boolean;
  title: string;
}

export interface OperationSpec {
  name: string;
  category: string;
  permission: string;
  description: string;
  required: string[];
  optional: string[];
  heavy: boolean;
  cacheable?: boolean;
}

export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

export interface Watchlist { id: string; name: string; symbols: string[]; created_at: string }
export interface WatchlistRow {
  symbol: string;
  price?: number;
  change_1d?: number;
  change_1m?: number;
  rsi_14?: number;
  trend?: string;
  volatility_30d?: number;
  signals?: string[];
  error?: string;
}
export interface AlertRuleRecord {
  id: string;
  symbol: string;
  metric: string;
  operator: string;
  threshold: number;
  reference_metric: string | null;
  active: boolean;
  note: string;
  last_triggered: string | null;
}
export interface NotificationItem {
  id: string;
  title: string;
  message: string;
  category: string;
  priority: string;
  read: boolean;
  created_at: string;
}
export interface ReportSchedule { id: string; report_type: string; cron: string; format: string; active: boolean; next_run?: string | null }
