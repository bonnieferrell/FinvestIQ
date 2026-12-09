"""Event bus, configuration, correlation regimes, economic calendar, entropy pooling, margin and basis.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import calendar
import dataclasses
import datetime as _dt
import math
import re
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import optimize as sopt
from scipy import stats as sstats

from .credit_rates import (
    swap_schedule,
)
from .foundations import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    PermissionDenied,
    ResultBase,
    as_array,
    as_matrix,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    parse_date,
    require,
    safe_divide,
    zscore,
)
from .risk import (
    historical_var,
)
from .simulation import (
    ols,
)
from .statistics import (
    anova_oneway,
    average_correlation,
    t_test_two_sample,
)
from .valuation import (
    black_scholes_price,
    bond_price,
)

# =============================================================================
# SECTION 173. DOMAIN EVENT BUS
# =============================================================================


@dataclass
class DomainEvent(ResultBase):
    name: str
    payload: dict[str, Any]
    event_id: str
    occurred_at: str
    actor_id: Optional[str] = None


class EventBus:
    """In-process publish/subscribe bus for platform events (e.g. ``portfolio.updated``).

    Subscribers may use ``*`` wildcards; handler failures are isolated and
    recorded so one bad subscriber cannot break publishing.
    """

    def __init__(self) -> None:
        self._subs: dict[str, list[Callable[[DomainEvent], None]]] = defaultdict(list)
        self.failures: list[dict[str, Any]] = []
        self.history: deque[DomainEvent] = deque(maxlen=1000)

    def subscribe(self, pattern: str, handler: Callable[[DomainEvent], None]) -> None:
        self._subs[pattern].append(handler)

    def unsubscribe(self, pattern: str, handler: Callable[[DomainEvent], None]) -> None:
        if handler in self._subs.get(pattern, []):
            self._subs[pattern].remove(handler)

    @staticmethod
    def _matches(pattern: str, name: str) -> bool:
        regex = "^" + re.escape(pattern).replace(r"\*", "[^.]*").replace(r"\.\*\*", r"(\..*)?") + "$"
        return re.match(regex, name) is not None

    def publish(self, name: str, payload: Optional[Mapping[str, Any]] = None, actor_id: Optional[str] = None) -> DomainEvent:
        event = DomainEvent(name, dict(payload or {}), str(uuid.uuid4()), _dt.datetime.now(_dt.timezone.utc).isoformat(), actor_id)
        self.history.append(event)
        for pattern, handlers in list(self._subs.items()):
            if self._matches(pattern, name):
                for h in list(handlers):
                    try:
                        h(event)
                    except Exception as exc:  # noqa: BLE001 - isolate subscribers
                        self.failures.append({"event": name, "handler": getattr(h, "__name__", str(h)), "error": str(exc)})
        return event


# =============================================================================
# SECTION 174. ENGINE CONFIGURATION AND FEATURE FLAGS
# =============================================================================


@dataclass
class EngineConfig(ResultBase):
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE
    trading_days: int = TRADING_DAYS_PER_YEAR
    default_confidence: float = DEFAULT_CONFIDENCE
    max_simulation_paths: int = 200_000
    cache_ttl_seconds: float = 300.0
    default_covariance_method: str = "ledoit_wolf"
    features: dict[str, bool] = field(default_factory=lambda: {
        "ai_assistant": True, "ml_forecasting": True, "crypto_analytics": True, "defi_analytics": False,
        "structured_products": True, "scheduled_reports": True})

    def validate(self) -> None:
        ensure_in_range(self.risk_free_rate, -0.05, 0.25, "risk_free_rate")
        require(self.trading_days in (252, 260, 365), "trading_days must be 252, 260 or 365")
        ensure_probability(self.default_confidence, "default_confidence")
        ensure_int(self.max_simulation_paths, "max_simulation_paths", minimum=1_000)
        require(self.default_covariance_method in {"sample", "ewma", "ledoit_wolf", "constant_correlation", "oas"},
                "unknown covariance method")

    def enabled(self, feature: str) -> bool:
        return bool(self.features.get(feature, False))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "EngineConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - names
        require(not unknown, "unknown configuration keys", keys=sorted(unknown))
        cfg = cls(**{k: v for k, v in data.items()})
        cfg.validate()
        return cfg


def require_feature(config: EngineConfig, feature: str) -> None:
    """Raise :class:`PermissionDenied` when a feature flag is off."""
    if not config.enabled(feature):
        raise PermissionDenied(f"feature '{feature}' is disabled on this deployment")


# =============================================================================
# SECTION 175. CORRELATION REGIMES
# =============================================================================


def rolling_average_correlation(returns: pd.DataFrame, window: int = 63) -> pd.Series:
    """Average pairwise correlation through time (a market fragility gauge)."""
    require(len(returns) > window and returns.shape[1] >= 2, "need more data or assets")
    values = {}
    for end in range(window, len(returns) + 1):
        c = returns.iloc[end - window:end].corr().to_numpy()
        values[returns.index[end - 1]] = average_correlation(c)
    return pd.Series(values)


def correlation_regime(returns: pd.DataFrame, window: int = 63) -> dict[str, Any]:
    """Current average correlation versus its history with a regime label."""
    series = rolling_average_correlation(returns, window)
    current = float(series.iloc[-1])
    pct = float((series < current).mean() * 100)
    label = "crisis-like (diversification failing)" if pct > 90 else "elevated" if pct > 70 else "low (dispersion)" if pct < 20 else "normal"
    return {"current": current, "percentile": pct, "regime": label, "history_mean": float(series.mean())}


# =============================================================================
# SECTION 176. ECONOMIC CALENDAR EVENTS
# =============================================================================


@dataclass
class EconomicEvent(ResultBase):
    name: str
    date: str
    actual: Optional[float] = None
    consensus: Optional[float] = None
    previous: Optional[float] = None
    importance: str = "medium"

    @property
    def surprise(self) -> Optional[float]:
        if self.actual is None or self.consensus is None:
            return None
        return self.actual - self.consensus


def event_impact_study(events: Sequence[EconomicEvent], prices: pd.Series, horizon: int = 1) -> dict[str, Any]:
    """Average market reaction to event surprises (regression of returns on standardised surprise)."""
    rows = []
    idx = prices.index
    for ev in events:
        if ev.surprise is None:
            continue
        d = pd.Timestamp(parse_date(ev.date))
        pos = idx.searchsorted(d)
        if pos == 0 or pos + horizon >= len(idx):
            continue
        ret = float(prices.iloc[pos + horizon - 1] / prices.iloc[pos - 1] - 1)
        rows.append((ev.surprise, ret))
    require(len(rows) >= 5, "need at least five events with surprises and price data")
    s = np.array([r[0] for r in rows])
    r = np.array([r[1] for r in rows])
    reg = ols(r, zscore(s).reshape(-1, 1), names=["surprise_z"], keep_residuals=False)
    return {"events": len(rows), "return_per_sigma_surprise": reg.coefficients["surprise_z"], "t_stat": reg.t_stats["surprise_z"],
            "average_abs_move": float(np.mean(np.abs(r)))}


def upcoming_events(events: Sequence[EconomicEvent], as_of: str, days: int = 7, min_importance: str = "medium") -> list[EconomicEvent]:
    """Events within the next ``days`` at or above an importance level."""
    levels = {"low": 0, "medium": 1, "high": 2}
    start = parse_date(as_of)
    end = start + _dt.timedelta(days=days)
    return sorted([e for e in events if start <= parse_date(e.date) <= end and levels[e.importance] >= levels[min_importance]],
                  key=lambda e: e.date)


# =============================================================================
# SECTION 177. ENTROPY POOLING
# =============================================================================


def entropy_pooling(scenarios: Any, prior_probabilities: Optional[ArrayLike] = None, *,
                    mean_views: Optional[Mapping[int, float]] = None,
                    inequality_views: Optional[Sequence[tuple[int, str, float]]] = None) -> dict[str, Any]:
    """Meucci entropy pooling: posterior scenario probabilities closest to the prior (minimum relative entropy)
    that satisfy views on asset means.

    ``mean_views`` maps column index -> required expected value;
    ``inequality_views`` holds (column, ">=" | "<=", value).
    """
    x = as_matrix(scenarios, "scenarios", min_rows=10)
    j = x.shape[0]
    p0 = np.full(j, 1 / j) if prior_probabilities is None else as_array(prior_probabilities, "prior_probabilities")
    require(len(p0) == j and abs(p0.sum() - 1) < 1e-8, "prior probabilities must sum to one")
    eq_rows, eq_vals = [np.ones(j)], [1.0]
    for col, val in (mean_views or {}).items():
        eq_rows.append(x[:, col])
        eq_vals.append(val)
    ineq_rows, ineq_vals = [], []
    for col, op, val in inequality_views or []:
        sign = 1.0 if op == "<=" else -1.0
        ineq_rows.append(sign * x[:, col])
        ineq_vals.append(sign * val)
    a = np.array(eq_rows)
    b = np.array(eq_vals)
    g = np.array(ineq_rows) if ineq_rows else np.zeros((0, j))
    h = np.array(ineq_vals) if ineq_vals else np.zeros(0)
    k_eq, k_in = len(b), len(h)

    def dual(lam: np.ndarray) -> tuple[float, np.ndarray]:
        mu_eq, mu_in = lam[:k_eq], lam[k_eq:]
        lin = a.T @ mu_eq + (g.T @ mu_in if k_in else 0.0)
        p = p0 * np.exp(-1 - lin)
        value = -(np.sum(p) + mu_eq @ b + (mu_in @ h if k_in else 0.0))
        grad_eq = b - a @ p
        grad_in = h - g @ p if k_in else np.zeros(0)
        # Minimise the negative dual; its gradient is (b - A p, h - G p).
        return -value, np.concatenate([grad_eq, grad_in])

    bounds = [(None, None)] * k_eq + [(0, None)] * k_in
    res = sopt.minimize(dual, np.zeros(k_eq + k_in), jac=True, method="L-BFGS-B", bounds=bounds,
                        options={"maxiter": 5000, "gtol": 1e-12})
    mu_eq, mu_in = res.x[:k_eq], res.x[k_eq:]
    lin = a.T @ mu_eq + (g.T @ mu_in if k_in else 0.0)
    p = p0 * np.exp(-1 - lin)
    p /= p.sum()
    ens = float(math.exp(-np.sum(p * np.log(np.maximum(p, 1e-300)))) / j)
    return {"probabilities": p.tolist(), "posterior_means": (p @ x).tolist(), "prior_means": (p0 @ x).tolist(),
            "effective_scenarios_ratio": ens, "relative_entropy": float(np.sum(p * np.log(np.maximum(p, 1e-300) / p0)))}


def weighted_scenario_statistics(scenarios: Any, probabilities: ArrayLike) -> dict[str, Any]:
    """Mean and covariance of scenarios under non-uniform probabilities."""
    x = as_matrix(scenarios, "scenarios")
    p = as_array(probabilities, "probabilities")
    mean = p @ x
    centered = x - mean
    cov = (centered * p[:, None]).T @ centered
    return {"mean": mean.tolist(), "covariance": cov.tolist()}


# =============================================================================
# SECTION 178. REGULATORY MARKET RISK
# =============================================================================


def stressed_var(returns: ArrayLike, window: int = 250, confidence: float = 0.99, horizon_days: int = 10) -> dict[str, Any]:
    """Basel 2.5 stressed VaR: the worst 1-year window's VaR, scaled to a 10-day horizon."""
    r = as_array(returns, "returns", min_length=window + 1)
    best = (-np.inf, 0)
    for start in range(0, len(r) - window + 1, 5):
        v = historical_var(r[start:start + window], confidence).var
        if v > best[0]:
            best = (v, start)
    current = historical_var(r[-window:], confidence).var
    scale = math.sqrt(horizon_days)
    return {"stressed_var": best[0] * scale, "stress_window_start": best[1], "current_var": current * scale,
            "capital_charge": 3 * (current + best[0]) * scale}


LIQUIDITY_HORIZONS: dict[str, int] = {"equity_large_cap": 10, "equity_small_cap": 20, "ig_credit": 40, "hy_credit": 60,
                                      "fx_major": 10, "fx_other": 20, "rates_major": 10, "rates_other": 20, "commodity": 20,
                                      "volatility": 60}


def liquidity_adjusted_expected_shortfall(es_10day_by_class: Mapping[str, float], *, base_horizon: int = 10) -> dict[str, float]:
    """FRTB-style cascade aggregation of 10-day ES across liquidity horizon buckets."""
    horizons = sorted(set(LIQUIDITY_HORIZONS.values()))
    total_sq = 0.0
    detail = {}
    for i, lh in enumerate(horizons):
        es_j = math.sqrt(sum(v**2 for k, v in es_10day_by_class.items() if LIQUIDITY_HORIZONS.get(k, 10) >= lh))
        scale = math.sqrt((lh - (horizons[i - 1] if i else 0)) / base_horizon) if i else 1.0
        contrib = (es_j * scale) ** 2
        total_sq += contrib
        detail[f"lh_{lh}"] = es_j * scale
    return {"liquidity_adjusted_es": math.sqrt(total_sq), "buckets": detail}


# =============================================================================
# SECTION 179. COUNTERPARTY EXPOSURE
# =============================================================================


def fx_forward_exposure_profile(notional: float, strike: float, spot: float, vol: float, maturity: float,
                                domestic_rate: float = 0.03, foreign_rate: float = 0.01, steps: int = 24,
                                paths: int = 5_000, confidence: float = 0.95, seed: Optional[int] = None) -> dict[str, Any]:
    """Expected exposure (EE) and potential future exposure (PFE) of a long FX forward."""
    rng = np.random.default_rng(seed)
    dt = maturity / steps
    s = np.full(paths, float(spot))
    times, ee, pfe = [], [], []
    for k in range(1, steps + 1):
        s = s * np.exp((domestic_rate - foreign_rate - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * rng.standard_normal(paths))
        tau = maturity - k * dt
        mtm = notional * (s * math.exp(-foreign_rate * tau) - strike * math.exp(-domestic_rate * tau))
        exposure = np.maximum(mtm, 0.0)
        times.append(k * dt)
        ee.append(float(exposure.mean()))
        pfe.append(float(np.quantile(exposure, confidence)))
    epe = float(np.mean(ee))
    return {"times": times, "expected_exposure": ee, "pfe": pfe, "expected_positive_exposure": epe,
            "peak_pfe": max(pfe), "effective_epe": float(np.mean(np.maximum.accumulate(ee)))}


def swap_exposure_profile(notional: float, fixed_rate: float, maturity: float, rate_vol: float = 0.01, r0: float = 0.04,
                          frequency: int = 2, paths: int = 3_000, seed: Optional[int] = None, confidence: float = 0.95) -> dict[str, Any]:
    """EE/PFE of a payer swap under a simple normal (Bachelier) short-rate shift model."""
    rng = np.random.default_rng(seed)
    times = swap_schedule(maturity, frequency)
    shifts = np.zeros(paths)
    ee, pfe = [], []
    prev_t = 0.0
    for t in times[:-1]:
        shifts += rate_vol * math.sqrt(t - prev_t) * rng.standard_normal(paths)
        prev_t = t
        remaining = times[times > t] - t
        rates = r0 + shifts
        annuity = np.array([np.sum(np.exp(-r * remaining) / frequency) for r in rates])
        float_leg = 1 - np.exp(-rates * remaining[-1])
        mtm = notional * (float_leg - fixed_rate * annuity)
        exposure = np.maximum(mtm, 0)
        ee.append(float(exposure.mean()))
        pfe.append(float(np.quantile(exposure, confidence)))
    return {"times": times[:-1].tolist(), "expected_exposure": ee, "pfe": pfe, "peak_pfe": max(pfe) if pfe else 0.0}


def netting_benefit(exposures_by_trade: Any) -> dict[str, float]:
    """Gross versus netted expected exposure across trades (rows = scenarios, cols = trades)."""
    m = as_matrix(exposures_by_trade, "exposures_by_trade", min_rows=10)
    gross = float(np.maximum(m, 0).sum(axis=1).mean())
    net = float(np.maximum(m.sum(axis=1), 0).mean())
    return {"gross_ee": gross, "net_ee": net, "netting_benefit": 1 - safe_divide(net, gross, 1.0)}


# =============================================================================
# SECTION 180. MARGIN
# =============================================================================


def reg_t_margin(long_value: float, short_value: float, cash: float, *, initial: float = 0.5,
                 maintenance_long: float = 0.25, maintenance_short: float = 0.30) -> dict[str, float]:
    """Regulation T style margin requirements and excess/deficit."""
    equity = long_value - short_value + cash
    initial_req = initial * (long_value + short_value)
    maint_req = maintenance_long * long_value + maintenance_short * short_value
    return {"equity": equity, "initial_requirement": initial_req, "maintenance_requirement": maint_req,
            "excess_over_maintenance": equity - maint_req, "buying_power": max(equity - initial_req, 0.0) / initial,
            "margin_call": equity < maint_req}


def margin_call_price(shares: float, entry_price: float, loan: float, maintenance: float = 0.25) -> float:
    """Share price at which a leveraged long position receives a margin call."""
    ensure_positive(shares, "shares")
    require(0 < maintenance < 1, "maintenance must be between 0 and 1")
    return loan / (shares * (1 - maintenance))


def portfolio_margin_requirement(positions: Sequence[Mapping[str, Any]], shocks: Sequence[float] = (-0.15, -0.1, -0.05, 0.05, 0.1, 0.15),
                                 vol_shocks: Sequence[float] = (-0.1, 0.1), rate: float = 0.04) -> dict[str, Any]:
    """Risk-based (TIMS-like) margin: worst loss across price and volatility shock grid."""
    worst, grid = 0.0, []
    for ds in shocks:
        for dv in vol_shocks:
            pnl = 0.0
            for p in positions:
                qty = float(p.get("quantity", 1)) * float(p.get("multiplier", 1))
                s0 = p["spot"]
                if p.get("type", "stock") == "stock":
                    pnl += qty * s0 * ds
                else:
                    v0 = black_scholes_price(s0, p["strike"], p["t"], rate, p["vol"], p["type"])
                    v1 = black_scholes_price(s0 * (1 + ds), p["strike"], p["t"], rate, max(p["vol"] + dv, 0.01), p["type"])
                    pnl += qty * (v1 - v0)
            grid.append({"price_shock": ds, "vol_shock": dv, "pnl": pnl})
            worst = min(worst, pnl)
    return {"requirement": -worst, "scenarios": grid}


# =============================================================================
# SECTION 181. HEDGE ACCOUNTING EFFECTIVENESS
# =============================================================================


def dollar_offset_test(hedged_item_changes: ArrayLike, hedge_changes: ArrayLike, lower: float = 0.8, upper: float = 1.25) -> dict[str, Any]:
    """Cumulative dollar-offset ratio test (80%-125% band)."""
    a = as_array(hedged_item_changes, "hedged_item_changes")
    b = as_array(hedge_changes, "hedge_changes")
    ensure_same_length(a, b, names=["hedged_item", "hedge"])
    ratio = abs(float(b.sum()) / float(a.sum())) if a.sum() else float("inf")
    return {"offset_ratio": ratio, "effective": lower <= ratio <= upper}


def regression_effectiveness_test(hedged_item_changes: ArrayLike, hedge_changes: ArrayLike) -> dict[str, Any]:
    """Regression test: slope between -0.8 and -1.25, R^2 >= 0.8 and significant slope."""
    a = as_array(hedged_item_changes, "hedged_item_changes", min_length=8)
    b = as_array(hedge_changes, "hedge_changes", min_length=8)
    reg = ols(b, a.reshape(-1, 1), names=["item"], keep_residuals=False)
    slope = reg.coefficients["item"]
    effective = -1.25 <= slope <= -0.8 and reg.r_squared >= 0.8 and reg.p_values["item"] < 0.05
    return {"slope": slope, "r_squared": reg.r_squared, "p_value": reg.p_values["item"], "effective": effective}


# =============================================================================
# SECTION 182. LOAN PORTFOLIO VINTAGE ANALYSIS
# =============================================================================


def roll_rate_matrix(delinquency_states: pd.DataFrame, states: Sequence[str] = ("current", "30", "60", "90", "default")) -> pd.DataFrame:
    """Month-over-month transition frequencies between delinquency buckets (rows = loans, cols = months)."""
    counts = pd.DataFrame(0.0, index=list(states), columns=list(states))
    cols = list(delinquency_states.columns)
    for a, b in zip(cols, cols[1:]):
        for s_from, s_to in zip(delinquency_states[a], delinquency_states[b]):
            if s_from in counts.index and s_to in counts.columns:
                counts.loc[s_from, s_to] += 1
    return counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def vintage_loss_curves(originations: Mapping[str, float], losses: Mapping[tuple[str, int], float]) -> pd.DataFrame:
    """Cumulative loss rate by vintage (rows) and months on book (columns)."""
    data: dict[str, dict[int, float]] = defaultdict(dict)
    for (vintage, mob), loss in losses.items():
        data[vintage][mob] = loss / originations[vintage]
    frame = pd.DataFrame(data).T.sort_index().sort_index(axis=1).fillna(0.0)
    return frame.cumsum(axis=1)


def project_lifetime_loss(cumulative_curve: ArrayLike, seasoning_curve: ArrayLike) -> float:
    """Extrapolate a young vintage's lifetime loss using a mature vintage's seasoning shape."""
    young = as_array(cumulative_curve, "cumulative_curve")
    shape = as_array(seasoning_curve, "seasoning_curve", min_length=len(young))
    shape_share = shape / shape[-1]
    require(shape_share[len(young) - 1] > 0, "seasoning curve has no losses at this age")
    return float(young[-1] / shape_share[len(young) - 1])


# =============================================================================
# SECTION 183. CALENDAR ANOMALIES
# =============================================================================


def day_of_week_effect(returns: pd.Series) -> dict[str, Any]:
    """Average return and t-stat by weekday with an ANOVA test of equality."""
    require(isinstance(returns.index, pd.DatetimeIndex), "returns need a DatetimeIndex")
    groups = {calendar.day_abbr[d]: returns[returns.index.weekday == d].dropna() for d in range(5)}
    stats_ = {k: {"mean": float(v.mean()), "t_stat": float(v.mean() / (v.std(ddof=1) / math.sqrt(len(v)))) if len(v) > 2 else float("nan"),
                  "observations": int(len(v))} for k, v in groups.items() if len(v)}
    valid = [v.to_numpy() for v in groups.values() if len(v) > 2]
    anova = anova_oneway(*valid) if len(valid) >= 2 else None
    return {"by_weekday": stats_, "anova": anova}


def turn_of_month_effect(returns: pd.Series, days_before: int = 1, days_after: int = 3) -> dict[str, float]:
    """Average return in the turn-of-month window versus other days."""
    require(isinstance(returns.index, pd.DatetimeIndex), "returns need a DatetimeIndex")
    r = returns.dropna()
    month_id = r.index.to_period("M")
    pos_in_month = r.groupby(month_id).cumcount()
    size = r.groupby(month_id).transform("size")
    from_end = size - pos_in_month
    tom = (pos_in_month < days_after) | (from_end <= days_before)
    inside, outside = r[tom], r[~tom]
    test = t_test_two_sample(inside.to_numpy(), outside.to_numpy()) if len(inside) > 3 and len(outside) > 3 else None
    return {"turn_of_month_mean": float(inside.mean()), "other_days_mean": float(outside.mean()),
            "difference": float(inside.mean() - outside.mean()), "p_value": test.p_value if test else float("nan")}


def monthly_seasonality_test(returns: pd.Series) -> dict[str, Any]:
    """Average return by calendar month with Kruskal-Wallis test of equality."""
    require(isinstance(returns.index, pd.DatetimeIndex), "returns need a DatetimeIndex")
    monthly = (1 + returns).resample("ME").prod() - 1
    groups = [monthly[monthly.index.month == m].to_numpy() for m in range(1, 13)]
    groups = [g for g in groups if len(g) >= 2]
    kw = sstats.kruskal(*groups) if len(groups) >= 2 else None
    means = monthly.groupby(monthly.index.month).mean()
    return {"average_by_month": {calendar.month_abbr[m]: float(v) for m, v in means.items()},
            "kruskal_p_value": float(kw.pvalue) if kw else float("nan")}


# =============================================================================
# SECTION 184. BOND FUTURES BASIS
# =============================================================================


def treasury_conversion_factor(coupon_rate: float, years_to_maturity: float, notional_yield: float = 0.06) -> float:
    """CBOT-style conversion factor: price of 1 at the notional yield (rounded down to quarters)."""
    quarters = math.floor(years_to_maturity * 4) / 4
    return bond_price(1.0, coupon_rate, notional_yield, max(quarters, 0.5), 2)


def cheapest_to_deliver(futures_price: float, deliverables: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Gross basis and the cheapest-to-deliver bond (lowest basis = price - futures * CF)."""
    rows = []
    for b in deliverables:
        cf = b.get("conversion_factor") or treasury_conversion_factor(b["coupon"], b["years"])
        basis = b["price"] - futures_price * cf
        rows.append({"id": b.get("id"), "conversion_factor": cf, "gross_basis": basis,
                     "invoice_price": futures_price * cf})
    rows.sort(key=lambda r: r["gross_basis"])
    return {"ctd": rows[0]["id"], "deliverables": rows}


def implied_repo_rate(bond_price_: float, futures_price: float, conversion_factor: float, coupon_income: float,
                      days: int) -> float:
    """Implied repo of buying the bond and delivering into the future."""
    invoice = futures_price * conversion_factor
    return (invoice + coupon_income - bond_price_) / bond_price_ * 360 / days


def repo_financing(cash_amount: float, repo_rate: float, days: int, haircut: float = 0.02) -> dict[str, float]:
    """Collateral required and interest owed on a repo."""
    collateral = cash_amount / (1 - haircut)
    interest = cash_amount * repo_rate * days / 360
    return {"collateral_required": collateral, "interest": interest, "repurchase_amount": cash_amount + interest}
