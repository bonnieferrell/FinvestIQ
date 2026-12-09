"""Copulas, volatility surfaces, macro, indices, screening, tax-loss harvesting, scenarios and option strategies.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import bisect
import dataclasses
import datetime as _dt
import math
import re
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import optimize as sopt
from scipy import stats as sstats

from .enterprise import (
    ROLE_HIERARCHY,
    AuditTrail,
    JobRegistry,
    Permission,
    Principal,
    Role,
    authorize,
    can_assign_role,
)
from .foundations import (
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    ConvergenceError,
    InsufficientDataError,
    NotFoundError,
    PermissionDenied,
    ResultBase,
    ValidationError,
    as_array,
    as_matrix,
    clamp,
    ensure_positive,
    ensure_same_length,
    linear_interpolate,
    nearest_psd,
    parse_date,
    real_rate,
    require,
    safe_divide,
    to_jsonable,
    zscore,
)
from .market import (
    MarketDataProvider,
    _period_change,
    analyze_equity,
    cross_asset_volatility_dashboard,
    get_market_data_provider,
)
from .portfolio import (
    Holding,
    Portfolio,
    performance_report,
    portfolio_volatility,
    sharpe_ratio,
)
from .risk import (
    build_risk_report,
    herfindahl_index,
    historical_var,
    risk_dashboard_payload,
)
from .simulation import (
    ols,
)
from .statistics import (
    log_returns,
    simple_returns,
)
from .valuation import (
    OptionType,
    black_scholes_greeks,
    implied_volatility,
    option_strategy_payoff,
)

# =============================================================================
# SECTION 90. COPULAS AND DEPENDENCE
# =============================================================================


def pseudo_observations(data: Any) -> np.ndarray:
    """Rank-transform each column to (0, 1) uniforms."""
    x = as_matrix(data, "data", min_rows=5)
    return np.column_stack([sstats.rankdata(x[:, j]) / (len(x) + 1) for j in range(x.shape[1])])


def fit_gaussian_copula(data: Any) -> dict[str, Any]:
    """Gaussian copula correlation from normal scores."""
    u = pseudo_observations(data)
    z = sstats.norm.ppf(u)
    corr = np.corrcoef(z, rowvar=False)
    return {"family": "gaussian", "correlation": np.atleast_2d(corr).tolist()}


def fit_student_t_copula(data: Any, dof_grid: Sequence[float] = (2.5, 3, 4, 5, 7, 10, 15, 30)) -> dict[str, Any]:
    """t copula: correlation via Kendall's tau, degrees of freedom by profile likelihood."""
    x = as_matrix(data, "data", min_rows=20)
    p = x.shape[1]
    tau = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            tau[i, j] = tau[j, i] = sstats.kendalltau(x[:, i], x[:, j])[0]
    rho = nearest_psd(np.sin(np.pi * tau / 2))
    d = np.sqrt(np.diag(rho))
    rho = rho / np.outer(d, d)
    u = pseudo_observations(x)
    best = (None, -np.inf)
    inv = np.linalg.inv(rho)
    logdet = np.linalg.slogdet(rho)[1]
    for nu in dof_grid:
        t = sstats.t.ppf(u, nu)
        quad = np.einsum("ij,jk,ik->i", t, inv, t)
        ll_joint = (math.lgamma((nu + p) / 2) - math.lgamma(nu / 2) - p / 2 * math.log(nu * math.pi) - 0.5 * logdet
                    - (nu + p) / 2 * np.log1p(quad / nu))
        ll_marg = sstats.t.logpdf(t, nu).sum(axis=1)
        ll = float(np.sum(ll_joint - ll_marg))
        if ll > best[1]:
            best = (nu, ll)
    return {"family": "student_t", "correlation": rho.tolist(), "dof": best[0], "log_likelihood": best[1]}


def simulate_copula(params: Mapping[str, Any], n: int, seed: Optional[int] = None) -> np.ndarray:
    """Draw uniforms from a fitted Gaussian or t copula."""
    rng = np.random.default_rng(seed)
    corr = np.asarray(params["correlation"], dtype=float)
    chol = np.linalg.cholesky(nearest_psd(corr) + 1e-12 * np.eye(len(corr)))
    z = rng.standard_normal((n, len(corr))) @ chol.T
    if params["family"] == "gaussian":
        return sstats.norm.cdf(z)
    nu = float(params["dof"])
    w = np.sqrt(nu / rng.chisquare(nu, n))
    return sstats.t.cdf(z * w[:, None], nu)


def tail_dependence(data: Any, quantile: float = 0.05) -> dict[str, float]:
    """Empirical lower and upper tail dependence coefficients for two series."""
    u = pseudo_observations(data)
    require(u.shape[1] == 2, "tail dependence needs exactly two series")
    lower = float(np.mean((u[:, 0] <= quantile) & (u[:, 1] <= quantile)) / quantile)
    upper = float(np.mean((u[:, 0] >= 1 - quantile) & (u[:, 1] >= 1 - quantile)) / quantile)
    return {"lower": lower, "upper": upper, "asymmetry": lower - upper}


def t_copula_tail_dependence(rho: float, dof: float) -> float:
    """Theoretical tail dependence coefficient of a bivariate t copula."""
    return float(2 * sstats.t.cdf(-math.sqrt((dof + 1) * (1 - rho) / (1 + rho)), dof + 1))


def copula_portfolio_var(returns: Any, weights: ArrayLike, *, family: str = "student_t", confidence: float = 0.99,
                         simulations: int = 20_000, seed: Optional[int] = None) -> dict[str, float]:
    """Portfolio VaR from a copula with empirical marginals (captures joint tail risk)."""
    x = as_matrix(returns, "returns", min_rows=50)
    w = as_array(weights, "weights")
    require(len(w) == x.shape[1], "weights must match the number of assets")
    params = fit_student_t_copula(x) if family == "student_t" else fit_gaussian_copula(x)
    u = simulate_copula(params, simulations, seed)
    sims = np.column_stack([np.quantile(x[:, j], u[:, j]) for j in range(x.shape[1])])
    port = sims @ w
    q = float(np.quantile(port, 1 - confidence))
    return {"var": -q, "expected_shortfall": -float(port[port <= q].mean()), "family": family,
            "dof": params.get("dof")}


# =============================================================================
# SECTION 91. VOLATILITY SURFACE
# =============================================================================


@dataclass
class OptionQuote(ResultBase):
    strike: float
    expiry_years: float
    price: float
    option_type: OptionType = OptionType.CALL
    bid: Optional[float] = None
    ask: Optional[float] = None


def implied_vol_surface(quotes: Sequence[OptionQuote], spot: float, rate: float, dividend: float = 0.0) -> pd.DataFrame:
    """Implied volatility for every quote (rows: expiry, strike) skipping unsolvable prices."""
    rows = []
    for q in quotes:
        price = q.price if q.bid is None or q.ask is None else (q.bid + q.ask) / 2
        try:
            iv = implied_volatility(price, spot, q.strike, q.expiry_years, rate, q.option_type, dividend)
        except (ValidationError, ConvergenceError):
            continue
        fwd = spot * math.exp((rate - dividend) * q.expiry_years)
        rows.append({"expiry": q.expiry_years, "strike": q.strike, "moneyness": math.log(q.strike / fwd),
                     "implied_vol": iv, "total_variance": iv**2 * q.expiry_years})
    require(bool(rows), "no quote produced an implied volatility")
    return pd.DataFrame(rows).sort_values(["expiry", "strike"]).reset_index(drop=True)


def svi_total_variance(k: ArrayLike, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """Raw SVI parameterisation of total implied variance w(k)."""
    kk = as_array(k, "k")
    return a + b * (rho * (kk - m) + np.sqrt((kk - m) ** 2 + sigma**2))


def fit_svi_slice(log_moneyness: ArrayLike, total_variance: ArrayLike) -> dict[str, float]:
    """Fit one expiry slice of the SVI smile by bounded least squares."""
    k = as_array(log_moneyness, "log_moneyness", min_length=5)
    w = as_array(total_variance, "total_variance", min_length=5)

    def loss(p: np.ndarray) -> float:
        a, b, rho, m, sig = p
        fit = svi_total_variance(k, a, b, rho, m, sig)
        penalty = 1e3 * max(0.0, -(a + b * sig * math.sqrt(1 - rho**2)))  # keep minimum variance positive
        return float(np.sum((fit - w) ** 2)) + penalty

    x0 = [max(w.min() * 0.5, 1e-4), 0.1, -0.3, 0.0, 0.1]
    bounds = [(-1.0, 1.0), (1e-6, 5.0), (-0.999, 0.999), (-2.0, 2.0), (1e-4, 3.0)]
    res = sopt.minimize(loss, x0, bounds=bounds, method="L-BFGS-B")
    a, b, rho, m, sig = res.x
    rmse = math.sqrt(float(np.mean((svi_total_variance(k, *res.x) - w) ** 2)))
    return {"a": float(a), "b": float(b), "rho": float(rho), "m": float(m), "sigma": float(sig), "rmse": rmse,
            "butterfly_arbitrage_free_wing": bool(b * (1 + abs(rho)) <= 4)}


def smile_metrics(surface: pd.DataFrame, expiry: float) -> dict[str, float]:
    """ATM vol, 25-delta style skew proxy and convexity from one expiry slice."""
    sl = surface[np.isclose(surface["expiry"], expiry)].sort_values("moneyness")
    require(len(sl) >= 3, "need at least three strikes for smile metrics")
    k = sl["moneyness"].to_numpy()
    v = sl["implied_vol"].to_numpy()
    coeffs = np.polyfit(k, v, 2)
    atm = float(np.polyval(coeffs, 0.0))
    return {"atm_vol": atm, "skew": float(coeffs[1]), "convexity": float(2 * coeffs[0]),
            "put_wing_vol": float(np.polyval(coeffs, -0.1)), "call_wing_vol": float(np.polyval(coeffs, 0.1)),
            "risk_reversal_10": float(np.polyval(coeffs, 0.1) - np.polyval(coeffs, -0.1))}


def interpolate_surface(surface: pd.DataFrame, expiry: float, moneyness: float) -> float:
    """Implied vol at (expiry, log-moneyness): linear in total variance across expiries."""
    expiries = sorted(surface["expiry"].unique())
    def vol_at(t: float) -> float:
        sl = surface[np.isclose(surface["expiry"], t)].sort_values("moneyness")
        return linear_interpolate(moneyness, sl["moneyness"].tolist(), sl["implied_vol"].tolist())
    if expiry <= expiries[0]:
        return vol_at(expiries[0])
    if expiry >= expiries[-1]:
        return vol_at(expiries[-1])
    idx = bisect.bisect_left(expiries, expiry)
    t0, t1 = expiries[idx - 1], expiries[idx]
    w0, w1 = vol_at(t0) ** 2 * t0, vol_at(t1) ** 2 * t1
    w = w0 + (w1 - w0) * (expiry - t0) / (t1 - t0)
    return math.sqrt(max(w, 0) / expiry)


def calendar_arbitrage_check(surface: pd.DataFrame) -> list[dict[str, float]]:
    """Total variance must not decrease with maturity at fixed moneyness."""
    violations = []
    expiries = sorted(surface["expiry"].unique())
    grid = np.linspace(surface["moneyness"].min(), surface["moneyness"].max(), 11)
    for t0, t1 in zip(expiries, expiries[1:]):
        for k in grid:
            w0 = interpolate_surface(surface, t0, k) ** 2 * t0
            w1 = interpolate_surface(surface, t1, k) ** 2 * t1
            if w1 < w0 - 1e-8:
                violations.append({"moneyness": float(k), "expiry_short": t0, "expiry_long": t1, "gap": w0 - w1})
    return violations


def variance_swap_strike(surface: pd.DataFrame, expiry: float, points: int = 101) -> float:
    """Fair variance strike from the smile (log-contract replication approximation)."""
    sl = surface[np.isclose(surface["expiry"], expiry)]
    require(len(sl) >= 3, "need a smile to replicate the variance swap")
    k = np.linspace(sl["moneyness"].min(), sl["moneyness"].max(), points)
    vols = np.array([linear_interpolate(x, sl.sort_values("moneyness")["moneyness"].tolist(),
                                        sl.sort_values("moneyness")["implied_vol"].tolist()) for x in k])
    weights = sstats.norm.pdf(k, 0, max(float(np.median(vols)) * math.sqrt(expiry), 1e-4))
    return float(math.sqrt(np.sum(weights * vols**2) / np.sum(weights)))


# =============================================================================
# SECTION 92. MACROECONOMIC ANALYTICS
# =============================================================================


def yield_curve_signals(yields: Mapping[float, float]) -> dict[str, Any]:
    """Slope, curvature and inversion flags of a sovereign yield curve."""
    tenors = sorted(yields)
    require(len(tenors) >= 3, "need at least three tenors")
    y = lambda t: linear_interpolate(t, tenors, [yields[x] for x in tenors])  # noqa: E731
    slope_10_2 = y(10) - y(2)
    slope_10_3m = y(10) - y(0.25)
    curvature = 2 * y(5) - y(2) - y(10)
    return {"slope_10y_2y": slope_10_2, "slope_10y_3m": slope_10_3m, "curvature": curvature,
            "inverted_10_2": slope_10_2 < 0, "inverted_10_3m": slope_10_3m < 0,
            "shape": "inverted" if slope_10_2 < 0 else "flat" if slope_10_2 < 0.0025 else "normal"}


def recession_probability_from_spread(term_spread: float, intercept: float = -0.5333, slope: float = -0.6330) -> float:
    """12-month recession probability from the 10y-3m spread (probit, NY Fed style coefficients).

    ``term_spread`` is in decimal (0.01 = 100bp); coefficients use percent units.
    """
    return float(sstats.norm.cdf(intercept + slope * term_spread * 100))


def taylor_rule_rate(neutral_real_rate: float, inflation: float, inflation_target: float, output_gap: float,
                     inflation_weight: float = 0.5, output_weight: float = 0.5) -> float:
    """Taylor (1993) policy rate prescription."""
    return neutral_real_rate + inflation + inflation_weight * (inflation - inflation_target) + output_weight * output_gap


def breakeven_inflation(nominal_yield: float, real_yield: float) -> float:
    """Exact breakeven inflation from nominal and inflation-linked yields."""
    return (1 + nominal_yield) / (1 + real_yield) - 1


def okun_output_gap(unemployment: float, natural_rate: float, coefficient: float = 2.0) -> float:
    """Output gap implied by Okun's law."""
    return -coefficient * (unemployment - natural_rate)


def phillips_curve_fit(unemployment: ArrayLike, inflation: ArrayLike) -> dict[str, float]:
    """Linear Phillips curve fit inflation = a + b * unemployment."""
    u = as_array(unemployment, "unemployment", min_length=5)
    p = as_array(inflation, "inflation", min_length=5)
    res = ols(p, u.reshape(-1, 1), names=["unemployment"], keep_residuals=False)
    return {"intercept": res.coefficients["const"], "slope": res.coefficients["unemployment"],
            "r_squared": res.r_squared, "implied_nairu_at_2pct": safe_divide(0.02 - res.coefficients["const"],
                                                                              res.coefficients["unemployment"])}


def leading_indicator_composite(indicators: Mapping[str, ArrayLike], weights: Optional[Mapping[str, float]] = None,
                                smoothing: int = 3) -> dict[str, Any]:
    """Composite leading indicator from standardised, smoothed component series."""
    require(bool(indicators), "no indicators supplied")
    w = weights or {k: 1.0 for k in indicators}
    n = min(len(v) for v in indicators.values())
    comp = np.zeros(n)
    for k, series in indicators.items():
        s = as_array(series, k)[-n:]
        comp += w.get(k, 0.0) * zscore(pd.Series(s).rolling(smoothing, min_periods=1).mean().to_numpy())
    comp /= sum(abs(x) for x in w.values())
    momentum = float(comp[-1] - comp[-min(6, n)])
    phase = ("expansion" if comp[-1] > 0 and momentum > 0 else "slowdown" if comp[-1] > 0
             else "recovery" if momentum > 0 else "contraction")
    return {"composite": comp.tolist(), "latest": float(comp[-1]), "six_period_change": momentum, "phase": phase}


def real_interest_rate(nominal: float, expected_inflation: float) -> float:
    return real_rate(nominal, expected_inflation)


def macro_asset_class_tilts(phase: str) -> dict[str, str]:
    """Stylised asset class tilts by business cycle phase (educational heuristics)."""
    table = {
        "expansion": {"equity": "overweight", "credit": "overweight", "government_bonds": "underweight",
                      "commodities": "neutral", "cash": "underweight"},
        "slowdown": {"equity": "neutral", "credit": "underweight", "government_bonds": "overweight",
                     "commodities": "overweight", "cash": "neutral"},
        "contraction": {"equity": "underweight", "credit": "underweight", "government_bonds": "overweight",
                        "commodities": "underweight", "cash": "overweight"},
        "recovery": {"equity": "overweight", "credit": "overweight", "government_bonds": "neutral",
                     "commodities": "neutral", "cash": "underweight"},
    }
    require(phase in table, f"unknown phase '{phase}'", allowed=sorted(table))
    return table[phase]


# =============================================================================
# SECTION 93. INDEX CONSTRUCTION
# =============================================================================


@dataclass
class IndexConstituent(ResultBase):
    symbol: str
    price: float
    shares_outstanding: float
    free_float: float = 1.0
    sector: str = "unclassified"
    dividend_per_share: float = 0.0

    @property
    def float_market_cap(self) -> float:
        return self.price * self.shares_outstanding * self.free_float


def index_weights(constituents: Sequence[IndexConstituent], method: str = "float_cap", *, cap: Optional[float] = None,
                  max_iterations: int = 100) -> dict[str, float]:
    """Constituent weights: float_cap, equal, price (Dow style) or fundamental-free sqrt cap, with optional capping."""
    require(len(constituents) >= 1, "index has no constituents")
    if method == "float_cap":
        raw = np.array([c.float_market_cap for c in constituents])
    elif method == "equal":
        raw = np.ones(len(constituents))
    elif method == "price":
        raw = np.array([c.price for c in constituents])
    elif method == "sqrt_cap":
        raw = np.sqrt([c.float_market_cap for c in constituents])
    else:
        raise ValidationError(f"unknown weighting method '{method}'")
    w = raw / raw.sum()
    if cap is not None:
        require(cap * len(w) >= 1, "cap too low for the number of constituents")
        for _ in range(max_iterations):
            over = w > cap + 1e-12
            if not over.any():
                break
            excess = float((w[over] - cap).sum())
            w[over] = cap
            under = ~over
            w[under] += excess * w[under] / w[under].sum()
    return {c.symbol: float(x) for c, x in zip(constituents, w)}


class PriceIndex:
    """Divisor-based capitalisation index with continuity through constituent changes."""

    def __init__(self, constituents: Sequence[IndexConstituent], base_value: float = 1000.0) -> None:
        self.constituents = {c.symbol: c for c in constituents}
        self.divisor = self._market_value() / base_value
        self.history: list[float] = [base_value]

    def _market_value(self) -> float:
        return float(sum(c.float_market_cap for c in self.constituents.values()))

    @property
    def level(self) -> float:
        return self._market_value() / self.divisor

    def update_prices(self, prices: Mapping[str, float]) -> float:
        for sym, p in prices.items():
            if sym in self.constituents:
                self.constituents[sym].price = ensure_positive(p, f"price of {sym}")
        self.history.append(self.level)
        return self.level

    def replace(self, remove_symbol: str, new: IndexConstituent) -> None:
        """Swap a constituent while keeping the index level unchanged (divisor adjustment)."""
        require(remove_symbol in self.constituents, f"{remove_symbol} is not in the index")
        before = self.level
        del self.constituents[remove_symbol]
        self.constituents[new.symbol] = new
        self.divisor = self._market_value() / before

    def apply_share_change(self, symbol: str, new_shares: float) -> None:
        before = self.level
        self.constituents[symbol].shares_outstanding = new_shares
        self.divisor = self._market_value() / before


def index_turnover(old_weights: Mapping[str, float], new_weights: Mapping[str, float]) -> float:
    """One-way turnover between two weight sets."""
    keys = set(old_weights) | set(new_weights)
    return 0.5 * sum(abs(new_weights.get(k, 0.0) - old_weights.get(k, 0.0)) for k in keys)


def selection_with_buffer(ranked_symbols: Sequence[str], current: Iterable[str], size: int, buffer: int = 5) -> list[str]:
    """Index selection with a buffer zone: incumbents survive if ranked within size + buffer."""
    incumbents = set(current)
    keep = [s for s in ranked_symbols[: size + buffer] if s in incumbents][:size]
    for s in ranked_symbols:
        if len(keep) >= size:
            break
        if s not in keep:
            keep.append(s)
    return sorted(keep, key=ranked_symbols.index)


def total_return_index_level(price_returns: ArrayLike, dividend_yields: ArrayLike, base: float = 100.0,
                             withholding_tax: float = 0.0) -> np.ndarray:
    """Gross or net total return index from price returns and periodic dividend yields."""
    r = as_array(price_returns, "price_returns")
    d = as_array(dividend_yields, "dividend_yields")
    ensure_same_length(r, d, names=["price_returns", "dividend_yields"])
    return base * np.concatenate([[1.0], np.cumprod(1 + r + d * (1 - withholding_tax))])


# =============================================================================
# SECTION 94. SCREENING ENGINE
# =============================================================================


@dataclass
class ScreenCriterion(ResultBase):
    field: str
    operator: str  # one of > >= < <= == != between in top_pct bottom_pct
    value: Any
    weight: float = 1.0


_SCREEN_OPS = {">", ">=", "<", "<=", "==", "!=", "between", "in", "top_pct", "bottom_pct"}


def _criterion_mask(frame: pd.DataFrame, c: ScreenCriterion) -> pd.Series:
    require(c.operator in _SCREEN_OPS, f"unknown screen operator '{c.operator}'", allowed=sorted(_SCREEN_OPS))
    require(c.field in frame.columns, f"unknown screen field '{c.field}'", available=sorted(frame.columns))
    col = frame[c.field]
    if c.operator == "between":
        lo, hi = c.value
        return col.between(lo, hi)
    if c.operator == "in":
        return col.isin(list(c.value))
    if c.operator in {"top_pct", "bottom_pct"}:
        pct = col.rank(pct=True)
        return pct >= 1 - c.value if c.operator == "top_pct" else pct <= c.value
    ops = {">": col.gt, ">=": col.ge, "<": col.lt, "<=": col.le, "==": col.eq, "!=": col.ne}
    return ops[c.operator](c.value)


def run_screen(universe: pd.DataFrame, criteria: Sequence[ScreenCriterion], *, rank_by: Optional[Sequence[tuple[str, bool]]] = None,
               limit: int = 50) -> pd.DataFrame:
    """Filter a universe (rows = securities) by criteria and rank survivors by a composite score.

    ``rank_by`` holds (field, higher_is_better) pairs combined with equal weights
    using percentile ranks.
    """
    require(isinstance(universe, pd.DataFrame) and not universe.empty, "universe must be a non-empty DataFrame")
    mask = pd.Series(True, index=universe.index)
    for crit in criteria:
        mask &= _criterion_mask(universe, crit).fillna(False)
    result = universe[mask].copy()
    if rank_by and not result.empty:
        score = pd.Series(0.0, index=result.index)
        for field_name, hib in rank_by:
            require(field_name in result.columns, f"unknown ranking field '{field_name}'")
            r = result[field_name].rank(pct=True)
            score += r if hib else 1 - r
        result["score"] = score / len(rank_by) * 100
        result = result.sort_values("score", ascending=False)
    return result.head(limit)


PRESET_SCREENS: dict[str, dict[str, Any]] = {
    "quality_value": {"criteria": [ScreenCriterion("roe", ">", 0.15), ScreenCriterion("debt_to_equity", "<", 1.0),
                                   ScreenCriterion("pe_ratio", "between", (0, 20))],
                      "rank_by": [("roe", True), ("pe_ratio", False), ("fcf_yield", True)]},
    "momentum": {"criteria": [ScreenCriterion("change_3m", ">", 0.0), ScreenCriterion("rsi_14", "<", 75)],
                 "rank_by": [("change_3m", True), ("change_1m", True)]},
    "dividend": {"criteria": [ScreenCriterion("dividend_yield", ">", 0.025), ScreenCriterion("payout_ratio", "<", 0.75)],
                 "rank_by": [("dividend_yield", True), ("payout_ratio", False)]},
    "low_volatility": {"criteria": [ScreenCriterion("volatility_1y", "bottom_pct", 0.3)],
                       "rank_by": [("volatility_1y", False), ("sharpe_1y", True)]},
    "oversold": {"criteria": [ScreenCriterion("rsi_14", "<", 30)], "rank_by": [("rsi_14", False)]},
}


def market_screen_universe(symbols: Sequence[str], provider: Optional[MarketDataProvider] = None) -> pd.DataFrame:
    """Build a technical screening universe from market data."""
    prov = provider or get_market_data_provider()
    rows = []
    for s in symbols:
        try:
            hist = prov.get_history(s)
            snap = analyze_equity(s, hist)
            r = simple_returns(hist["close"].to_numpy(float))[-252:]
            rows.append({"symbol": s.upper(), "price": snap.last_price, "change_1m": snap.change_1m,
                         "change_3m": snap.change_3m, "rsi_14": snap.rsi_14, "volatility_1y": snap.volatility_1y,
                         "distance_from_high": snap.distance_from_high, "sharpe_1y": sharpe_ratio(r),
                         "trend": snap.trend})
        except (NotFoundError, InsufficientDataError, ValidationError):
            continue
    return pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame()


def run_preset_screen(name: str, universe: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    require(name in PRESET_SCREENS, f"unknown preset '{name}'", available=sorted(PRESET_SCREENS))
    preset = PRESET_SCREENS[name]
    usable = [c for c in preset["criteria"] if c.field in universe.columns]
    ranks = [(f, h) for f, h in preset["rank_by"] if f in universe.columns]
    return run_screen(universe, usable, rank_by=ranks or None, limit=limit)


# =============================================================================
# SECTION 95. TAX-LOSS HARVESTING
# =============================================================================


@dataclass
class TaxLot(ResultBase):
    symbol: str
    quantity: float
    cost_per_share: float
    acquired: str

    def holding_days(self, as_of: Union[str, _dt.date]) -> int:
        return (parse_date(as_of) - parse_date(self.acquired)).days


def harvest_candidates(lots: Sequence[TaxLot], prices: Mapping[str, float], as_of: str, *,
                       min_loss: float = 100.0, min_loss_pct: float = 0.05, short_term_rate: float = 0.37,
                       long_term_rate: float = 0.20, recent_purchases: Optional[Mapping[str, str]] = None,
                       wash_sale_days: int = 30) -> list[dict[str, Any]]:
    """Lots with unrealised losses worth harvesting, flagging wash-sale conflicts."""
    out = []
    for lot in lots:
        price = prices.get(lot.symbol)
        if price is None:
            continue
        loss = (price - lot.cost_per_share) * lot.quantity
        loss_pct = price / lot.cost_per_share - 1
        if loss >= -min_loss or loss_pct > -min_loss_pct:
            continue
        days = lot.holding_days(as_of)
        term = "long" if days > 365 else "short"
        rate = long_term_rate if term == "long" else short_term_rate
        wash = False
        if recent_purchases and lot.symbol in recent_purchases:
            wash = abs((parse_date(as_of) - parse_date(recent_purchases[lot.symbol])).days) <= wash_sale_days
        out.append({"symbol": lot.symbol, "acquired": lot.acquired, "quantity": lot.quantity, "loss": loss,
                    "loss_pct": loss_pct, "term": term, "tax_benefit": -loss * rate, "wash_sale_risk": wash})
    return sorted(out, key=lambda r: -r["tax_benefit"])


REPLACEMENT_SECURITIES: dict[str, list[str]] = {
    "SPY": ["IVV", "VOO", "SPLG"], "QQQ": ["QQQM", "VGT"], "IWM": ["VTWO", "SCHA"], "TLT": ["VGLT", "SPTL"],
    "GLD": ["IAU", "GLDM"], "AAPL": ["XLK"], "MSFT": ["XLK"], "NVDA": ["SMH", "SOXX"], "JPM": ["XLF"], "XOM": ["XLE"],
}


def harvest_plan(lots: Sequence[TaxLot], prices: Mapping[str, float], as_of: str, *, realized_gains_ytd: float = 0.0,
                 max_harvest: Optional[float] = None, **kwargs: Any) -> dict[str, Any]:
    """Choose lots to sell to offset gains (and up to 3,000 of ordinary income) avoiding wash sales."""
    cands = [c for c in harvest_candidates(lots, prices, as_of, **kwargs) if not c["wash_sale_risk"]]
    target = (max_harvest if max_harvest is not None else realized_gains_ytd + 3_000.0)
    chosen, harvested = [], 0.0
    for c in cands:
        if harvested >= target:
            break
        chosen.append({**c, "replacement": REPLACEMENT_SECURITIES.get(c["symbol"], [])[:2]})
        harvested += -c["loss"]
    return {"lots_to_sell": chosen, "losses_harvested": harvested,
            "estimated_tax_saving": sum(c["tax_benefit"] for c in chosen),
            "offset_gains": min(harvested, realized_gains_ytd),
            "ordinary_income_offset": min(max(harvested - realized_gains_ytd, 0.0), 3_000.0),
            "carryforward": max(harvested - realized_gains_ytd - 3_000.0, 0.0)}


def capital_gains_summary(realized: Sequence[Mapping[str, Any]], short_term_rate: float = 0.37,
                          long_term_rate: float = 0.20) -> dict[str, float]:
    """Net short- and long-term gains with offsetting rules and estimated tax."""
    st = sum(r["gain"] for r in realized if r.get("term") == "short")
    lt = sum(r["gain"] for r in realized if r.get("term") == "long")
    if st < 0 < lt:
        lt, st = lt + st, 0.0
        if lt < 0:
            st, lt = lt, 0.0
    elif lt < 0 < st:
        st, lt = st + lt, 0.0
        if st < 0:
            lt, st = st, 0.0
    tax = max(st, 0) * short_term_rate + max(lt, 0) * long_term_rate
    net = st + lt
    return {"net_short_term": st, "net_long_term": lt, "net_gain": net, "estimated_tax": tax,
            "deductible_loss": min(-net, 3_000.0) if net < 0 else 0.0}


# =============================================================================
# SECTION 96. ECONOMIC SCENARIO GENERATOR
# =============================================================================


@dataclass
class ESGParameters(ResultBase):
    """Parameters of a joint rates / inflation / equity / credit scenario generator."""

    r0: float = 0.04
    rate_mean_reversion: float = 0.15
    rate_long_run: float = 0.035
    rate_volatility: float = 0.01
    inflation0: float = 0.03
    inflation_mean_reversion: float = 0.3
    inflation_long_run: float = 0.025
    inflation_volatility: float = 0.008
    equity_risk_premium: float = 0.05
    equity_volatility: float = 0.17
    credit_spread0: float = 0.015
    credit_spread_volatility: float = 0.25
    corr_rate_inflation: float = 0.5
    corr_equity_rate: float = -0.2
    corr_equity_spread: float = -0.6


def economic_scenarios(params: Optional[ESGParameters] = None, years: int = 10, steps_per_year: int = 12,
                       scenarios: int = 1_000, seed: Optional[int] = None) -> dict[str, np.ndarray]:
    """Simulate correlated short rates (Vasicek), inflation (OU), equity (GBM) and credit spreads (lognormal)."""
    p = params or ESGParameters()
    rng = np.random.default_rng(seed)
    n = years * steps_per_year
    dt = 1 / steps_per_year
    corr = np.array([[1.0, p.corr_rate_inflation, p.corr_equity_rate, 0.0],
                     [p.corr_rate_inflation, 1.0, 0.0, 0.0],
                     [p.corr_equity_rate, 0.0, 1.0, p.corr_equity_spread],
                     [0.0, 0.0, p.corr_equity_spread, 1.0]])
    chol = np.linalg.cholesky(nearest_psd(corr))
    rates = np.empty((scenarios, n + 1))
    infl = np.empty((scenarios, n + 1))
    equity = np.empty((scenarios, n + 1))
    spread = np.empty((scenarios, n + 1))
    rates[:, 0], infl[:, 0], equity[:, 0], spread[:, 0] = p.r0, p.inflation0, 100.0, p.credit_spread0
    for t in range(n):
        z = rng.standard_normal((scenarios, 4)) @ chol.T
        r = rates[:, t]
        rates[:, t + 1] = r + p.rate_mean_reversion * (p.rate_long_run - r) * dt + p.rate_volatility * math.sqrt(dt) * z[:, 0]
        i = infl[:, t]
        infl[:, t + 1] = i + p.inflation_mean_reversion * (p.inflation_long_run - i) * dt + p.inflation_volatility * math.sqrt(dt) * z[:, 1]
        mu = r + p.equity_risk_premium
        equity[:, t + 1] = equity[:, t] * np.exp((mu - 0.5 * p.equity_volatility**2) * dt + p.equity_volatility * math.sqrt(dt) * z[:, 2])
        spread[:, t + 1] = spread[:, t] * np.exp(-0.5 * p.credit_spread_volatility**2 * dt + p.credit_spread_volatility * math.sqrt(dt) * z[:, 3])
    return {"short_rate": rates, "inflation": infl, "equity_index": equity, "credit_spread": spread,
            "times": np.arange(n + 1) * dt}


def summarize_scenarios(sims: Mapping[str, np.ndarray], percentiles: Sequence[int] = (5, 25, 50, 75, 95)) -> dict[str, Any]:
    """Percentile fan charts and terminal statistics for each simulated variable."""
    out: dict[str, Any] = {}
    for key, arr in sims.items():
        if key == "times":
            continue
        out[key] = {"fan": {f"p{q}": np.percentile(arr, q, axis=0)[:: max(1, arr.shape[1] // 40)].tolist() for q in percentiles},
                    "terminal_mean": float(arr[:, -1].mean()), "terminal_std": float(arr[:, -1].std(ddof=1))}
    eq = sims["equity_index"]
    years = float(sims["times"][-1])
    out["equity_annualized_return_median"] = float(np.median((eq[:, -1] / eq[:, 0]) ** (1 / years) - 1))
    out["probability_negative_rates"] = float((sims["short_rate"][:, -1] < 0).mean())
    return out


def asset_returns_from_scenarios(sims: Mapping[str, np.ndarray], bond_duration: float = 7.0,
                                 credit_duration: float = 5.0) -> dict[str, np.ndarray]:
    """Per-period returns of equities, government bonds, corporate bonds and cash per scenario."""
    dt = float(sims["times"][1] - sims["times"][0])
    r = sims["short_rate"]
    s = sims["credit_spread"]
    eq = sims["equity_index"][:, 1:] / sims["equity_index"][:, :-1] - 1
    gov = r[:, :-1] * dt - bond_duration * np.diff(r, axis=1)
    corp = (r[:, :-1] + s[:, :-1]) * dt - credit_duration * (np.diff(r, axis=1) + np.diff(s, axis=1)) - 0.4 * 0.02 * dt
    cash = r[:, :-1] * dt
    return {"equity": eq, "government_bonds": gov, "corporate_bonds": corp, "cash": cash}


def scenario_portfolio_outcomes(weights: Mapping[str, float], asset_returns: Mapping[str, np.ndarray],
                                inflation: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Distribution of portfolio outcomes (nominal and real) across economic scenarios."""
    keys = list(weights)
    require(all(k in asset_returns for k in keys), "weights reference unknown asset classes")
    w = np.array([weights[k] for k in keys])
    stacked = np.stack([asset_returns[k] for k in keys], axis=-1)
    port = stacked @ w
    wealth = np.cumprod(1 + port, axis=1)
    terminal = wealth[:, -1]
    out = {"median_terminal_wealth": float(np.median(terminal)), "p05_terminal_wealth": float(np.quantile(terminal, 0.05)),
           "p95_terminal_wealth": float(np.quantile(terminal, 0.95)), "probability_of_loss": float((terminal < 1).mean()),
           "median_max_drawdown": float(np.median((wealth / np.maximum.accumulate(wealth, axis=1) - 1).min(axis=1)))}
    if inflation is not None:
        # Inflation is an annualised rate sampled each step; convert with the step count per year.
        steps_per_year = port.shape[1] / max(1, (inflation.shape[1] - 1)) * 12
        price_level = np.cumprod(1 + inflation[:, :-1] / steps_per_year, axis=1)[:, -1]
        real = terminal / price_level
        out["median_real_terminal_wealth"] = float(np.median(real))
        out["probability_real_loss"] = float((real < 1).mean())
    return out


# =============================================================================
# SECTION 97. OPTION STRATEGY ANALYTICS
# =============================================================================


@dataclass
class OptionLeg(ResultBase):
    option_type: str  # call, put or stock
    strike: float
    quantity: float
    expiry_years: float
    volatility: float = 0.2
    premium: Optional[float] = None


def strategy_legs(name: str, spot: float, expiry: float, vol: float, width: float = 0.05) -> list[OptionLeg]:
    """Standard strategy templates around the current spot."""
    k = spot
    w = spot * width
    templates: dict[str, list[OptionLeg]] = {
        "long_call": [OptionLeg("call", k, 1, expiry, vol)],
        "long_put": [OptionLeg("put", k, 1, expiry, vol)],
        "covered_call": [OptionLeg("stock", 0, 1, expiry, vol), OptionLeg("call", k + w, -1, expiry, vol)],
        "protective_put": [OptionLeg("stock", 0, 1, expiry, vol), OptionLeg("put", k - w, 1, expiry, vol)],
        "bull_call_spread": [OptionLeg("call", k, 1, expiry, vol), OptionLeg("call", k + w, -1, expiry, vol)],
        "bear_put_spread": [OptionLeg("put", k, 1, expiry, vol), OptionLeg("put", k - w, -1, expiry, vol)],
        "long_straddle": [OptionLeg("call", k, 1, expiry, vol), OptionLeg("put", k, 1, expiry, vol)],
        "long_strangle": [OptionLeg("call", k + w, 1, expiry, vol), OptionLeg("put", k - w, 1, expiry, vol)],
        "iron_condor": [OptionLeg("put", k - 2 * w, 1, expiry, vol), OptionLeg("put", k - w, -1, expiry, vol),
                        OptionLeg("call", k + w, -1, expiry, vol), OptionLeg("call", k + 2 * w, 1, expiry, vol)],
        "butterfly": [OptionLeg("call", k - w, 1, expiry, vol), OptionLeg("call", k, -2, expiry, vol),
                      OptionLeg("call", k + w, 1, expiry, vol)],
        "collar": [OptionLeg("stock", 0, 1, expiry, vol), OptionLeg("put", k - w, 1, expiry, vol),
                   OptionLeg("call", k + w, -1, expiry, vol)],
    }
    require(name in templates, f"unknown strategy '{name}'", available=sorted(templates))
    return templates[name]


def analyze_option_strategy(legs: Sequence[OptionLeg], spot: float, rate: float = 0.04, *, dividend: float = 0.0,
                            points: int = 121) -> dict[str, Any]:
    """Cost, Greeks, payoff profile, breakevens and probability of profit at expiry (lognormal)."""
    total_cost = 0.0
    greeks = defaultdict(float)
    priced = []
    for leg in legs:
        if leg.option_type == "stock":
            premium = spot
            total_cost += leg.quantity * spot
            greeks["delta"] += leg.quantity
            priced.append({**leg.to_dict(), "premium": spot})
            continue
        g = black_scholes_greeks(spot, leg.strike, leg.expiry_years, rate, leg.volatility, leg.option_type, dividend)
        premium = leg.premium if leg.premium is not None else g.price
        total_cost += leg.quantity * premium
        for name in ("delta", "gamma", "vega", "theta"):
            greeks[name] += leg.quantity * getattr(g, name)
        priced.append({**leg.to_dict(), "premium": premium})
    grid = np.linspace(spot * 0.5, spot * 1.5, points)
    legs_for_payoff = [{"type": "stock" if l["option_type"] == "stock" else l["option_type"], "strike": l["strike"],
                        "quantity": l["quantity"], "premium": l["premium"]} for l in priced]
    payoff = option_strategy_payoff(legs_for_payoff, grid)
    expiry = max(l.expiry_years for l in legs)
    vol = float(np.mean([l.volatility for l in legs]))
    mu = math.log(spot) + (rate - dividend - 0.5 * vol**2) * expiry
    sd = vol * math.sqrt(expiry)
    pnl = np.asarray(payoff["payoff"])
    density = sstats.norm.pdf(np.log(grid), mu, sd) / grid
    density /= np.trapezoid(density, grid)
    pop = float(np.trapezoid(np.where(pnl > 0, density, 0.0), grid))
    expected = float(np.trapezoid(pnl * density, grid))
    return {"legs": priced, "net_debit": total_cost, "greeks": dict(greeks), "max_profit": payoff["max_profit"],
            "max_loss": payoff["max_loss"], "breakevens": payoff["breakevens"], "probability_of_profit": pop,
            "expected_pnl_lognormal": expected, "payoff_curve": {"spot": grid.tolist(), "pnl": pnl.tolist()}}


def volatility_cone_option_signal(implied_vol: float, realized_vols: ArrayLike) -> dict[str, Any]:
    """Compare implied vol with the history of realised vol (rich / cheap options)."""
    rv = as_array(realized_vols, "realized_vols", min_length=10)
    pct = float((rv < implied_vol).mean() * 100)
    return {"implied_vol": implied_vol, "realized_median": float(np.median(rv)), "implied_percentile": pct,
            "signal": "options rich (consider selling premium)" if pct > 80 else
            "options cheap (consider buying premium)" if pct < 20 else "fairly priced"}


# =============================================================================
# SECTION 98. ACTUARIAL AND ANNUITY MATHEMATICS
# =============================================================================


def gompertz_makeham_qx(age: int, a: float = 0.0002, b: float = 0.00003, c: float = 1.1) -> float:
    """One-year death probability from a Gompertz-Makeham force of mortality."""
    mu_integral = a + b * c**age * (c - 1) / math.log(c)
    return float(1 - math.exp(-mu_integral))


def life_table(start_age: int = 0, max_age: int = 120, qx_func: Optional[Callable[[int], float]] = None,
               radix: float = 100_000.0) -> pd.DataFrame:
    """Period life table with lx, dx, qx, px, Lx, Tx and ex columns."""
    qf = qx_func or gompertz_makeham_qx
    ages = list(range(start_age, max_age + 1))
    lx, rows = radix, []
    for age in ages:
        q = 1.0 if age == max_age else clamp(qf(age), 0.0, 1.0)
        d = lx * q
        rows.append({"age": age, "lx": lx, "qx": q, "px": 1 - q, "dx": d, "Lx": lx - d / 2})
        lx -= d
    table = pd.DataFrame(rows).set_index("age")
    table["Tx"] = table["Lx"][::-1].cumsum()[::-1]
    table["ex"] = table["Tx"] / table["lx"]
    return table


def survival_curve(table: pd.DataFrame, age: int, years: int) -> np.ndarray:
    """Probabilities of surviving 0..years from ``age``."""
    require(age in table.index, f"age {age} not in life table")
    l0 = table.loc[age, "lx"]
    return np.array([table["lx"].get(age + t, 0.0) / l0 for t in range(years + 1)])


def life_annuity_value(table: pd.DataFrame, age: int, rate: float, payment: float = 1.0, *, due: bool = False,
                       deferral: int = 0, term: Optional[int] = None) -> float:
    """Actuarial present value of a (deferred, temporary) life annuity."""
    max_years = int(table.index.max() - age)
    n = min(term, max_years) if term else max_years
    surv = survival_curve(table, age, deferral + n + 1)
    start = deferral if due else deferral + 1
    times = np.arange(start, start + n)
    return float(payment * np.sum(surv[times] / (1 + rate) ** times))


def whole_life_insurance_value(table: pd.DataFrame, age: int, rate: float, benefit: float = 1.0) -> float:
    """APV of a whole life policy paying at the end of the year of death."""
    max_years = int(table.index.max() - age)
    surv = survival_curve(table, age, max_years + 1)
    deaths = surv[:-1] - surv[1:]
    v = (1 + rate) ** -np.arange(1, len(deaths) + 1)
    return float(benefit * np.sum(deaths * v))


def term_insurance_value(table: pd.DataFrame, age: int, rate: float, years: int, benefit: float = 1.0) -> float:
    surv = survival_curve(table, age, years)
    deaths = surv[:-1] - surv[1:]
    return float(benefit * np.sum(deaths * (1 + rate) ** -np.arange(1, years + 1)))


def level_premium(table: pd.DataFrame, age: int, rate: float, benefit: float, years: Optional[int] = None) -> dict[str, float]:
    """Net level annual premium via the equivalence principle."""
    if years is None:
        apv_benefit = whole_life_insurance_value(table, age, rate, benefit)
        annuity = life_annuity_value(table, age, rate, 1.0, due=True)
    else:
        apv_benefit = term_insurance_value(table, age, rate, years, benefit)
        annuity = life_annuity_value(table, age, rate, 1.0, due=True, term=years)
    return {"apv_benefit": apv_benefit, "annuity_due_factor": annuity, "net_premium": apv_benefit / annuity}


def pension_annuity_income(balance: float, table: pd.DataFrame, age: int, rate: float, *,
                           indexation: float = 0.0, loading: float = 0.03) -> dict[str, float]:
    """Annual lifetime income a lump sum buys (with insurer expense loading)."""
    eff_rate = (1 + rate) / (1 + indexation) - 1
    factor = life_annuity_value(table, age, eff_rate, 1.0, due=True)
    income = balance / (factor * (1 + loading))
    return {"annuity_factor": factor, "annual_income": income, "payout_rate": income / balance,
            "life_expectancy": float(table.loc[age, "ex"])}


# =============================================================================
# SECTION 99. WHAT-IF ANALYSIS AND PRE-TRADE COMPLIANCE
# =============================================================================


@dataclass
class ProposedTrade(ResultBase):
    symbol: str
    quantity: float
    price: float
    asset_class: str = "equity"
    sector: str = "unclassified"
    country: str = "US"
    currency: str = "USD"


@dataclass
class ComplianceRule(ResultBase):
    name: str
    kind: str  # max_position, max_sector, restricted, min_cash, max_holdings, max_asset_class
    limit: float = 0.0
    target: Optional[str] = None
    symbols: list[str] = field(default_factory=list)
    hard: bool = True


DEFAULT_COMPLIANCE_RULES: list[ComplianceRule] = [
    ComplianceRule("Single issuer limit", "max_position", 0.10),
    ComplianceRule("Sector concentration", "max_sector", 0.35),
    ComplianceRule("Minimum cash buffer", "min_cash", 0.01, hard=False),
    ComplianceRule("Crypto allocation cap", "max_asset_class", 0.05, target="crypto"),
]


def apply_trades(portfolio: Portfolio, trades: Sequence[ProposedTrade]) -> Portfolio:
    """Return a copy of the portfolio after executing the proposed trades at their prices."""
    clone = Portfolio(portfolio.name, [dataclasses.replace(h) for h in portfolio.holdings], portfolio.cash,
                      portfolio.base_currency)
    for t in trades:
        try:
            h = clone.get(t.symbol)
            h.quantity += t.quantity
            h.price = t.price
        except NotFoundError:
            clone.holdings.append(Holding(t.symbol, t.quantity, t.price, t.asset_class, t.sector, t.country, t.currency,
                                          cost_basis=t.price))
        clone.cash -= t.quantity * t.price
    clone.holdings = [h for h in clone.holdings if abs(h.quantity) > 1e-12]
    return clone


def check_compliance(portfolio: Portfolio, rules: Sequence[ComplianceRule] = tuple(DEFAULT_COMPLIANCE_RULES)) -> list[dict[str, Any]]:
    """Evaluate compliance rules; returns violations with severity."""
    nav = portfolio.total_value
    require(nav > 0, "portfolio NAV must be positive")
    violations = []
    weights = {h.symbol: h.market_value / nav for h in portfolio.holdings}
    for rule in rules:
        if rule.kind == "max_position":
            for sym, w in weights.items():
                if abs(w) > rule.limit:
                    violations.append({"rule": rule.name, "subject": sym, "value": w, "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "max_sector":
            for sec, w in portfolio.group_weights("sector").items():
                w_nav = w * portfolio.invested_value / nav
                if abs(w_nav) > rule.limit:
                    violations.append({"rule": rule.name, "subject": sec, "value": w_nav, "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "max_asset_class":
            w = sum(v for h, v in zip(portfolio.holdings, weights.values()) if h.asset_class == rule.target)
            if w > rule.limit:
                violations.append({"rule": rule.name, "subject": rule.target, "value": w, "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "restricted":
            for sym in rule.symbols:
                if sym.upper() in weights:
                    violations.append({"rule": rule.name, "subject": sym.upper(), "value": weights[sym.upper()],
                                       "limit": 0.0, "hard": rule.hard})
        elif rule.kind == "min_cash":
            if portfolio.cash / nav < rule.limit:
                violations.append({"rule": rule.name, "subject": "cash", "value": portfolio.cash / nav,
                                   "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "max_holdings":
            if len(portfolio.holdings) > rule.limit:
                violations.append({"rule": rule.name, "subject": "holdings", "value": len(portfolio.holdings),
                                   "limit": rule.limit, "hard": rule.hard})
        else:
            raise ValidationError(f"unknown compliance rule kind '{rule.kind}'")
    return violations


def what_if_analysis(portfolio: Portfolio, trades: Sequence[ProposedTrade], asset_returns: pd.DataFrame, *,
                     rules: Sequence[ComplianceRule] = tuple(DEFAULT_COMPLIANCE_RULES)) -> dict[str, Any]:
    """Compare risk and compliance before and after proposed trades."""
    after = apply_trades(portfolio, trades)

    def stats(p: Portfolio) -> dict[str, float]:
        syms = [s for s in p.symbols if s in asset_returns.columns]
        require(bool(syms), "no return history for the portfolio holdings")
        rets = asset_returns[syms].dropna()
        w = np.array([p.get(s).market_value for s in syms]) / p.total_value
        port = rets.to_numpy() @ w
        cov = np.atleast_2d(np.cov(rets.to_numpy(), rowvar=False)) * TRADING_DAYS_PER_YEAR
        return {"volatility": portfolio_volatility(w, cov), "var_99": historical_var(port, 0.99).var,
                "hhi": herfindahl_index(w) if np.any(w) else 0.0, "cash_share": p.cash / p.total_value}

    before_stats, after_stats = stats(portfolio), stats(after)
    viol_after = check_compliance(after, rules)
    return {"before": before_stats, "after": after_stats,
            "change": {k: after_stats[k] - before_stats[k] for k in before_stats},
            "violations_before": check_compliance(portfolio, rules), "violations_after": viol_after,
            "approved": not any(v["hard"] for v in viol_after), "trade_value": sum(abs(t.quantity * t.price) for t in trades)}


# =============================================================================
# SECTION 100. DASHBOARD AGGREGATION SERVICES
# =============================================================================


def market_overview(provider: Optional[MarketDataProvider] = None,
                    symbols: Sequence[str] = ("SPY", "QQQ", "TLT", "GLD", "USO", "BTC-USD", "EURUSD")) -> dict[str, Any]:
    """Cross-asset snapshot used by the home dashboard."""
    prov = provider or get_market_data_provider()
    tiles, closes = [], {}
    for s in symbols:
        try:
            h = prov.get_history(s)
        except (NotFoundError, ValidationError):
            continue
        c = h["close"].to_numpy(float)
        closes[s] = c
        tiles.append({"symbol": s, "price": float(c[-1]), "change_1d": float(c[-1] / c[-2] - 1),
                      "change_1m": _period_change(c, 21), "change_ytd": _period_change(c, min(252, len(c) - 1)),
                      "volatility_30d": float(log_returns(c)[-21:].std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)),
                      "sparkline": c[-60:].round(4).tolist()})
    vol_dash = cross_asset_volatility_dashboard({k: v for k, v in closes.items() if len(v) >= 60})
    stress = float(np.mean([r["ratio"] for r in vol_dash])) if vol_dash else float("nan")
    return {"tiles": tiles, "volatility": vol_dash, "average_vol_ratio": stress,
            "risk_mood": "risk-off" if stress > 1.25 else "risk-on" if stress < 0.85 else "neutral"}


def portfolio_dashboard(portfolio: Portfolio, provider: Optional[MarketDataProvider] = None,
                        benchmark: str = "SPY") -> dict[str, Any]:
    """Everything the portfolio dashboard renders: value, allocation, performance, risk."""
    prov = provider or get_market_data_provider()
    closes = prov.get_closes(portfolio.symbols + ([benchmark] if benchmark not in portfolio.symbols else []))
    latest = closes.iloc[-1]
    portfolio.update_prices({s: float(latest[s]) for s in portfolio.symbols if s in latest})
    rets = closes.pct_change().dropna()
    w = portfolio.weight_vector(portfolio.symbols) * portfolio.invested_value / portfolio.total_value
    port_ret = rets[portfolio.symbols].to_numpy() @ w
    bench = rets[benchmark].to_numpy()
    perf = performance_report(port_ret, benchmark_returns=bench)
    equity_curve = (np.cumprod(1 + port_ret) * portfolio.total_value / np.prod(1 + port_ret)).tolist()
    risk = build_risk_report(portfolio, rets[portfolio.symbols])
    return {
        "summary": portfolio.summary(),
        "allocation": {"by_symbol": portfolio.weights(include_cash=True), "by_sector": portfolio.group_weights("sector"),
                       "by_asset_class": portfolio.group_weights("asset_class")},
        "performance": perf,
        "equity_curve": {"dates": [str(d.date()) for d in rets.index], "values": equity_curve},
        "benchmark_curve": (np.cumprod(1 + bench) * 100).tolist(),
        "risk": risk_dashboard_payload(risk),
    }


def admin_dashboard(audit: AuditTrail, users: Sequence[Mapping[str, Any]], jobs: JobRegistry) -> dict[str, Any]:
    """Platform administration overview."""
    by_role = Counter(u.get("role", "viewer") for u in users)
    active = sum(1 for u in users if u.get("is_active", True))
    job_list = jobs.list()
    return {"users": {"total": len(users), "active": active, "by_role": dict(by_role)},
            "audit": audit.summary(), "audit_chain": audit.verify(),
            "jobs": {"total": len(job_list), "by_status": dict(Counter(j["status"] for j in job_list))}}


# =============================================================================
# SECTION 101. ENTERPRISE DOMAIN SERVICES
# =============================================================================


def slugify(text: str, max_length: int = 60) -> str:
    """URL-safe slug for organisation and report names."""
    s = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return s[:max_length] or "item"


def validate_email(email: str) -> str:
    """Normalise and validate an email address (pragmatic RFC 5322 subset)."""
    e = (email or "").strip().lower()
    require(len(e) <= 254 and re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", e) is not None,
            "invalid email address")
    return e


@dataclass
class OrganizationRecord(ResultBase):
    organization_id: str
    name: str
    slug: str
    plan: str = "professional"
    seats: int = 25
    created_at: str = ""
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass
class UserRecord(ResultBase):
    user_id: str
    email: str
    full_name: str
    organization_id: Optional[str]
    role: Role
    is_active: bool = True
    title: str = ""
    preferences: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def principal(self) -> Principal:
        return Principal(self.user_id, self.organization_id, [self.role], is_active=self.is_active)


@dataclass
class SavedAnalysis(ResultBase):
    analysis_id: str
    owner_id: str
    organization_id: Optional[str]
    kind: str
    title: str
    parameters: dict[str, Any]
    result: Any
    tags: list[str]
    shared: bool
    created_at: str
    version: int = 1


ANALYSIS_KINDS = frozenset({"ratios", "dcf", "ddm", "comparables", "monte_carlo", "optimization", "frontier", "var",
                            "stress_test", "backtest", "garch", "arima", "regression", "technical", "research_report",
                            "query", "lbo", "screen", "custom"})

PLAN_LIMITS: dict[str, dict[str, int]] = {
    "starter": {"seats": 5, "portfolios": 10, "saved_analyses": 200, "simulation_paths": 20_000},
    "professional": {"seats": 25, "portfolios": 100, "saved_analyses": 5_000, "simulation_paths": 100_000},
    "enterprise": {"seats": 10_000, "portfolios": 100_000, "saved_analyses": 1_000_000, "simulation_paths": 1_000_000},
}


class EnterpriseDirectory:
    """In-memory organisation, user and saved-analysis service.

    The HTTP layer persists the same entities with SQLAlchemy; this service
    holds the business rules (seat limits, role assignment, sharing) so they
    can be tested and reused without a database.
    """

    def __init__(self, audit: Optional[AuditTrail] = None) -> None:
        self.organizations: dict[str, OrganizationRecord] = {}
        self.users: dict[str, UserRecord] = {}
        self.analyses: dict[str, SavedAnalysis] = {}
        self.audit = audit or AuditTrail()

    @staticmethod
    def _now() -> str:
        return _dt.datetime.now(_dt.timezone.utc).isoformat()

    def create_organization(self, name: str, plan: str = "professional", actor: Optional[Principal] = None) -> OrganizationRecord:
        require(2 <= len(name.strip()) <= 120, "organization name must be 2-120 characters")
        require(plan in PLAN_LIMITS, f"unknown plan '{plan}'", allowed=sorted(PLAN_LIMITS))
        slug = slugify(name)
        require(all(o.slug != slug for o in self.organizations.values()), "an organization with this name exists")
        org = OrganizationRecord(str(uuid.uuid4()), name.strip(), slug, plan, PLAN_LIMITS[plan]["seats"], self._now())
        self.organizations[org.organization_id] = org
        self.audit.record("organization.create", "organization", actor_id=actor.user_id if actor else None,
                          organization_id=org.organization_id, resource_id=org.organization_id)
        return org

    def seats_used(self, organization_id: str) -> int:
        return sum(1 for u in self.users.values() if u.organization_id == organization_id and u.is_active)

    def create_user(self, email: str, full_name: str, organization_id: Optional[str], role: Union[Role, str] = Role.ANALYST,
                    actor: Optional[Principal] = None) -> UserRecord:
        e = validate_email(email)
        require(all(u.email != e for u in self.users.values()), "email is already registered")
        require(1 <= len(full_name.strip()) <= 120, "full name must be 1-120 characters")
        r = Role(role)
        if organization_id is not None:
            org = self.organizations.get(organization_id)
            if org is None:
                raise NotFoundError("organization not found")
            require(self.seats_used(organization_id) < org.seats, "organization has no free seats")
        if actor is not None:
            authorize(actor, Permission.MANAGE_USERS, resource_org_id=organization_id)
            if not can_assign_role(actor, r):
                raise PermissionDenied(f"cannot assign role '{r.value}'")
        user = UserRecord(str(uuid.uuid4()), e, full_name.strip(), organization_id, r, created_at=self._now())
        self.users[user.user_id] = user
        self.audit.record("user.create", "user", actor_id=actor.user_id if actor else None,
                          organization_id=organization_id, resource_id=user.user_id, details={"role": r.value})
        return user

    def change_role(self, actor: Principal, user_id: str, role: Union[Role, str]) -> UserRecord:
        user = self.get_user(user_id)
        authorize(actor, Permission.MANAGE_USERS, resource_org_id=user.organization_id)
        r = Role(role)
        if not can_assign_role(actor, r) or (ROLE_HIERARCHY[user.role] >= ROLE_HIERARCHY[actor.highest_role]
                                             and Role.SUPER_ADMIN not in actor.roles):
            self.audit.record("user.role_change", "user", actor_id=actor.user_id, resource_id=user_id, outcome="denied")
            raise PermissionDenied("insufficient privileges to change this role")
        old = user.role
        user.role = r
        self.audit.record("user.role_change", "user", actor_id=actor.user_id, organization_id=user.organization_id,
                          resource_id=user_id, details={"from": old.value, "to": r.value})
        return user

    def deactivate_user(self, actor: Principal, user_id: str) -> UserRecord:
        user = self.get_user(user_id)
        authorize(actor, Permission.MANAGE_USERS, resource_org_id=user.organization_id)
        require(user.user_id != actor.user_id, "you cannot deactivate yourself")
        user.is_active = False
        self.audit.record("user.deactivate", "user", actor_id=actor.user_id, resource_id=user_id)
        return user

    def get_user(self, user_id: str) -> UserRecord:
        if user_id not in self.users:
            raise NotFoundError("user not found")
        return self.users[user_id]

    def update_profile(self, actor: Principal, user_id: str, **fields: Any) -> UserRecord:
        user = self.get_user(user_id)
        if actor.user_id != user_id:
            authorize(actor, Permission.MANAGE_USERS, resource_org_id=user.organization_id)
        allowed = {"full_name", "title", "preferences"}
        unknown = set(fields) - allowed
        require(not unknown, "only full_name, title and preferences can be updated", fields=sorted(unknown))
        for k, v in fields.items():
            setattr(user, k, v)
        self.audit.record("user.update_profile", "user", actor_id=actor.user_id, resource_id=user_id,
                          details={"fields": sorted(fields)})
        return user

    def save_analysis(self, actor: Principal, kind: str, title: str, parameters: Mapping[str, Any], result: Any,
                      *, tags: Sequence[str] = (), shared: bool = False) -> SavedAnalysis:
        authorize(actor, Permission.SAVE_ANALYSES)
        require(kind in ANALYSIS_KINDS, f"unknown analysis kind '{kind}'", allowed=sorted(ANALYSIS_KINDS))
        require(1 <= len(title.strip()) <= 200, "title must be 1-200 characters")
        org = self.organizations.get(actor.organization_id or "")
        limit = PLAN_LIMITS[org.plan]["saved_analyses"] if org else PLAN_LIMITS["starter"]["saved_analyses"]
        owned = sum(1 for a in self.analyses.values() if a.owner_id == actor.user_id)
        require(owned < limit, "saved analysis limit reached for your plan")
        item = SavedAnalysis(str(uuid.uuid4()), actor.user_id, actor.organization_id, kind, title.strip(),
                             dict(parameters), to_jsonable(result), [t.lower()[:30] for t in tags][:10], shared, self._now())
        self.analyses[item.analysis_id] = item
        self.audit.record("analysis.save", "analysis", actor_id=actor.user_id, organization_id=actor.organization_id,
                          resource_id=item.analysis_id, details={"kind": kind})
        return item

    def visible_analyses(self, actor: Principal, *, kind: Optional[str] = None, tag: Optional[str] = None) -> list[SavedAnalysis]:
        out = []
        for a in self.analyses.values():
            mine = a.owner_id == actor.user_id
            shared = a.shared and a.organization_id == actor.organization_id
            if not (mine or shared):
                continue
            if kind and a.kind != kind:
                continue
            if tag and tag.lower() not in a.tags:
                continue
            out.append(a)
        return sorted(out, key=lambda a: a.created_at, reverse=True)

    def delete_analysis(self, actor: Principal, analysis_id: str) -> None:
        item = self.analyses.get(analysis_id)
        if item is None:
            raise NotFoundError("analysis not found")
        if item.owner_id != actor.user_id:
            authorize(actor, Permission.MANAGE_ORGANIZATION, resource_org_id=item.organization_id)
        del self.analyses[analysis_id]
        self.audit.record("analysis.delete", "analysis", actor_id=actor.user_id, resource_id=analysis_id)

    def organization_report(self, organization_id: str) -> dict[str, Any]:
        org = self.organizations.get(organization_id)
        if org is None:
            raise NotFoundError("organization not found")
        members = [u for u in self.users.values() if u.organization_id == organization_id]
        analyses = [a for a in self.analyses.values() if a.organization_id == organization_id]
        return {"organization": org.to_dict(), "seats_used": self.seats_used(organization_id), "seats": org.seats,
                "members_by_role": dict(Counter(u.role.value for u in members)),
                "analyses_by_kind": dict(Counter(a.kind for a in analyses)), "analyses": len(analyses)}
