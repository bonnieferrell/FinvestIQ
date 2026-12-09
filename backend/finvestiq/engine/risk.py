"""Value at risk, expected shortfall, VaR backtests, drawdowns, stress, liquidity, market and concentration risk.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import datetime as _dt
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import optimize as sopt
from scipy import stats as sstats

from .foundations import (
    DEFAULT_CONFIDENCE,
    EPSILON,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    InsufficientDataError,
    ResultBase,
    ValidationError,
    as_array,
    as_matrix,
    clamp,
    deannualize_return,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    linear_interpolate,
    nearest_psd,
    periods_per_year,
    require,
    safe_divide,
)
from .portfolio import (
    Holding,
    Portfolio,
    portfolio_volatility,
    risk_contributions,
    tracking_error,
)
from .simulation import (
    bootstrap_paths,
)
from .statistics import (
    TestResult,
    _decide,
    annualized_return,
    cornish_fisher_quantile,
    correlation_from_covariance,
    evt_var,
    wealth_index,
)
from .valuation import (
    black_scholes_greeks,
    estimate_beta,
)

# =============================================================================
# SECTION 43. VALUE AT RISK AND EXPECTED SHORTFALL
# =============================================================================


@dataclass
class VaRResult(ResultBase):
    method: str
    confidence: float
    horizon_days: int
    var: float
    expected_shortfall: float
    var_amount: Optional[float] = None
    es_amount: Optional[float] = None
    details: dict[str, Any] = field(default_factory=dict)


def _scale(value: float, horizon: int) -> float:
    return value * math.sqrt(horizon)


def historical_var(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE, horizon_days: int = 1,
                   portfolio_value: Optional[float] = None) -> VaRResult:
    """Historical simulation VaR and ES (losses reported as positive numbers).

    Multi-day figures use overlapping h-day compounded returns when enough
    data exists, otherwise square-root-of-time scaling.
    """
    ensure_probability(confidence, "confidence")
    r = as_array(returns, "returns", min_length=20)
    ensure_int(horizon_days, "horizon_days", minimum=1)
    scaled = False
    if horizon_days > 1 and len(r) >= horizon_days * 50:
        wealth = np.cumprod(1 + r)
        wealth = np.concatenate([[1.0], wealth])
        r_h = wealth[horizon_days:] / wealth[:-horizon_days] - 1
    else:
        r_h = r
        scaled = horizon_days > 1
    q = float(np.quantile(r_h, 1 - confidence, method="lower"))
    tail = r_h[r_h <= q]
    var = -q
    es = -float(tail.mean())
    if scaled:
        var, es = _scale(var, horizon_days), _scale(es, horizon_days)
    return VaRResult("historical", confidence, horizon_days, var, es,
                     var * portfolio_value if portfolio_value else None,
                     es * portfolio_value if portfolio_value else None,
                     {"observations": int(len(r_h)), "sqrt_time_scaled": scaled})


def parametric_var(returns: Optional[ArrayLike] = None, confidence: float = DEFAULT_CONFIDENCE,
                   horizon_days: int = 1, portfolio_value: Optional[float] = None, *, mean: Optional[float] = None,
                   std: Optional[float] = None, distribution: str = "normal", dof: Optional[float] = None) -> VaRResult:
    """Variance-covariance VaR under a normal, Student-t or Cornish-Fisher model."""
    ensure_probability(confidence, "confidence")
    if returns is not None:
        r = as_array(returns, "returns", min_length=10)
        mu = float(r.mean()) if mean is None else mean
        sd = float(r.std(ddof=1)) if std is None else std
    else:
        require(mean is not None and std is not None, "provide returns or both mean and std")
        r = None
        mu, sd = float(mean), float(std)
    alpha = 1 - confidence
    h = horizon_days
    mu_h, sd_h = mu * h, sd * math.sqrt(h)
    details: dict[str, Any] = {"mean": mu, "std": sd}
    if distribution == "normal":
        z = float(sstats.norm.ppf(alpha))
        es_z = float(sstats.norm.pdf(z) / alpha)
        var = -(mu_h + z * sd_h)
        es = -(mu_h - es_z * sd_h)
    elif distribution == "t":
        if dof is None:
            require(r is not None, "dof is required without return data")
            dof = float(sstats.t.fit(r)[0])
        require(dof > 2, "degrees of freedom must exceed 2")
        scale = math.sqrt((dof - 2) / dof)
        tq = float(sstats.t.ppf(alpha, dof))
        var = -(mu_h + tq * scale * sd_h)
        es_t = sstats.t.pdf(tq, dof) / alpha * (dof + tq**2) / (dof - 1)
        es = -(mu_h - es_t * scale * sd_h)
        details["dof"] = dof
    elif distribution == "cornish_fisher":
        require(r is not None, "Cornish-Fisher VaR needs return data")
        s, k = float(sstats.skew(r)), float(sstats.kurtosis(r))
        zcf = cornish_fisher_quantile(alpha, s, k)
        var = -(mu_h + zcf * sd_h)
        # ES by numerically averaging CF quantiles across the tail.
        grid = np.linspace(alpha / 200, alpha, 200)
        es = -float(np.mean([mu_h + cornish_fisher_quantile(a, s, k) * sd_h for a in grid]))
        details.update({"skewness": s, "excess_kurtosis": k, "cf_quantile": zcf})
    else:
        raise ValidationError(f"unknown distribution '{distribution}'")
    return VaRResult(f"parametric_{distribution}", confidence, h, float(var), float(es),
                     var * portfolio_value if portfolio_value else None,
                     es * portfolio_value if portfolio_value else None, details)


def monte_carlo_var(weights: ArrayLike, expected_returns: ArrayLike, cov: Any, *,
                    confidence: float = DEFAULT_CONFIDENCE, horizon_days: int = 1,
                    portfolio_value: Optional[float] = None, simulations: int = 100_000,
                    distribution: str = "normal", dof: float = 5.0, seed: Optional[int] = None) -> VaRResult:
    """Monte Carlo VaR from daily expected returns and covariance (normal or multivariate t)."""
    w = as_array(weights, "weights")
    mu = as_array(expected_returns, "expected_returns")
    c = nearest_psd(as_matrix(cov, "cov", square=True))
    require(len(w) == len(mu) == c.shape[0], "dimension mismatch")
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(c + 1e-14 * np.eye(len(w)))
    z = rng.standard_normal((simulations, len(w)))
    if distribution == "t":
        require(dof > 2, "dof must exceed 2")
        chi = rng.chisquare(dof, simulations) / dof
        z = z / np.sqrt(chi)[:, None] * math.sqrt((dof - 2) / dof)
    sims = mu * horizon_days + (z @ chol.T) * math.sqrt(horizon_days)
    port = sims @ w
    q = float(np.quantile(port, 1 - confidence))
    var = -q
    es = -float(port[port <= q].mean())
    se = math.sqrt(confidence * (1 - confidence) / simulations) / max(
        float(sstats.gaussian_kde(port)(q)[0]), EPSILON)
    return VaRResult("monte_carlo", confidence, horizon_days, var, es,
                     var * portfolio_value if portfolio_value else None,
                     es * portfolio_value if portfolio_value else None,
                     {"simulations": simulations, "distribution": distribution, "var_standard_error": se})


def filtered_historical_var(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE, lam: float = 0.94,
                            portfolio_value: Optional[float] = None) -> VaRResult:
    """Filtered historical simulation: devolatilise with EWMA, rescale by current vol."""
    r = as_array(returns, "returns", min_length=50)
    var_path = np.empty(len(r) + 1)
    var_path[0] = r[:30].var(ddof=1)
    for t in range(len(r)):
        var_path[t + 1] = lam * var_path[t] + (1 - lam) * r[t] ** 2
    std_resid = r / np.sqrt(var_path[:-1])
    scaled = std_resid * math.sqrt(var_path[-1])
    res = historical_var(scaled, confidence, 1, portfolio_value)
    res.method = "filtered_historical"
    res.details["current_volatility"] = float(math.sqrt(var_path[-1]))
    return res


def portfolio_var_components(weights: ArrayLike, cov: Any, confidence: float = DEFAULT_CONFIDENCE,
                             portfolio_value: float = 1.0, names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Parametric marginal, component and incremental VaR (Euler decomposition)."""
    w = as_array(weights, "weights")
    c = as_matrix(cov, "cov", square=True)
    z = float(sstats.norm.ppf(confidence))
    vol = portfolio_volatility(w, c)
    require(vol > 0, "portfolio volatility is zero")
    total_var = z * vol * portfolio_value
    marginal = z * (c @ w) / vol
    component = w * marginal * portfolio_value
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(len(w))]
    incremental = {}
    for i, lab in enumerate(labels):
        w_ex = w.copy()
        w_ex[i] = 0.0
        vol_ex = portfolio_volatility(w_ex, c) if np.any(w_ex) else 0.0
        incremental[lab] = total_var - z * vol_ex * portfolio_value
    return {
        "portfolio_var": total_var,
        "marginal_var": dict(zip(labels, marginal.tolist())),
        "component_var": dict(zip(labels, component.tolist())),
        "component_var_pct": dict(zip(labels, (component / total_var).tolist())),
        "incremental_var": incremental,
        "diversification_benefit": float(z * np.abs(w) @ np.sqrt(np.diag(c)) * portfolio_value - total_var),
    }


def conditional_var(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE) -> float:
    """Expected shortfall (CVaR) from historical returns, as a positive loss."""
    return historical_var(returns, confidence).expected_shortfall


def var_comparison(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE,
                   portfolio_value: Optional[float] = None) -> list[VaRResult]:
    """Compute VaR under every univariate method for side-by-side comparison."""
    r = as_array(returns, "returns", min_length=50)
    results = [
        historical_var(r, confidence, 1, portfolio_value),
        parametric_var(r, confidence, 1, portfolio_value),
        parametric_var(r, confidence, 1, portfolio_value, distribution="t"),
        parametric_var(r, confidence, 1, portfolio_value, distribution="cornish_fisher"),
        filtered_historical_var(r, confidence, portfolio_value=portfolio_value),
    ]
    try:
        evt = evt_var(r, confidence)
        results.append(VaRResult("extreme_value", confidence, 1, evt["var"], evt["expected_shortfall"],
                                 evt["var"] * portfolio_value if portfolio_value else None,
                                 evt["expected_shortfall"] * portfolio_value if portfolio_value else None,
                                 {"gpd_shape": evt["shape"]}))
    except (ValidationError, InsufficientDataError):
        pass
    return results


def rolling_var(returns: ArrayLike, window: int = 250, confidence: float = DEFAULT_CONFIDENCE,
                method: str = "historical") -> np.ndarray:
    """One-day-ahead VaR forecasts on a rolling window (NaN during warm-up)."""
    r = as_array(returns, "returns", min_length=window + 1)
    out = np.full(len(r), np.nan)
    for t in range(window, len(r)):
        sample = r[t - window : t]
        if method == "historical":
            out[t] = historical_var(sample, confidence).var
        elif method == "parametric":
            out[t] = parametric_var(sample, confidence).var
        else:
            raise ValidationError(f"unknown rolling VaR method '{method}'")
    return out


# =============================================================================
# SECTION 44. VAR BACKTESTING
# =============================================================================


def var_exceptions(returns: ArrayLike, var_forecasts: ArrayLike) -> np.ndarray:
    """Boolean array of days where the loss exceeded the VaR forecast."""
    r = as_array(returns, "returns", allow_nan=False)
    v = np.asarray(var_forecasts, dtype=float)
    require(len(r) == len(v), "returns and VaR forecasts must align")
    valid = np.isfinite(v)
    out = np.zeros(len(r), dtype=bool)
    out[valid] = -r[valid] > v[valid]
    return out


def kupiec_pof_test(exceptions: ArrayLike, confidence: float, alpha: float = 0.05) -> TestResult:
    """Kupiec proportion-of-failures likelihood ratio test."""
    x = np.asarray(exceptions, dtype=bool)
    n = len(x)
    k = int(x.sum())
    p = 1 - confidence
    require(n > 0, "no observations")
    phat = k / n
    if k == 0:
        lr = -2 * n * math.log(1 - p)
    elif k == n:
        lr = -2 * n * math.log(p)
    else:
        lr = -2 * ((n - k) * math.log(1 - p) + k * math.log(p) - (n - k) * math.log(1 - phat) - k * math.log(phat))
    pval = float(sstats.chi2.sf(lr, 1))
    return _decide("Kupiec POF", lr, pval, alpha, "the exception rate equals 1 - confidence",
                   "the model mis-estimates risk (wrong exception frequency)",
                   "the exception frequency is consistent with the model",
                   exceptions=k, observations=n, expected=n * p, exception_rate=phat)


def christoffersen_independence_test(exceptions: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Christoffersen test that exceptions do not cluster."""
    x = np.asarray(exceptions, dtype=int)
    require(len(x) > 2, "need at least three observations")
    prev, curr = x[:-1], x[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi0 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi1 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(p: float, a: int, b: int) -> float:
        out = 0.0
        if a:
            out += a * math.log(1 - p) if p < 1 else -1e9
        if b:
            out += b * math.log(p) if p > 0 else -1e9
        return out

    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    lr = max(lr, 0.0)
    pval = float(sstats.chi2.sf(lr, 1))
    return _decide("Christoffersen independence", lr, pval, alpha, "exceptions are independent",
                   "exceptions cluster in time", "no evidence of exception clustering",
                   transitions={"n00": n00, "n01": n01, "n10": n10, "n11": n11})


def christoffersen_conditional_coverage(exceptions: ArrayLike, confidence: float, alpha: float = 0.05) -> TestResult:
    """Joint test of correct coverage and independence (LR_cc = LR_pof + LR_ind)."""
    pof = kupiec_pof_test(exceptions, confidence, alpha)
    ind = christoffersen_independence_test(exceptions, alpha)
    lr = pof.statistic + ind.statistic
    pval = float(sstats.chi2.sf(lr, 2))
    return _decide("Christoffersen conditional coverage", lr, pval, alpha,
                   "correct coverage with independent exceptions", "the VaR model is rejected",
                   "the VaR model passes conditional coverage")


def basel_traffic_light(exceptions: int, observations: int = 250, confidence: float = 0.99) -> dict[str, Any]:
    """Basel II traffic light zone and capital multiplier plus factor."""
    p = 1 - confidence
    cumulative = float(sstats.binom.cdf(exceptions, observations, p))
    if cumulative < 0.95:
        zone, plus = "green", 0.0
    elif cumulative < 0.9999:
        zone = "yellow"
        plus_table = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
        plus = plus_table.get(exceptions, 0.85 if exceptions > 9 else 0.40)
    else:
        zone, plus = "red", 1.0
    return {"zone": zone, "exceptions": exceptions, "cumulative_probability": cumulative,
            "plus_factor": plus, "capital_multiplier": 3.0 + plus}


def expected_shortfall_backtest(returns: ArrayLike, var_forecasts: ArrayLike, es_forecasts: ArrayLike) -> dict[str, float]:
    """Acerbi-Szekely Z2 style test statistic for ES forecasts."""
    r = as_array(returns, "returns")
    v = np.asarray(var_forecasts, dtype=float)
    e = np.asarray(es_forecasts, dtype=float)
    require(len(r) == len(v) == len(e), "inputs must align")
    valid = np.isfinite(v) & np.isfinite(e) & (e > 0)
    r, v, e = r[valid], v[valid], e[valid]
    exc = -r > v
    n = len(r)
    require(n > 0, "no valid forecasts")
    alpha = float(exc.mean()) if exc.any() else 1e-9
    z1 = float(np.sum(exc * (-r) / e) / max(exc.sum(), 1) - 1) if exc.any() else 0.0
    return {"z1": z1, "exceptions": int(exc.sum()), "observations": n,
            "average_loss_beyond_var": float(-r[exc].mean()) if exc.any() else 0.0,
            "average_es_forecast": float(e[exc].mean()) if exc.any() else float(e.mean()),
            "observed_alpha": alpha}


def backtest_var_model(returns: ArrayLike, *, window: int = 250, confidence: float = 0.99,
                       method: str = "historical") -> dict[str, Any]:
    """Generate rolling VaR forecasts and run the standard backtest battery."""
    r = as_array(returns, "returns", min_length=window + 50)
    forecasts = rolling_var(r, window, confidence, method)
    exc = var_exceptions(r, forecasts)[window:]
    test_returns = r[window:]
    return {
        "method": method,
        "confidence": confidence,
        "kupiec": kupiec_pof_test(exc, confidence),
        "independence": christoffersen_independence_test(exc),
        "conditional_coverage": christoffersen_conditional_coverage(exc, confidence),
        "traffic_light": basel_traffic_light(int(exc[-250:].sum()), min(250, len(exc)), confidence),
        "exception_dates_index": (np.where(exc)[0] + window).tolist(),
        "average_var": float(np.nanmean(forecasts[window:])),
        "realized_volatility": float(test_returns.std(ddof=1)),
    }


# =============================================================================
# SECTION 45. DRAWDOWN ANALYTICS
# =============================================================================


@dataclass
class DrawdownEpisode(ResultBase):
    peak_index: int
    trough_index: int
    recovery_index: Optional[int]
    depth: float
    length_to_trough: int
    recovery_length: Optional[int]
    total_length: Optional[int]


def drawdown_series(returns: ArrayLike) -> np.ndarray:
    """Percentage drawdown from the running peak (0 at highs, negative otherwise)."""
    wealth = wealth_index(returns)
    return wealth / np.maximum.accumulate(wealth) - 1.0


def max_drawdown(returns: ArrayLike) -> dict[str, Any]:
    """Maximum drawdown with peak, trough and recovery indices (wealth index positions)."""
    wealth = wealth_index(returns)
    peaks = np.maximum.accumulate(wealth)
    dd = wealth / peaks - 1
    trough = int(np.argmin(dd))
    peak = int(np.argmax(wealth[: trough + 1]))
    recovery = None
    for i in range(trough, len(wealth)):
        if wealth[i] >= wealth[peak]:
            recovery = i
            break
    return {"max_drawdown": float(dd[trough]), "peak_index": peak, "trough_index": trough,
            "recovery_index": recovery, "duration_to_trough": trough - peak,
            "recovery_duration": None if recovery is None else recovery - trough}


def drawdown_episodes(returns: ArrayLike, min_depth: float = 0.0) -> list[DrawdownEpisode]:
    """Every distinct drawdown episode deeper than ``min_depth`` (sorted by depth)."""
    wealth = wealth_index(returns)
    episodes: list[DrawdownEpisode] = []
    peak_idx = 0
    in_dd = False
    trough_idx = 0
    for i in range(1, len(wealth)):
        if wealth[i] >= wealth[peak_idx]:
            if in_dd:
                depth = wealth[trough_idx] / wealth[peak_idx] - 1
                if depth <= -min_depth:
                    episodes.append(DrawdownEpisode(peak_idx, trough_idx, i, float(depth), trough_idx - peak_idx,
                                                    i - trough_idx, i - peak_idx))
                in_dd = False
            peak_idx = i
        else:
            if not in_dd:
                in_dd = True
                trough_idx = i
            elif wealth[i] < wealth[trough_idx]:
                trough_idx = i
    if in_dd:
        depth = wealth[trough_idx] / wealth[peak_idx] - 1
        if depth <= -min_depth:
            episodes.append(DrawdownEpisode(peak_idx, trough_idx, None, float(depth), trough_idx - peak_idx,
                                            None, None))
    return sorted(episodes, key=lambda e: e.depth)


def drawdown_statistics(returns: ArrayLike, periods: Union[int, str] = "daily") -> dict[str, Any]:
    """Summary of drawdown behaviour including pain index and conditional drawdown."""
    dd = drawdown_series(returns)
    episodes = drawdown_episodes(returns)
    depths = np.array([e.depth for e in episodes]) if episodes else np.array([0.0])
    lengths = [e.total_length for e in episodes if e.total_length is not None]
    mdd = max_drawdown(returns)
    worst5 = np.sort(depths)[: max(1, int(math.ceil(len(depths) * 0.05)))]
    ann = annualized_return(returns, periods)
    return {
        "max_drawdown": mdd["max_drawdown"],
        "current_drawdown": float(dd[-1]),
        "average_drawdown": float(depths.mean()),
        "pain_index": float(-dd.mean()),
        "pain_ratio": safe_divide(ann, float(-dd.mean())),
        "conditional_drawdown_5pct": float(worst5.mean()),
        "episodes": len(episodes),
        "average_recovery_periods": float(np.mean(lengths)) if lengths else None,
        "longest_drawdown_periods": int(max(lengths)) if lengths else None,
        "time_underwater_pct": float((dd < 0).mean()),
        "sterling_ratio": safe_divide(ann, abs(float(depths.mean())) + 0.10),
        "burke_ratio": safe_divide(ann, float(math.sqrt(np.sum(depths**2)))),
    }


def drawdown_at_risk(returns: ArrayLike, confidence: float = 0.95, horizon: int = 252, simulations: int = 2_000,
                     block_size: int = 10, seed: Optional[int] = None) -> dict[str, float]:
    """Distribution of maximum drawdown over a horizon via block bootstrap."""
    paths = bootstrap_paths(returns, horizon, simulations, block_size=block_size, seed=seed)
    wealth = np.cumprod(1 + paths, axis=1)
    wealth = np.concatenate([np.ones((simulations, 1)), wealth], axis=1)
    mdd = (wealth / np.maximum.accumulate(wealth, axis=1) - 1).min(axis=1)
    return {"median_max_drawdown": float(np.median(mdd)),
            "drawdown_at_risk": float(np.quantile(mdd, 1 - confidence)),
            "expected_worst_drawdown": float(mdd[mdd <= np.quantile(mdd, 1 - confidence)].mean())}


def recovery_time_estimate(drawdown: float, expected_return: float, periods: Union[int, str] = "daily") -> float:
    """Periods needed to recover a drawdown at a constant annual expected return."""
    require(-1 < drawdown <= 0, "drawdown must lie in (-100%, 0]")
    if drawdown == 0:
        return 0.0
    require(expected_return > 0, "expected return must be positive to recover")
    per = deannualize_return(expected_return, periods_per_year(periods))
    return math.log(1 / (1 + drawdown)) / math.log1p(per)


# =============================================================================
# SECTION 46. STRESS TESTING
# =============================================================================


@dataclass
class StressScenario(ResultBase):
    """Factor or asset-class shocks applied instantaneously.

    ``shocks`` maps a risk factor (asset class, sector, symbol or
    ``rates_bp``/``fx_usd``/``vol_points``) to a return shock (or basis
    point move for rates).
    """

    name: str
    shocks: dict[str, float]
    description: str = ""
    historical: bool = False


HISTORICAL_STRESS_SCENARIOS: list[StressScenario] = [
    StressScenario("Global Financial Crisis (2008)",
                   {"equity": -0.50, "fixed_income": 0.06, "real_assets": -0.35, "commodity": -0.45,
                    "crypto": 0.0, "credit": -0.25, "Financials": -0.75, "rates_bp": -200.0},
                   "Peak-to-trough moves from Oct 2007 to Mar 2009.", True),
    StressScenario("COVID-19 Crash (2020)",
                   {"equity": -0.34, "fixed_income": 0.03, "real_assets": -0.40, "commodity": -0.30,
                    "crypto": -0.50, "Energy": -0.55, "Industrials": -0.40, "rates_bp": -150.0},
                   "February to March 2020 drawdown.", True),
    StressScenario("Dot-com Bust (2000-2002)",
                   {"equity": -0.49, "fixed_income": 0.10, "Technology": -0.78, "commodity": 0.05,
                    "rates_bp": -450.0}, "Mar 2000 to Oct 2002.", True),
    StressScenario("2022 Inflation Shock",
                   {"equity": -0.25, "fixed_income": -0.17, "Technology": -0.35, "crypto": -0.65,
                    "commodity": 0.20, "rates_bp": 300.0}, "Rate hiking cycle of 2022.", True),
    StressScenario("1987 Black Monday",
                   {"equity": -0.22, "fixed_income": 0.02, "rates_bp": -50.0}, "Single-day crash of Oct 19 1987.", True),
    StressScenario("Taper Tantrum (2013)",
                   {"equity": -0.06, "fixed_income": -0.05, "real_assets": -0.12, "rates_bp": 100.0},
                   "May-June 2013 bond sell-off.", True),
]


def hypothetical_scenarios() -> list[StressScenario]:
    """Forward-looking hypothetical shocks maintained by the risk team."""
    return [
        StressScenario("Equity -20%", {"equity": -0.20}, "Broad equity sell-off."),
        StressScenario("Rates +200bp", {"rates_bp": 200.0, "equity": -0.08, "real_assets": -0.10},
                       "Parallel shift up in yields."),
        StressScenario("USD +10%", {"fx_usd": 0.10, "commodity": -0.08}, "Broad dollar strength."),
        StressScenario("Credit spreads +300bp", {"credit": -0.12, "equity": -0.15, "fixed_income": -0.03},
                       "Credit event with flight to quality."),
        StressScenario("Crypto winter", {"crypto": -0.70, "Technology": -0.10}, "Collapse in digital assets."),
        StressScenario("Oil shock +50%", {"commodity": 0.35, "Energy": 0.25, "Consumer Discretionary": -0.12,
                                          "equity": -0.05}, "Supply disruption."),
    ]


def _holding_shock(holding: Holding, scenario: StressScenario, duration: Optional[float] = None) -> float:
    shocks = scenario.shocks
    for key in (holding.symbol, holding.sector, holding.asset_class):
        if key in shocks:
            base = shocks[key]
            break
    else:
        base = 0.0
    if holding.asset_class == "fixed_income" and "rates_bp" in shocks:
        dur = duration if duration is not None else 6.0
        base_rate = -dur * shocks["rates_bp"] / 1e4
        base = base_rate if holding.symbol not in shocks else base
    if "fx_usd" in shocks and holding.currency != "USD":
        base = (1 + base) * (1 - shocks["fx_usd"]) - 1
    if holding.beta is not None and holding.asset_class == "equity" and holding.symbol not in shocks \
            and holding.sector not in shocks and "equity" in shocks:
        base = holding.beta * shocks["equity"]
    return base


def run_stress_test(portfolio: Portfolio, scenario: StressScenario,
                    durations: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Apply a scenario to every holding and report the P&L."""
    total = portfolio.total_value
    require(total > 0, "portfolio value must be positive")
    rows = []
    pnl_total = 0.0
    for h in portfolio.holdings:
        shock = _holding_shock(h, scenario, (durations or {}).get(h.symbol))
        pnl = h.market_value * shock
        pnl_total += pnl
        rows.append({"symbol": h.symbol, "asset_class": h.asset_class, "sector": h.sector,
                     "market_value": h.market_value, "shock": shock, "pnl": pnl})
    rows.sort(key=lambda r: r["pnl"])
    return {"scenario": scenario.name, "description": scenario.description, "pnl": pnl_total,
            "return": pnl_total / total, "post_stress_value": total + pnl_total,
            "worst_positions": rows[:5], "positions": rows}


def stress_test_suite(portfolio: Portfolio, scenarios: Optional[Sequence[StressScenario]] = None,
                      durations: Optional[Mapping[str, float]] = None) -> list[dict[str, Any]]:
    """Run historical and hypothetical scenarios, worst first."""
    scs = list(scenarios) if scenarios is not None else HISTORICAL_STRESS_SCENARIOS + hypothetical_scenarios()
    results = [run_stress_test(portfolio, s, durations) for s in scs]
    return sorted(results, key=lambda r: r["return"])


def historical_replay(weights: ArrayLike, asset_returns: Any, window_start: int, window_end: int) -> dict[str, Any]:
    """Replay a historical window of asset returns on today's weights."""
    w = as_array(weights, "weights")
    r = as_matrix(asset_returns, "asset_returns", min_rows=2)
    require(0 <= window_start < window_end <= r.shape[0], "invalid replay window")
    port = r[window_start:window_end] @ w
    wealth = np.cumprod(1 + port)
    return {"cumulative_return": float(wealth[-1] - 1), "max_drawdown": float(max_drawdown(port)["max_drawdown"]),
            "worst_day": float(port.min()), "path": wealth.tolist()}


def reverse_stress_test(portfolio: Portfolio, loss_threshold: float, factor: str = "equity",
                        bounds: tuple[float, float] = (-0.99, 0.0)) -> dict[str, Any]:
    """Find the shock to one factor that produces a given portfolio loss."""
    require(0 < loss_threshold < 1, "loss threshold must be a fraction in (0, 1)")

    def gap(shock: float) -> float:
        return run_stress_test(portfolio, StressScenario("reverse", {factor: shock}))["return"] + loss_threshold

    lo, hi = bounds
    if gap(lo) * gap(hi) > 0:
        return {"factor": factor, "found": False,
                "message": f"no {factor} shock within bounds produces a {loss_threshold:.0%} loss"}
    shock = float(sopt.brentq(gap, lo, hi))
    return {"factor": factor, "found": True, "required_shock": shock, "loss_threshold": loss_threshold}


def correlation_stress(cov: Any, stressed_correlation: float = 0.9, vol_multiplier: float = 1.5) -> np.ndarray:
    """Covariance with correlations pushed towards a crisis level and vols scaled."""
    c = as_matrix(cov, "cov", square=True)
    vols = np.sqrt(np.diag(c)) * vol_multiplier
    corr = correlation_from_covariance(c)
    stressed = corr + (stressed_correlation - corr) * (1 - np.eye(len(vols)))
    stressed = np.where(np.eye(len(vols)) == 1, 1.0, np.maximum(corr, stressed))
    return nearest_psd(stressed * np.outer(vols, vols))


def sensitivity_ladder(portfolio: Portfolio, factor: str = "equity",
                       shocks: Sequence[float] = (-0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2)) -> list[dict[str, float]]:
    """Portfolio P&L across a ladder of shocks to one factor."""
    return [{"shock": s, **{k: v for k, v in run_stress_test(portfolio, StressScenario("ladder", {factor: s})).items()
                            if k in ("pnl", "return")}} for s in shocks]


# =============================================================================
# SECTION 47. LIQUIDITY RISK
# =============================================================================


def days_to_liquidate(quantity: float, adv: float, participation: float = 0.2) -> float:
    """Trading days needed to exit a position at a share of average daily volume."""
    ensure_positive(adv, "adv")
    ensure_in_range(participation, 1e-6, 1.0, "participation")
    return abs(quantity) / (adv * participation)


def liquidity_profile(portfolio: Portfolio, participation: float = 0.2,
                      buckets: Sequence[int] = (1, 5, 20, 60)) -> dict[str, Any]:
    """Share of portfolio value that can be liquidated within each horizon."""
    total = portfolio.invested_value
    require(total > 0, "portfolio has no invested value")
    rows = []
    liquid_by_bucket = {b: 0.0 for b in buckets}
    unknown = 0.0
    for h in portfolio.holdings:
        if not h.adv:
            unknown += abs(h.market_value)
            rows.append({"symbol": h.symbol, "days_to_liquidate": None, "market_value": h.market_value})
            continue
        days = days_to_liquidate(h.quantity, h.adv, participation)
        rows.append({"symbol": h.symbol, "days_to_liquidate": days, "market_value": h.market_value})
        for b in buckets:
            liquid_by_bucket[b] += abs(h.market_value) * min(1.0, b / days)
    gross = sum(abs(h.market_value) for h in portfolio.holdings)
    return {
        "participation": participation,
        "liquidity_buckets": {f"{b}d": v / gross for b, v in liquid_by_bucket.items()},
        "unknown_liquidity_share": unknown / gross,
        "positions": sorted(rows, key=lambda r: -(r["days_to_liquidate"] or 0)),
        "weighted_days_to_liquidate": float(sum((r["days_to_liquidate"] or 0) * abs(r["market_value"]) for r in rows) / gross),
    }


def liquidity_adjusted_var(var_amount: float, position_value: float, spread: float, spread_volatility: float = 0.0,
                           confidence_multiplier: float = 2.33) -> dict[str, float]:
    """Bangia et al. LVaR: VaR plus half the (stressed) bid-ask spread cost."""
    cost = 0.5 * position_value * (spread + confidence_multiplier * spread_volatility)
    return {"var": var_amount, "liquidity_cost": cost, "lvar": var_amount + cost,
            "liquidity_share": safe_divide(cost, var_amount + cost)}


def market_impact_cost(order_value: float, adv_value: float, daily_volatility: float,
                       coefficient: float = 0.1) -> dict[str, float]:
    """Square-root market impact model: cost = c * sigma * sqrt(Q / ADV)."""
    ensure_positive(adv_value, "adv_value")
    participation = abs(order_value) / adv_value
    impact = coefficient * daily_volatility * math.sqrt(participation)
    return {"participation": participation, "impact_pct": impact, "impact_cost": impact * abs(order_value)}


def amihud_illiquidity(returns: ArrayLike, dollar_volume: ArrayLike) -> float:
    """Amihud (2002) ratio: mean |r| / dollar volume (scaled by 1e6)."""
    r = as_array(returns, "returns")
    v = as_array(dollar_volume, "dollar_volume")
    ensure_same_length(r, v, names=["returns", "dollar_volume"])
    require(bool(np.all(v > 0)), "dollar volume must be positive")
    return float(np.mean(np.abs(r) / v) * 1e6)


def roll_spread_estimate(prices: ArrayLike) -> float:
    """Roll (1984) effective spread from negative serial covariance of price changes."""
    dp = np.diff(as_array(prices, "prices", min_length=10))
    cov = float(np.cov(dp[1:], dp[:-1])[0, 1])
    return 2 * math.sqrt(-cov) if cov < 0 else 0.0


def funding_liquidity_coverage(liquid_assets: float, stressed_outflows_30d: float) -> dict[str, Any]:
    """Liquidity coverage ratio style metric."""
    ensure_positive(stressed_outflows_30d, "stressed_outflows_30d")
    lcr = liquid_assets / stressed_outflows_30d
    return {"coverage_ratio": lcr, "compliant": lcr >= 1.0,
            "buffer": liquid_assets - stressed_outflows_30d}


# =============================================================================
# SECTION 48. MARKET RISK
# =============================================================================


def factor_exposures(asset_returns: Any, factor_returns: Any, *, asset_names: Optional[Sequence[str]] = None,
                     factor_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Regression betas of each asset on a set of factors (rows = assets)."""
    a = as_matrix(asset_returns, "asset_returns", min_rows=10)
    f = as_matrix(factor_returns, "factor_returns", min_rows=10)
    require(a.shape[0] == f.shape[0], "asset and factor returns must align")
    an = list(asset_names) if asset_names else [f"asset_{i + 1}" for i in range(a.shape[1])]
    fn = list(factor_names) if factor_names else [f"factor_{j + 1}" for j in range(f.shape[1])]
    x = np.column_stack([np.ones(len(f)), f])
    beta, *_ = np.linalg.lstsq(x, a, rcond=None)
    resid = a - x @ beta
    out = pd.DataFrame(beta[1:].T, index=an, columns=fn)
    out["alpha"] = beta[0]
    out["idiosyncratic_vol"] = resid.std(axis=0, ddof=x.shape[1]) * math.sqrt(TRADING_DAYS_PER_YEAR)
    return out


def factor_risk_decomposition(weights: ArrayLike, exposures: Any, factor_cov: Any,
                              specific_variance: ArrayLike, *, factor_names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Split portfolio variance into factor and specific risk (Barra style)."""
    w = as_array(weights, "weights")
    b = as_matrix(exposures, "exposures")
    fc = as_matrix(factor_cov, "factor_cov", square=True)
    s = as_array(specific_variance, "specific_variance")
    require(b.shape == (len(w), fc.shape[0]) and len(s) == len(w), "dimension mismatch")
    port_exp = b.T @ w
    factor_var = float(port_exp @ fc @ port_exp)
    spec_var = float(np.sum(w**2 * s))
    total = factor_var + spec_var
    contrib = port_exp * (fc @ port_exp)
    names = list(factor_names) if factor_names else [f"factor_{j + 1}" for j in range(fc.shape[0])]
    return {"total_volatility": math.sqrt(total), "factor_volatility": math.sqrt(factor_var),
            "specific_volatility": math.sqrt(spec_var), "factor_share": factor_var / total,
            "portfolio_exposures": dict(zip(names, port_exp.tolist())),
            "factor_contributions_pct": dict(zip(names, (contrib / total).tolist()))}


def rate_sensitivity(portfolio_duration: float, portfolio_value: float, convexity: float = 0.0,
                     shifts_bp: Sequence[float] = (-200, -100, -50, -25, 25, 50, 100, 200)) -> list[dict[str, float]]:
    """P&L of a fixed income book across parallel yield shifts."""
    rows = []
    for bp in shifts_bp:
        dy = bp / 1e4
        pct = -portfolio_duration * dy + 0.5 * convexity * dy**2
        rows.append({"shift_bp": float(bp), "return": pct, "pnl": pct * portfolio_value})
    return rows


def key_rate_durations(cash_flow_times: ArrayLike, cash_flows: ArrayLike, zero_curve: Mapping[float, float],
                       key_rates: Sequence[float] = (1, 2, 5, 10, 30), bump_bp: float = 1.0) -> dict[float, float]:
    """Key rate durations using triangular bumps of an annually compounded zero curve."""
    t = as_array(cash_flow_times, "times")
    cf = as_array(cash_flows, "cash_flows")
    tenors = sorted(zero_curve)
    rates = [zero_curve[k] for k in tenors]

    def price(bumped: Callable[[float], float]) -> float:
        return float(sum(c / (1 + bumped(x)) ** x for x, c in zip(t, cf)))

    base = price(lambda x: linear_interpolate(x, tenors, rates))
    keys = list(key_rates)
    out = {}
    for i, k in enumerate(keys):
        left = keys[i - 1] if i > 0 else None
        right = keys[i + 1] if i + 1 < len(keys) else None

        def weight(x: float, k=k, left=left, right=right) -> float:
            if x == k:
                return 1.0
            if x < k:
                return 1.0 if left is None else max(0.0, (x - left) / (k - left))
            return 1.0 if right is None else max(0.0, (right - x) / (right - k))

        up = price(lambda x: linear_interpolate(x, tenors, rates) + weight(x) * bump_bp / 1e4)
        down = price(lambda x: linear_interpolate(x, tenors, rates) - weight(x) * bump_bp / 1e4)
        out[float(k)] = (down - up) / (2 * base * bump_bp / 1e4)
    return out


def option_book_greeks(positions: Sequence[Mapping[str, Any]], *, rate: float = 0.04) -> dict[str, float]:
    """Aggregate Black-Scholes Greeks of an option book.

    Each position: spot, strike, t, vol, type, quantity, multiplier (default 100).
    """
    totals = defaultdict(float)
    for pos in positions:
        g = black_scholes_greeks(pos["spot"], pos["strike"], pos["t"], rate, pos["vol"], pos.get("type", "call"),
                                 pos.get("dividend", 0.0))
        scale = float(pos.get("quantity", 1)) * float(pos.get("multiplier", 100))
        totals["delta_shares"] += g.delta * scale
        totals["dollar_delta"] += g.delta * scale * pos["spot"]
        totals["gamma"] += g.gamma * scale
        totals["dollar_gamma_1pct"] += 0.5 * g.gamma * scale * (0.01 * pos["spot"]) ** 2
        totals["vega_per_vol_point"] += g.vega * scale / 100
        totals["theta_per_day"] += g.theta * scale / 365
        totals["market_value"] += g.price * scale
    return dict(totals)


def delta_gamma_var(dollar_delta: float, gamma_dollar: float, daily_vol: float, confidence: float = 0.99) -> dict[str, float]:
    """Delta-gamma (Cornish-Fisher) VaR of an option position for a 1-day horizon.

    ``gamma_dollar`` is d2V/dS2 * S^2 so that dV = delta*S*r + 0.5*gamma*S^2*r^2.
    """
    mean = 0.5 * gamma_dollar * daily_vol**2
    var = (dollar_delta * daily_vol) ** 2 + 0.5 * (gamma_dollar * daily_vol**2) ** 2
    sd = math.sqrt(var)
    skew = (3 * dollar_delta**2 * gamma_dollar * daily_vol**4 + gamma_dollar**3 * daily_vol**6) / sd**3 if sd > 0 else 0.0
    z = cornish_fisher_quantile(1 - confidence, skew, 0.0)
    return {"delta_normal_var": -sstats.norm.ppf(1 - confidence) * abs(dollar_delta) * daily_vol,
            "delta_gamma_var": float(-(mean + z * sd)), "skewness": skew}


def beta_adjusted_exposure(portfolio: Portfolio) -> dict[str, float]:
    """Net and gross exposure scaled by each holding's beta (missing beta = 1)."""
    total = portfolio.total_value
    net = sum(h.market_value * (h.beta if h.beta is not None else 1.0) for h in portfolio.holdings)
    gross = sum(abs(h.market_value) * abs(h.beta if h.beta is not None else 1.0) for h in portfolio.holdings)
    return {"beta_adjusted_net": net / total, "beta_adjusted_gross": gross / total,
            "portfolio_beta": net / portfolio.invested_value if portfolio.invested_value else 0.0}


def hedge_ratio_futures(portfolio_beta_value: float, portfolio_value: float, futures_price: float,
                        multiplier: float = 50.0, target_beta: float = 0.0) -> dict[str, float]:
    """Number of index futures contracts to move portfolio beta to a target."""
    ensure_positive(futures_price, "futures_price")
    contracts = (target_beta - portfolio_beta_value) * portfolio_value / (futures_price * multiplier)
    return {"contracts": contracts, "rounded_contracts": float(round(contracts)),
            "notional": contracts * futures_price * multiplier}


def minimum_variance_hedge_ratio(spot_returns: ArrayLike, hedge_returns: ArrayLike) -> dict[str, float]:
    """h* = Cov(S, F) / Var(F) and the variance reduction it achieves."""
    s = as_array(spot_returns, "spot_returns", min_length=5)
    f = as_array(hedge_returns, "hedge_returns", min_length=5)
    ensure_same_length(s, f, names=["spot", "hedge"])
    h = float(np.cov(s, f, ddof=1)[0, 1] / np.var(f, ddof=1))
    hedged = s - h * f
    return {"hedge_ratio": h, "hedge_effectiveness": float(1 - hedged.var(ddof=1) / s.var(ddof=1))}


# =============================================================================
# SECTION 49. CONCENTRATION RISK
# =============================================================================


def herfindahl_index(weights: ArrayLike) -> float:
    """Herfindahl-Hirschman index of absolute weights (normalised to sum to one)."""
    w = np.abs(as_array(weights, "weights"))
    require(w.sum() > 0, "weights sum to zero")
    w = w / w.sum()
    return float(np.sum(w**2))


def effective_number_of_holdings(weights: ArrayLike) -> float:
    """1 / HHI."""
    return 1.0 / herfindahl_index(weights)


def gini_coefficient(weights: ArrayLike) -> float:
    """Gini coefficient of position sizes (0 = equal, 1 = single position)."""
    w = np.sort(np.abs(as_array(weights, "weights")))
    n = len(w)
    require(w.sum() > 0, "weights sum to zero")
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * w) / (n * w.sum())) - (n + 1) / n)


def top_n_concentration(weights: Mapping[str, float], n: int = 10) -> dict[str, Any]:
    """Share of the portfolio in the n largest positions."""
    ranked = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
    gross = sum(abs(v) for _, v in ranked)
    require(gross > 0, "weights sum to zero")
    top = ranked[:n]
    return {"n": n, "share": sum(abs(v) for _, v in top) / gross, "positions": top}


def concentration_report(portfolio: Portfolio, *, single_name_limit: float = 0.10, sector_limit: float = 0.30,
                         country_limit: float = 0.60) -> dict[str, Any]:
    """Concentration metrics and limit breaches for a portfolio."""
    weights = portfolio.weights()
    w = np.array(list(weights.values()))
    breaches = []
    for sym, wt in weights.items():
        if abs(wt) > single_name_limit:
            breaches.append({"type": "single_name", "name": sym, "weight": wt, "limit": single_name_limit})
    sectors = portfolio.group_weights("sector")
    for sec, wt in sectors.items():
        if abs(wt) > sector_limit:
            breaches.append({"type": "sector", "name": sec, "weight": wt, "limit": sector_limit})
    countries = portfolio.group_weights("country")
    for ctry, wt in countries.items():
        if abs(wt) > country_limit:
            breaches.append({"type": "country", "name": ctry, "weight": wt, "limit": country_limit})
    return {
        "hhi": herfindahl_index(w),
        "effective_holdings": effective_number_of_holdings(w),
        "gini": gini_coefficient(w) if len(w) > 1 else 1.0,
        "top_5": top_n_concentration(weights, 5),
        "top_10": top_n_concentration(weights, 10),
        "sector_hhi": herfindahl_index(list(sectors.values())),
        "sector_weights": sectors,
        "country_weights": countries,
        "limit_breaches": breaches,
        "status": "breach" if breaches else "within limits",
    }


def issuer_concentration(exposures: Mapping[str, float], capital: float, limit: float = 0.25) -> list[dict[str, Any]]:
    """Large exposure check: issuer exposure as a share of capital."""
    ensure_positive(capital, "capital")
    rows = [{"issuer": k, "exposure": v, "share_of_capital": v / capital, "breach": v / capital > limit}
            for k, v in exposures.items()]
    return sorted(rows, key=lambda r: -r["share_of_capital"])


def granularity_adjustment(exposures: ArrayLike, pd_: float = 0.02, lgd: float = 0.45) -> float:
    """Simplified Gordy granularity add-on proportional to the exposure HHI."""
    hhi = herfindahl_index(exposures)
    return float(0.5 * hhi * lgd * (1 + pd_) * 4.83 * pd_ ** 0.5)


# =============================================================================
# SECTION 50. EXPOSURE ANALYSIS
# =============================================================================


def exposure_breakdown(portfolio: Portfolio, attribute: str) -> list[dict[str, float]]:
    """Long, short, gross and net exposure by an attribute, as shares of NAV."""
    require(attribute in {"asset_class", "sector", "country", "currency"}, f"cannot group by '{attribute}'")
    nav = portfolio.total_value
    require(nav > 0, "portfolio NAV must be positive")
    groups: dict[str, dict[str, float]] = defaultdict(lambda: {"long": 0.0, "short": 0.0})
    for h in portfolio.holdings:
        key = getattr(h, attribute)
        if h.market_value >= 0:
            groups[key]["long"] += h.market_value
        else:
            groups[key]["short"] += h.market_value
    rows = []
    for key, g in groups.items():
        rows.append({"group": key, "long": g["long"] / nav, "short": g["short"] / nav,
                     "gross": (g["long"] - g["short"]) / nav, "net": (g["long"] + g["short"]) / nav})
    return sorted(rows, key=lambda r: -r["gross"])


def exposure_summary(portfolio: Portfolio) -> dict[str, Any]:
    """Headline exposures used by the risk dashboard."""
    nav = portfolio.total_value
    require(nav > 0, "portfolio NAV must be positive")
    longs = sum(h.market_value for h in portfolio.holdings if h.market_value > 0)
    shorts = sum(h.market_value for h in portfolio.holdings if h.market_value < 0)
    return {
        "nav": nav,
        "long_exposure": longs / nav,
        "short_exposure": shorts / nav,
        "gross_exposure": (longs - shorts) / nav,
        "net_exposure": (longs + shorts) / nav,
        "cash_share": portfolio.cash / nav,
        "leverage": (longs - shorts) / nav,
        "long_short_ratio": safe_divide(longs, abs(shorts), float("inf")),
        "by_asset_class": exposure_breakdown(portfolio, "asset_class"),
        "by_sector": exposure_breakdown(portfolio, "sector"),
        "by_country": exposure_breakdown(portfolio, "country"),
        "by_currency": exposure_breakdown(portfolio, "currency"),
        **beta_adjusted_exposure(portfolio),
    }


def currency_exposure(portfolio: Portfolio, hedges: Optional[Mapping[str, float]] = None) -> list[dict[str, float]]:
    """Unhedged and hedged currency exposure relative to the base currency."""
    nav = portfolio.total_value
    hedge = hedges or {}
    gross: dict[str, float] = defaultdict(float)
    for h in portfolio.holdings:
        gross[h.currency] += h.market_value
    gross[portfolio.base_currency] += portfolio.cash
    rows = []
    for ccy, value in gross.items():
        hedged = hedge.get(ccy, 0.0)
        rows.append({"currency": ccy, "exposure": value / nav, "hedge": hedged / nav,
                     "net_exposure": (value - hedged) / nav, "is_base": ccy == portfolio.base_currency})
    return sorted(rows, key=lambda r: -abs(r["net_exposure"]))


def style_exposures(holdings_characteristics: pd.DataFrame, weights: Mapping[str, float],
                    universe: Optional[pd.DataFrame] = None) -> dict[str, float]:
    """Weighted z-score exposures to style characteristics (value, size, momentum...).

    ``holdings_characteristics`` is indexed by symbol with one column per
    characteristic; z-scores use ``universe`` statistics when provided.
    """
    ref = universe if universe is not None else holdings_characteristics
    mu, sd = ref.mean(), ref.std(ddof=0).replace(0, 1.0)
    z = (holdings_characteristics - mu) / sd
    w = pd.Series(weights, dtype=float).reindex(z.index).fillna(0.0)
    require(abs(w.sum()) > EPSILON, "weights do not cover any holding")
    return {col: float((z[col] * w).sum() / w.abs().sum()) for col in z.columns}


def look_through_exposure(fund_holdings: Mapping[str, Mapping[str, float]], fund_weights: Mapping[str, float]) -> dict[str, float]:
    """Aggregate underlying exposures of funds-of-funds via look-through."""
    out: dict[str, float] = defaultdict(float)
    for fund, w in fund_weights.items():
        require(fund in fund_holdings, f"no look-through data for fund '{fund}'")
        for name, inner in fund_holdings[fund].items():
            out[name] += w * inner
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def exposure_limits_check(summary: Mapping[str, Any], limits: Mapping[str, float]) -> list[dict[str, Any]]:
    """Compare headline exposures with a limits dictionary (e.g. gross_exposure: 2.0)."""
    breaches = []
    for key, limit in limits.items():
        value = summary.get(key)
        if value is None:
            continue
        if abs(float(value)) > limit:
            breaches.append({"metric": key, "value": float(value), "limit": float(limit)})
    return breaches


# =============================================================================
# SECTION 51. RISK REPORTING
# =============================================================================


@dataclass
class RiskLimits(ResultBase):
    var_99_pct: float = 0.05
    max_drawdown: float = 0.25
    gross_exposure: float = 1.5
    single_name: float = 0.10
    sector: float = 0.30
    tracking_error: float = 0.06
    beta_range: tuple[float, float] = (0.7, 1.3)


@dataclass
class RiskReport(ResultBase):
    portfolio: str
    as_of: str
    nav: float
    volatility: float
    var: dict[str, VaRResult]
    expected_shortfall_99: float
    drawdown: dict[str, Any]
    exposures: dict[str, Any]
    concentration: dict[str, Any]
    stress_tests: list[dict[str, Any]]
    liquidity: Optional[dict[str, Any]]
    risk_contributions: dict[str, float]
    limit_breaches: list[dict[str, Any]]
    risk_score: float
    risk_rating: str
    commentary: list[str]


def _risk_rating(score: float) -> str:
    if score >= 80:
        return "very high"
    if score >= 60:
        return "high"
    if score >= 40:
        return "moderate"
    if score >= 20:
        return "low"
    return "very low"


def build_risk_report(
    portfolio: Portfolio,
    asset_returns: pd.DataFrame,
    *,
    benchmark_returns: Optional[ArrayLike] = None,
    limits: Optional[RiskLimits] = None,
    as_of: Optional[str] = None,
) -> RiskReport:
    """Aggregate every risk engine into a single report for a portfolio.

    ``asset_returns`` holds daily returns with one column per holding symbol.
    """
    lim = limits or RiskLimits()
    symbols = portfolio.symbols
    missing = [s for s in symbols if s not in asset_returns.columns]
    require(not missing, "asset returns are missing for some holdings", missing=missing)
    rets = asset_returns[symbols].dropna()
    require(len(rets) >= 60, "at least 60 return observations are required")
    w = portfolio.weight_vector(symbols) * portfolio.invested_value / portfolio.total_value
    port_ret = rets.to_numpy() @ w
    nav = portfolio.total_value
    cov = np.cov(rets.to_numpy(), rowvar=False) * TRADING_DAYS_PER_YEAR
    cov = np.atleast_2d(cov)
    vol = portfolio_volatility(w, cov)
    var95 = historical_var(port_ret, 0.95, 1, nav)
    var99 = historical_var(port_ret, 0.99, 1, nav)
    pvar99 = parametric_var(port_ret, 0.99, 1, nav)
    dd = drawdown_statistics(port_ret)
    exposures = exposure_summary(portfolio)
    conc = concentration_report(portfolio, single_name_limit=lim.single_name, sector_limit=lim.sector)
    stress = stress_test_suite(portfolio)[:5]
    liq = liquidity_profile(portfolio) if any(h.adv for h in portfolio.holdings) else None
    try:
        rc = risk_contributions(w, cov)["percent"]
        rc_map = {s: float(v) for s, v in zip(symbols, rc)}
    except ValidationError:
        rc_map = {}
    breaches = list(conc["limit_breaches"])
    if var99.var > lim.var_99_pct:
        breaches.append({"type": "var_99", "value": var99.var, "limit": lim.var_99_pct})
    if abs(dd["max_drawdown"]) > lim.max_drawdown:
        breaches.append({"type": "max_drawdown", "value": dd["max_drawdown"], "limit": -lim.max_drawdown})
    if exposures["gross_exposure"] > lim.gross_exposure:
        breaches.append({"type": "gross_exposure", "value": exposures["gross_exposure"], "limit": lim.gross_exposure})
    commentary: list[str] = []
    if benchmark_returns is not None:
        b = as_array(benchmark_returns, "benchmark_returns")
        b = b[-len(port_ret):]
        te = tracking_error(port_ret[-len(b):], b)
        beta = estimate_beta(port_ret[-len(b):], b)["beta"]
        if te > lim.tracking_error:
            breaches.append({"type": "tracking_error", "value": te, "limit": lim.tracking_error})
        if not lim.beta_range[0] <= beta <= lim.beta_range[1]:
            breaches.append({"type": "beta", "value": beta, "limit": list(lim.beta_range)})
        commentary.append(f"Ex-post tracking error is {te:.1%} with a beta of {beta:.2f}.")
    # Composite 0-100 score: volatility, tail risk, drawdown and concentration.
    score = (
        clamp(vol / 0.40, 0, 1) * 35
        + clamp(var99.expected_shortfall / 0.08, 0, 1) * 25
        + clamp(abs(dd["max_drawdown"]) / 0.5, 0, 1) * 20
        + clamp(conc["hhi"] / 0.3, 0, 1) * 20
    )
    commentary.insert(0, f"Annualised volatility is {vol:.1%}; 1-day 99% VaR is {var99.var:.2%} of NAV "
                         f"({var99.var_amount:,.0f}).")
    worst = stress[0] if stress else None
    if worst:
        commentary.append(f"The worst stress scenario is '{worst['scenario']}' with a {worst['return']:.1%} loss.")
    if conc["limit_breaches"]:
        commentary.append(f"{len(conc['limit_breaches'])} concentration limit(s) are breached.")
    if rc_map:
        top = max(rc_map.items(), key=lambda kv: kv[1])
        commentary.append(f"{top[0]} contributes the most risk ({top[1]:.0%} of volatility).")
    return RiskReport(
        portfolio=portfolio.name,
        as_of=as_of or _dt.date.today().isoformat(),
        nav=nav,
        volatility=vol,
        var={"historical_95": var95, "historical_99": var99, "parametric_99": pvar99},
        expected_shortfall_99=var99.expected_shortfall,
        drawdown=dd,
        exposures=exposures,
        concentration=conc,
        stress_tests=[{k: v for k, v in s.items() if k != "positions"} for s in stress],
        liquidity=liq,
        risk_contributions=rc_map,
        limit_breaches=breaches,
        risk_score=float(score),
        risk_rating=_risk_rating(score),
        commentary=commentary,
    )


def risk_dashboard_payload(report: RiskReport) -> dict[str, Any]:
    """Compact JSON payload for the risk dashboard cards and charts."""
    return {
        "headline": {
            "nav": report.nav,
            "volatility": report.volatility,
            "var_99": report.var["historical_99"].var,
            "es_99": report.expected_shortfall_99,
            "max_drawdown": report.drawdown["max_drawdown"],
            "risk_score": report.risk_score,
            "risk_rating": report.risk_rating,
        },
        "risk_contributions": [{"symbol": k, "share": v} for k, v in report.risk_contributions.items()],
        "stress": [{"scenario": s["scenario"], "return": s["return"]} for s in report.stress_tests],
        "sectors": [{"sector": k, "weight": v} for k, v in report.concentration["sector_weights"].items()],
        "breaches": report.limit_breaches,
        "commentary": report.commentary,
    }
