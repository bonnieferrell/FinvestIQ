"""Reference validation, sentiment, hedging, stat-arb, changepoints, forecasting, lineage and data quality.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import itertools
import json
import math
import re
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import optimize as sopt
from scipy import stats as sstats

from .assistant import (
    COMPARISON_DIMENSIONS,
    guidance_extraction,
    keyword_frequencies,
    lexicon_sentiment,
    tokenize,
)
from .credit_rates import (
    merton_distance_to_default,
)
from .enterprise import (
    ReportFormat,
)
from .foundations import (
    DEFAULT_RISK_FREE_RATE,
    EPSILON,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    InsufficientDataError,
    OptimizationError,
    ResultBase,
    ValidationError,
    annuity_payment,
    as_array,
    as_matrix,
    business_days_between,
    cagr,
    clamp,
    ensure_in_range,
    ensure_positive,
    ensure_same_length,
    ensure_weights,
    irr,
    linear_interpolate,
    npv,
    parse_date,
    require,
    safe_divide,
    to_jsonable,
    zscore,
)
from .market import (
    MarketDataProvider,
    get_market_data_provider,
    market_breadth,
    sma,
)
from .portfolio import (
    OptimizationConstraints,
    OptimizationResult,
    Portfolio,
    global_minimum_variance_closed_form,
    maximum_sharpe_portfolio,
    mean_variance_optimize,
    performance_report,
    rebalance_orders,
    risk_parity_portfolio,
    simulate_rebalancing_policy,
)
from .quant_extensions import (
    validate_email,
)
from .risk import (
    max_drawdown,
    parametric_var,
)
from .simulation import (
    cointegration_test,
)
from .statements import (
    CashFlowStatement,
    CompanyFinancials,
    FinancialPeriod,
    IncomeStatement,
    validate_statements,
)
from .statistics import (
    annualized_return,
    annualized_volatility,
    log_returns,
    multiple_testing_adjust,
)
from .valuation import (
    OptionType,
    black_scholes_price,
    bond_price,
    bond_ytm,
    gordon_growth_value,
    h_model_value,
    macaulay_duration,
    modified_duration,
    treasury_stock_method,
)
from .wealth_alternatives import (
    progressive_tax,
)

# =============================================================================
# SECTION 102. REFERENCE VALIDATION HARNESS
# =============================================================================


@dataclass
class ReferenceCheck(ResultBase):
    name: str
    computed: float
    expected: float
    tolerance: float
    passed: bool
    source: str


def _check(name: str, computed: float, expected: float, tol: float, source: str) -> ReferenceCheck:
    return ReferenceCheck(name, float(computed), float(expected), tol,
                          bool(math.isfinite(computed) and abs(computed - expected) <= tol), source)


def run_reference_checks() -> dict[str, Any]:
    """Validate core algorithms against independently known textbook results.

    Each expected value is a closed-form or published reference figure, so a
    failure signals a regression in the engine.  Exposed through the health
    API so deployments can prove numerical correctness at start-up.
    """
    checks = [
        _check("Black-Scholes call (S=K=100, T=1, r=5%, vol=20%)", black_scholes_price(100, 100, 1, 0.05, 0.2),
               10.450583572185565, 1e-9, "Hull, Options Futures and Other Derivatives"),
        _check("Black-Scholes put via parity", black_scholes_price(100, 100, 1, 0.05, 0.2, OptionType.PUT),
               10.450583572185565 - 100 + 100 * math.exp(-0.05), 1e-9, "put-call parity"),
        _check("Bond price 5% coupon, 6% YTM, 10y semiannual", bond_price(1000, 0.05, 0.06, 10, 2), 925.6126, 1e-3,
               "closed-form annuity plus principal"),
        _check("Annuity payment 200k, 0.5%/month, 360 months", annuity_payment(200_000, 0.005, 360), 1199.1010503, 1e-6,
               "standard mortgage formula"),
        _check("IRR of [-1000, 300, 400, 500]", irr([-1000, 300, 400, 500]), 0.0889633947, 1e-8, "polynomial root"),
        _check("NPV at 10% of [-1000, 300, 400, 500]", npv(0.10, [-1000, 300, 400, 500]), -21.036814425244, 1e-8,
               "direct discounting"),
        _check("Gordon growth D0=2, r=10%, g=5%", gordon_growth_value(2, 0.10, 0.05), 42.0, 1e-12, "D0(1+g)/(r-g)"),
        _check("H-model D0=2, r=10%, gS=15%, gL=5%, H=2.5", h_model_value(2, 0.10, 0.15, 0.05, 2.5), 52.0, 1e-12,
               "Fuller-Hsia"),
        _check("Normal 99% one-day VaR, sigma=1%", parametric_var(mean=0, std=0.01, confidence=0.99).var,
               0.0232634787, 1e-9, "z(0.99) x sigma"),
        _check("Normal 99% expected shortfall, sigma=1%", parametric_var(mean=0, std=0.01, confidence=0.99).expected_shortfall,
               0.0266521422, 1e-9, "phi(z)/alpha x sigma"),
        _check("CAGR 100 to 121 over 2 years", cagr(100, 121, 2), 0.10, 1e-12, "geometric growth"),
        _check("Merton asset value (E=3, vol=80%, D=10, r=5%)",
               merton_distance_to_default(3, 0.8, 10, 0.05)["asset_value"], 12.40, 0.01, "Hull example 24.3"),
        _check("Macaulay duration 5% coupon, 6% YTM, 10y", macaulay_duration(1000, 0.05, 0.06, 10, 2), 7.895, 1e-3,
               "weighted average time of cash flows"),
        _check("Treasury stock method diluted shares", treasury_stock_method(100, 50, [(10, 30), (5, 60)])["diluted_shares"],
               104.0, 1e-12, "10 options at 30 with price 50 -> 4 net new shares"),
        _check("Progressive tax on 100k", progressive_tax(100_000, [(11_000, 0.10), (44_725, 0.12), (95_375, 0.22),
                                                                    (float("inf"), 0.24)])["tax"], 17_400.0, 1e-6,
               "bracket arithmetic"),
    ]
    gmv = global_minimum_variance_closed_form(np.array([[0.04, 0.0], [0.0, 0.01]]))
    checks.append(_check("GMV weight of the low-variance asset (independent assets)", gmv[1], 0.8, 1e-12,
                         "inverse-variance weights for uncorrelated assets"))
    rp = risk_parity_portfolio(np.array([[0.04, 0.0], [0.0, 0.01]]))
    checks.append(_check("Risk parity weight (uncorrelated 20%/10% vol assets)", rp.weights["asset_2"], 2 / 3, 1e-6,
                         "inverse-volatility for uncorrelated assets"))
    passed = sum(c.passed for c in checks)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


# =============================================================================
# SECTION 103. MARKET SENTIMENT INDICATORS
# =============================================================================


def put_call_ratio_signal(put_volume: ArrayLike, call_volume: ArrayLike, window: int = 10) -> dict[str, Any]:
    """Smoothed put/call ratio with contrarian interpretation."""
    p = as_array(put_volume, "put_volume", min_length=window)
    c = as_array(call_volume, "call_volume", min_length=window)
    ensure_same_length(p, c, names=["put_volume", "call_volume"])
    ratio = p / np.maximum(c, 1.0)
    smooth = pd.Series(ratio).rolling(window).mean().to_numpy()
    z = float(zscore(ratio[-252:])[-1]) if len(ratio) >= 20 else 0.0
    signal = "contrarian bullish (extreme fear)" if z > 1.5 else "contrarian bearish (complacency)" if z < -1.5 else "neutral"
    return {"latest": float(ratio[-1]), "smoothed": float(smooth[-1]), "zscore": z, "signal": signal}


def fear_greed_index(components: Mapping[str, float]) -> dict[str, Any]:
    """Composite 0-100 sentiment index from components already scaled to 0-100.

    Typical components: momentum (price vs 125d MA), strength (new highs vs
    lows), breadth, put_call, volatility (inverted), safe_haven_demand,
    junk_bond_demand.
    """
    require(bool(components), "no sentiment components supplied")
    for k, v in components.items():
        ensure_in_range(v, 0, 100, k)
    value = float(np.mean(list(components.values())))
    label = ("extreme fear" if value < 25 else "fear" if value < 45 else "neutral" if value <= 55
             else "greed" if value <= 75 else "extreme greed")
    return {"index": value, "label": label, "components": dict(components),
            "most_fearful": min(components, key=components.get), "most_greedy": max(components, key=components.get)}


def sentiment_components_from_prices(index_close: ArrayLike, safe_haven_close: Optional[ArrayLike] = None,
                                     universe_closes: Optional[pd.DataFrame] = None) -> dict[str, float]:
    """Derive fear/greed components from market prices (0 = fear, 100 = greed)."""
    c = as_array(index_close, "index_close", min_length=130)
    ma = sma(c, 125)[-1]
    mom = clamp(50 + (c[-1] / ma - 1) * 500, 0, 100)
    r = log_returns(c)
    vol_ratio = r[-21:].std() / r[-252:].std() if len(r) >= 252 else 1.0
    vol_score = clamp(100 - (vol_ratio - 0.5) * 100, 0, 100)
    out = {"momentum": float(mom), "volatility": float(vol_score)}
    if safe_haven_close is not None:
        s = as_array(safe_haven_close, "safe_haven_close", min_length=21)
        diff = (c[-1] / c[-21] - 1) - (s[-1] / s[-21] - 1)
        out["safe_haven_demand"] = float(clamp(50 + diff * 500, 0, 100))
    if universe_closes is not None and len(universe_closes) > 60:
        br = market_breadth(universe_closes)
        out["breadth"] = float(br["pct_above_ma"] * 100)
        out["strength"] = float(clamp(50 + (br["pct_new_highs"] - br["pct_new_lows"]) * 250, 0, 100))
    return out


def fund_flow_momentum(flows: ArrayLike, assets_under_management: ArrayLike, window: int = 4) -> dict[str, float]:
    """Flow as a share of AUM and its recent trend."""
    f = as_array(flows, "flows", min_length=window)
    a = as_array(assets_under_management, "assets_under_management", min_length=window)
    ensure_same_length(f, a, names=["flows", "aum"])
    pct = f / np.maximum(a, EPSILON)
    return {"latest_flow_pct": float(pct[-1]), "rolling_flow_pct": float(pct[-window:].sum()),
            "zscore": float(zscore(pct)[-1]) if len(pct) > 3 else 0.0}


def short_interest_metrics(short_interest: float, float_shares: float, average_daily_volume: float) -> dict[str, Any]:
    """Short interest ratio, days to cover and squeeze risk label."""
    pct_float = short_interest / float_shares
    days = short_interest / max(average_daily_volume, 1.0)
    risk = "high" if pct_float > 0.2 and days > 5 else "elevated" if pct_float > 0.1 else "low"
    return {"short_pct_float": pct_float, "days_to_cover": days, "squeeze_risk": risk}


def news_sentiment_index(headlines: Sequence[str], decay: float = 0.9) -> dict[str, Any]:
    """Exponentially weighted sentiment of a chronological list of headlines."""
    require(bool(headlines), "no headlines supplied")
    scores = [lexicon_sentiment(h).score for h in headlines]
    weights = np.array([decay ** (len(scores) - 1 - i) for i in range(len(scores))])
    idx = float(np.dot(scores, weights) / weights.sum())
    return {"index": idx, "label": "positive" if idx > 0.15 else "negative" if idx < -0.15 else "neutral",
            "positive_share": float(np.mean([s > 0 for s in scores])), "headline_count": len(scores),
            "most_negative": headlines[int(np.argmin(scores))], "most_positive": headlines[int(np.argmax(scores))]}


# =============================================================================
# SECTION 104. HEDGING AND OVERLAY STRATEGIES
# =============================================================================


def beta_hedge(portfolio_value: float, portfolio_beta: float, hedge_instrument_price: float,
               hedge_beta: float = 1.0, target_beta: float = 0.0, contract_multiplier: float = 1.0) -> dict[str, float]:
    """Units of a hedge instrument needed to reach a target beta."""
    ensure_positive(hedge_instrument_price, "hedge_instrument_price")
    notional = (target_beta - portfolio_beta) * portfolio_value / hedge_beta
    units = notional / (hedge_instrument_price * contract_multiplier)
    return {"hedge_notional": notional, "units": units, "rounded_units": float(round(units)),
            "residual_beta": portfolio_beta + round(units) * hedge_instrument_price * contract_multiplier * hedge_beta / portfolio_value}


def protective_put_cost(portfolio_value: float, index_level: float, moneyness: float, expiry_years: float,
                        volatility: float, rate: float = 0.04, dividend: float = 0.015,
                        portfolio_beta: float = 1.0) -> dict[str, float]:
    """Cost and protection level of an index put overlay sized by beta."""
    strike = index_level * moneyness
    put = black_scholes_price(index_level, strike, expiry_years, rate, volatility, OptionType.PUT, dividend)
    contracts_notional = portfolio_value * portfolio_beta
    units = contracts_notional / index_level
    cost = units * put
    return {"strike": strike, "put_price": put, "units": units, "total_cost": cost,
            "cost_pct": cost / portfolio_value, "annualized_cost_pct": cost / portfolio_value / expiry_years,
            "max_loss_before_protection": 1 - moneyness}


def zero_cost_collar(index_level: float, put_moneyness: float, expiry_years: float, volatility: float,
                     rate: float = 0.04, dividend: float = 0.015, skew: float = 0.0) -> dict[str, float]:
    """Call strike that finances a protective put (optionally with vol skew per unit moneyness)."""
    k_put = index_level * put_moneyness
    put_vol = volatility + skew * (1 - put_moneyness)
    put = black_scholes_price(index_level, k_put, expiry_years, rate, put_vol, OptionType.PUT, dividend)

    def gap(call_m: float) -> float:
        call_vol = max(volatility - skew * (call_m - 1), 0.01)
        return black_scholes_price(index_level, index_level * call_m, expiry_years, rate, call_vol, OptionType.CALL, dividend) - put

    call_m = float(sopt.brentq(gap, 1.0, 3.0))
    return {"put_strike": k_put, "call_strike": index_level * call_m, "put_premium": put,
            "upside_cap": call_m - 1, "downside_floor": put_moneyness - 1}


def currency_overlay(exposures: Mapping[str, float], hedge_ratios: Mapping[str, float], forward_points_bp: Mapping[str, float]) -> dict[str, Any]:
    """Forward hedge notionals and annual carry cost of a currency overlay."""
    rows = []
    total_cost = 0.0
    for ccy, exposure in exposures.items():
        ratio = clamp(hedge_ratios.get(ccy, 0.0), 0.0, 1.5)
        notional = exposure * ratio
        cost = notional * forward_points_bp.get(ccy, 0.0) / 1e4
        total_cost += cost
        rows.append({"currency": ccy, "exposure": exposure, "hedge_ratio": ratio, "forward_notional": -notional,
                     "annual_carry": cost})
    gross = sum(abs(e) for e in exposures.values())
    return {"hedges": rows, "total_annual_carry": total_cost, "carry_pct_of_exposure": safe_divide(total_cost, gross, 0.0)}


def tail_hedge_backtest(portfolio_returns: ArrayLike, hedge_payoffs: ArrayLike, hedge_cost_per_period: float) -> dict[str, float]:
    """Effect of a tail hedge on return, volatility and drawdown."""
    r = as_array(portfolio_returns, "portfolio_returns", min_length=20)
    h = as_array(hedge_payoffs, "hedge_payoffs")
    ensure_same_length(r, h, names=["returns", "hedge_payoffs"])
    hedged = r + h - hedge_cost_per_period
    return {"unhedged_return": annualized_return(r), "hedged_return": annualized_return(hedged),
            "unhedged_max_drawdown": max_drawdown(r)["max_drawdown"], "hedged_max_drawdown": max_drawdown(hedged)["max_drawdown"],
            "unhedged_vol": annualized_volatility(r), "hedged_vol": annualized_volatility(hedged),
            "worst_period_improvement": float(hedged.min() - r.min())}


def duration_overlay(portfolio_value: float, current_duration: float, target_duration: float,
                     futures_dv01: float) -> dict[str, float]:
    """Treasury futures contracts needed to move portfolio duration."""
    ensure_positive(futures_dv01, "futures_dv01")
    dv01_gap = (target_duration - current_duration) * portfolio_value * 1e-4
    contracts = dv01_gap / futures_dv01
    return {"dv01_change": dv01_gap, "contracts": contracts, "rounded_contracts": float(round(contracts))}


# =============================================================================
# SECTION 105. STATISTICAL ARBITRAGE RESEARCH
# =============================================================================


def distance_method_pairs(prices: pd.DataFrame, formation: int = 252, top_n: int = 10) -> list[dict[str, Any]]:
    """Gatev et al. distance method: pairs with the smallest normalised price distance."""
    require(len(prices) >= formation, "not enough history for the formation period")
    norm = prices.iloc[-formation:] / prices.iloc[-formation]
    cols = list(norm.columns)
    rows = []
    for a, b in itertools.combinations(cols, 2):
        ssd = float(((norm[a] - norm[b]) ** 2).sum())
        rows.append({"pair": (a, b), "ssd": ssd, "spread_std": float((norm[a] - norm[b]).std())})
    return sorted(rows, key=lambda r: r["ssd"])[:top_n]


def cointegration_screen(prices: pd.DataFrame, alpha: float = 0.05, max_pairs: int = 20,
                         min_half_life: float = 2.0, max_half_life: float = 120.0) -> list[dict[str, Any]]:
    """Engle-Granger screen across all pairs with half-life filtering and Holm correction."""
    logp = np.log(prices.dropna())
    cols = list(logp.columns)
    found = []
    for a, b in itertools.combinations(cols, 2):
        try:
            res = cointegration_test(logp[a].to_numpy(), logp[b].to_numpy(), alpha)
        except (ValidationError, InsufficientDataError):
            continue
        found.append({"pair": (a, b), "p_value": res["test"].p_value, "hedge_ratio": res["hedge_ratio"],
                      "half_life": res["half_life"], "spread_zscore": res["spread_zscore"]})
    if not found:
        return []
    adj = multiple_testing_adjust([f["p_value"] for f in found], "holm")
    for f, p in zip(found, adj):
        f["adjusted_p_value"] = p
    keep = [f for f in found if f["adjusted_p_value"] < alpha and math.isfinite(f["half_life"])
            and min_half_life <= f["half_life"] <= max_half_life]
    return sorted(keep, key=lambda f: f["adjusted_p_value"])[:max_pairs]


def spread_trading_signals(spread: ArrayLike, window: int = 60, entry: float = 2.0, exit_: float = 0.5,
                           stop: float = 4.0) -> dict[str, Any]:
    """Position path for a mean-reverting spread with entry, exit and stop-loss z-scores."""
    s = pd.Series(as_array(spread, "spread", min_length=window + 5))
    z = ((s - s.rolling(window).mean()) / s.rolling(window).std()).to_numpy()
    pos = np.zeros(len(s))
    state = 0
    trades = 0
    for i, zi in enumerate(z):
        if not math.isfinite(zi):
            continue
        if state == 0:
            if zi > entry:
                state, trades = -1, trades + 1
            elif zi < -entry:
                state, trades = 1, trades + 1
        elif abs(zi) > stop or (state == 1 and zi > -exit_) or (state == -1 and zi < exit_):
            state = 0
        pos[i] = state
    pnl = pos[:-1] * np.diff(s.to_numpy())
    return {"positions": pos.tolist(), "zscores": z.tolist(), "trades": trades, "total_pnl": float(pnl.sum()),
            "hit_rate": float((pnl[pnl != 0] > 0).mean()) if (pnl != 0).any() else 0.0}


def kalman_hedge_ratio(y: ArrayLike, x: ArrayLike, delta: float = 1e-4, observation_var: float = 1e-3) -> dict[str, np.ndarray]:
    """Time-varying hedge ratio and intercept via a Kalman filter (random walk coefficients)."""
    yv, xv = as_array(y, "y", min_length=10), as_array(x, "x", min_length=10)
    ensure_same_length(yv, xv, names=["y", "x"])
    n = len(yv)
    theta = np.zeros(2)
    p = np.eye(2)
    q = delta / (1 - delta) * np.eye(2)
    betas, alphas, errors = np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        h = np.array([xv[t], 1.0])
        p = p + q
        e = yv[t] - h @ theta
        s = h @ p @ h + observation_var
        k = p @ h / s
        theta = theta + k * e
        p = p - np.outer(k, h) @ p
        betas[t], alphas[t], errors[t] = theta[0], theta[1], e
    return {"beta": betas, "alpha": alphas, "forecast_error": errors}


# =============================================================================
# SECTION 106. CHANGEPOINT AND OUTLIER DETECTION IN TIME SERIES
# =============================================================================


def cusum_changepoints(values: ArrayLike, threshold: float = 5.0, drift: float = 0.5) -> list[dict[str, Any]]:
    """Two-sided standardised CUSUM change detection."""
    x = zscore(as_array(values, "values", min_length=10))
    pos = neg = 0.0
    events = []
    for i, v in enumerate(x):
        pos = max(0.0, pos + v - drift)
        neg = min(0.0, neg + v + drift)
        if pos > threshold:
            events.append({"index": i, "direction": "up"})
            pos = 0.0
        elif neg < -threshold:
            events.append({"index": i, "direction": "down"})
            neg = 0.0
    return events


def binary_segmentation(values: ArrayLike, max_changepoints: int = 5, min_size: int = 10, penalty: Optional[float] = None) -> list[int]:
    """Mean-shift changepoints by recursive binary segmentation with a BIC-style penalty."""
    x = as_array(values, "values", min_length=2 * min_size)
    pen = penalty if penalty is not None else 2 * math.log(len(x)) * float(np.var(x))

    def cost(seg: np.ndarray) -> float:
        return float(np.sum((seg - seg.mean()) ** 2))

    segments = [(0, len(x))]
    cps: list[int] = []
    while len(cps) < max_changepoints:
        best = None
        for start, end in segments:
            if end - start < 2 * min_size:
                continue
            base = cost(x[start:end])
            for k in range(start + min_size, end - min_size + 1):
                gain = base - cost(x[start:k]) - cost(x[k:end])
                if best is None or gain > best[0]:
                    best = (gain, k, start, end)
        if best is None or best[0] < pen:
            break
        _, k, start, end = best
        cps.append(k)
        segments.remove((start, end))
        segments += [(start, k), (k, end)]
    return sorted(cps)


def hampel_filter(values: ArrayLike, window: int = 7, n_sigmas: float = 3.0) -> dict[str, Any]:
    """Hampel identifier: replace points far from the rolling median.

    For each point the window is the ``window`` neighbours on each side; the scale is the
    window's median absolute deviation about its own median (times 1.4826, so it estimates
    a normal standard deviation).  When that scale is zero the window is flat, and any point
    that differs from the median is an outlier.
    """
    x = as_array(values, "values", min_length=2 * window + 1)
    n = len(x)
    med = np.empty(n)
    scale = np.empty(n)
    for i in range(n):
        seg = x[max(0, i - window): i + window + 1]
        m = float(np.median(seg))
        med[i] = m
        scale[i] = 1.4826 * float(np.median(np.abs(seg - m)))
    dev = np.abs(x - med)
    tolerance = 1e-12 * np.maximum(1.0, np.abs(med))
    outliers = np.where(scale > 0, dev > n_sigmas * scale, dev > tolerance)
    cleaned = np.where(outliers, med, x)
    return {"cleaned": cleaned.tolist(), "outlier_indices": [int(i) for i in np.flatnonzero(outliers)]}


def volatility_breaks(returns: ArrayLike, min_size: int = 30) -> list[dict[str, Any]]:
    """Changepoints in volatility via segmentation of log squared returns."""
    r = as_array(returns, "returns", min_length=3 * min_size)
    signal = np.log(r**2 + 1e-12)
    cps = binary_segmentation(signal, max_changepoints=4, min_size=min_size)
    bounds = [0] + cps + [len(r)]
    out = []
    for a, b in zip(bounds, bounds[1:]):
        out.append({"start": a, "end": b, "volatility": float(r[a:b].std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))})
    return out


# =============================================================================
# SECTION 107. EARNINGS CALL ANALYSIS
# =============================================================================

HEDGING_PHRASES: tuple[str, ...] = (
    "we believe", "we think", "it's possible", "it is possible", "somewhat", "to some extent", "kind of", "sort of",
    "we hope", "potentially", "at this point", "too early to tell", "remains to be seen", "we'll see", "we will see",
    "difficult to predict", "hard to say", "not in a position", "we don't provide", "we do not provide",
)

DEFLECTION_PHRASES: tuple[str, ...] = (
    "we don't comment", "we do not comment", "won't comment", "not going to comment", "as we said", "as i said",
    "i'd refer you", "i would refer you", "we'll come back", "take that offline", "not disclose",
)


@dataclass
class TranscriptSegment(ResultBase):
    speaker: str
    role: str
    section: str
    text: str


def parse_transcript(text: str, executives: Optional[Sequence[str]] = None) -> list[TranscriptSegment]:
    """Split an earnings call transcript into speaker turns and sections.

    Speaker lines look like ``Name - Title:`` or ``Name:``.  The section
    switches to Q&A once an operator line mentions questions.
    """
    require(bool(text and text.strip()), "transcript is empty")
    execs = {e.lower() for e in (executives or [])}
    pattern = re.compile(r"^\s*([A-Z][A-Za-z.'\- ]{1,60}?)(?:\s*[-,]\s*([A-Za-z&,.' ]{2,80}))?\s*:\s*(.*)$")
    segments: list[TranscriptSegment] = []
    section = "prepared_remarks"
    current: Optional[dict[str, Any]] = None
    for line in text.splitlines():
        m = pattern.match(line)
        if m and len(m.group(1).split()) <= 5:
            if current and current["text"].strip():
                segments.append(TranscriptSegment(**current))
            name = m.group(1).strip()
            title = (m.group(2) or "").strip()
            lowered = name.lower()
            if lowered == "operator":
                role = "operator"
                if re.search(r"question", m.group(3), re.I):
                    section = "qa"
            elif lowered in execs or re.search(r"chief|ceo|cfo|president|officer|head of|investor relations", title, re.I):
                role = "executive"
            else:
                role = "analyst" if section == "qa" else "executive"
            current = {"speaker": name, "role": role, "section": section, "text": m.group(3)}
        elif current is not None:
            current["text"] += " " + line.strip()
    if current and current["text"].strip():
        segments.append(TranscriptSegment(**current))
    return segments


def _phrase_rate(text: str, phrases: Sequence[str]) -> float:
    lowered = text.lower()
    words = max(len(tokenize(text)), 1)
    return sum(lowered.count(p) for p in phrases) / words * 1000


def analyze_earnings_call(text: str, executives: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Tone, hedging, deflection and topic analysis of an earnings call."""
    segs = parse_transcript(text, executives)
    require(bool(segs), "no speaker turns were found in the transcript")
    prepared = " ".join(s.text for s in segs if s.section == "prepared_remarks" and s.role == "executive")
    qa_exec = " ".join(s.text for s in segs if s.section == "qa" and s.role == "executive")
    analyst = " ".join(s.text for s in segs if s.role == "analyst")
    tone_prepared = lexicon_sentiment(prepared) if prepared else None
    tone_qa = lexicon_sentiment(qa_exec) if qa_exec else None
    speakers = Counter(s.speaker for s in segs)
    by_speaker = {}
    for name in speakers:
        joined = " ".join(s.text for s in segs if s.speaker == name)
        by_speaker[name] = {"turns": speakers[name], "words": len(tokenize(joined)),
                            "sentiment": lexicon_sentiment(joined).score,
                            "role": next(s.role for s in segs if s.speaker == name)}
    topics = keyword_frequencies(analyst, 10) if analyst else []
    tone_gap = (tone_prepared.score - tone_qa.score) if tone_prepared and tone_qa else None
    flags = []
    if tone_gap is not None and tone_gap > 0.3:
        flags.append("management sounds notably less positive in Q&A than in prepared remarks")
    if qa_exec and _phrase_rate(qa_exec, HEDGING_PHRASES) > 8:
        flags.append("high use of hedging language in answers")
    if qa_exec and _phrase_rate(qa_exec, DEFLECTION_PHRASES) > 2:
        flags.append("answers frequently deflect analyst questions")
    return {
        "segments": len(segs),
        "prepared_tone": tone_prepared.score if tone_prepared else None,
        "qa_tone": tone_qa.score if tone_qa else None,
        "tone_gap": tone_gap,
        "hedging_per_1000_words": _phrase_rate(qa_exec or prepared, HEDGING_PHRASES),
        "deflection_per_1000_words": _phrase_rate(qa_exec, DEFLECTION_PHRASES) if qa_exec else 0.0,
        "analyst_questions": sum(1 for s in segs if s.role == "analyst"),
        "analyst_focus_topics": topics,
        "guidance": guidance_extraction(prepared + " " + qa_exec),
        "speakers": by_speaker,
        "flags": flags,
    }


def guidance_change(previous: Sequence[Mapping[str, Any]], current: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare guidance ranges between two calls (raised / lowered / maintained)."""
    prev = {g["metric"]: g for g in previous}
    out = []
    for g in current:
        p = prev.get(g["metric"])
        if not p:
            out.append({"metric": g["metric"], "status": "new", "midpoint": g["midpoint"]})
            continue
        change = g["midpoint"] / p["midpoint"] - 1 if p["midpoint"] else float("nan")
        status = "raised" if change > 0.005 else "lowered" if change < -0.005 else "maintained"
        out.append({"metric": g["metric"], "status": status, "previous_midpoint": p["midpoint"],
                    "midpoint": g["midpoint"], "change": change,
                    "range_width_change": (g["high"] - g["low"]) - (p["high"] - p["low"])})
    return out


# =============================================================================
# SECTION 108. THREE-STATEMENT FORECASTING
# =============================================================================


@dataclass
class ForecastPolicy(ResultBase):
    revenue_growth: list[float]
    gross_margin: Optional[float] = None
    sga_pct: Optional[float] = None
    rd_pct: Optional[float] = None
    da_pct_ppe: Optional[float] = None
    capex_pct_revenue: Optional[float] = None
    tax_rate: Optional[float] = None
    dso: Optional[float] = None
    dio: Optional[float] = None
    dpo: Optional[float] = None
    interest_rate: Optional[float] = None
    cash_yield: float = 0.02
    payout_ratio: Optional[float] = None
    debt_repayment: float = 0.0
    minimum_cash_pct_revenue: float = 0.05


def _historical_policy(company: CompanyFinancials, policy: ForecastPolicy) -> ForecastPolicy:
    """Fill unspecified forecast drivers with averages of the historical periods.

    Drivers the caller set explicitly are kept; the rest are the mean of the
    finite historical values, or a conservative default when history is empty.
    """
    ps = company.periods

    def avg(f: Callable[[FinancialPeriod], float], default: float) -> float:
        vals = [f(p) for p in ps]
        vals = [v for v in vals if math.isfinite(v)]
        return float(np.mean(vals)) if vals else default

    def pick(name: str, extractor: Callable[[FinancialPeriod], float], default: float,
             bounds: Optional[tuple[float, float]] = None) -> float:
        current = getattr(policy, name)
        if current is not None:
            return current
        value = avg(extractor, default)
        return clamp(value, *bounds) if bounds else value

    return dataclasses.replace(
        policy,
        gross_margin=pick("gross_margin", lambda p: safe_divide(p.income.gross_profit, p.income.revenue), 0.4),
        sga_pct=pick("sga_pct", lambda p: safe_divide(p.income.selling_general_admin, p.income.revenue), 0.15),
        rd_pct=pick("rd_pct", lambda p: safe_divide(p.income.research_development, p.income.revenue), 0.0),
        da_pct_ppe=pick("da_pct_ppe", lambda p: safe_divide(p.income.depreciation_amortization, p.balance.ppe_net), 0.1),
        capex_pct_revenue=pick("capex_pct_revenue",
                               lambda p: safe_divide(abs(p.cash_flow.capital_expenditure), p.income.revenue), 0.05),
        tax_rate=pick("tax_rate", lambda p: p.income.effective_tax_rate, 0.25, (0.0, 0.4)),
        dso=pick("dso", lambda p: safe_divide(p.balance.receivables * 365, p.income.revenue), 45),
        dio=pick("dio", lambda p: safe_divide(p.balance.inventory * 365, p.income.cost_of_revenue), 60),
        dpo=pick("dpo", lambda p: safe_divide(p.balance.accounts_payable * 365, p.income.cost_of_revenue), 40),
        interest_rate=pick("interest_rate", lambda p: safe_divide(p.income.interest_expense, p.balance.total_debt), 0.05),
        payout_ratio=pick("payout_ratio", lambda p: safe_divide(abs(p.cash_flow.dividends_paid), p.income.net_income), 0.0,
                          (0.0, 1.0)),
    )


def forecast_three_statements(company: CompanyFinancials, policy: ForecastPolicy) -> list[FinancialPeriod]:
    """Project linked income statement, balance sheet and cash flow statement.

    Cash is the balancing item; if it falls below the minimum a revolver is
    drawn (added to short-term debt).  Interest uses opening balances to
    avoid circular references.  Every projected balance sheet balances.
    """
    require(len(company.periods) >= 1, "company has no historical periods")
    p = _historical_policy(company, policy)
    last = company.latest
    bal = dataclasses.replace(last.balance)
    # Force the opening balance sheet to balance by absorbing any gap in other assets.
    ok, gap = bal.balance_check(0.0)
    if abs(gap) > 1e-6:
        bal.other_noncurrent_assets -= gap
    revenue = last.income.revenue
    shares = last.income.shares_diluted or last.income.shares_basic or 1.0
    out: list[FinancialPeriod] = []
    for t, g in enumerate(p.revenue_growth, start=1):
        revenue *= 1 + g
        cogs = revenue * (1 - p.gross_margin)
        sga = revenue * p.sga_pct
        rd = revenue * p.rd_pct
        dep = bal.ppe_net * p.da_pct_ppe
        interest = bal.total_debt * p.interest_rate
        interest_income = bal.cash * p.cash_yield
        ebt = revenue - cogs - sga - rd - dep - interest + interest_income
        tax = max(ebt, 0.0) * p.tax_rate
        ni = ebt - tax
        inc = IncomeStatement(period=f"F{t}", revenue=revenue, cost_of_revenue=cogs, selling_general_admin=sga,
                              research_development=rd, depreciation_amortization=dep, interest_expense=interest,
                              interest_income=interest_income, income_tax=tax, shares_basic=shares, shares_diluted=shares)
        receivables = revenue * p.dso / 365
        inventory = cogs * p.dio / 365
        payables = cogs * p.dpo / 365
        delta_wc = (receivables - bal.receivables) + (inventory - bal.inventory) - (payables - bal.accounts_payable)
        capex = revenue * p.capex_pct_revenue
        dividends = max(ni, 0.0) * p.payout_ratio
        repay = min(p.debt_repayment, bal.long_term_debt)
        cfo = ni + dep - delta_wc
        cash = bal.cash + cfo - capex - dividends - repay
        st_debt = bal.short_term_debt
        min_cash = revenue * p.minimum_cash_pct_revenue
        draw = 0.0
        if cash < min_cash:
            draw = min_cash - cash
            cash = min_cash
            st_debt += draw
        elif st_debt > 0:
            pay = min(st_debt, cash - min_cash)
            st_debt -= pay
            cash -= pay
            draw = -pay
        new_bal = dataclasses.replace(bal, period=f"F{t}", cash=cash, receivables=receivables, inventory=inventory,
                                      ppe_net=bal.ppe_net + capex - dep, accounts_payable=payables,
                                      short_term_debt=st_debt, long_term_debt=bal.long_term_debt - repay,
                                      common_equity=bal.common_equity + ni - dividends)
        cf = CashFlowStatement(period=f"F{t}", net_income=ni, depreciation_amortization=dep,
                               change_in_working_capital=-delta_wc, capital_expenditure=capex,
                               debt_issued=max(draw, 0.0), debt_repaid=repay + max(-draw, 0.0), dividends_paid=dividends)
        out.append(FinancialPeriod(f"F{t}", inc, new_bal, cf))
        bal = new_bal
    return out


def forecast_summary(company: CompanyFinancials, forecast: Sequence[FinancialPeriod]) -> pd.DataFrame:
    """Key lines and ratios for historical plus forecast periods."""
    rows = []
    for p in list(company.periods) + list(forecast):
        rows.append({"period": p.period, "revenue": p.income.revenue, "ebit": p.income.operating_income,
                     "net_income": p.income.net_income, "eps": p.income.eps_diluted,
                     "free_cash_flow": p.cash_flow.free_cash_flow, "cash": p.balance.cash, "total_debt": p.balance.total_debt,
                     "equity": p.balance.common_equity,
                     "balance_gap": p.balance.total_assets - p.balance.total_liabilities - p.balance.total_equity,
                     "net_debt_to_ebitda": safe_divide(p.balance.net_debt, p.income.ebitda)})
    return pd.DataFrame(rows).set_index("period")


# =============================================================================
# SECTION 109. DIVIDEND AND INCOME ANALYTICS
# =============================================================================


def dividend_growth_profile(dividends_per_share: ArrayLike) -> dict[str, Any]:
    """Growth streaks, CAGR and consistency of an annual dividend history (oldest first)."""
    d = as_array(dividends_per_share, "dividends_per_share", min_length=2)
    growth = d[1:] / np.where(d[:-1] == 0, np.nan, d[:-1]) - 1
    streak = 0
    for g in growth[::-1]:
        if math.isfinite(g) and g > 0:
            streak += 1
        else:
            break
    cuts = int(np.sum(np.nan_to_num(growth) < -0.001))
    years = len(d) - 1
    try:
        dgr = cagr(d[0], d[-1], years) if d[0] > 0 and d[-1] > 0 else float("nan")
    except ValidationError:
        dgr = float("nan")
    status = ("dividend king" if streak >= 50 else "dividend aristocrat" if streak >= 25 else
              "dividend achiever" if streak >= 10 else "grower" if streak >= 3 else "inconsistent")
    return {"growth_streak": streak, "cuts": cuts, "cagr": dgr, "latest_growth": float(growth[-1]),
            "status": status, "growth_volatility": float(np.nanstd(growth, ddof=1)) if len(growth) > 1 else 0.0}


def chowder_number(dividend_yield: float, dividend_growth_5y: float) -> dict[str, Any]:
    """Yield plus 5-year dividend growth (in percentage points) with a rule-of-thumb verdict."""
    value = (dividend_yield + dividend_growth_5y) * 100
    threshold = 12 if dividend_yield >= 0.03 else 15
    return {"chowder": value, "threshold": threshold, "passes": value >= threshold}


def yield_trap_screen(dividend_yield: float, payout_ratio: float, fcf_payout: float, net_debt_to_ebitda: float,
                      eps_growth: float, price_change_1y: float) -> dict[str, Any]:
    """Score the risk that a high yield is unsustainable."""
    flags = []
    if dividend_yield > 0.07:
        flags.append("yield above 7%")
    if payout_ratio > 0.9:
        flags.append("earnings payout above 90%")
    if fcf_payout > 1.0:
        flags.append("dividend exceeds free cash flow")
    if net_debt_to_ebitda > 3.5:
        flags.append("high leverage")
    if eps_growth < -0.1:
        flags.append("earnings declining")
    if price_change_1y < -0.3:
        flags.append("share price down more than 30%")
    risk = "high" if len(flags) >= 3 else "moderate" if len(flags) >= 1 else "low"
    return {"risk": risk, "flags": flags}


def income_portfolio_plan(target_income: float, candidates: Sequence[Mapping[str, Any]], budget: float,
                          max_weight: float = 0.15) -> dict[str, Any]:
    """Allocate a budget to income securities maximising yield subject to a quality floor and weight cap.

    Each candidate: symbol, yield, safety_score (0-100).  Uses an LP that
    maximises yield with an average safety of at least 60.
    """
    n = len(candidates)
    require(n >= 1, "no candidates supplied")
    y = np.array([c["yield"] for c in candidates], dtype=float)
    safety = np.array([c.get("safety_score", 60) for c in candidates], dtype=float)
    res = sopt.linprog(-y, A_ub=[-(safety - 60)], b_ub=[0.0], A_eq=[np.ones(n)], b_eq=[1.0],
                       bounds=[(0, max_weight)] * n, method="highs")
    if not res.success:
        raise OptimizationError(f"income allocation infeasible: {res.message}")
    w = res.x
    income = float(budget * (w @ y))
    return {"weights": {c["symbol"]: float(wi) for c, wi in zip(candidates, w) if wi > 1e-6},
            "portfolio_yield": float(w @ y), "annual_income": income, "meets_target": income >= target_income,
            "required_budget_for_target": target_income / float(w @ y) if w @ y > 0 else float("inf"),
            "average_safety": float(w @ safety)}


# =============================================================================
# SECTION 110. MODEL PORTFOLIO MANAGEMENT
# =============================================================================


@dataclass
class ModelPortfolio(ResultBase):
    model_id: str
    name: str
    targets: dict[str, float]
    tolerance_bands: dict[str, float] = field(default_factory=dict)
    default_band: float = 0.03
    description: str = ""
    version: int = 1

    def validate(self) -> None:
        total = sum(self.targets.values())
        require(abs(total - 1.0) <= 1e-6, "model targets must sum to 1", total=total)
        require(all(v >= 0 for v in self.targets.values()), "model targets must be non-negative")

    def band(self, symbol: str) -> float:
        return self.tolerance_bands.get(symbol, self.default_band)


MODEL_LIBRARY: dict[str, ModelPortfolio] = {
    "income_conservative": ModelPortfolio("income_conservative", "Conservative Income",
                                          {"IEF": 0.35, "LQD": 0.25, "SPY": 0.20, "GLD": 0.05, "TLT": 0.15},
                                          description="Capital preservation with modest equity exposure."),
    "balanced_60_40": ModelPortfolio("balanced_60_40", "Balanced 60/40", {"SPY": 0.45, "QQQ": 0.15, "IEF": 0.25, "LQD": 0.15},
                                     description="Classic balanced allocation."),
    "growth": ModelPortfolio("growth", "Growth", {"SPY": 0.45, "QQQ": 0.30, "LQD": 0.10, "GLD": 0.05, "IEF": 0.10},
                             description="Equity-heavy long-horizon allocation."),
    "all_weather": ModelPortfolio("all_weather", "All Weather Style", {"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075,
                                                                       "USO": 0.075},
                                  description="Risk-balanced across growth and inflation regimes."),
}


def drift_report(portfolio: Portfolio, model: ModelPortfolio) -> dict[str, Any]:
    """Current versus model weights with band breaches."""
    model.validate()
    weights = portfolio.weights(include_cash=True)
    rows = []
    for sym in sorted(set(weights) | set(model.targets)):
        if sym == "CASH" and sym not in model.targets:
            continue
        cur, tgt = weights.get(sym, 0.0), model.targets.get(sym, 0.0)
        rows.append({"symbol": sym, "current": cur, "target": tgt, "drift": cur - tgt,
                     "breach": abs(cur - tgt) > model.band(sym)})
    return {"model": model.name, "rows": rows, "breaches": sum(r["breach"] for r in rows),
            "tracking_distance": float(math.sqrt(sum(r["drift"] ** 2 for r in rows))),
            "cash_drag": weights.get("CASH", 0.0) - model.targets.get("CASH", 0.0)}


def model_backtest(model: ModelPortfolio, provider: Optional[MarketDataProvider] = None,
                   rebalance: str = "threshold") -> dict[str, Any]:
    """Historical simulation of a model portfolio with a rebalancing policy."""
    model.validate()
    prov = provider or get_market_data_provider()
    closes = prov.get_closes(list(model.targets))
    rets = closes.pct_change().dropna()
    w = np.array([model.targets[c] for c in closes.columns])
    sim = simulate_rebalancing_policy(rets, w, policy="threshold" if rebalance == "threshold" else "calendar",
                                      band=model.default_band)
    daily = np.diff(sim["path"]) / np.array(sim["path"][:-1])
    return {"model": model.name, "performance": performance_report(daily), "rebalances": sim["rebalances"],
            "turnover": sim["turnover"]}


def bulk_rebalance(accounts: Sequence[Portfolio], model: ModelPortfolio, *, min_trade_value: float = 50.0) -> dict[str, Any]:
    """Generate rebalancing orders for many accounts following one model."""
    model.validate()
    orders = {}
    summary = Counter()
    for acct in accounts:
        rep = drift_report(acct, model)
        if not rep["breaches"]:
            summary["within_band"] += 1
            continue
        missing = [s for s in model.targets if s not in acct.symbols]
        if missing:
            summary["needs_new_positions"] += 1
        targets = {s: model.targets[s] for s in model.targets if s in acct.symbols}
        orders[acct.name] = rebalance_orders(acct, targets, min_trade_value=min_trade_value)
        summary["rebalanced"] += 1
    return {"orders": orders, "summary": dict(summary)}


# =============================================================================
# SECTION 111. CALCULATION LINEAGE
# =============================================================================


@dataclass
class CalculationRecord(ResultBase):
    record_id: str
    function: str
    inputs_hash: str
    output_hash: str
    started_at: str
    duration_ms: float
    engine_version: str
    inputs_preview: dict[str, Any]
    parent_id: Optional[str] = None


class LineageTracker:
    """Records which function produced which result from which inputs.

    Hashes make every stored analysis reproducible: re-running the function
    with the same inputs must produce the same output hash.
    """

    ENGINE_VERSION = "1.0.0"

    def __init__(self, max_records: int = 10_000) -> None:
        self.records: deque[CalculationRecord] = deque(maxlen=max_records)
        self._lock = threading.Lock()

    @staticmethod
    def _hash(obj: Any) -> str:
        try:
            payload = json.dumps(to_jsonable(obj), sort_keys=True, default=str)
        except (TypeError, ValueError):
            payload = repr(obj)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    @staticmethod
    def _preview(kwargs: Mapping[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in list(kwargs.items())[:12]:
            if isinstance(v, (int, float, str, bool)) or v is None:
                out[k] = v
            elif isinstance(v, (list, tuple, np.ndarray, pd.Series)):
                out[k] = f"<{type(v).__name__} len={len(v)}>"
            else:
                out[k] = f"<{type(v).__name__}>"
        return out

    def track(self, func: Callable[..., Any], *args: Any, parent_id: Optional[str] = None, **kwargs: Any) -> tuple[Any, CalculationRecord]:
        started = _dt.datetime.now(_dt.timezone.utc).isoformat()
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        rec = CalculationRecord(str(uuid.uuid4()), getattr(func, "__qualname__", str(func)),
                                self._hash({"args": args, "kwargs": kwargs}), self._hash(result), started,
                                (time.perf_counter() - t0) * 1000, self.ENGINE_VERSION,
                                self._preview({**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}), parent_id)
        with self._lock:
            self.records.append(rec)
        return result, rec

    def verify(self, record: CalculationRecord, func: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        """Re-run a calculation and confirm it reproduces the recorded output."""
        if self._hash({"args": args, "kwargs": kwargs}) != record.inputs_hash:
            return False
        return self._hash(func(*args, **kwargs)) == record.output_hash

    def history(self, function: Optional[str] = None, limit: int = 100) -> list[CalculationRecord]:
        items = [r for r in reversed(self.records) if function is None or r.function == function]
        return items[:limit]

    def statistics(self) -> dict[str, Any]:
        by_fn: dict[str, list[float]] = defaultdict(list)
        for r in self.records:
            by_fn[r.function].append(r.duration_ms)
        return {fn: {"calls": len(v), "mean_ms": float(np.mean(v)), "p95_ms": float(np.percentile(v, 95))}
                for fn, v in by_fn.items()}


# =============================================================================
# SECTION 112. LOCALISATION AND FORMATTING
# =============================================================================


CURRENCY_FORMATS: dict[str, dict[str, Any]] = {
    "USD": {"symbol": "$", "decimals": 2, "prefix": True},
    "EUR": {"symbol": "€", "decimals": 2, "prefix": False},
    "GBP": {"symbol": "£", "decimals": 2, "prefix": True},
    "JPY": {"symbol": "¥", "decimals": 0, "prefix": True},
    "CHF": {"symbol": "CHF", "decimals": 2, "prefix": True},
    "KES": {"symbol": "KSh", "decimals": 2, "prefix": True},
    "INR": {"symbol": "₹", "decimals": 2, "prefix": True},
    "BTC": {"symbol": "₿", "decimals": 8, "prefix": True},
}

LOCALE_SEPARATORS: dict[str, tuple[str, str]] = {
    "en": (",", "."), "en-US": (",", "."), "en-GB": (",", "."), "de": (".", ","), "fr": (" ", ","),
    "es": (".", ","), "it": (".", ","), "ja": (",", "."), "sw": (",", "."), "en-IN": (",", "."),
}


def format_number(value: float, decimals: int = 2, locale: str = "en") -> str:
    """Format a number with locale thousands and decimal separators (Indian grouping for en-IN)."""
    if value is None or not math.isfinite(value):
        return "n/a"
    thousands, decimal = LOCALE_SEPARATORS.get(locale, LOCALE_SEPARATORS["en"])
    sign = "-" if value < 0 else ""
    text = f"{abs(value):.{decimals}f}"
    whole, _, frac = text.partition(".")
    if locale == "en-IN" and len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = thousands.join(groups + [tail])
    else:
        whole = f"{int(whole):,}".replace(",", thousands)
    return sign + whole + (decimal + frac if frac else "")


def format_currency(value: float, currency: str = "USD", locale: str = "en", *, compact: bool = False) -> str:
    """Locale-aware currency formatting with optional compact (K/M/B) notation."""
    spec = CURRENCY_FORMATS.get(currency.upper(), {"symbol": currency.upper() + " ", "decimals": 2, "prefix": True})
    if value is None or not math.isfinite(value):
        return "n/a"
    if compact and abs(value) >= 1_000:
        for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(value) >= threshold:
                body = format_number(value / threshold, 2, locale) + suffix
                break
    else:
        body = format_number(value, spec["decimals"], locale)
    neg = body.startswith("-")
    body = body.lstrip("-")
    out = f"{spec['symbol']}{body}" if spec["prefix"] else f"{body} {spec['symbol']}"
    return ("-" if neg else "") + out


def format_percent(value: float, decimals: int = 2, locale: str = "en", *, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    text = format_number(value * 100, decimals, locale)
    if signed and value > 0:
        text = "+" + text
    return text + (" %" if locale in {"fr", "de"} else "%")


def format_basis_points(value: float) -> str:
    return f"{value * 1e4:+.1f} bp"


def parse_localized_number(text: str, locale: str = "en") -> float:
    """Parse '1.234,56' (de) or '1,234.56' (en) style numbers."""
    thousands, decimal = LOCALE_SEPARATORS.get(locale, LOCALE_SEPARATORS["en"])
    cleaned = re.sub(r"[^\d\-" + re.escape(thousands + decimal) + "]", "", text.strip())
    cleaned = cleaned.replace(thousands, "").replace(decimal, ".")
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValidationError(f"cannot parse number '{text}'") from exc


def humanize_duration(seconds: float) -> str:
    """'3d 4h', '12m 5s' style durations."""
    s = int(abs(seconds))
    parts = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        if s >= size or (unit == "s" and not parts):
            parts.append(f"{s // size}{unit}")
            s %= size
        if len(parts) == 2:
            break
    return " ".join(parts)


# =============================================================================
# SECTION 113. REPORT SCHEDULING
# =============================================================================


def _parse_cron_field(field_text: str, low: int, high: int) -> set[int]:
    values: set[int] = set()
    for part in field_text.split(","):
        step = 1
        if "/" in part:
            part, step_text = part.split("/")
            step = int(step_text)
            require(step > 0, "cron step must be positive")
        if part in ("*", ""):
            start, end = low, high
        elif "-" in part:
            a, b = part.split("-")
            start, end = int(a), int(b)
        else:
            start = end = int(part)
        require(low <= start <= end <= high, f"cron value out of range [{low}, {high}]")
        values.update(range(start, end + 1, step))
    return values


@dataclass
class CronSchedule:
    """Five-field cron expression (minute hour day-of-month month day-of-week)."""

    expression: str

    def __post_init__(self) -> None:
        parts = self.expression.split()
        require(len(parts) == 5, "cron expressions need five fields")
        self.minutes = _parse_cron_field(parts[0], 0, 59)
        self.hours = _parse_cron_field(parts[1], 0, 23)
        self.days = _parse_cron_field(parts[2], 1, 31)
        self.months = _parse_cron_field(parts[3], 1, 12)
        self.weekdays = {d % 7 for d in _parse_cron_field(parts[4], 0, 7)}
        self._dom_any = parts[2] == "*"
        self._dow_any = parts[4] == "*"

    def matches(self, t: _dt.datetime) -> bool:
        cron_dow = (t.weekday() + 1) % 7  # cron: 0 = Sunday
        if self._dom_any and self._dow_any:
            day_ok = True
        elif self._dom_any:
            day_ok = cron_dow in self.weekdays
        elif self._dow_any:
            day_ok = t.day in self.days
        else:
            day_ok = t.day in self.days or cron_dow in self.weekdays
        return t.minute in self.minutes and t.hour in self.hours and t.month in self.months and day_ok

    def next_run(self, after: _dt.datetime, max_minutes: int = 366 * 24 * 60) -> _dt.datetime:
        t = (after + _dt.timedelta(minutes=1)).replace(second=0, microsecond=0)
        for _ in range(max_minutes):
            if t.month not in self.months:
                t = (t.replace(day=1, hour=0, minute=0) + _dt.timedelta(days=32)).replace(day=1)
                continue
            if self.matches(t):
                return t
            if t.hour not in self.hours:
                t = t.replace(minute=0) + _dt.timedelta(hours=1)
                continue
            t += _dt.timedelta(minutes=1)
        raise ValidationError("no run time found within a year")

    def upcoming(self, after: _dt.datetime, count: int = 5) -> list[_dt.datetime]:
        out, t = [], after
        for _ in range(count):
            t = self.next_run(t)
            out.append(t)
        return out


SCHEDULE_PRESETS: dict[str, str] = {
    "daily_close": "15 21 * * 1-5",
    "weekly_monday": "0 7 * * 1",
    "month_end": "0 22 28-31 * *",
    "quarterly": "0 6 1 1,4,7,10 *",
    "hourly_market": "0 14-21 * * 1-5",
}


@dataclass
class ScheduledReport(ResultBase):
    schedule_id: str
    owner_id: str
    report_type: str
    cron: str
    parameters: dict[str, Any]
    recipients: list[str]
    format: ReportFormat = ReportFormat.MARKDOWN
    active: bool = True
    last_run: Optional[str] = None


class ReportScheduler:
    """Determines which scheduled reports are due and runs them through callbacks."""

    def __init__(self) -> None:
        self.schedules: dict[str, ScheduledReport] = {}

    def add(self, owner_id: str, report_type: str, cron: str, parameters: Mapping[str, Any], recipients: Sequence[str],
            fmt: Union[ReportFormat, str] = ReportFormat.MARKDOWN) -> ScheduledReport:
        expr = SCHEDULE_PRESETS.get(cron, cron)
        CronSchedule(expr)
        for r in recipients:
            validate_email(r)
        item = ScheduledReport(str(uuid.uuid4()), owner_id, report_type, expr, dict(parameters), list(recipients),
                               ReportFormat(fmt))
        self.schedules[item.schedule_id] = item
        return item

    def due(self, now: _dt.datetime) -> list[ScheduledReport]:
        out = []
        for s in self.schedules.values():
            if not s.active:
                continue
            cron = CronSchedule(s.cron)
            last = _dt.datetime.fromisoformat(s.last_run) if s.last_run else now - _dt.timedelta(days=1)
            if cron.next_run(last) <= now:
                out.append(s)
        return out

    def run_due(self, now: _dt.datetime, runner: Callable[[ScheduledReport], Any]) -> list[dict[str, Any]]:
        results = []
        for s in self.due(now):
            try:
                output = runner(s)
                status = "ok"
            except Exception as exc:  # noqa: BLE001 - recorded per schedule
                output, status = str(exc), "error"
            s.last_run = now.isoformat()
            results.append({"schedule_id": s.schedule_id, "status": status, "output": output})
        return results


# =============================================================================
# SECTION 114. BOND RELATIVE VALUE
# =============================================================================


@dataclass
class BondQuote(ResultBase):
    identifier: str
    issuer: str
    coupon_rate: float
    years_to_maturity: float
    price: float
    rating: str = "BBB"
    frequency: int = 2

    @property
    def ytm(self) -> float:
        return bond_ytm(self.price, 100.0, self.coupon_rate, self.years_to_maturity, self.frequency)


def spread_to_curve(bond: BondQuote, curve: Mapping[float, float]) -> float:
    """Yield spread of a bond over an interpolated benchmark curve."""
    tenors = sorted(curve)
    bench = linear_interpolate(bond.years_to_maturity, tenors, [curve[t] for t in tenors])
    return bond.ytm - bench


def fit_spread_curve(bonds: Sequence[BondQuote], curve: Mapping[float, float]) -> dict[str, Any]:
    """Fit spread = a + b*ln(maturity) across an issuer's or rating's bonds; flag rich/cheap residuals."""
    require(len(bonds) >= 3, "need at least three bonds to fit a spread curve")
    m = np.array([b.years_to_maturity for b in bonds])
    s = np.array([spread_to_curve(b, curve) for b in bonds])
    coef = np.polyfit(np.log(m), s, 1)
    fitted = np.polyval(coef, np.log(m))
    resid = s - fitted
    sd = float(resid.std(ddof=1)) if len(resid) > 2 else float("nan")
    rows = []
    for b, spread, fit, r in zip(bonds, s, fitted, resid):
        z = r / sd if sd and sd > 0 else 0.0
        rows.append({"identifier": b.identifier, "maturity": b.years_to_maturity, "spread_bp": spread * 1e4,
                     "fitted_bp": fit * 1e4, "residual_bp": r * 1e4, "zscore": z,
                     "signal": "cheap" if z > 1 else "rich" if z < -1 else "fair"})
    return {"slope_per_log_year_bp": coef[0] * 1e4, "intercept_bp": coef[1] * 1e4, "bonds": rows}


def rating_spread_matrix(bonds: Sequence[BondQuote], curve: Mapping[float, float],
                         buckets: Sequence[tuple[float, float]] = ((0, 3), (3, 7), (7, 12), (12, 40))) -> pd.DataFrame:
    """Median spread (bp) by rating and maturity bucket."""
    rows = []
    for b in bonds:
        for lo, hi in buckets:
            if lo <= b.years_to_maturity < hi:
                rows.append({"rating": b.rating, "bucket": f"{lo}-{hi}y", "spread_bp": spread_to_curve(b, curve) * 1e4})
    require(bool(rows), "no bonds fell into the maturity buckets")
    return pd.DataFrame(rows).pivot_table(index="rating", columns="bucket", values="spread_bp", aggfunc="median")


def breakeven_spread_widening(bond: BondQuote, horizon_years: float = 1.0) -> float:
    """Spread widening (bp) that wipes out one horizon of carry."""
    dur = modified_duration(100.0, bond.coupon_rate, bond.ytm, bond.years_to_maturity, bond.frequency)
    return bond.ytm * horizon_years / max(dur - horizon_years, 1e-6) * 1e4


def switch_analysis(sell: BondQuote, buy: BondQuote, curve: Mapping[float, float]) -> dict[str, float]:
    """Yield pickup, duration change and spread comparison of a bond swap."""
    ds = modified_duration(100.0, sell.coupon_rate, sell.ytm, sell.years_to_maturity, sell.frequency)
    db = modified_duration(100.0, buy.coupon_rate, buy.ytm, buy.years_to_maturity, buy.frequency)
    return {"yield_pickup_bp": (buy.ytm - sell.ytm) * 1e4, "duration_change": db - ds,
            "spread_pickup_bp": (spread_to_curve(buy, curve) - spread_to_curve(sell, curve)) * 1e4,
            "pickup_per_duration_bp": (buy.ytm - sell.ytm) * 1e4 / max(abs(db - ds), 0.25)}


# =============================================================================
# SECTION 115. SECTOR REFERENCE DATA AND PEER STATISTICS
# =============================================================================


# Indicative median ratios by sector used when no peer set is available.
SECTOR_BENCHMARKS: dict[str, dict[str, float]] = {
    "Technology": {"gross_margin": 0.58, "operating_margin": 0.22, "net_margin": 0.17, "roe": 0.22, "current_ratio": 2.2,
                   "debt_to_equity": 0.45, "pe_ratio": 27.0, "ev_to_ebitda": 18.0, "revenue_growth": 0.10},
    "Health Care": {"gross_margin": 0.62, "operating_margin": 0.16, "net_margin": 0.11, "roe": 0.16, "current_ratio": 1.8,
                    "debt_to_equity": 0.65, "pe_ratio": 22.0, "ev_to_ebitda": 14.0, "revenue_growth": 0.06},
    "Financials": {"net_margin": 0.20, "roe": 0.11, "debt_to_equity": 2.5, "pe_ratio": 12.5, "pb_ratio": 1.3,
                   "revenue_growth": 0.05},
    "Consumer Staples": {"gross_margin": 0.36, "operating_margin": 0.13, "net_margin": 0.08, "roe": 0.20, "current_ratio": 1.0,
                         "debt_to_equity": 1.0, "pe_ratio": 21.0, "ev_to_ebitda": 14.0, "revenue_growth": 0.04},
    "Consumer Discretionary": {"gross_margin": 0.38, "operating_margin": 0.10, "net_margin": 0.06, "roe": 0.18,
                               "current_ratio": 1.4, "debt_to_equity": 1.1, "pe_ratio": 20.0, "ev_to_ebitda": 12.0,
                               "revenue_growth": 0.06},
    "Energy": {"gross_margin": 0.30, "operating_margin": 0.12, "net_margin": 0.08, "roe": 0.14, "current_ratio": 1.3,
               "debt_to_equity": 0.5, "pe_ratio": 11.0, "ev_to_ebitda": 6.0, "revenue_growth": 0.03},
    "Industrials": {"gross_margin": 0.30, "operating_margin": 0.12, "net_margin": 0.08, "roe": 0.17, "current_ratio": 1.4,
                    "debt_to_equity": 0.9, "pe_ratio": 19.0, "ev_to_ebitda": 12.5, "revenue_growth": 0.05},
    "Utilities": {"gross_margin": 0.40, "operating_margin": 0.20, "net_margin": 0.11, "roe": 0.10, "current_ratio": 0.8,
                  "debt_to_equity": 1.6, "pe_ratio": 17.0, "ev_to_ebitda": 11.0, "revenue_growth": 0.03},
    "Materials": {"gross_margin": 0.28, "operating_margin": 0.13, "net_margin": 0.08, "roe": 0.13, "current_ratio": 1.7,
                  "debt_to_equity": 0.6, "pe_ratio": 16.0, "ev_to_ebitda": 9.0, "revenue_growth": 0.04},
    "Real Estate": {"operating_margin": 0.30, "net_margin": 0.20, "roe": 0.07, "debt_to_equity": 1.2, "pe_ratio": 30.0,
                    "ev_to_ebitda": 18.0, "revenue_growth": 0.05},
    "Communication Services": {"gross_margin": 0.55, "operating_margin": 0.20, "net_margin": 0.13, "roe": 0.15,
                               "current_ratio": 1.3, "debt_to_equity": 0.8, "pe_ratio": 18.0, "ev_to_ebitda": 10.0,
                               "revenue_growth": 0.06},
}


def sector_relative_ratios(ratios: Mapping[str, float], sector: str) -> list[dict[str, Any]]:
    """Company ratios relative to indicative sector medians."""
    bench = SECTOR_BENCHMARKS.get(sector)
    require(bench is not None, f"no benchmarks for sector '{sector}'", available=sorted(SECTOR_BENCHMARKS))
    hib = {m: h for dim in COMPARISON_DIMENSIONS.values() for m, h in dim}
    rows = []
    for k, ref in bench.items():
        v = ratios.get(k)
        if v is None or not math.isfinite(v):
            continue
        rel = v / ref - 1 if ref else float("nan")
        better = (v >= ref) if hib.get(k, True) else (v <= ref)
        rows.append({"ratio": k, "company": v, "sector_median": ref, "relative": rel,
                     "assessment": "above sector" if better else "below sector"})
    return rows


def peer_statistics(values: Mapping[str, float]) -> dict[str, Any]:
    """Distribution summary of one metric across a peer group (with outlier-robust stats)."""
    arr = np.array([v for v in values.values() if v is not None and math.isfinite(v)], dtype=float)
    require(len(arr) >= 3, "need at least three peer values")
    med = float(np.median(arr))
    return {"count": int(len(arr)), "mean": float(arr.mean()), "median": med, "trimmed_mean": float(sstats.trim_mean(arr, 0.1)),
            "std": float(arr.std(ddof=1)), "mad": float(np.median(np.abs(arr - med))),
            "q1": float(np.quantile(arr, 0.25)), "q3": float(np.quantile(arr, 0.75)),
            "best": max(values, key=lambda k: values[k] if math.isfinite(values[k]) else -np.inf),
            "worst": min(values, key=lambda k: values[k] if math.isfinite(values[k]) else np.inf)}


# =============================================================================
# SECTION 116. ADVANCED PORTFOLIO OPTIMISATION
# =============================================================================


def tracking_error_minimization(asset_returns: Any, benchmark_returns: ArrayLike, *, max_assets: Optional[int] = None,
                                names: Optional[Sequence[str]] = None, max_weight: float = 1.0) -> dict[str, Any]:
    """Index replication: minimise tracking error to a benchmark (optional cardinality by greedy pruning)."""
    x = as_matrix(asset_returns, "asset_returns", min_rows=20)
    b = as_array(benchmark_returns, "benchmark_returns")
    require(len(b) == x.shape[0], "benchmark must align with asset returns")
    n = x.shape[1]
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(n)]
    active = list(range(n))

    def solve(idx: list[int]) -> np.ndarray:
        sub = x[:, idx]
        k = len(idx)
        res = sopt.minimize(lambda w: float(np.var(sub @ w - b, ddof=1)), np.full(k, 1 / k), method="SLSQP",
                            bounds=[(0, max_weight)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                            options={"ftol": 1e-14, "maxiter": 1000})
        return res.x

    w = solve(active)
    while max_assets is not None and len(active) > max_assets:
        drop = int(np.argmin(w))
        active.pop(drop)
        w = solve(active)
    full = np.zeros(n)
    full[active] = w
    te = float(np.std(x @ full - b, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    return {"weights": {labels[i]: float(full[i]) for i in range(n) if full[i] > 1e-6}, "tracking_error": te,
            "holdings": len(active), "r_squared": float(np.corrcoef(x @ full, b)[0, 1] ** 2)}


def turnover_constrained_rebalance(current: ArrayLike, expected_returns: ArrayLike, cov: Any, *, max_turnover: float = 0.2,
                                   risk_aversion: float = 3.0, cost_bps: float = 10.0) -> dict[str, Any]:
    """Mean-variance step from current weights with a turnover budget and linear costs."""
    w0 = ensure_weights(current)
    cons = OptimizationConstraints(max_turnover=max_turnover, current_weights=w0.tolist())
    res = mean_variance_optimize(expected_returns, cov, risk_aversion=risk_aversion, constraints=cons,
                                 transaction_cost=cost_bps / 1e4)
    w1 = np.array(list(res.weights.values()))
    return {"result": res, "turnover": float(np.abs(w1 - w0).sum()),
            "estimated_cost": float(np.abs(w1 - w0).sum() * cost_bps / 1e4)}


def multi_period_glide_optimization(expected_returns: ArrayLike, cov: Any, horizons: Sequence[int],
                                    risk_aversion_start: float = 2.0, risk_aversion_end: float = 8.0) -> list[dict[str, Any]]:
    """Sequence of optimal portfolios as risk aversion rises towards a target date."""
    out = []
    n = len(horizons)
    for i, h in enumerate(horizons):
        lam = risk_aversion_start + (risk_aversion_end - risk_aversion_start) * (i / max(n - 1, 1))
        r = mean_variance_optimize(expected_returns, cov, risk_aversion=lam)
        out.append({"years_to_target": h, "risk_aversion": lam, "weights": r.weights, "volatility": r.volatility,
                    "expected_return": r.expected_return})
    return out


def risk_budget_allocation(cov: Any, budgets: Mapping[str, float], names: Sequence[str]) -> OptimizationResult:
    """Risk budgeting with named budgets (e.g. 50% equity risk, 30% rates, 20% commodities)."""
    b = np.array([budgets.get(n, 0.0) for n in names], dtype=float)
    require(bool(np.all(b > 0)), "every asset needs a positive risk budget")
    return risk_parity_portfolio(cov, risk_budget=b, names=names)


def portfolio_tilts_from_signals(base_weights: Mapping[str, float], signals: Mapping[str, float], *,
                                 max_tilt: float = 0.05, scale: float = 0.02) -> dict[str, float]:
    """Tactical tilts: shift weight towards positive z-score signals within limits, re-normalised."""
    w = dict(base_weights)
    for k, z in signals.items():
        if k in w:
            w[k] = max(0.0, w[k] + clamp(z * scale, -max_tilt, max_tilt))
    total = sum(w.values())
    require(total > 0, "tilted weights sum to zero")
    return {k: v / total for k, v in w.items()}


def cardinality_heuristic(expected_returns: ArrayLike, cov: Any, k: int, *, names: Optional[Sequence[str]] = None,
                          risk_free: float = DEFAULT_RISK_FREE_RATE) -> OptimizationResult:
    """Maximum-Sharpe portfolio restricted to at most k assets (greedy backward elimination)."""
    mu = as_array(expected_returns, "expected_returns")
    c = as_matrix(cov, "cov", square=True)
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(len(mu))]
    keep = list(range(len(mu)))
    while len(keep) > k:
        best_sr, drop = -np.inf, None
        for j in keep:
            trial = [i for i in keep if i != j]
            try:
                r = maximum_sharpe_portfolio(mu[trial], c[np.ix_(trial, trial)], risk_free=risk_free)
            except (ValidationError, OptimizationError):
                continue
            if r.sharpe_ratio > best_sr:
                best_sr, drop = r.sharpe_ratio, j
        require(drop is not None, "no feasible subset found")
        keep.remove(drop)
    res = maximum_sharpe_portfolio(mu[keep], c[np.ix_(keep, keep)], names=[labels[i] for i in keep], risk_free=risk_free)
    res.method = f"max_sharpe_cardinality_{k}"
    return res


# =============================================================================
# SECTION 117. DATA QUALITY MONITORING
# =============================================================================


@dataclass
class DataQualityIssue(ResultBase):
    dataset: str
    check: str
    severity: str
    message: str
    affected: int


def stale_data_check(frame: pd.DataFrame, as_of: Union[str, _dt.date], max_age_days: int = 3, dataset: str = "prices") -> list[DataQualityIssue]:
    """Flag datasets whose last observation is older than allowed (business days)."""
    require(isinstance(frame.index, pd.DatetimeIndex) and len(frame) > 0, "frame needs a non-empty DatetimeIndex")
    last = frame.index[-1].date()
    age = business_days_between(last, parse_date(as_of))
    if age > max_age_days:
        return [DataQualityIssue(dataset, "staleness", "high" if age > 2 * max_age_days else "medium",
                                 f"last observation {last} is {age} business days old", age)]
    return []


def cross_source_reconciliation(primary: pd.Series, secondary: pd.Series, tolerance: float = 0.005,
                                dataset: str = "prices") -> list[DataQualityIssue]:
    """Compare two vendors' series and flag dates that disagree beyond a tolerance."""
    joined = pd.concat([primary.rename("a"), secondary.rename("b")], axis=1).dropna()
    diff = (joined["a"] / joined["b"] - 1).abs()
    bad = diff[diff > tolerance]
    missing = len(primary.index.symmetric_difference(secondary.index))
    issues = []
    if len(bad):
        issues.append(DataQualityIssue(dataset, "reconciliation", "high" if diff.max() > 5 * tolerance else "medium",
                                       f"{len(bad)} observations differ by more than {tolerance:.2%} (max {diff.max():.2%})",
                                       int(len(bad))))
    if missing:
        issues.append(DataQualityIssue(dataset, "coverage", "low", f"{missing} dates present in only one source", missing))
    return issues


def statement_quality_checks(company: CompanyFinancials) -> list[DataQualityIssue]:
    """Accounting identity and plausibility checks on uploaded statements."""
    issues = []
    for p in company.periods:
        for w in validate_statements(p):
            issues.append(DataQualityIssue(company.ticker, "statement_integrity", "medium", f"{p.period}: {w}", 1))
        if p.income.shares_basic <= 0:
            issues.append(DataQualityIssue(company.ticker, "missing_shares", "low", f"{p.period}: share count missing", 1))
    periods = [p.period for p in company.periods]
    if len(set(periods)) != len(periods):
        issues.append(DataQualityIssue(company.ticker, "duplicates", "high", "duplicate reporting periods", len(periods) - len(set(periods))))
    return issues


def data_quality_report(issues: Sequence[DataQualityIssue]) -> dict[str, Any]:
    """Aggregate issues into a score and severity counts."""
    weights = {"high": 15, "medium": 5, "low": 1}
    counts = Counter(i.severity for i in issues)
    score = max(0, 100 - sum(weights.get(i.severity, 1) for i in issues))
    return {"score": score, "issues": len(issues), "by_severity": dict(counts),
            "status": "healthy" if score >= 90 else "degraded" if score >= 60 else "poor",
            "details": [i.to_dict() for i in issues]}
