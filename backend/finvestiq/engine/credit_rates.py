"""Credit risk, interest rate derivatives, fixed income portfolios, factor research and ML forecasting.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sstats

from .foundations import (
    ArrayLike,
    ConvergenceError,
    OptimizationError,
    ResultBase,
    ValidationError,
    as_array,
    as_matrix,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    fv_annuity,
    linear_interpolate,
    require,
    safe_divide,
)
from .market import (
    atr,
    bollinger_bands,
    macd,
    ohlc_frame,
    rsi,
)
from .simulation import (
    forecast_accuracy,
    ols,
)
from .statistics import (
    histogram,
)
from .valuation import (
    bond_convexity,
    bond_price,
    modified_duration,
)

# =============================================================================
# SECTION 73. CREDIT RISK ANALYTICS
# =============================================================================


def merton_distance_to_default(equity_value: float, equity_vol: float, debt_face: float, risk_free: float,
                               horizon: float = 1.0, *, drift: Optional[float] = None) -> dict[str, float]:
    """Merton structural model: solve for asset value and volatility, then distance to default.

    Equity is a call on the firm's assets struck at the face value of debt:
    E = V N(d1) - D e^{-rT} N(d2) and sigma_E E = N(d1) sigma_V V.
    """
    ensure_positive(equity_value, "equity_value")
    ensure_positive(equity_vol, "equity_vol")
    ensure_positive(debt_face, "debt_face")

    def equations(x: np.ndarray) -> list[float]:
        v, sv = x
        if v <= 0 or sv <= 0:
            return [1e6, 1e6]
        d1 = (math.log(v / debt_face) + (risk_free + 0.5 * sv**2) * horizon) / (sv * math.sqrt(horizon))
        d2 = d1 - sv * math.sqrt(horizon)
        e = v * sstats.norm.cdf(d1) - debt_face * math.exp(-risk_free * horizon) * sstats.norm.cdf(d2)
        return [e - equity_value, sstats.norm.cdf(d1) * sv * v - equity_vol * equity_value]

    v0 = equity_value + debt_face * math.exp(-risk_free * horizon)
    sv0 = equity_vol * equity_value / v0
    sol, info, ier, msg = sopt.fsolve(equations, [v0, sv0], full_output=True)
    if ier != 1:
        raise ConvergenceError(f"Merton model did not converge: {msg}")
    v, sv = float(sol[0]), float(sol[1])
    mu = risk_free if drift is None else drift
    dd = (math.log(v / debt_face) + (mu - 0.5 * sv**2) * horizon) / (sv * math.sqrt(horizon))
    pd_ = float(sstats.norm.cdf(-dd))
    debt_value = v - equity_value
    spread = -math.log(debt_value / (debt_face * math.exp(-risk_free * horizon))) / horizon if debt_value > 0 else float("nan")
    return {"asset_value": v, "asset_volatility": sv, "distance_to_default": dd, "default_probability": pd_,
            "market_value_of_debt": debt_value, "credit_spread": spread, "leverage": debt_face / v}


def hazard_rate_from_spread(spread: float, recovery: float = 0.4) -> float:
    """Constant hazard rate lambda = s / (1 - R)."""
    ensure_in_range(recovery, 0.0, 0.999, "recovery")
    return spread / (1 - recovery)


def survival_probability(hazard_rate: float, t: float) -> float:
    return math.exp(-hazard_rate * t)


def cumulative_default_probability(hazard_rate: float, t: float) -> float:
    return 1 - survival_probability(hazard_rate, t)


def cds_par_spread(hazard_rate: float, recovery: float, risk_free: float, maturity: float,
                   payments_per_year: int = 4) -> dict[str, float]:
    """Par CDS spread with a flat hazard rate and flat risk-free curve."""
    dt = 1.0 / payments_per_year
    times = np.arange(dt, maturity + 1e-9, dt)
    df = np.exp(-risk_free * times)
    surv = np.exp(-hazard_rate * times)
    prev_surv = np.concatenate([[1.0], surv[:-1]])
    premium_leg = float(np.sum(df * dt * (surv + prev_surv) / 2))
    protection_leg = float((1 - recovery) * np.sum(df * (prev_surv - surv)))
    spread = protection_leg / premium_leg
    return {"par_spread": spread, "par_spread_bp": spread * 1e4, "risky_annuity": premium_leg,
            "protection_leg_pv": protection_leg}


def credit_scorecard(features: Mapping[str, float], weights: Optional[Mapping[str, float]] = None,
                     *, base_score: float = 600.0, pdo: float = 20.0, base_odds: float = 50.0) -> dict[str, Any]:
    """Logistic scorecard: points = offset + factor * ln(odds of being good).

    ``features`` are pre-scaled risk drivers (weight-of-evidence style values).
    """
    default_weights = {"interest_coverage": 0.35, "debt_to_ebitda": -0.45, "current_ratio": 0.25,
                       "profit_margin": 0.30, "years_in_business": 0.10, "payment_history": 0.55}
    w = dict(default_weights if weights is None else weights)
    log_odds = math.log(base_odds) + sum(w.get(k, 0.0) * float(v) for k, v in features.items())
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    score = offset + factor * log_odds
    pd_ = 1 / (1 + math.exp(log_odds))
    grade = next(g for cut, g in ((750, "A"), (700, "B"), (650, "C"), (600, "D"), (550, "E"), (-1e9, "F")) if score >= cut)
    return {"score": score, "probability_of_default": pd_, "grade": grade,
            "contributions": {k: w.get(k, 0.0) * float(v) * factor for k, v in features.items()}}


def rating_migration_forecast(transition_matrix: Any, initial_distribution: ArrayLike, years: int,
                              ratings: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Project a rating distribution forward with a Markov transition matrix."""
    p = as_matrix(transition_matrix, "transition_matrix", square=True)
    require(np.allclose(p.sum(axis=1), 1.0, atol=1e-6), "transition matrix rows must sum to 1")
    x = as_array(initial_distribution, "initial_distribution")
    require(len(x) == p.shape[0], "distribution must match matrix size")
    labels = list(ratings) if ratings else [f"R{i}" for i in range(len(x))]
    path = [x.copy()]
    for _ in range(years):
        x = x @ p
        path.append(x.copy())
    multi = np.linalg.matrix_power(p, years)
    return {"distribution": dict(zip(labels, x.tolist())), "path": [v.tolist() for v in path],
            "cumulative_default_by_rating": dict(zip(labels, multi[:, -1].tolist()))}


def generator_matrix_from_transitions(annual_matrix: Any) -> np.ndarray:
    """Approximate continuous-time generator via the matrix logarithm (negatives clipped)."""
    p = as_matrix(annual_matrix, "annual_matrix", square=True)
    q = np.real(sla.logm(p))
    off = q - np.diag(np.diag(q))
    off = np.maximum(off, 0)
    np.fill_diagonal(off, -off.sum(axis=1))
    return off


def portfolio_expected_loss(exposures: ArrayLike, pds: ArrayLike, lgds: ArrayLike) -> dict[str, float]:
    """Expected loss of a loan book."""
    e, p, l = as_array(exposures, "exposures"), as_array(pds, "pds"), as_array(lgds, "lgds")
    ensure_same_length(e, p, l, names=["exposures", "pds", "lgds"])
    el = e * p * l
    return {"expected_loss": float(el.sum()), "expected_loss_rate": float(el.sum() / e.sum()),
            "total_exposure": float(e.sum())}


def vasicek_portfolio_loss(pd_: float, rho: float, confidence: float = 0.999, lgd: float = 0.45) -> dict[str, float]:
    """Asymptotic single risk factor (Basel IRB) loss quantile and capital."""
    ensure_probability(pd_, "pd")
    ensure_in_range(rho, 0.0, 0.999, "rho")
    wcdr = float(sstats.norm.cdf((sstats.norm.ppf(pd_) + math.sqrt(rho) * sstats.norm.ppf(confidence)) / math.sqrt(1 - rho)))
    return {"worst_case_default_rate": wcdr, "unexpected_loss_capital": lgd * (wcdr - pd_),
            "expected_loss": lgd * pd_}


def basel_corporate_correlation(pd_: float) -> float:
    """Basel II corporate asset correlation as a function of PD."""
    k = (1 - math.exp(-50 * pd_)) / (1 - math.exp(-50))
    return 0.12 * k + 0.24 * (1 - k)


def simulate_credit_portfolio_losses(exposures: ArrayLike, pds: ArrayLike, lgds: ArrayLike, rho: float = 0.2,
                                     simulations: int = 20_000, seed: Optional[int] = None) -> dict[str, Any]:
    """One-factor Gaussian copula Monte Carlo of portfolio credit losses."""
    e, p, l = as_array(exposures, "exposures"), as_array(pds, "pds"), as_array(lgds, "lgds")
    ensure_same_length(e, p, l, names=["exposures", "pds", "lgds"])
    rng = np.random.default_rng(seed)
    thresholds = sstats.norm.ppf(np.clip(p, 1e-12, 1 - 1e-12))
    losses = np.empty(simulations)
    batch = 2_000
    for start in range(0, simulations, batch):
        n = min(batch, simulations - start)
        m = rng.standard_normal((n, 1))
        eps = rng.standard_normal((n, len(e)))
        latent = math.sqrt(rho) * m + math.sqrt(1 - rho) * eps
        losses[start : start + n] = ((latent < thresholds) * (e * l)).sum(axis=1)
    el = float(losses.mean())
    q99, q999 = np.quantile(losses, [0.99, 0.999])
    return {"expected_loss": el, "var_99": float(q99), "var_999": float(q999),
            "economic_capital_999": float(q999 - el),
            "expected_shortfall_99": float(losses[losses >= q99].mean()),
            "loss_distribution": histogram(losses, 40)}


def credit_valuation_adjustment(expected_exposure: ArrayLike, times: ArrayLike, hazard_rate: float,
                                recovery: float = 0.4, risk_free: float = 0.03) -> float:
    """Unilateral CVA = (1 - R) * sum EE(t) * DF(t) * PD(t_{i-1}, t_i)."""
    ee = as_array(expected_exposure, "expected_exposure")
    t = as_array(times, "times")
    ensure_same_length(ee, t, names=["expected_exposure", "times"])
    prev = np.concatenate([[0.0], t[:-1]])
    marginal_pd = np.exp(-hazard_rate * prev) - np.exp(-hazard_rate * t)
    return float((1 - recovery) * np.sum(ee * np.exp(-risk_free * t) * marginal_pd))


def loan_pricing(principal: float, pd_: float, lgd: float, funding_cost: float, operating_cost_rate: float,
                 capital_ratio: float, target_roe: float, tax_rate: float = 0.25) -> dict[str, float]:
    """Risk-based loan pricing: required rate covering funding, EL, costs and return on capital."""
    el = pd_ * lgd
    capital = principal * capital_ratio
    required_profit = capital * target_roe / (1 - tax_rate)
    rate = funding_cost * (1 - capital_ratio) + el + operating_cost_rate + required_profit / principal
    return {"required_rate": rate, "expected_loss_rate": el, "capital": capital,
            "risk_adjusted_return": (rate - funding_cost * (1 - capital_ratio) - el - operating_cost_rate)
            * principal * (1 - tax_rate) / capital}


def z_spread(price: float, cash_flows: ArrayLike, times: ArrayLike, zero_rates: ArrayLike) -> float:
    """Constant spread over the zero curve that reprices a bond (continuous compounding)."""
    cf, t, z = as_array(cash_flows, "cash_flows"), as_array(times, "times"), as_array(zero_rates, "zero_rates")
    ensure_same_length(cf, t, z, names=["cash_flows", "times", "zero_rates"])
    func = lambda s: float(np.sum(cf * np.exp(-(z + s) * t))) - price  # noqa: E731
    return float(sopt.brentq(func, -0.5, 2.0))


# =============================================================================
# SECTION 74. INTEREST RATE DERIVATIVES
# =============================================================================


@dataclass
class DiscountCurve:
    """Zero curve with log-linear interpolation of discount factors."""

    times: list[float]
    zero_rates: list[float]  # continuously compounded

    def __post_init__(self) -> None:
        require(len(self.times) == len(self.zero_rates) and len(self.times) >= 1, "times and rates must align")
        require(all(t > 0 for t in self.times), "curve times must be positive")
        order = np.argsort(self.times)
        self.times = [float(self.times[i]) for i in order]
        self.zero_rates = [float(self.zero_rates[i]) for i in order]

    def discount(self, t: float) -> float:
        if t <= 0:
            return 1.0
        log_dfs = [-r * tt for r, tt in zip(self.zero_rates, self.times)]
        if t <= self.times[0]:
            return math.exp(-self.zero_rates[0] * t)
        if t >= self.times[-1]:
            return math.exp(-self.zero_rates[-1] * t)
        return math.exp(linear_interpolate(t, self.times, log_dfs))

    def zero(self, t: float) -> float:
        return -math.log(self.discount(t)) / t if t > 0 else self.zero_rates[0]

    def forward(self, t1: float, t2: float) -> float:
        """Simple (money-market) forward rate between t1 and t2."""
        require(t2 > t1 >= 0, "t2 must exceed t1")
        return (self.discount(t1) / self.discount(t2) - 1) / (t2 - t1)

    def shifted(self, bp: float) -> "DiscountCurve":
        return DiscountCurve(list(self.times), [r + bp / 1e4 for r in self.zero_rates])

    @classmethod
    def flat(cls, rate: float, max_t: float = 50.0) -> "DiscountCurve":
        return cls([0.25, 1.0, 5.0, 10.0, max_t], [rate] * 5)


def fra_rate(curve: DiscountCurve, start: float, end: float) -> float:
    """Fair forward rate agreement rate."""
    return curve.forward(start, end)


def fra_value(curve: DiscountCurve, notional: float, contract_rate: float, start: float, end: float,
              pay_fixed: bool = True) -> float:
    """Mark-to-market of a FRA (pay fixed receives floating)."""
    tau = end - start
    fwd = curve.forward(start, end)
    sign = 1 if pay_fixed else -1
    return sign * notional * (fwd - contract_rate) * tau * curve.discount(end)


def swap_schedule(maturity: float, frequency: int) -> np.ndarray:
    ensure_positive(maturity, "maturity")
    n = int(round(maturity * frequency))
    require(n >= 1, "swap must have at least one period")
    return np.arange(1, n + 1) / frequency


def par_swap_rate(curve: DiscountCurve, maturity: float, frequency: int = 2, start: float = 0.0) -> float:
    """Par fixed rate of a (forward starting) vanilla interest rate swap."""
    times = start + swap_schedule(maturity, frequency)
    annuity = sum(curve.discount(t) / frequency for t in times)
    return (curve.discount(start) - curve.discount(times[-1])) / annuity


def swap_value(curve: DiscountCurve, notional: float, fixed_rate: float, maturity: float, frequency: int = 2,
               pay_fixed: bool = True) -> dict[str, float]:
    """Value, PV01 and par rate of a payer (or receiver) swap starting today."""
    times = swap_schedule(maturity, frequency)
    annuity = sum(curve.discount(t) / frequency for t in times)
    fixed_leg = notional * fixed_rate * annuity
    float_leg = notional * (1 - curve.discount(times[-1]))
    value = (float_leg - fixed_leg) if pay_fixed else (fixed_leg - float_leg)
    up = curve.shifted(1.0)
    annuity_up = sum(up.discount(t) / frequency for t in times)
    value_up_float = notional * (1 - up.discount(times[-1]))
    value_up = (value_up_float - notional * fixed_rate * annuity_up) * (1 if pay_fixed else -1)
    return {"value": value, "fixed_leg_pv": fixed_leg, "floating_leg_pv": float_leg,
            "par_rate": (1 - curve.discount(times[-1])) / annuity, "pv01": value_up - value,
            "annuity": annuity * notional}


def bootstrap_swap_curve(swap_rates: Mapping[float, float], frequency: int = 1) -> DiscountCurve:
    """Bootstrap a discount curve from par swap rates on a regular grid."""
    maturities = sorted(swap_rates)
    dfs: dict[float, float] = {}
    step = 1.0 / frequency
    for i, m in enumerate(maturities):
        require(abs(m - step * (i + 1)) < 1e-9, "swap maturities must form a regular grid from one period")
        s = swap_rates[m]
        annuity_prev = sum(dfs[t] * step for t in maturities[:i])
        dfs[m] = (1 - s * annuity_prev) / (1 + s * step)
    return DiscountCurve(list(dfs), [-math.log(d) / t for t, d in dfs.items()])


def black_caplet(curve: DiscountCurve, notional: float, strike: float, start: float, end: float, vol: float,
                 is_cap: bool = True) -> float:
    """Black-76 caplet (or floorlet) price."""
    tau = end - start
    f = curve.forward(start, end)
    df = curve.discount(end)
    if start <= 0:
        intrinsic = max(f - strike, 0) if is_cap else max(strike - f, 0)
        return notional * tau * df * intrinsic
    sd = vol * math.sqrt(start)
    d1 = (math.log(f / strike) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    if is_cap:
        return notional * tau * df * (f * sstats.norm.cdf(d1) - strike * sstats.norm.cdf(d2))
    return notional * tau * df * (strike * sstats.norm.cdf(-d2) - f * sstats.norm.cdf(-d1))


def cap_floor_price(curve: DiscountCurve, notional: float, strike: float, maturity: float, vol: float,
                    frequency: int = 4, is_cap: bool = True) -> dict[str, Any]:
    """Cap or floor as a strip of caplets (first fixing excluded)."""
    times = swap_schedule(maturity, frequency)
    starts = np.concatenate([[0.0], times[:-1]])
    lets = [black_caplet(curve, notional, strike, s, e, vol, is_cap) for s, e in zip(starts[1:], times[1:])]
    return {"price": float(sum(lets)), "caplets": lets, "type": "cap" if is_cap else "floor"}


def black_swaption(curve: DiscountCurve, notional: float, strike: float, expiry: float, tenor: float, vol: float,
                   frequency: int = 2, payer: bool = True) -> dict[str, float]:
    """European swaption price under Black-76 on the forward swap rate."""
    ensure_positive(expiry, "expiry")
    times = expiry + swap_schedule(tenor, frequency)
    annuity = sum(curve.discount(t) / frequency for t in times)
    fwd = (curve.discount(expiry) - curve.discount(times[-1])) / annuity
    sd = vol * math.sqrt(expiry)
    d1 = (math.log(fwd / strike) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    if payer:
        price = notional * annuity * (fwd * sstats.norm.cdf(d1) - strike * sstats.norm.cdf(d2))
    else:
        price = notional * annuity * (strike * sstats.norm.cdf(-d2) - fwd * sstats.norm.cdf(-d1))
    return {"price": float(price), "forward_swap_rate": fwd, "annuity": annuity * notional}


def futures_fair_value(spot: float, rate: float, dividend_yield: float, years: float) -> float:
    """Equity index futures fair value under continuous carry."""
    return spot * math.exp((rate - dividend_yield) * years)


def convexity_adjustment(futures_rate: float, sigma: float, t1: float, t2: float) -> float:
    """Ho-Lee style convexity adjustment: forward = futures - 0.5 sigma^2 t1 t2."""
    return futures_rate - 0.5 * sigma**2 * t1 * t2


def swap_curve_risk(curve: DiscountCurve, notional: float, fixed_rate: float, maturity: float,
                    buckets: Sequence[float] = (1, 2, 5, 10, 30), frequency: int = 2) -> dict[float, float]:
    """Bucketed DV01 of a payer swap by bumping each curve node by 1bp."""
    base = swap_value(curve, notional, fixed_rate, maturity, frequency)["value"]
    out: dict[float, float] = {}
    for b in buckets:
        times = list(curve.times)
        rates = list(curve.zero_rates)
        if b not in times:
            rates.append(curve.zero(b))
            times.append(float(b))
        bumped = DiscountCurve(times, [r + (1e-4 if t == b else 0.0) for t, r in zip(times, rates)])
        out[float(b)] = swap_value(bumped, notional, fixed_rate, maturity, frequency)["value"] - base
    return out


# =============================================================================
# SECTION 75. FIXED INCOME PORTFOLIO MANAGEMENT
# =============================================================================


@dataclass
class BondPosition(ResultBase):
    identifier: str
    face: float
    coupon_rate: float
    years_to_maturity: float
    ytm: float
    frequency: int = 2
    rating: str = "BBB"
    sector: str = "corporate"

    @property
    def price(self) -> float:
        return bond_price(100.0, self.coupon_rate, self.ytm, self.years_to_maturity, self.frequency)

    @property
    def market_value(self) -> float:
        return self.face * self.price / 100.0

    @property
    def modified_duration(self) -> float:
        return modified_duration(100.0, self.coupon_rate, self.ytm, self.years_to_maturity, self.frequency)

    @property
    def convexity(self) -> float:
        return bond_convexity(100.0, self.coupon_rate, self.ytm, self.years_to_maturity, self.frequency)


def bond_portfolio_analytics(positions: Sequence[BondPosition]) -> dict[str, Any]:
    """Market value weighted duration, convexity, yield and rating mix."""
    require(len(positions) >= 1, "portfolio has no bonds")
    mv = np.array([p.market_value for p in positions])
    w = mv / mv.sum()
    dur = np.array([p.modified_duration for p in positions])
    conv = np.array([p.convexity for p in positions])
    ytm = np.array([p.ytm for p in positions])
    mats = np.array([p.years_to_maturity for p in positions])
    ratings: dict[str, float] = defaultdict(float)
    sectors: dict[str, float] = defaultdict(float)
    for p, wi in zip(positions, w):
        ratings[p.rating] += wi
        sectors[p.sector] += wi
    return {"market_value": float(mv.sum()), "modified_duration": float(w @ dur), "convexity": float(w @ conv),
            "yield": float(w @ ytm), "average_maturity": float(w @ mats),
            "dv01": float(mv.sum() * (w @ dur) * 1e-4), "rating_mix": dict(ratings), "sector_mix": dict(sectors)}


def immunization_weights(target_duration: float, duration_short: float, duration_long: float) -> dict[str, float]:
    """Two-bond barbell weights matching a target duration."""
    require(duration_short < target_duration < duration_long, "target must lie between the two bond durations")
    w_long = (target_duration - duration_short) / (duration_long - duration_short)
    return {"short_weight": 1 - w_long, "long_weight": w_long}


def redington_immunization_check(asset_pv: float, asset_duration: float, asset_convexity: float,
                                 liability_pv: float, liability_duration: float, liability_convexity: float) -> dict[str, Any]:
    """Redington conditions: PV_A >= PV_L, matched durations, convexity_A >= convexity_L."""
    dollar_gap = asset_pv * asset_duration - liability_pv * liability_duration
    return {"pv_condition": asset_pv >= liability_pv,
            "duration_gap": asset_duration - liability_duration,
            "dollar_duration_gap": dollar_gap,
            "convexity_condition": asset_convexity >= liability_convexity,
            "immunized": asset_pv >= liability_pv and abs(asset_duration - liability_duration) < 0.05
            and asset_convexity >= liability_convexity}


def cash_flow_matching(liabilities: Mapping[float, float], bonds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cheapest bond portfolio whose cash flows cover each liability (LP).

    ``bonds``: each with ``price``, ``coupon`` (per 100 face, annual) and
    ``maturity`` (whole years).  Surplus cash is carried forward at 0%.
    """
    years = sorted(liabilities)
    require(bool(years), "no liabilities supplied")
    n = len(bonds)
    horizon = int(max(years))
    cf = np.zeros((horizon, n))
    for j, b in enumerate(bonds):
        m = int(b["maturity"])
        for t in range(1, min(m, horizon) + 1):
            cf[t - 1, j] = b["coupon"] + (100.0 if t == m else 0.0)
    prices = np.array([b["price"] for b in bonds], dtype=float)
    # Variables: x_j (units) and surplus s_t; cumulative cover constraints.
    cost = np.concatenate([prices, np.zeros(horizon)])
    a_eq = np.zeros((horizon, n + horizon))
    b_eq = np.zeros(horizon)
    for t in range(horizon):
        a_eq[t, :n] = cf[t]
        a_eq[t, n + t] = -1.0
        if t > 0:
            a_eq[t, n + t - 1] = 1.0
        b_eq[t] = liabilities.get(float(t + 1), liabilities.get(t + 1, 0.0))
    res = sopt.linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=[(0, None)] * (n + horizon), method="highs")
    if not res.success:
        raise OptimizationError(f"cash flow matching infeasible: {res.message}")
    units = res.x[:n]
    return {"units": units.tolist(), "cost": float(res.fun), "surplus": res.x[n:].tolist(),
            "bonds_used": [bonds[j].get("id", j) for j in range(n) if units[j] > 1e-9]}


def bond_ladder(total: float, start_year: int, end_year: int, yields: Mapping[int, float]) -> list[dict[str, float]]:
    """Equal-weighted ladder of zero-coupon rungs with maturity values."""
    require(end_year >= start_year >= 1, "invalid ladder range")
    rungs = list(range(start_year, end_year + 1))
    each = total / len(rungs)
    return [{"maturity": y, "investment": each, "yield": yields.get(y, float("nan")),
             "maturity_value": each * (1 + yields.get(y, 0.0)) ** y} for y in rungs]


def horizon_return(price_now: float, coupon: float, years: float, price_at_horizon: float,
                   reinvestment_rate: float, frequency: int = 2) -> float:
    """Total annualised return over a holding period including reinvested coupons."""
    n = int(round(years * frequency))
    c = coupon / frequency
    fv_coupons = fv_annuity(c, reinvestment_rate / frequency, n)
    total = price_at_horizon + fv_coupons
    return (total / price_now) ** (1 / years) - 1


def roll_down_return(curve: Mapping[float, float], maturity: float, horizon: float = 1.0) -> dict[str, float]:
    """Carry plus roll-down of a zero-coupon bond on an unchanged curve."""
    tenors = sorted(curve)
    y_now = linear_interpolate(maturity, tenors, [curve[t] for t in tenors])
    y_later = linear_interpolate(maturity - horizon, tenors, [curve[t] for t in tenors])
    p_now = (1 + y_now) ** -maturity
    p_later = (1 + y_later) ** -(maturity - horizon)
    total = p_later / p_now - 1
    return {"yield_now": y_now, "yield_at_horizon": y_later, "total_return": total,
            "carry": (1 + y_now) ** horizon - 1, "roll_down": total - ((1 + y_now) ** horizon - 1)}


def liability_driven_hedge_ratio(asset_dv01: float, liability_dv01: float) -> dict[str, float]:
    """Interest rate hedge ratio of an LDI programme."""
    ensure_positive(liability_dv01, "liability_dv01")
    ratio = asset_dv01 / liability_dv01
    return {"hedge_ratio": ratio, "unhedged_dv01": liability_dv01 - asset_dv01,
            "status": "over-hedged" if ratio > 1.05 else "under-hedged" if ratio < 0.95 else "matched"}


def funded_status(assets: float, liability_cash_flows: ArrayLike, discount_rate: float) -> dict[str, float]:
    """Pension funded status from projected benefit payments."""
    cfs = as_array(liability_cash_flows, "liability_cash_flows")
    pv = float(np.sum(cfs / (1 + discount_rate) ** np.arange(1, len(cfs) + 1)))
    times = np.arange(1, len(cfs) + 1)
    disc = cfs / (1 + discount_rate) ** times
    duration = float(np.sum(times * disc) / disc.sum()) if disc.sum() else 0.0
    return {"liability_pv": pv, "funded_ratio": assets / pv, "surplus": assets - pv,
            "liability_duration": duration / (1 + discount_rate)}


# =============================================================================
# SECTION 76. FACTOR INVESTING RESEARCH
# =============================================================================


def cross_sectional_zscore(frame: pd.DataFrame, winsor: float = 0.025) -> pd.DataFrame:
    """Winsorised z-scores of each row (date) across assets (columns)."""
    lo = frame.quantile(winsor, axis=1)
    hi = frame.quantile(1 - winsor, axis=1)
    clipped = frame.clip(lower=lo, upper=hi, axis=0)
    mean = clipped.mean(axis=1)
    std = clipped.std(axis=1).replace(0, np.nan)
    return clipped.sub(mean, axis=0).div(std, axis=0)


def momentum_factor(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """12-1 style momentum signal."""
    return prices.shift(skip) / prices.shift(lookback) - 1


def low_volatility_factor(prices: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    """Negative trailing volatility (higher = less volatile)."""
    return -prices.pct_change().rolling(window).std()


def short_term_reversal_factor(prices: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Negative one-month return."""
    return -(prices / prices.shift(window) - 1)


def information_coefficient(signal: pd.DataFrame, forward_returns: pd.DataFrame, method: str = "spearman") -> pd.Series:
    """Per-date rank (or Pearson) correlation between signal and forward returns."""
    common = signal.index.intersection(forward_returns.index)
    out = {}
    for d in common:
        s = signal.loc[d]
        r = forward_returns.loc[d]
        mask = s.notna() & r.notna()
        if mask.sum() >= 3:
            out[d] = float(s[mask].corr(r[mask], method=method))
    return pd.Series(out, dtype=float)


def ic_summary(ic: pd.Series) -> dict[str, float]:
    """Mean IC, IC volatility, ICIR and t-statistic."""
    v = ic.dropna()
    require(len(v) >= 3, "not enough IC observations")
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    return {"mean_ic": mean, "ic_std": sd, "icir": safe_divide(mean, sd), "t_stat": safe_divide(mean, sd / math.sqrt(len(v))),
            "hit_rate": float((v > 0).mean()), "observations": int(len(v))}


def forward_returns(prices: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Forward simple returns aligned to the signal date."""
    return prices.shift(-horizon) / prices - 1


def quantile_returns(signal: pd.DataFrame, fwd: pd.DataFrame, quantiles: int = 5) -> pd.DataFrame:
    """Average forward return by signal quantile for each date (rows) and quantile (cols)."""
    rows = {}
    for d in signal.index.intersection(fwd.index):
        s, r = signal.loc[d], fwd.loc[d]
        mask = s.notna() & r.notna()
        if mask.sum() < quantiles:
            continue
        labels = pd.qcut(s[mask].rank(method="first"), quantiles, labels=False) + 1
        rows[d] = r[mask].groupby(labels).mean()
    return pd.DataFrame(rows).T.sort_index()


def factor_report(signal: pd.DataFrame, prices: pd.DataFrame, horizon: int = 21, quantiles: int = 5) -> dict[str, Any]:
    """Alphalens-style tear sheet: IC statistics, quantile spread and turnover."""
    fwd = forward_returns(prices, horizon)
    ic = information_coefficient(signal, fwd)
    q = quantile_returns(signal, fwd, quantiles)
    spread = (q[quantiles] - q[1]) if not q.empty else pd.Series(dtype=float)
    ranks = signal.rank(axis=1, pct=True)
    top = ranks >= 1 - 1 / quantiles
    turnover = float((top != top.shift(1)).sum(axis=1).iloc[1:].mean() / max(top.sum(axis=1).mean(), 1))
    monotonic = bool(np.all(np.diff(q.mean().to_numpy()) > 0)) if not q.empty else False
    return {"ic": ic_summary(ic) if len(ic.dropna()) >= 3 else None,
            "quantile_mean_returns": q.mean().to_dict() if not q.empty else {},
            "long_short_spread": float(spread.mean()) if len(spread) else float("nan"),
            "spread_t_stat": float(spread.mean() / (spread.std(ddof=1) / math.sqrt(len(spread)))) if len(spread) > 2 else float("nan"),
            "monotonic": monotonic, "top_quantile_turnover": turnover, "horizon": horizon}


def ic_decay(signal: pd.DataFrame, prices: pd.DataFrame, horizons: Sequence[int] = (1, 5, 10, 21, 63)) -> dict[int, float]:
    """Mean IC as the forecast horizon lengthens (signal half-life)."""
    out = {}
    for h in horizons:
        ic = information_coefficient(signal, forward_returns(prices, h)).dropna()
        out[h] = float(ic.mean()) if len(ic) else float("nan")
    return out


def combine_factors(signals: Mapping[str, pd.DataFrame], weights: Optional[Mapping[str, float]] = None) -> pd.DataFrame:
    """Weighted sum of cross-sectionally standardised factor signals."""
    require(bool(signals), "no signals supplied")
    w = weights or {k: 1.0 for k in signals}
    total = None
    for name, sig in signals.items():
        z = cross_sectional_zscore(sig) * w.get(name, 0.0)
        total = z if total is None else total.add(z, fill_value=0.0)
    return total / sum(abs(v) for v in w.values())


def factor_portfolio_returns(signal: pd.DataFrame, prices: pd.DataFrame, *, quantile: float = 0.2,
                             rebalance: int = 21, long_short: bool = True) -> pd.Series:
    """Daily returns of a periodically rebalanced quantile factor portfolio."""
    rets = prices.pct_change()
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    current = pd.Series(0.0, index=prices.columns)
    for i, d in enumerate(prices.index):
        if i % rebalance == 0:
            s = signal.loc[d].dropna() if d in signal.index else pd.Series(dtype=float)
            current = pd.Series(0.0, index=prices.columns)
            if len(s) >= 5:
                k = max(1, int(len(s) * quantile))
                ordered = s.sort_values()
                current[ordered.index[-k:]] = (0.5 if long_short else 1.0) / k
                if long_short:
                    current[ordered.index[:k]] = -0.5 / k
        weights.loc[d] = current
    return (weights.shift(1) * rets).sum(axis=1).iloc[1:]


def fama_macbeth(returns: pd.DataFrame, exposures: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Fama-MacBeth two-pass regression of returns on characteristics.

    For each date the cross-section of next-period returns is regressed on
    current exposures; the time-series of slopes gives premia and t-stats.
    """
    names = list(exposures)
    slopes = []
    dates = returns.index[:-1]
    for i, d in enumerate(dates):
        nxt = returns.index[i + 1]
        y = returns.loc[nxt]
        x = pd.DataFrame({n: exposures[n].loc[d] if d in exposures[n].index else np.nan for n in names})
        mask = y.notna() & x.notna().all(axis=1)
        if mask.sum() <= len(names) + 2:
            continue
        reg = ols(y[mask].to_numpy(), x[mask].to_numpy(), names=names, keep_residuals=False)
        slopes.append([reg.coefficients[n] for n in names])
    require(len(slopes) >= 3, "not enough cross-sections for Fama-MacBeth")
    arr = np.array(slopes)
    mean = arr.mean(axis=0)
    se = arr.std(axis=0, ddof=1) / math.sqrt(len(arr))
    return {"premia": dict(zip(names, mean.tolist())), "t_stats": dict(zip(names, (mean / se).tolist())),
            "periods": len(arr)}


# =============================================================================
# SECTION 77. MACHINE LEARNING FORECASTING
# =============================================================================


def build_features(ohlcv: Union[pd.DataFrame, Mapping[str, ArrayLike]], *, lags: Sequence[int] = (1, 2, 3, 5, 10),
                   windows: Sequence[int] = (5, 10, 21, 63)) -> pd.DataFrame:
    """Engineer price/volume features using only information available at each date."""
    f = ohlc_frame(ohlcv)
    c = f["close"].astype(float)
    r = c.pct_change()
    feats = pd.DataFrame(index=f.index)
    for lag in lags:
        feats[f"ret_lag_{lag}"] = r.shift(lag - 1)
    for w in windows:
        feats[f"ret_{w}d"] = c / c.shift(w) - 1
        feats[f"vol_{w}d"] = r.rolling(w).std()
        feats[f"zscore_{w}d"] = (c - c.rolling(w).mean()) / c.rolling(w).std()
    feats["rsi_14"] = rsi(c.to_numpy()) / 100
    m = macd(c.to_numpy())
    feats["macd_hist"] = m["histogram"] / c.to_numpy()
    bb = bollinger_bands(c.to_numpy())
    feats["bb_pct_b"] = bb["percent_b"]
    feats["atr_pct"] = atr(f["high"], f["low"], f["close"]) / c.to_numpy()
    feats["hl_range"] = (f["high"] - f["low"]) / c
    if f["volume"].sum() > 0:
        v = f["volume"].astype(float)
        feats["rel_volume"] = v / v.rolling(21).mean()
        feats["volume_trend"] = v.rolling(5).mean() / v.rolling(21).mean()
    feats["day_of_week"] = [d.weekday() if hasattr(d, "weekday") else 0 for d in f.index]
    return feats.replace([np.inf, -np.inf], np.nan)


def make_target(close: Union[pd.Series, ArrayLike], horizon: int = 5, kind: str = "direction") -> pd.Series:
    """Forward target: ``direction`` (1 if up), ``return`` or ``volatility``."""
    c = close if isinstance(close, pd.Series) else pd.Series(as_array(close, "close"))
    fwd = c.shift(-horizon) / c - 1
    if kind == "direction":
        return (fwd > 0).astype(float).where(fwd.notna())
    if kind == "return":
        return fwd
    if kind == "volatility":
        return c.pct_change().rolling(horizon).std().shift(-horizon)
    raise ValidationError(f"unknown target kind '{kind}'")


def purged_walk_forward_splits(n: int, n_splits: int = 5, *, embargo: int = 5, min_train: Optional[int] = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits with an embargo gap to prevent label leakage."""
    ensure_int(n_splits, "n_splits", minimum=2)
    test_size = n // (n_splits + 1)
    require(test_size >= 5, "not enough samples for the requested splits")
    start_train = min_train or test_size
    splits = []
    for k in range(n_splits):
        test_start = start_train + k * test_size
        test_end = min(test_start + test_size, n)
        train_end = max(test_start - embargo, 1)
        if test_start >= n:
            break
        splits.append((np.arange(0, train_end), np.arange(test_start, test_end)))
    return splits


@dataclass
class MLForecastResult(ResultBase):
    model: str
    task: str
    folds: int
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    feature_importance: dict[str, float]
    latest_prediction: float
    latest_probability: Optional[float]
    predictions: list[float]


def _make_model(name: str, task: str, seed: int = 0) -> Any:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "random_forest":
        return (RandomForestClassifier if task == "classification" else RandomForestRegressor)(
            n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=seed, n_jobs=1)
    if name == "gradient_boosting":
        return (GradientBoostingClassifier if task == "classification" else GradientBoostingRegressor)(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed)
    if name == "linear":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000) if task == "classification"
                             else Ridge(alpha=10.0))
    raise ValidationError(f"unknown model '{name}'", details={"allowed": ["random_forest", "gradient_boosting", "linear"]})


def ml_forecast(ohlcv: Union[pd.DataFrame, Mapping[str, ArrayLike]], *, horizon: int = 5, model: str = "random_forest",
                task: str = "classification", n_splits: int = 5, embargo: Optional[int] = None,
                seed: int = 0) -> MLForecastResult:
    """Walk-forward ML forecast of direction (classification) or forward return (regression).

    Out-of-sample metrics are compared with a naive baseline (majority class
    or zero return) so that apparent skill can be judged honestly.
    """
    require(task in {"classification", "regression"}, "task must be classification or regression")
    f = ohlc_frame(ohlcv)
    feats = build_features(f)
    target = make_target(f["close"].astype(float), horizon, "direction" if task == "classification" else "return")
    data = feats.join(target.rename("target")).dropna()
    require(len(data) >= 150, "at least 150 complete rows are needed for ML forecasting")
    x = data.drop(columns="target").to_numpy()
    y = data["target"].to_numpy()
    preds = np.full(len(y), np.nan)
    probs = np.full(len(y), np.nan)
    importances = np.zeros(x.shape[1])
    splits = purged_walk_forward_splits(len(y), n_splits, embargo=embargo if embargo is not None else horizon)
    for train_idx, test_idx in splits:
        mdl = _make_model(model, task, seed)
        if task == "classification" and len(np.unique(y[train_idx])) < 2:
            continue
        mdl.fit(x[train_idx], y[train_idx])
        preds[test_idx] = mdl.predict(x[test_idx])
        if task == "classification" and hasattr(mdl, "predict_proba"):
            probs[test_idx] = mdl.predict_proba(x[test_idx])[:, 1]
        est = mdl.steps[-1][1] if hasattr(mdl, "steps") else mdl
        if hasattr(est, "feature_importances_"):
            importances += est.feature_importances_
        elif hasattr(est, "coef_"):
            importances += np.abs(np.ravel(est.coef_))
    mask = np.isfinite(preds)
    require(mask.sum() > 10, "walk-forward produced too few predictions")
    yt, yp = y[mask], preds[mask]
    if task == "classification":
        majority = float(np.round(y[: np.argmax(mask)].mean())) if np.argmax(mask) > 0 else 1.0
        tp = float(np.sum((yp == 1) & (yt == 1)))
        fp = float(np.sum((yp == 1) & (yt == 0)))
        fn = float(np.sum((yp == 0) & (yt == 1)))
        metrics = {"accuracy": float((yp == yt).mean()), "precision": safe_divide(tp, tp + fp, 0.0),
                   "recall": safe_divide(tp, tp + fn, 0.0)}
        pm = probs[mask]
        if np.isfinite(pm).all() and len(np.unique(yt)) == 2:
            from sklearn.metrics import roc_auc_score

            metrics["roc_auc"] = float(roc_auc_score(yt, pm))
        baseline = {"accuracy": float((yt == majority).mean())}
    else:
        metrics = forecast_accuracy(yt, yp)
        metrics["information_coefficient"] = float(sstats.spearmanr(yt, yp)[0])
        baseline = forecast_accuracy(yt, np.zeros_like(yt))
    names = list(data.drop(columns="target").columns)
    total_imp = importances.sum() or 1.0
    ranked = dict(sorted(zip(names, (importances / total_imp).tolist()), key=lambda kv: -kv[1])[:15])
    final = _make_model(model, task, seed)
    final.fit(x, y)
    latest_x = feats.dropna().iloc[[-1]].to_numpy()
    latest_pred = float(final.predict(latest_x)[0])
    latest_prob = float(final.predict_proba(latest_x)[0, 1]) if task == "classification" and hasattr(final, "predict_proba") else None
    return MLForecastResult(model=model, task=task, folds=len(splits), metrics=metrics, baseline_metrics=baseline,
                            feature_importance=ranked, latest_prediction=latest_pred, latest_probability=latest_prob,
                            predictions=[float(p) for p in preds[mask][-50:]])


def cluster_assets(returns: pd.DataFrame, n_clusters: int = 4, seed: int = 0) -> dict[str, Any]:
    """K-means clustering of assets on return correlations (via PCA embedding)."""
    from sklearn.cluster import KMeans

    x = as_matrix(returns, "returns", min_rows=10)
    require(x.shape[1] >= n_clusters, "need at least as many assets as clusters")
    corr = np.corrcoef(x, rowvar=False)
    vals, vecs = np.linalg.eigh(corr)
    k = min(5, x.shape[1])
    embed = vecs[:, -k:] * np.sqrt(np.maximum(vals[-k:], 0))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(embed)
    names = list(returns.columns) if isinstance(returns, pd.DataFrame) else [f"asset_{i}" for i in range(x.shape[1])]
    clusters: dict[int, list[str]] = defaultdict(list)
    for name, lab in zip(names, km.labels_):
        clusters[int(lab)].append(str(name))
    return {"clusters": dict(clusters), "labels": dict(zip(map(str, names), km.labels_.tolist())),
            "inertia": float(km.inertia_)}


def regime_classifier_features(returns: ArrayLike, window: int = 21) -> pd.DataFrame:
    """Rolling features used to classify market regimes."""
    r = pd.Series(as_array(returns, "returns", min_length=window * 2))
    return pd.DataFrame({"mean": r.rolling(window).mean(), "vol": r.rolling(window).std(),
                         "skew": r.rolling(window).skew(), "drawdown": (1 + r).cumprod() / (1 + r).cumprod().cummax() - 1}).dropna()
