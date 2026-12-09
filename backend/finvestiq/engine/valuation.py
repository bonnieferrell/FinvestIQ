"""Cost of capital, DCF, dividend discount, comparables, enterprise value, FCF, residual income, bonds and options.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import enum
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import optimize as sopt
from scipy import stats as sstats

from .foundations import (
    EPSILON,
    ArrayLike,
    ConvergenceError,
    DayCount,
    ResultBase,
    ValidationError,
    as_array,
    clamp,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_same_length,
    harmonic_mean,
    pct_change,
    require,
    safe_divide,
    year_fraction,
)
from .statements import (
    CompanyFinancials,
    IncomeStatement,
)

# =============================================================================
# SECTION 10. COST OF CAPITAL
# =============================================================================


def capm_cost_of_equity(
    risk_free: float,
    beta: float,
    market_risk_premium: float,
    *,
    size_premium: float = 0.0,
    country_risk_premium: float = 0.0,
    specific_risk_premium: float = 0.0,
) -> float:
    """Build-up CAPM: rf + beta * MRP + size + country + company specific."""
    return risk_free + beta * market_risk_premium + size_premium + country_risk_premium + specific_risk_premium


def fama_french_cost_of_equity(
    risk_free: float,
    betas: Mapping[str, float],
    premiums: Mapping[str, float],
) -> float:
    """Multi-factor cost of equity: rf + sum(beta_k * premium_k)."""
    missing = set(betas) - set(premiums)
    require(not missing, "a premium is required for every factor beta", missing=sorted(missing))
    return risk_free + sum(betas[k] * premiums[k] for k in betas)


def gordon_implied_cost_of_equity(price: float, next_dividend: float, growth: float) -> float:
    """Market-implied cost of equity from the Gordon growth model."""
    ensure_positive(price, "price")
    return next_dividend / price + growth


def bond_yield_plus_premium(bond_yield: float, premium: float = 0.035) -> float:
    """Bond-yield-plus-risk-premium approach to the cost of equity."""
    return bond_yield + premium


def unlever_beta(levered_beta: float, debt_to_equity: float, tax_rate: float, debt_beta: float = 0.0) -> float:
    """Hamada unlevering (with optional debt beta)."""
    return (levered_beta + debt_beta * (1 - tax_rate) * debt_to_equity) / (1 + (1 - tax_rate) * debt_to_equity)


def relever_beta(unlevered_beta: float, debt_to_equity: float, tax_rate: float, debt_beta: float = 0.0) -> float:
    """Hamada relevering (with optional debt beta)."""
    return unlevered_beta + (unlevered_beta - debt_beta) * (1 - tax_rate) * debt_to_equity


def blume_adjusted_beta(raw_beta: float, weight: float = 2.0 / 3.0) -> float:
    """Blume adjustment pulling beta towards 1."""
    return weight * raw_beta + (1 - weight) * 1.0


def vasicek_adjusted_beta(raw_beta: float, beta_se: float, prior_mean: float = 1.0, prior_sd: float = 0.5) -> float:
    """Bayesian (Vasicek) shrinkage of a regression beta."""
    ensure_positive(beta_se, "beta_se")
    ensure_positive(prior_sd, "prior_sd")
    w = prior_sd**2 / (prior_sd**2 + beta_se**2)
    return w * raw_beta + (1 - w) * prior_mean


def estimate_beta(asset_returns: ArrayLike, market_returns: ArrayLike) -> dict[str, float]:
    """OLS beta with standard error, alpha and R-squared."""
    y = as_array(asset_returns, "asset_returns", min_length=3)
    x = as_array(market_returns, "market_returns", min_length=3)
    ensure_same_length(y, x, names=["asset", "market"])
    var_x = np.var(x, ddof=1)
    require(var_x > EPSILON, "market returns have zero variance")
    beta = float(np.cov(y, x, ddof=1)[0, 1] / var_x)
    alpha = float(y.mean() - beta * x.mean())
    resid = y - alpha - beta * x
    n = len(y)
    s2 = float(resid @ resid / (n - 2)) if n > 2 else float("nan")
    se = math.sqrt(s2 / (var_x * (n - 1))) if n > 2 else float("nan")
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    return {"beta": beta, "alpha": alpha, "beta_se": se, "r_squared": r2, "observations": n}


SYNTHETIC_RATING_TABLE: list[tuple[float, str, float]] = [
    # (minimum interest coverage, rating, default spread) for large firms.
    (8.50, "AAA", 0.0059),
    (6.50, "AA", 0.0070),
    (5.50, "A+", 0.0092),
    (4.25, "A", 0.0107),
    (3.00, "A-", 0.0121),
    (2.50, "BBB", 0.0156),
    (2.25, "BB+", 0.0200),
    (2.00, "BB", 0.0240),
    (1.75, "B+", 0.0351),
    (1.50, "B", 0.0421),
    (1.25, "B-", 0.0515),
    (0.80, "CCC", 0.0820),
    (0.65, "CC", 0.0864),
    (0.20, "C", 0.1134),
    (-1e18, "D", 0.1512),
]


def synthetic_rating(interest_coverage: float) -> tuple[str, float]:
    """Map interest coverage to a synthetic credit rating and default spread."""
    if not math.isfinite(interest_coverage):
        return "AAA", SYNTHETIC_RATING_TABLE[0][2]
    for threshold, rating, spread in SYNTHETIC_RATING_TABLE:
        if interest_coverage >= threshold:
            return rating, spread
    return "D", SYNTHETIC_RATING_TABLE[-1][2]


def pre_tax_cost_of_debt(
    risk_free: float,
    *,
    interest_coverage: Optional[float] = None,
    credit_spread: Optional[float] = None,
    interest_expense: Optional[float] = None,
    average_debt: Optional[float] = None,
) -> float:
    """Cost of debt from an explicit spread, a synthetic rating, or the book rate."""
    if credit_spread is not None:
        return risk_free + credit_spread
    if interest_coverage is not None:
        return risk_free + synthetic_rating(interest_coverage)[1]
    if interest_expense is not None and average_debt:
        return interest_expense / average_debt
    raise ValidationError("provide a credit spread, interest coverage, or interest expense with debt")


@dataclass
class WACCResult(ResultBase):
    wacc: float
    cost_of_equity: float
    after_tax_cost_of_debt: float
    cost_of_preferred: float
    weight_equity: float
    weight_debt: float
    weight_preferred: float


def wacc(
    equity_value: float,
    debt_value: float,
    cost_of_equity: float,
    cost_of_debt: float,
    tax_rate: float,
    *,
    preferred_value: float = 0.0,
    cost_of_preferred: float = 0.0,
) -> WACCResult:
    """Weighted average cost of capital using market-value weights."""
    ensure_positive(equity_value, "equity_value", allow_zero=True)
    ensure_positive(debt_value, "debt_value", allow_zero=True)
    total = equity_value + debt_value + preferred_value
    require(total > 0, "total capital must be positive")
    we, wd, wp = equity_value / total, debt_value / total, preferred_value / total
    kd_after = cost_of_debt * (1 - tax_rate)
    return WACCResult(
        wacc=we * cost_of_equity + wd * kd_after + wp * cost_of_preferred,
        cost_of_equity=cost_of_equity,
        after_tax_cost_of_debt=kd_after,
        cost_of_preferred=cost_of_preferred,
        weight_equity=we,
        weight_debt=wd,
        weight_preferred=wp,
    )


def optimal_capital_structure(
    unlevered_beta: float,
    risk_free: float,
    market_risk_premium: float,
    tax_rate: float,
    ebit: float,
    firm_value: float,
    debt_ratios: Optional[Sequence[float]] = None,
) -> list[dict[str, float]]:
    """WACC across debt ratios, with synthetic ratings driving the cost of debt.

    Interest coverage is computed from EBIT and the implied interest bill
    using the spread for the previous rating iteration (fixed-point loop).
    """
    ratios = debt_ratios or [i / 10 for i in range(0, 10)]
    rows: list[dict[str, float]] = []
    for dr in ratios:
        require(0 <= dr < 1, "debt ratios must lie in [0, 1)")
        debt = dr * firm_value
        equity = firm_value - debt
        de = debt / equity
        beta = relever_beta(unlevered_beta, de, tax_rate)
        ke = risk_free + beta * market_risk_premium
        spread = SYNTHETIC_RATING_TABLE[0][2]
        rating = "AAA"
        for _ in range(20):
            interest = debt * (risk_free + spread)
            coverage = ebit / interest if interest > 0 else float("inf")
            new_rating, new_spread = synthetic_rating(coverage)
            if new_rating == rating:
                break
            rating, spread = new_rating, new_spread
        kd = risk_free + spread
        effective_tax = tax_rate if dr == 0 else min(tax_rate, tax_rate * ebit / max(debt * kd, EPSILON))
        result = wacc(equity, debt, ke, kd, effective_tax)
        rows.append(
            {
                "debt_ratio": dr,
                "beta": beta,
                "cost_of_equity": ke,
                "rating": rating,
                "cost_of_debt": kd,
                "wacc": result.wacc,
            }
        )
    return rows


def equity_risk_premium_implied(
    index_level: float,
    expected_cash_yield: float,
    growth_years: int,
    growth_rate: float,
    terminal_growth: float,
    risk_free: float,
) -> float:
    """Implied ERP from a two-stage model of index cash returns (Damodaran style)."""
    ensure_positive(index_level, "index_level")
    base_cash = index_level * expected_cash_yield

    def value_at(r: float) -> float:
        total = 0.0
        cash = base_cash
        for t in range(1, growth_years + 1):
            cash *= 1 + growth_rate
            total += cash / (1 + r) ** t
        terminal = cash * (1 + terminal_growth) / (r - terminal_growth)
        return total + terminal / (1 + r) ** growth_years - index_level

    r = sopt.brentq(value_at, terminal_growth + 1e-4, 1.0)
    return r - risk_free


# =============================================================================
# SECTION 11. DISCOUNTED CASH FLOW VALUATION
# =============================================================================


@dataclass
class DCFAssumptions(ResultBase):
    """Driver-based assumptions for a free cash flow to the firm DCF."""

    base_revenue: float
    revenue_growth: list[float]
    ebit_margin: list[float]
    tax_rate: float
    da_pct_revenue: float
    capex_pct_revenue: float
    nwc_pct_revenue: float
    wacc: float
    terminal_growth: float = 0.025
    terminal_method: str = "gordon"
    exit_multiple: float = 10.0
    mid_year: bool = True
    net_debt: float = 0.0
    minority_interest: float = 0.0
    non_operating_assets: float = 0.0
    shares_outstanding: float = 1.0

    def validate(self) -> None:
        require(self.base_revenue > 0, "base revenue must be positive")
        require(len(self.revenue_growth) >= 1, "at least one forecast year is required")
        require(len(self.ebit_margin) in (1, len(self.revenue_growth)),
                "ebit_margin must have one value or one per forecast year")
        require(0 <= self.tax_rate < 1, "tax_rate must lie in [0, 1)")
        require(self.wacc > 0, "wacc must be positive")
        require(self.terminal_method in {"gordon", "exit_multiple"}, "unknown terminal method")
        if self.terminal_method == "gordon":
            require(self.wacc > self.terminal_growth, "wacc must exceed terminal growth")
        require(self.shares_outstanding > 0, "shares outstanding must be positive")


@dataclass
class DCFYear(ResultBase):
    year: int
    revenue: float
    ebit: float
    nopat: float
    depreciation: float
    capex: float
    change_in_nwc: float
    fcff: float
    discount_factor: float
    present_value: float


@dataclass
class DCFResult(ResultBase):
    projections: list[DCFYear]
    pv_forecast: float
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    equity_value: float
    value_per_share: float
    terminal_value_share: float
    implied_exit_multiple: float
    implied_perpetual_growth: float


def project_fcff(assumptions: DCFAssumptions) -> list[DCFYear]:
    """Build year-by-year FCFF projections from the drivers."""
    a = assumptions
    a.validate()
    n = len(a.revenue_growth)
    margins = a.ebit_margin * n if len(a.ebit_margin) == 1 else a.ebit_margin
    rows: list[DCFYear] = []
    revenue = a.base_revenue
    nwc_prev = a.base_revenue * a.nwc_pct_revenue
    for t in range(1, n + 1):
        revenue = revenue * (1 + a.revenue_growth[t - 1])
        ebit = revenue * margins[t - 1]
        nopat = ebit * (1 - a.tax_rate)
        dep = revenue * a.da_pct_revenue
        capex = revenue * a.capex_pct_revenue
        nwc = revenue * a.nwc_pct_revenue
        delta = nwc - nwc_prev
        nwc_prev = nwc
        fcff = nopat + dep - capex - delta
        timing = t - 0.5 if a.mid_year else t
        df = 1.0 / (1 + a.wacc) ** timing
        rows.append(DCFYear(t, revenue, ebit, nopat, dep, capex, delta, fcff, df, fcff * df))
    return rows


def dcf_valuation(assumptions: DCFAssumptions) -> DCFResult:
    """Enterprise and equity value from an FCFF DCF."""
    a = assumptions
    rows = project_fcff(a)
    last = rows[-1]
    n = len(rows)
    pv_forecast = sum(r.present_value for r in rows)
    ebitda_last = last.ebit + last.depreciation
    if a.terminal_method == "gordon":
        tv = last.fcff * (1 + a.terminal_growth) / (a.wacc - a.terminal_growth)
    else:
        tv = ebitda_last * a.exit_multiple
    # The terminal value is discounted from the end of the final year, with a
    # half-year uplift under the mid-year convention for the Gordon method.
    tv_timing = n - 0.5 if (a.mid_year and a.terminal_method == "gordon") else n
    pv_tv = tv / (1 + a.wacc) ** tv_timing
    ev = pv_forecast + pv_tv
    equity = ev - a.net_debt - a.minority_interest + a.non_operating_assets
    implied_multiple = safe_divide(tv, ebitda_last)
    implied_growth = safe_divide(tv * a.wacc - last.fcff, tv + last.fcff)
    return DCFResult(
        projections=rows,
        pv_forecast=pv_forecast,
        terminal_value=tv,
        pv_terminal_value=pv_tv,
        enterprise_value=ev,
        equity_value=equity,
        value_per_share=equity / a.shares_outstanding,
        terminal_value_share=safe_divide(pv_tv, ev),
        implied_exit_multiple=implied_multiple,
        implied_perpetual_growth=implied_growth,
    )


def dcf_sensitivity_grid(
    assumptions: DCFAssumptions,
    wacc_values: Sequence[float],
    growth_values: Sequence[float],
) -> pd.DataFrame:
    """Value per share across WACC (rows) and terminal growth (columns)."""
    grid: dict[float, dict[float, float]] = {}
    for g in growth_values:
        column: dict[float, float] = {}
        for w in wacc_values:
            if w <= g:
                column[w] = float("nan")
                continue
            trial = dataclasses.replace(assumptions, wacc=w, terminal_growth=g)
            column[w] = dcf_valuation(trial).value_per_share
        grid[g] = column
    frame = pd.DataFrame(grid)
    frame.index.name = "wacc"
    frame.columns.name = "terminal_growth"
    return frame


def reverse_dcf_growth(assumptions: DCFAssumptions, target_price: float) -> float:
    """Constant revenue growth rate that justifies ``target_price``."""
    ensure_positive(target_price, "target_price")
    n = len(assumptions.revenue_growth)

    def gap(g: float) -> float:
        trial = dataclasses.replace(assumptions, revenue_growth=[g] * n)
        return dcf_valuation(trial).value_per_share - target_price

    try:
        return float(sopt.brentq(gap, -0.5, 2.0))
    except ValueError as exc:
        raise ConvergenceError("no growth rate in [-50%, 200%] matches the target price") from exc


def fcfe_dcf(
    fcfe_forecast: ArrayLike,
    cost_of_equity: float,
    terminal_growth: float,
    shares_outstanding: float,
) -> dict[str, float]:
    """Equity value directly from forecast free cash flow to equity."""
    cfs = as_array(fcfe_forecast, "fcfe_forecast")
    require(cost_of_equity > terminal_growth, "cost of equity must exceed terminal growth")
    n = len(cfs)
    pv = float(sum(cfs[t] / (1 + cost_of_equity) ** (t + 1) for t in range(n)))
    tv = cfs[-1] * (1 + terminal_growth) / (cost_of_equity - terminal_growth)
    pv_tv = tv / (1 + cost_of_equity) ** n
    equity = pv + pv_tv
    return {
        "pv_forecast": pv,
        "terminal_value": float(tv),
        "pv_terminal_value": float(pv_tv),
        "equity_value": float(equity),
        "value_per_share": float(equity / shares_outstanding),
    }


def apv_valuation(
    unlevered_fcf: ArrayLike,
    unlevered_cost_of_equity: float,
    terminal_growth: float,
    debt_schedule: ArrayLike,
    cost_of_debt: float,
    tax_rate: float,
    *,
    expected_bankruptcy_cost: float = 0.0,
) -> dict[str, float]:
    """Adjusted present value: unlevered value + PV of tax shields - distress costs."""
    fcf = as_array(unlevered_fcf, "unlevered_fcf")
    debt = as_array(debt_schedule, "debt_schedule")
    require(len(debt) == len(fcf), "debt schedule must match the forecast horizon")
    ku = unlevered_cost_of_equity
    require(ku > terminal_growth, "unlevered cost of equity must exceed growth")
    n = len(fcf)
    pv_fcf = float(sum(fcf[t] / (1 + ku) ** (t + 1) for t in range(n)))
    tv = fcf[-1] * (1 + terminal_growth) / (ku - terminal_growth)
    unlevered_value = pv_fcf + tv / (1 + ku) ** n
    shields = debt * cost_of_debt * tax_rate
    pv_shields = float(sum(shields[t] / (1 + cost_of_debt) ** (t + 1) for t in range(n)))
    terminal_shield = shields[-1] * (1 + terminal_growth) / (ku - terminal_growth) / (1 + ku) ** n
    total_shield = pv_shields + terminal_shield
    return {
        "unlevered_value": unlevered_value,
        "pv_tax_shields": total_shield,
        "expected_bankruptcy_cost": expected_bankruptcy_cost,
        "apv": unlevered_value + total_shield - expected_bankruptcy_cost,
    }


def dcf_from_company(
    company: CompanyFinancials,
    *,
    wacc_rate: float,
    years: int = 5,
    terminal_growth: float = 0.025,
    growth_fade_to: Optional[float] = None,
) -> DCFResult:
    """Auto-calibrate DCF drivers from historical statements and value the firm."""
    require(len(company.periods) >= 2, "at least two periods are needed to calibrate a DCF")
    revenues = company.series("income", "revenue")
    hist_growth = [pct_change(revenues[i], revenues[i - 1]) for i in range(1, len(revenues))]
    start_growth = float(np.nanmean(hist_growth))
    end_growth = terminal_growth if growth_fade_to is None else growth_fade_to
    growth_path = list(np.linspace(start_growth, end_growth, years))
    latest = company.latest
    inc, bal, cf = latest.income, latest.balance, latest.cash_flow
    margin = safe_divide(inc.operating_income, inc.revenue, 0.1)
    return dcf_valuation(
        DCFAssumptions(
            base_revenue=inc.revenue,
            revenue_growth=growth_path,
            ebit_margin=[margin],
            tax_rate=clamp(inc.effective_tax_rate, 0.0, 0.4),
            da_pct_revenue=safe_divide(inc.depreciation_amortization, inc.revenue, 0.03),
            capex_pct_revenue=safe_divide(abs(cf.capital_expenditure), inc.revenue, 0.04),
            nwc_pct_revenue=safe_divide(bal.operating_working_capital, inc.revenue, 0.1),
            wacc=wacc_rate,
            terminal_growth=terminal_growth,
            net_debt=bal.net_debt,
            minority_interest=bal.minority_interest,
            shares_outstanding=inc.shares_diluted or inc.shares_basic or 1.0,
        )
    )


# =============================================================================
# SECTION 12. DIVIDEND DISCOUNT MODELS
# =============================================================================


def gordon_growth_value(current_dividend: float, required_return: float, growth: float) -> float:
    """Constant-growth DDM: D1 / (r - g) with D1 = D0 * (1 + g)."""
    require(required_return > growth, "required return must exceed growth")
    return current_dividend * (1 + growth) / (required_return - growth)


def two_stage_ddm(
    current_dividend: float,
    required_return: float,
    high_growth: float,
    high_growth_years: int,
    stable_growth: float,
    *,
    stable_required_return: Optional[float] = None,
) -> dict[str, Any]:
    """Two-stage DDM with an optional different discount rate in maturity."""
    ensure_int(high_growth_years, "high_growth_years", minimum=1)
    r_stable = stable_required_return if stable_required_return is not None else required_return
    require(r_stable > stable_growth, "stable required return must exceed stable growth")
    dividends = []
    pv_dividends = 0.0
    dividend = current_dividend
    for t in range(1, high_growth_years + 1):
        dividend *= 1 + high_growth
        dividends.append(dividend)
        pv_dividends += dividend / (1 + required_return) ** t
    terminal = dividend * (1 + stable_growth) / (r_stable - stable_growth)
    pv_terminal = terminal / (1 + required_return) ** high_growth_years
    return {
        "dividends": dividends,
        "pv_dividends": pv_dividends,
        "terminal_price": terminal,
        "pv_terminal": pv_terminal,
        "value": pv_dividends + pv_terminal,
    }


def h_model_value(
    current_dividend: float,
    required_return: float,
    initial_growth: float,
    stable_growth: float,
    half_life_years: float,
) -> float:
    """Fuller-Hsia H-model with linearly declining growth.

    V = D0 * [(1 + gL) + H * (gS - gL)] / (r - gL), where H is half the
    length of the high-growth period.
    """
    require(required_return > stable_growth, "required return must exceed stable growth")
    return current_dividend * ((1 + stable_growth) + half_life_years * (initial_growth - stable_growth)) / (
        required_return - stable_growth
    )


def three_stage_ddm(
    current_dividend: float,
    required_return: float,
    high_growth: float,
    high_years: int,
    transition_years: int,
    stable_growth: float,
) -> dict[str, Any]:
    """Three-stage DDM with linear growth decline during the transition."""
    ensure_int(high_years, "high_years", minimum=0)
    ensure_int(transition_years, "transition_years", minimum=0)
    require(required_return > stable_growth, "required return must exceed stable growth")
    path: list[float] = [high_growth] * high_years
    for k in range(1, transition_years + 1):
        path.append(high_growth - (high_growth - stable_growth) * k / (transition_years + 1))
    dividend = current_dividend
    dividends: list[float] = []
    pv = 0.0
    for t, g in enumerate(path, start=1):
        dividend *= 1 + g
        dividends.append(dividend)
        pv += dividend / (1 + required_return) ** t
    n = len(path)
    terminal = dividend * (1 + stable_growth) / (required_return - stable_growth)
    pv_terminal = terminal / (1 + required_return) ** n
    return {
        "growth_path": path,
        "dividends": dividends,
        "pv_dividends": pv,
        "terminal_price": terminal,
        "pv_terminal": pv_terminal,
        "value": pv + pv_terminal,
    }


def sustainable_growth_rate(roe: float, payout_ratio: float) -> float:
    """g = ROE x retention ratio."""
    ensure_in_range(payout_ratio, -1.0, 2.0, "payout_ratio")
    return roe * (1 - payout_ratio)


def implied_growth_from_price(price: float, current_dividend: float, required_return: float) -> float:
    """Growth implied by the Gordon model given the market price."""
    ensure_positive(price, "price")
    return (price * required_return - current_dividend) / (price + current_dividend)


def present_value_growth_opportunities(price: float, eps: float, required_return: float) -> dict[str, float]:
    """Split price into no-growth value (E/r) and PVGO."""
    ensure_positive(required_return, "required_return")
    no_growth = eps / required_return
    return {
        "no_growth_value": no_growth,
        "pvgo": price - no_growth,
        "pvgo_share": safe_divide(price - no_growth, price),
    }


def justified_pe(payout_ratio: float, required_return: float, growth: float, *, leading: bool = True) -> float:
    """Justified P/E from the Gordon model (leading or trailing)."""
    require(required_return > growth, "required return must exceed growth")
    base = payout_ratio / (required_return - growth)
    return base if leading else base * (1 + growth)


def justified_pb(roe: float, required_return: float, growth: float) -> float:
    """Justified P/B = (ROE - g) / (r - g)."""
    require(required_return > growth, "required return must exceed growth")
    return (roe - growth) / (required_return - growth)


def dividend_safety(eps: float, dps: float, fcf_per_share: float, net_debt_to_ebitda: float) -> dict[str, Any]:
    """Score dividend sustainability on coverage and balance-sheet strength."""
    eps_cover = safe_divide(eps, dps)
    fcf_cover = safe_divide(fcf_per_share, dps)
    score = 0
    reasons = []
    if math.isfinite(eps_cover) and eps_cover >= 1.5:
        score += 1
        reasons.append("earnings cover the dividend at least 1.5x")
    if math.isfinite(fcf_cover) and fcf_cover >= 1.2:
        score += 1
        reasons.append("free cash flow covers the dividend at least 1.2x")
    if math.isfinite(net_debt_to_ebitda) and net_debt_to_ebitda < 2.5:
        score += 1
        reasons.append("leverage is moderate")
    label = {3: "safe", 2: "adequate", 1: "at risk", 0: "unsafe"}[score]
    return {"eps_coverage": eps_cover, "fcf_coverage": fcf_cover, "score": score, "label": label, "reasons": reasons}


# =============================================================================
# SECTION 13. COMPARABLE COMPANY VALUATION
# =============================================================================


@dataclass
class PeerMetrics(ResultBase):
    """Market and fundamental data for one comparable company."""

    ticker: str
    market_cap: float
    enterprise_value: float
    revenue: float
    ebitda: float
    ebit: float
    net_income: float
    book_value: float
    revenue_growth: float = 0.0
    sector: str = ""

    def multiples(self) -> dict[str, float]:
        return {
            "ev_revenue": safe_divide(self.enterprise_value, self.revenue),
            "ev_ebitda": safe_divide(self.enterprise_value, self.ebitda) if self.ebitda > 0 else float("nan"),
            "ev_ebit": safe_divide(self.enterprise_value, self.ebit) if self.ebit > 0 else float("nan"),
            "pe": safe_divide(self.market_cap, self.net_income) if self.net_income > 0 else float("nan"),
            "pb": safe_divide(self.market_cap, self.book_value) if self.book_value > 0 else float("nan"),
        }


@dataclass
class MultipleSummary(ResultBase):
    multiple: str
    count: int
    mean: float
    median: float
    harmonic_mean: float
    low_quartile: float
    high_quartile: float
    trimmed_mean: float


def summarize_multiples(peers: Sequence[PeerMetrics], *, trim: float = 0.1) -> dict[str, MultipleSummary]:
    """Statistical summary of each multiple across a peer set (NaNs excluded)."""
    require(len(peers) >= 2, "at least two peers are required")
    table = pd.DataFrame([p.multiples() for p in peers])
    out: dict[str, MultipleSummary] = {}
    for col in table.columns:
        vals = table[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        out[col] = MultipleSummary(
            multiple=col,
            count=int(len(vals)),
            mean=float(vals.mean()),
            median=float(np.median(vals)),
            harmonic_mean=harmonic_mean(vals),
            low_quartile=float(np.quantile(vals, 0.25)),
            high_quartile=float(np.quantile(vals, 0.75)),
            trimmed_mean=float(sstats.trim_mean(vals, trim)) if len(vals) >= 3 else float(vals.mean()),
        )
    return out


@dataclass
class ComparablesValuation(ResultBase):
    target: str
    implied_values: dict[str, dict[str, float]]
    football_field: list[dict[str, float]]
    blended_equity_value: float
    blended_value_per_share: float


def comparable_valuation(
    target: PeerMetrics,
    peers: Sequence[PeerMetrics],
    *,
    net_debt: float,
    shares_outstanding: float,
    weights: Optional[Mapping[str, float]] = None,
    statistic: str = "median",
) -> ComparablesValuation:
    """Value a target from peer multiples.

    EV multiples are converted to equity by subtracting net debt.  The
    football field reports the equity value per share implied by the low
    quartile, the chosen statistic and the high quartile of each multiple.
    """
    ensure_positive(shares_outstanding, "shares_outstanding")
    summary = summarize_multiples(peers)
    drivers = {
        "ev_revenue": (target.revenue, True),
        "ev_ebitda": (target.ebitda, True),
        "ev_ebit": (target.ebit, True),
        "pe": (target.net_income, False),
        "pb": (target.book_value, False),
    }
    implied: dict[str, dict[str, float]] = {}
    field_rows: list[dict[str, float]] = []
    for name, stats in summary.items():
        metric, is_ev = drivers[name]
        if metric <= 0:
            continue
        values = {}
        for label, mult in (("low", stats.low_quartile), ("mid", getattr(stats, statistic)), ("high", stats.high_quartile)):
            value = mult * metric
            equity = value - net_debt if is_ev else value
            values[label] = equity / shares_outstanding
        implied[name] = values
        field_rows.append({"multiple": name, **values})
    require(bool(implied), "no usable multiples for the target")
    w = dict(weights) if weights else {k: 1.0 for k in implied}
    total_w = sum(w.get(k, 0.0) for k in implied)
    require(total_w > 0, "weights must include at least one usable multiple")
    blended_ps = sum(implied[k]["mid"] * w.get(k, 0.0) for k in implied) / total_w
    return ComparablesValuation(
        target=target.ticker,
        implied_values=implied,
        football_field=field_rows,
        blended_equity_value=blended_ps * shares_outstanding,
        blended_value_per_share=blended_ps,
    )


def regression_multiple(peers: Sequence[PeerMetrics], multiple: str = "ev_ebitda") -> dict[str, float]:
    """Regress a multiple on revenue growth to growth-adjust peer valuations."""
    pairs = [(p.revenue_growth, p.multiples()[multiple]) for p in peers]
    pairs = [(g, m) for g, m in pairs if math.isfinite(m) and m > 0]
    require(len(pairs) >= 3, "at least three valid peers are required for a regression")
    x = np.array([g for g, _ in pairs])
    y = np.array([m for _, m in pairs])
    slope, intercept, r, p, se = sstats.linregress(x, y)
    return {"intercept": float(intercept), "slope": float(slope), "r_squared": float(r**2),
            "p_value": float(p), "std_err": float(se)}


def peg_ratio(pe: float, growth_rate_pct: float) -> float:
    """PEG ratio using growth expressed in percent (e.g. 15 for 15%)."""
    return safe_divide(pe, growth_rate_pct)


def select_peers(
    universe: Sequence[PeerMetrics],
    target: PeerMetrics,
    *,
    max_peers: int = 8,
    size_band: float = 4.0,
) -> list[PeerMetrics]:
    """Choose peers in the same sector within a market cap band, nearest first."""
    candidates = [
        p for p in universe
        if p.ticker != target.ticker
        and (not target.sector or p.sector == target.sector)
        and target.market_cap / size_band <= p.market_cap <= target.market_cap * size_band
    ]

    def distance(p: PeerMetrics) -> float:
        size = abs(math.log(max(p.market_cap, 1.0) / max(target.market_cap, 1.0)))
        growth = abs(p.revenue_growth - target.revenue_growth) * 5
        return size + growth

    return sorted(candidates, key=distance)[:max_peers]


# =============================================================================
# SECTION 14. ENTERPRISE VALUE
# =============================================================================


@dataclass
class EnterpriseValueBridge(ResultBase):
    market_cap: float
    plus_debt: float
    plus_leases: float
    plus_preferred: float
    plus_minority_interest: float
    plus_pension_deficit: float
    less_cash: float
    less_investments: float
    less_associates: float
    enterprise_value: float


def enterprise_value_bridge(
    share_price: float,
    diluted_shares: float,
    *,
    total_debt: float = 0.0,
    leases: float = 0.0,
    preferred: float = 0.0,
    minority_interest: float = 0.0,
    pension_deficit: float = 0.0,
    cash: float = 0.0,
    investments: float = 0.0,
    associates: float = 0.0,
) -> EnterpriseValueBridge:
    """Market capitalisation to enterprise value bridge."""
    mcap = share_price * diluted_shares
    ev = mcap + total_debt + leases + preferred + minority_interest + pension_deficit - cash - investments - associates
    return EnterpriseValueBridge(
        market_cap=mcap,
        plus_debt=total_debt,
        plus_leases=leases,
        plus_preferred=preferred,
        plus_minority_interest=minority_interest,
        plus_pension_deficit=pension_deficit,
        less_cash=cash,
        less_investments=investments,
        less_associates=associates,
        enterprise_value=ev,
    )


def equity_value_from_ev(
    enterprise_value: float,
    *,
    net_debt: float,
    preferred: float = 0.0,
    minority_interest: float = 0.0,
    non_operating_assets: float = 0.0,
) -> float:
    """Reverse bridge from EV to equity value."""
    return enterprise_value - net_debt - preferred - minority_interest + non_operating_assets


def treasury_stock_method(
    basic_shares: float,
    share_price: float,
    options: Sequence[tuple[float, float]],
    *,
    rsus: float = 0.0,
) -> dict[str, float]:
    """Diluted share count via the treasury stock method.

    ``options`` is a list of ``(count, strike)`` tranches.  Only in-the-money
    tranches dilute; exercise proceeds repurchase shares at market.
    """
    ensure_positive(share_price, "share_price")
    new_shares = 0.0
    repurchased = 0.0
    for count, strike in options:
        if strike < share_price:
            new_shares += count
            repurchased += count * strike / share_price
    diluted = basic_shares + new_shares - repurchased + rsus
    return {
        "basic_shares": basic_shares,
        "options_exercised": new_shares,
        "shares_repurchased": repurchased,
        "rsus": rsus,
        "diluted_shares": diluted,
        "dilution_pct": safe_divide(diluted - basic_shares, basic_shares),
    }


def convertible_dilution(
    basic_shares: float,
    net_income: float,
    convertible_face: float,
    conversion_price: float,
    coupon_rate: float,
    tax_rate: float,
) -> dict[str, Any]:
    """If-converted method: is the convertible dilutive to EPS?"""
    ensure_positive(conversion_price, "conversion_price")
    extra_shares = convertible_face / conversion_price
    interest_saved = convertible_face * coupon_rate * (1 - tax_rate)
    basic_eps = net_income / basic_shares
    if_converted_eps = (net_income + interest_saved) / (basic_shares + extra_shares)
    dilutive = if_converted_eps < basic_eps
    return {
        "basic_eps": basic_eps,
        "if_converted_eps": if_converted_eps,
        "dilutive": dilutive,
        "diluted_eps": if_converted_eps if dilutive else basic_eps,
        "additional_shares": extra_shares if dilutive else 0.0,
    }


def ev_multiples(enterprise_value: float, income: IncomeStatement, *, ufcf: Optional[float] = None) -> dict[str, float]:
    """Core EV-based multiples for a company."""
    out = {
        "ev_revenue": safe_divide(enterprise_value, income.revenue),
        "ev_gross_profit": safe_divide(enterprise_value, income.gross_profit),
        "ev_ebitda": safe_divide(enterprise_value, income.ebitda),
        "ev_ebit": safe_divide(enterprise_value, income.operating_income),
    }
    if ufcf is not None:
        out["ev_ufcf"] = safe_divide(enterprise_value, ufcf)
        out["ufcf_yield"] = safe_divide(ufcf, enterprise_value)
    return out


def implied_share_price_from_ev(
    enterprise_value: float,
    net_debt: float,
    diluted_shares: float,
    *,
    other_claims: float = 0.0,
) -> float:
    """Value per share implied by an enterprise value."""
    ensure_positive(diluted_shares, "diluted_shares")
    return (enterprise_value - net_debt - other_claims) / diluted_shares


def accretion_dilution(
    acquirer_net_income: float,
    acquirer_shares: float,
    target_net_income: float,
    purchase_price: float,
    acquirer_share_price: float,
    *,
    stock_pct: float = 0.5,
    debt_rate: float = 0.06,
    cash_yield: float = 0.03,
    cash_used: float = 0.0,
    synergies: float = 0.0,
    tax_rate: float = 0.25,
) -> dict[str, float]:
    """Pro forma EPS accretion / dilution for an acquisition."""
    ensure_in_range(stock_pct, 0.0, 1.0, "stock_pct")
    ensure_positive(acquirer_share_price, "acquirer_share_price")
    new_shares = purchase_price * stock_pct / acquirer_share_price
    debt_funded = max(purchase_price * (1 - stock_pct) - cash_used, 0.0)
    after_tax_interest = debt_funded * debt_rate * (1 - tax_rate)
    foregone_interest = cash_used * cash_yield * (1 - tax_rate)
    pro_forma_ni = (
        acquirer_net_income + target_net_income + synergies * (1 - tax_rate)
        - after_tax_interest - foregone_interest
    )
    standalone = acquirer_net_income / acquirer_shares
    pro_forma = pro_forma_ni / (acquirer_shares + new_shares)
    return {
        "standalone_eps": standalone,
        "pro_forma_eps": pro_forma,
        "accretion_pct": pro_forma / standalone - 1.0,
        "new_shares_issued": new_shares,
        "new_debt": debt_funded,
        "breakeven_synergies": max(
            0.0,
            (standalone * (acquirer_shares + new_shares) - (pro_forma_ni - synergies * (1 - tax_rate)))
            / (1 - tax_rate),
        ),
    }


# =============================================================================
# SECTION 15. FREE CASH FLOW MODELLING
# =============================================================================


@dataclass
class OperatingModelDrivers(ResultBase):
    """Per-year drivers for a three-statement style operating model."""

    revenue_growth: list[float]
    gross_margin: list[float]
    opex_pct_revenue: list[float]
    da_pct_ppe: float = 0.10
    capex_pct_revenue: float = 0.05
    tax_rate: float = 0.25
    dso: float = 45.0
    dio: float = 60.0
    dpo: float = 40.0
    interest_rate_on_debt: float = 0.05
    interest_rate_on_cash: float = 0.02
    mandatory_debt_repayment: float = 0.0
    payout_ratio: float = 0.0
    minimum_cash: float = 0.0

    def horizon(self) -> int:
        lengths = {len(self.revenue_growth), len(self.gross_margin), len(self.opex_pct_revenue)}
        require(len(lengths) == 1, "driver lists must share the same length")
        return len(self.revenue_growth)


@dataclass
class ModelYear(ResultBase):
    year: int
    revenue: float
    gross_profit: float
    opex: float
    depreciation: float
    ebit: float
    interest_expense: float
    interest_income: float
    pretax_income: float
    taxes: float
    net_income: float
    receivables: float
    inventory: float
    payables: float
    net_working_capital: float
    change_in_nwc: float
    capex: float
    ppe: float
    cfo: float
    fcf: float
    dividends: float
    debt: float
    cash: float
    equity: float
    revolver_draw: float


def build_operating_model(
    drivers: OperatingModelDrivers,
    *,
    base_revenue: float,
    base_ppe: float,
    base_debt: float,
    base_cash: float,
    base_equity: float,
    base_nwc: Optional[float] = None,
) -> list[ModelYear]:
    """Integrated income statement, balance sheet and cash flow projection.

    Interest is computed on opening balances to avoid circularity.  When cash
    would drop below ``minimum_cash`` a revolver is drawn; surplus cash first
    repays the revolver.
    """
    n = drivers.horizon()
    revenue = base_revenue
    ppe = base_ppe
    debt = base_debt
    cash = base_cash
    equity = base_equity
    revolver = 0.0
    prev_nwc = base_nwc if base_nwc is not None else base_revenue * (drivers.dso + drivers.dio - drivers.dpo) / 365.0
    rows: list[ModelYear] = []
    for t in range(n):
        revenue *= 1 + drivers.revenue_growth[t]
        gross = revenue * drivers.gross_margin[t]
        cogs = revenue - gross
        opex = revenue * drivers.opex_pct_revenue[t]
        dep = ppe * drivers.da_pct_ppe
        ebit = gross - opex - dep
        interest_exp = (debt + revolver) * drivers.interest_rate_on_debt
        interest_inc = cash * drivers.interest_rate_on_cash
        pretax = ebit - interest_exp + interest_inc
        taxes = max(pretax, 0.0) * drivers.tax_rate
        ni = pretax - taxes
        receivables = revenue * drivers.dso / 365.0
        inventory = cogs * drivers.dio / 365.0
        payables = cogs * drivers.dpo / 365.0
        nwc = receivables + inventory - payables
        delta_nwc = nwc - prev_nwc
        prev_nwc = nwc
        capex = revenue * drivers.capex_pct_revenue
        ppe = ppe + capex - dep
        cfo = ni + dep - delta_nwc
        fcf = cfo - capex
        dividends = max(ni, 0.0) * drivers.payout_ratio
        repayment = min(drivers.mandatory_debt_repayment, debt)
        debt -= repayment
        cash = cash + fcf - dividends - repayment
        draw = 0.0
        if cash < drivers.minimum_cash:
            draw = drivers.minimum_cash - cash
            revolver += draw
            cash = drivers.minimum_cash
        elif revolver > 0:
            paydown = min(revolver, cash - drivers.minimum_cash)
            revolver -= paydown
            cash -= paydown
            draw = -paydown
        equity = equity + ni - dividends
        rows.append(
            ModelYear(
                year=t + 1, revenue=revenue, gross_profit=gross, opex=opex, depreciation=dep,
                ebit=ebit, interest_expense=interest_exp, interest_income=interest_inc,
                pretax_income=pretax, taxes=taxes, net_income=ni, receivables=receivables,
                inventory=inventory, payables=payables, net_working_capital=nwc,
                change_in_nwc=delta_nwc, capex=capex, ppe=ppe, cfo=cfo, fcf=fcf,
                dividends=dividends, debt=debt + revolver, cash=cash, equity=equity,
                revolver_draw=draw,
            )
        )
    return rows


def model_to_frame(rows: Sequence[ModelYear]) -> pd.DataFrame:
    """Convert model years into a DataFrame indexed by year."""
    return pd.DataFrame([r.to_dict() for r in rows]).set_index("year")


def fcf_margin_path(start_margin: float, target_margin: float, years: int, *, curve: str = "linear") -> list[float]:
    """Margin glide path from current to target level."""
    ensure_int(years, "years", minimum=1)
    if curve == "linear":
        return [start_margin + (target_margin - start_margin) * (t / years) for t in range(1, years + 1)]
    if curve == "exponential":
        k = 3.0 / years
        return [target_margin + (start_margin - target_margin) * math.exp(-k * t) for t in range(1, years + 1)]
    raise ValidationError(f"unknown curve '{curve}'")


def growth_fade(initial: float, terminal: float, years: int) -> list[float]:
    """Linearly fade growth from ``initial`` to ``terminal`` over ``years``."""
    ensure_int(years, "years", minimum=1)
    if years == 1:
        return [terminal]
    return [initial + (terminal - initial) * t / (years - 1) for t in range(years)]


def reinvestment_rate_growth(roic: float, reinvestment_rate: float) -> float:
    """Fundamental growth: g = ROIC x reinvestment rate."""
    return roic * reinvestment_rate


def value_driver_formula(nopat: float, growth: float, roic: float, wacc_rate: float) -> float:
    """McKinsey value driver formula: NOPAT(1 - g/ROIC) / (WACC - g)."""
    require(wacc_rate > growth, "WACC must exceed growth")
    require(roic != 0, "ROIC cannot be zero")
    return nopat * (1 + growth) * (1 - growth / roic) / (wacc_rate - growth)


def fcf_volatility_profile(fcf_history: ArrayLike) -> dict[str, float]:
    """Stability statistics for a free cash flow history."""
    arr = as_array(fcf_history, "fcf_history", min_length=3)
    mean = float(arr.mean())
    return {
        "mean": mean,
        "std": float(arr.std(ddof=1)),
        "coefficient_of_variation": safe_divide(float(arr.std(ddof=1)), abs(mean)),
        "positive_years_pct": float((arr > 0).mean()),
        "trend_slope": float(np.polyfit(np.arange(len(arr)), arr, 1)[0]),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


# =============================================================================
# SECTION 16. RESIDUAL INCOME AND ECONOMIC VALUE ADDED
# =============================================================================


def residual_income_valuation(
    book_value: float,
    forecast_eps: ArrayLike,
    forecast_dps: ArrayLike,
    cost_of_equity: float,
    *,
    persistence: float = 1.0,
    terminal_growth: float = 0.0,
) -> dict[str, Any]:
    """Residual income model with clean-surplus book value roll-forward.

    ``persistence`` (omega) in [0, 1] controls how the final residual income
    fades: 1 means a perpetuity growing at ``terminal_growth``; values below
    one use the fading formula RI_T * w / (1 + r - w).
    """
    eps = as_array(forecast_eps, "forecast_eps")
    dps = as_array(forecast_dps, "forecast_dps")
    ensure_same_length(eps, dps, names=["eps", "dps"])
    ensure_in_range(persistence, 0.0, 1.0, "persistence")
    bv = book_value
    rows = []
    pv_ri = 0.0
    ri = 0.0
    for t in range(len(eps)):
        ri = eps[t] - cost_of_equity * bv
        pv = ri / (1 + cost_of_equity) ** (t + 1)
        pv_ri += pv
        rows.append({"year": t + 1, "opening_book_value": bv, "eps": float(eps[t]),
                     "residual_income": float(ri), "present_value": float(pv)})
        bv = bv + eps[t] - dps[t]
    n = len(eps)
    if persistence >= 1.0:
        require(cost_of_equity > terminal_growth, "cost of equity must exceed terminal growth")
        terminal = ri * (1 + terminal_growth) / (cost_of_equity - terminal_growth)
    else:
        terminal = ri * persistence / (1 + cost_of_equity - persistence)
    pv_terminal = terminal / (1 + cost_of_equity) ** n
    return {
        "rows": rows,
        "book_value": book_value,
        "pv_residual_income": pv_ri,
        "terminal_value": terminal,
        "pv_terminal": pv_terminal,
        "value": book_value + pv_ri + pv_terminal,
    }


def economic_value_added(nopat: float, invested_capital: float, wacc_rate: float) -> float:
    """EVA = NOPAT - WACC x invested capital."""
    return nopat - wacc_rate * invested_capital


def market_value_added(market_value: float, invested_capital: float) -> float:
    """MVA = market value of capital - invested capital."""
    return market_value - invested_capital


def eva_valuation(
    invested_capital: float,
    eva_forecast: ArrayLike,
    wacc_rate: float,
    terminal_growth: float = 0.0,
) -> dict[str, float]:
    """Firm value = invested capital + PV of future EVA."""
    eva = as_array(eva_forecast, "eva_forecast")
    require(wacc_rate > terminal_growth, "WACC must exceed terminal growth")
    pv = float(sum(eva[t] / (1 + wacc_rate) ** (t + 1) for t in range(len(eva))))
    tv = eva[-1] * (1 + terminal_growth) / (wacc_rate - terminal_growth)
    pv_tv = tv / (1 + wacc_rate) ** len(eva)
    return {"invested_capital": invested_capital, "pv_eva": pv, "pv_terminal_eva": float(pv_tv),
            "firm_value": invested_capital + pv + float(pv_tv)}


def roic_wacc_spread_analysis(roic_series: ArrayLike, wacc_rate: float) -> dict[str, Any]:
    """Track value creation through the ROIC - WACC spread."""
    roic = as_array(roic_series, "roic_series")
    spread = roic - wacc_rate
    return {
        "spread": spread.tolist(),
        "average_spread": float(spread.mean()),
        "years_creating_value": int((spread > 0).sum()),
        "years_destroying_value": int((spread <= 0).sum()),
        "verdict": "value creating" if spread.mean() > 0 else "value destroying",
    }


def abnormal_earnings_growth_value(
    eps_next: float,
    dps_next: float,
    eps_after: float,
    cost_of_equity: float,
    agr_growth: float = 0.0,
) -> float:
    """Ohlson-Juettner-Nauroth abnormal earnings growth model (single step).

    AEG_2 = EPS_2 + r * DPS_1 - (1 + r) * EPS_1; value = (EPS_1 + AEG/(r - g)) / r.
    """
    r = cost_of_equity
    require(r > agr_growth, "cost of equity must exceed AEG growth")
    aeg = eps_after + r * dps_next - (1 + r) * eps_next
    return (eps_next + aeg / (r - agr_growth)) / r


# =============================================================================
# SECTION 17. FIXED INCOME ANALYTICS
# =============================================================================


def bond_cash_flows(face: float, coupon_rate: float, years: float, frequency: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Times (in years) and cash flows of a plain-vanilla bullet bond."""
    ensure_positive(face, "face")
    ensure_positive(years, "years")
    ensure_int(frequency, "frequency", minimum=1)
    n = int(round(years * frequency))
    require(n >= 1, "bond must have at least one payment")
    times = np.arange(1, n + 1) / frequency
    cfs = np.full(n, face * coupon_rate / frequency)
    cfs[-1] += face
    return times, cfs


def bond_price(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Clean price of a bullet bond on a coupon date."""
    times, cfs = bond_cash_flows(face, coupon_rate, years, frequency)
    periods = times * frequency
    return float(np.sum(cfs / (1 + ytm / frequency) ** periods))


def bond_ytm(price: float, face: float, coupon_rate: float, years: float, frequency: int = 2) -> float:
    """Yield to maturity solving the bond price equation."""
    ensure_positive(price, "price")
    func = lambda y: bond_price(face, coupon_rate, y, years, frequency) - price  # noqa: E731
    return float(sopt.brentq(func, -0.99 * frequency + 1e-6, 5.0))


def current_yield(annual_coupon: float, price: float) -> float:
    return safe_divide(annual_coupon, price)


def macaulay_duration(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Macaulay duration in years."""
    times, cfs = bond_cash_flows(face, coupon_rate, years, frequency)
    dfs = (1 + ytm / frequency) ** (-times * frequency)
    pv = cfs * dfs
    return float(np.sum(times * pv) / np.sum(pv))


def modified_duration(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Modified duration = Macaulay / (1 + y/m)."""
    return macaulay_duration(face, coupon_rate, ytm, years, frequency) / (1 + ytm / frequency)


def bond_convexity(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Annualised convexity of a bullet bond."""
    times, cfs = bond_cash_flows(face, coupon_rate, years, frequency)
    periods = times * frequency
    y = ytm / frequency
    price = np.sum(cfs / (1 + y) ** periods)
    conv = np.sum(cfs * periods * (periods + 1) / (1 + y) ** (periods + 2)) / price
    return float(conv / frequency**2)


def effective_duration(price_func: Callable[[float], float], ytm: float, bump: float = 1e-4) -> float:
    """Numerical (effective) duration from any pricing function of yield."""
    p0, up, down = price_func(ytm), price_func(ytm + bump), price_func(ytm - bump)
    return (down - up) / (2 * p0 * bump)


def effective_convexity(price_func: Callable[[float], float], ytm: float, bump: float = 1e-4) -> float:
    """Numerical (effective) convexity."""
    p0, up, down = price_func(ytm), price_func(ytm + bump), price_func(ytm - bump)
    return (down + up - 2 * p0) / (p0 * bump**2)


def dv01(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Dollar value of a basis point."""
    up = bond_price(face, coupon_rate, ytm + 0.0001, years, frequency)
    down = bond_price(face, coupon_rate, ytm - 0.0001, years, frequency)
    return (down - up) / 2


def price_change_estimate(modified_dur: float, convexity: float, price: float, dy: float) -> float:
    """Duration-convexity approximation of a price move."""
    return price * (-modified_dur * dy + 0.5 * convexity * dy**2)


def accrued_interest(
    face: float,
    coupon_rate: float,
    last_coupon: Union[str, _dt.date],
    settlement: Union[str, _dt.date],
    next_coupon: Union[str, _dt.date],
    frequency: int = 2,
    convention: Union[DayCount, str] = DayCount.ACT_ACT,
) -> float:
    """Accrued interest between coupon dates."""
    accrued_frac = year_fraction(last_coupon, settlement, convention)
    period_frac = year_fraction(last_coupon, next_coupon, convention)
    require(period_frac > 0, "next coupon must follow the last coupon")
    return face * coupon_rate / frequency * accrued_frac / period_frac


def bootstrap_zero_curve(par_yields: Mapping[float, float], frequency: int = 1) -> dict[float, float]:
    """Bootstrap annually compounded zero rates from par yields.

    Keys are maturities in years that must form a regular grid of
    ``1/frequency`` steps.
    """
    maturities = sorted(par_yields)
    zeros: dict[float, float] = {}
    dfs: dict[float, float] = {}
    step = 1.0 / frequency
    for i, m in enumerate(maturities):
        require(abs(m - step * (i + 1)) < 1e-9, "maturities must form a regular grid starting at one period")
        c = par_yields[m] / frequency
        sum_prev = sum(c * dfs[maturities[j]] for j in range(i))
        df = (1 - sum_prev) / (1 + c)
        require(df > 0, "bootstrapped discount factor is not positive", maturity=m)
        dfs[m] = df
        zeros[m] = df ** (-1.0 / m) - 1.0
    return zeros


def forward_rate(zero_t1: float, t1: float, zero_t2: float, t2: float) -> float:
    """Implied annual forward rate between t1 and t2 from zero rates."""
    require(t2 > t1 >= 0, "t2 must exceed t1")
    return ((1 + zero_t2) ** t2 / (1 + zero_t1) ** t1) ** (1.0 / (t2 - t1)) - 1.0


def nelson_siegel(t: ArrayLike, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Nelson-Siegel yield curve."""
    tt = np.maximum(as_array(t, "t"), 1e-8)
    x = tt / tau
    factor = (1 - np.exp(-x)) / x
    return beta0 + beta1 * factor + beta2 * (factor - np.exp(-x))


def fit_nelson_siegel(maturities: ArrayLike, yields: ArrayLike) -> dict[str, float]:
    """Least-squares Nelson-Siegel fit."""
    m = as_array(maturities, "maturities", min_length=4)
    y = as_array(yields, "yields", min_length=4)

    def loss(params: np.ndarray) -> float:
        b0, b1, b2, tau = params
        if tau <= 0.05:
            return 1e6
        return float(np.sum((nelson_siegel(m, b0, b1, b2, tau) - y) ** 2))

    res = sopt.minimize(loss, x0=[y[-1], y[0] - y[-1], 0.0, 2.0], method="Nelder-Mead",
                        options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-12})
    b0, b1, b2, tau = res.x
    return {"beta0": float(b0), "beta1": float(b1), "beta2": float(b2), "tau": float(tau),
            "rmse": float(math.sqrt(res.fun / len(m)))}


def credit_spread_pd(spread: float, recovery_rate: float = 0.4) -> float:
    """Approximate annual default probability from a credit spread."""
    ensure_in_range(recovery_rate, 0.0, 0.999, "recovery_rate")
    return spread / (1 - recovery_rate)


def expected_loss(pd_: float, lgd: float, ead: float) -> float:
    """Expected credit loss = PD x LGD x EAD."""
    ensure_in_range(pd_, 0.0, 1.0, "pd")
    ensure_in_range(lgd, 0.0, 1.0, "lgd")
    return pd_ * lgd * ead


@dataclass
class BondAnalytics(ResultBase):
    price: float
    ytm: float
    current_yield: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


def analyze_bond(face: float, coupon_rate: float, years: float, *, price: Optional[float] = None,
                 ytm: Optional[float] = None, frequency: int = 2) -> BondAnalytics:
    """Full analytics for a bullet bond given either its price or its yield."""
    require((price is None) != (ytm is None), "provide exactly one of price or ytm")
    if ytm is None:
        ytm = bond_ytm(price, face, coupon_rate, years, frequency)  # type: ignore[arg-type]
    if price is None:
        price = bond_price(face, coupon_rate, ytm, years, frequency)
    return BondAnalytics(
        price=price,
        ytm=ytm,
        current_yield=current_yield(face * coupon_rate, price),
        macaulay_duration=macaulay_duration(face, coupon_rate, ytm, years, frequency),
        modified_duration=modified_duration(face, coupon_rate, ytm, years, frequency),
        convexity=bond_convexity(face, coupon_rate, ytm, years, frequency),
        dv01=dv01(face, coupon_rate, ytm, years, frequency),
    )


# =============================================================================
# SECTION 18. OPTION PRICING
# =============================================================================


class OptionType(str, enum.Enum):
    CALL = "call"
    PUT = "put"


def _d1_d2(spot: float, strike: float, t: float, rate: float, vol: float, dividend: float) -> tuple[float, float]:
    ensure_positive(spot, "spot")
    ensure_positive(strike, "strike")
    ensure_positive(t, "time_to_expiry")
    ensure_positive(vol, "volatility")
    d1 = (math.log(spot / strike) + (rate - dividend + 0.5 * vol**2) * t) / (vol * math.sqrt(t))
    return d1, d1 - vol * math.sqrt(t)


def black_scholes_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> float:
    """Black-Scholes-Merton price of a European option with continuous yield."""
    kind = OptionType(option_type)
    d1, d2 = _d1_d2(spot, strike, t, rate, vol, dividend)
    df_r = math.exp(-rate * t)
    df_q = math.exp(-dividend * t)
    if kind is OptionType.CALL:
        return spot * df_q * sstats.norm.cdf(d1) - strike * df_r * sstats.norm.cdf(d2)
    return strike * df_r * sstats.norm.cdf(-d2) - spot * df_q * sstats.norm.cdf(-d1)


@dataclass
class Greeks(ResultBase):
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    vanna: float
    volga: float
    charm: float


def black_scholes_greeks(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> Greeks:
    """Analytical Black-Scholes Greeks.

    Vega and rho are per 1.00 change (divide by 100 for per-point values);
    theta is per year (divide by 365 for per-day decay).
    """
    kind = OptionType(option_type)
    d1, d2 = _d1_d2(spot, strike, t, rate, vol, dividend)
    sqrt_t = math.sqrt(t)
    pdf = sstats.norm.pdf(d1)
    df_r = math.exp(-rate * t)
    df_q = math.exp(-dividend * t)
    price = black_scholes_price(spot, strike, t, rate, vol, kind, dividend)
    gamma = df_q * pdf / (spot * vol * sqrt_t)
    vega = spot * df_q * pdf * sqrt_t
    vanna = -df_q * pdf * d2 / vol
    volga = vega * d1 * d2 / vol
    if kind is OptionType.CALL:
        delta = df_q * sstats.norm.cdf(d1)
        theta = (-spot * df_q * pdf * vol / (2 * sqrt_t)
                 - rate * strike * df_r * sstats.norm.cdf(d2)
                 + dividend * spot * df_q * sstats.norm.cdf(d1))
        rho = strike * t * df_r * sstats.norm.cdf(d2)
        charm = dividend * df_q * sstats.norm.cdf(d1) - df_q * pdf * (
            2 * (rate - dividend) * t - d2 * vol * sqrt_t) / (2 * t * vol * sqrt_t)
    else:
        delta = -df_q * sstats.norm.cdf(-d1)
        theta = (-spot * df_q * pdf * vol / (2 * sqrt_t)
                 + rate * strike * df_r * sstats.norm.cdf(-d2)
                 - dividend * spot * df_q * sstats.norm.cdf(-d1))
        rho = -strike * t * df_r * sstats.norm.cdf(-d2)
        charm = -dividend * df_q * sstats.norm.cdf(-d1) - df_q * pdf * (
            2 * (rate - dividend) * t - d2 * vol * sqrt_t) / (2 * t * vol * sqrt_t)
    return Greeks(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta,
                  rho=rho, vanna=vanna, volga=volga, charm=charm)


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    t: float,
    rate: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> float:
    """Implied volatility by Brent's method on [1e-4, 5]."""
    kind = OptionType(option_type)
    intrinsic = max(0.0, (spot * math.exp(-dividend * t) - strike * math.exp(-rate * t))
                    * (1 if kind is OptionType.CALL else -1))
    require(price > intrinsic - 1e-10, "option price is below intrinsic value", intrinsic=intrinsic)
    func = lambda v: black_scholes_price(spot, strike, t, rate, v, kind, dividend) - price  # noqa: E731
    try:
        return float(sopt.brentq(func, 1e-4, 5.0, xtol=1e-12))
    except ValueError as exc:
        raise ConvergenceError("implied volatility not found in [0.01%, 500%]") from exc


def put_call_parity_gap(call: float, put: float, spot: float, strike: float, t: float, rate: float,
                        dividend: float = 0.0) -> float:
    """C - P - (S e^{-qT} - K e^{-rT}); zero when parity holds."""
    return call - put - (spot * math.exp(-dividend * t) - strike * math.exp(-rate * t))


def binomial_tree_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    steps: int = 200,
    option_type: Union[OptionType, str] = OptionType.CALL,
    american: bool = False,
    dividend: float = 0.0,
) -> float:
    """Cox-Ross-Rubinstein binomial tree (European or American)."""
    kind = OptionType(option_type)
    ensure_int(steps, "steps", minimum=1)
    dt = t / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((rate - dividend) * dt) - d) / (u - d)
    require(0 < p < 1, "risk-neutral probability outside (0, 1); increase steps")
    disc = math.exp(-rate * dt)
    j = np.arange(steps + 1)
    prices = spot * u ** (steps - j) * d**j
    sign = 1 if kind is OptionType.CALL else -1
    values = np.maximum(sign * (prices - strike), 0.0)
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            prices = spot * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
            values = np.maximum(values, sign * (prices - strike))
    return float(values[0])


def monte_carlo_option_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    *,
    option_type: Union[OptionType, str] = OptionType.CALL,
    paths: int = 100_000,
    seed: Optional[int] = None,
    antithetic: bool = True,
) -> dict[str, float]:
    """European option by Monte Carlo with optional antithetic variates."""
    kind = OptionType(option_type)
    rng = np.random.default_rng(seed)
    half = paths // 2 if antithetic else paths
    z = rng.standard_normal(half)
    if antithetic:
        z = np.concatenate([z, -z])
    st = spot * np.exp((rate - 0.5 * vol**2) * t + vol * math.sqrt(t) * z)
    payoff = np.maximum(st - strike, 0) if kind is OptionType.CALL else np.maximum(strike - st, 0)
    disc = math.exp(-rate * t) * payoff
    if antithetic:
        pair = 0.5 * (disc[:half] + disc[half:])
        se = float(pair.std(ddof=1) / math.sqrt(half))
    else:
        se = float(disc.std(ddof=1) / math.sqrt(len(disc)))
    price = float(disc.mean())
    return {"price": price, "standard_error": se,
            "ci_low": price - 1.96 * se, "ci_high": price + 1.96 * se}


def asian_option_mc(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    *,
    steps: int = 52,
    paths: int = 50_000,
    option_type: Union[OptionType, str] = OptionType.CALL,
    seed: Optional[int] = None,
) -> dict[str, float]:
    """Arithmetic-average Asian option priced by Monte Carlo."""
    kind = OptionType(option_type)
    rng = np.random.default_rng(seed)
    dt = t / steps
    z = rng.standard_normal((paths, steps))
    log_paths = np.cumsum((rate - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * z, axis=1)
    avg = spot * np.exp(log_paths).mean(axis=1)
    payoff = np.maximum(avg - strike, 0) if kind is OptionType.CALL else np.maximum(strike - avg, 0)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths))}


def quantlib_european_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> Optional[float]:
    """Price a European option with QuantLib when it is installed.

    Used as an independent reference implementation; returns ``None`` when
    QuantLib is unavailable so callers can degrade gracefully.
    """
    try:
        import QuantLib as ql  # type: ignore
    except ImportError:  # pragma: no cover - optional dependency
        return None
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    days = int(round(t * 365))
    maturity = today + days
    kind = ql.Option.Call if OptionType(option_type) is OptionType.CALL else ql.Option.Put
    payoff = ql.PlainVanillaPayoff(kind, strike)
    exercise = ql.EuropeanExercise(maturity)
    dc = ql.Actual365Fixed()
    spot_h = ql.QuoteHandle(ql.SimpleQuote(spot))
    rate_h = ql.YieldTermStructureHandle(ql.FlatForward(today, rate, dc))
    div_h = ql.YieldTermStructureHandle(ql.FlatForward(today, dividend, dc))
    vol_h = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), vol, dc))
    process = ql.BlackScholesMertonProcess(spot_h, div_h, rate_h, vol_h)
    option = ql.VanillaOption(payoff, exercise)
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return float(option.NPV())


def option_strategy_payoff(legs: Sequence[Mapping[str, Any]], spot_range: ArrayLike) -> dict[str, Any]:
    """Payoff at expiry of a multi-leg option strategy.

    Each leg: ``{"type": "call"|"put"|"stock", "strike": K, "quantity": q,
    "premium": p}`` where positive quantity means long.
    """
    s = as_array(spot_range, "spot_range")
    total = np.zeros_like(s)
    net_premium = 0.0
    for leg in legs:
        qty = float(leg.get("quantity", 1))
        premium = float(leg.get("premium", 0.0))
        kind = leg.get("type", "call")
        if kind == "stock":
            total += qty * (s - premium)
            continue
        k = float(leg["strike"])
        intrinsic = np.maximum(s - k, 0) if kind == "call" else np.maximum(k - s, 0)
        total += qty * (intrinsic - premium)
        net_premium += qty * premium
    breakevens = []
    for i in range(len(s) - 1):
        if total[i] == 0:
            breakevens.append(float(s[i]))
        elif total[i] * total[i + 1] < 0:
            breakevens.append(float(s[i] - total[i] * (s[i + 1] - s[i]) / (total[i + 1] - total[i])))
    return {"spot": s.tolist(), "payoff": total.tolist(), "max_profit": float(total.max()),
            "max_loss": float(total.min()), "breakevens": breakevens, "net_premium": net_premium}
