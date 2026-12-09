"""Loss reserving, lending, MBS, convertibles, calendars, ratings, credit term structures and position sizing.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import calendar
import datetime as _dt
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import optimize as sopt

from .foundations import (
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    ResultBase,
    ValidationError,
    amortization_schedule,
    annuity_payment,
    as_array,
    as_matrix,
    clamp,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    fv_annuity,
    parse_date,
    pv_annuity,
    require,
    safe_divide,
)
from .portfolio import (
    Portfolio,
    portfolio_volatility,
)
from .quant_extensions import (
    life_annuity_value,
    life_table,
)
from .risk import (
    StressScenario,
    herfindahl_index,
)
from .simulation import (
    fit_ornstein_uhlenbeck,
)
from .specialised import (
    natural_cubic_spline,
)
from .valuation import (
    bond_price,
    bond_ytm,
)

# =============================================================================
# SECTION 151. INSURANCE LOSS RESERVING
# =============================================================================


def chain_ladder(triangle: Any) -> dict[str, Any]:
    """Chain-ladder reserve estimate from a cumulative loss development triangle.

    ``triangle`` rows are accident years and columns development periods;
    unknown future cells are NaN.
    """
    tri = np.array(triangle, dtype=float)
    require(tri.ndim == 2 and tri.shape[0] >= 2, "triangle must be two-dimensional with at least two rows")
    n_dev = tri.shape[1]
    factors = []
    for j in range(n_dev - 1):
        mask = ~np.isnan(tri[:, j]) & ~np.isnan(tri[:, j + 1])
        require(mask.any(), f"no data to estimate development factor {j + 1}")
        factors.append(float(tri[mask, j + 1].sum() / tri[mask, j].sum()))
    full = tri.copy()
    for i in range(full.shape[0]):
        for j in range(1, n_dev):
            if np.isnan(full[i, j]):
                full[i, j] = full[i, j - 1] * factors[j - 1]
    latest = np.array([row[~np.isnan(row)][-1] for row in tri])
    ultimate = full[:, -1]
    reserves = ultimate - latest
    cdf = np.cumprod(factors[::-1])[::-1].tolist() + [1.0]
    return {"development_factors": factors, "cumulative_factors": cdf, "ultimate": ultimate.tolist(),
            "latest_diagonal": latest.tolist(), "reserves": reserves.tolist(), "total_reserve": float(reserves.sum()),
            "completed_triangle": full.tolist()}


def bornhuetter_ferguson(premiums: ArrayLike, expected_loss_ratio: float, latest_losses: ArrayLike,
                         cumulative_factors: ArrayLike) -> dict[str, Any]:
    """Bornhuetter-Ferguson reserves blending an a-priori loss ratio with development."""
    p = as_array(premiums, "premiums")
    l = as_array(latest_losses, "latest_losses")
    cdf = as_array(cumulative_factors, "cumulative_factors")
    ensure_same_length(p, l, cdf, names=["premiums", "latest_losses", "cumulative_factors"])
    unreported = 1 - 1 / cdf
    reserve = p * expected_loss_ratio * unreported
    return {"reserves": reserve.tolist(), "ultimate": (l + reserve).tolist(), "total_reserve": float(reserve.sum())}


def combined_ratio(losses: float, loss_adjustment_expenses: float, underwriting_expenses: float,
                   earned_premium: float, written_premium: Optional[float] = None) -> dict[str, float]:
    """Insurance underwriting profitability ratios."""
    ensure_positive(earned_premium, "earned_premium")
    loss_ratio = (losses + loss_adjustment_expenses) / earned_premium
    expense_ratio = underwriting_expenses / (written_premium or earned_premium)
    return {"loss_ratio": loss_ratio, "expense_ratio": expense_ratio, "combined_ratio": loss_ratio + expense_ratio,
            "underwriting_margin": 1 - loss_ratio - expense_ratio}


# =============================================================================
# SECTION 152. LENDING PRODUCTS
# =============================================================================


def apr_with_fees(principal: float, monthly_payment: float, months: int, upfront_fees: float) -> float:
    """Annual percentage rate: the rate equating net proceeds with the payment stream."""
    net = principal - upfront_fees
    require(net > 0, "fees exceed the principal")
    func = lambda r: pv_annuity(monthly_payment, r, months) - net  # noqa: E731
    return float(sopt.brentq(func, 1e-9, 1.0) * 12)


def interest_only_schedule(principal: float, annual_rate: float, io_months: int, amortizing_months: int) -> list[dict[str, float]]:
    """Interest-only period followed by full amortisation."""
    rows = []
    r = annual_rate / 12
    for m in range(1, io_months + 1):
        rows.append({"month": m, "payment": principal * r, "interest": principal * r, "principal": 0.0, "balance": principal})
    pmt = annuity_payment(principal, r, amortizing_months)
    bal = principal
    for m in range(1, amortizing_months + 1):
        interest = bal * r
        prin = pmt - interest
        bal = max(bal - prin, 0.0)
        rows.append({"month": io_months + m, "payment": pmt, "interest": interest, "principal": prin, "balance": bal})
    return rows


def balloon_loan(principal: float, annual_rate: float, amortization_months: int, term_months: int) -> dict[str, float]:
    """Payment based on a long amortisation with a balloon at maturity."""
    require(term_months <= amortization_months, "term cannot exceed amortisation")
    r = annual_rate / 12
    pmt = annuity_payment(principal, r, amortization_months)
    balloon = principal * (1 + r) ** term_months - fv_annuity(pmt, r, term_months)
    return {"monthly_payment": pmt, "balloon_payment": balloon, "total_paid": pmt * term_months + balloon}


def adjustable_rate_simulation(principal: float, initial_rate: float, margin: float, index_path: Sequence[float],
                               *, months: int = 360, fixed_months: int = 60, reset_every: int = 12,
                               periodic_cap: float = 0.02, lifetime_cap: float = 0.05) -> dict[str, Any]:
    """ARM payment path with initial fixed period, periodic and lifetime caps."""
    r = initial_rate
    bal = principal
    rows = []
    payment = annuity_payment(bal, r / 12, months)
    idx_iter = iter(index_path)
    for m in range(1, months + 1):
        if m > fixed_months and (m - fixed_months - 1) % reset_every == 0:
            index = next(idx_iter, index_path[-1] if index_path else initial_rate)
            target = index + margin
            target = clamp(target, r - periodic_cap, r + periodic_cap)
            r = clamp(target, 0.0, initial_rate + lifetime_cap)
            payment = annuity_payment(bal, r / 12, months - m + 1)
        interest = bal * r / 12
        bal = max(bal - (payment - interest), 0.0)
        rows.append({"month": m, "rate": r, "payment": payment, "balance": bal})
        if bal <= 0:
            break
    return {"schedule": rows, "max_payment": max(r_["payment"] for r_ in rows), "max_rate": max(r_["rate"] for r_ in rows),
            "total_interest": sum(r_["payment"] for r_ in rows) - principal}


def prepayment_savings(principal: float, annual_rate: float, months: int, extra_monthly: float) -> dict[str, float]:
    """Interest saved and term shortened by extra principal payments."""
    base = amortization_schedule(principal, annual_rate, months / 12)
    fast = amortization_schedule(principal, annual_rate, months / 12, extra_payment=extra_monthly)
    base_interest = sum(r.interest for r in base)
    fast_interest = sum(r.interest for r in fast)
    return {"interest_saved": base_interest - fast_interest, "months_saved": len(base) - len(fast),
            "new_term_months": len(fast)}


# =============================================================================
# SECTION 153. MORTGAGE-BACKED SECURITIES
# =============================================================================


def psa_cpr(month: int, psa_speed: float = 100.0) -> float:
    """Annual conditional prepayment rate under the PSA benchmark."""
    base = 0.06 * min(month, 30) / 30
    return base * psa_speed / 100


def smm_from_cpr(cpr: float) -> float:
    """Single monthly mortality from an annual CPR."""
    return 1 - (1 - cpr) ** (1 / 12)


def mbs_cash_flows(balance: float, wac: float, pass_through_rate: float, months: int = 360, *, psa_speed: float = 100.0,
                   age: int = 0) -> dict[str, Any]:
    """Pass-through MBS cash flows with PSA prepayments, servicing spread and weighted average life."""
    r = wac / 12
    bal = balance
    rows = []
    for m in range(1, months + 1):
        if bal <= 1e-6:
            break
        remaining = months - m + 1
        pmt = annuity_payment(bal, r, remaining)
        interest = bal * r
        sched_prin = pmt - interest
        smm = smm_from_cpr(psa_cpr(m + age, psa_speed))
        prepay = (bal - sched_prin) * smm
        prin = sched_prin + prepay
        investor_interest = bal * pass_through_rate / 12
        rows.append({"month": m, "balance": bal, "scheduled_principal": sched_prin, "prepayment": prepay,
                     "investor_interest": investor_interest, "cash_flow": prin + investor_interest})
        bal -= prin
    principal_flows = np.array([r_["scheduled_principal"] + r_["prepayment"] for r_ in rows])
    times = np.arange(1, len(rows) + 1) / 12
    wal = float(np.sum(times * principal_flows) / principal_flows.sum())
    return {"cash_flows": rows, "weighted_average_life": wal, "months_to_payoff": len(rows)}


def mbs_price(cash_flows: Sequence[Mapping[str, float]], annual_yield: float) -> float:
    """Price of MBS cash flows at a monthly-compounded yield."""
    y = annual_yield / 12
    return float(sum(cf["cash_flow"] / (1 + y) ** cf["month"] for cf in cash_flows))


def mbs_effective_duration(balance: float, wac: float, pass_through_rate: float, annual_yield: float, *,
                           psa_base: float = 150.0, psa_up: float = 100.0, psa_down: float = 250.0, shock_bp: float = 50.0) -> dict[str, float]:
    """Effective duration and convexity with rate-dependent prepayment speeds (negative convexity)."""
    dy = shock_bp / 1e4
    p0 = mbs_price(mbs_cash_flows(balance, wac, pass_through_rate, psa_speed=psa_base)["cash_flows"], annual_yield)
    p_up = mbs_price(mbs_cash_flows(balance, wac, pass_through_rate, psa_speed=psa_up)["cash_flows"], annual_yield + dy)
    p_down = mbs_price(mbs_cash_flows(balance, wac, pass_through_rate, psa_speed=psa_down)["cash_flows"], annual_yield - dy)
    return {"price": p0, "effective_duration": (p_down - p_up) / (2 * p0 * dy),
            "effective_convexity": (p_down + p_up - 2 * p0) / (p0 * dy**2)}


# =============================================================================
# SECTION 154. CONVERTIBLE AND INFLATION-LINKED BONDS
# =============================================================================


def convertible_bond_binomial(
    spot: float,
    conversion_ratio: float,
    face: float,
    coupon_rate: float,
    t: float,
    rate: float,
    vol: float,
    credit_spread: float,
    *,
    steps: int = 200,
    call_price: Optional[float] = None,
    put_price: Optional[float] = None,
    dividend: float = 0.0,
) -> dict[str, float]:
    """Tsiveriotis-Fernandes convertible bond on a CRR tree.

    The value is split into an equity component (discounted at the risk-free
    rate) and a cash component (discounted at the risky rate).  Optional
    issuer call and holder put prices are honoured at every node.
    """
    ensure_int(steps, "steps", minimum=10)
    dt = t / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((rate - dividend) * dt) - d) / (u - d)
    require(0 < p < 1, "risk-neutral probability outside (0, 1)")
    disc_rf = math.exp(-rate * dt)
    disc_risky = math.exp(-(rate + credit_spread) * dt)
    coupon = face * coupon_rate * dt
    j = np.arange(steps + 1)
    s = spot * u ** (steps - j) * d**j
    conv = conversion_ratio * s
    redeem = face + coupon
    equity = np.where(conv >= redeem, conv, 0.0)
    cash = np.where(conv >= redeem, 0.0, redeem)
    for i in range(steps - 1, -1, -1):
        s = spot * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
        equity = disc_rf * (p * equity[:-1] + (1 - p) * equity[1:])
        cash = disc_risky * (p * cash[:-1] + (1 - p) * cash[1:]) + coupon
        total = equity + cash
        conv = conversion_ratio * s
        if put_price is not None:
            put_mask = total < put_price
            cash = np.where(put_mask, put_price, cash)
            equity = np.where(put_mask, 0.0, equity)
            total = equity + cash
        if call_price is not None:
            call_mask = total > call_price
            forced = np.maximum(call_price, conv)
            equity = np.where(call_mask & (conv >= call_price), forced, equity)
            cash = np.where(call_mask & (conv >= call_price), 0.0, cash)
            cash = np.where(call_mask & (conv < call_price), call_price, cash)
            equity = np.where(call_mask & (conv < call_price), 0.0, equity)
            total = equity + cash
        convert_mask = conv > total
        equity = np.where(convert_mask, conv, equity)
        cash = np.where(convert_mask, 0.0, cash)
    value = float(equity[0] + cash[0])
    straight = bond_price(face, coupon_rate, rate + credit_spread, t, 1)
    parity = conversion_ratio * spot
    return {"value": value, "equity_component": float(equity[0]), "debt_component": float(cash[0]),
            "parity": parity, "investment_value": straight, "conversion_premium": value / parity - 1,
            "option_value": value - straight}


def inflation_linked_bond_cash_flows(face: float, real_coupon: float, years: int, inflation_path: Sequence[float],
                                     *, deflation_floor: bool = True, frequency: int = 1) -> dict[str, Any]:
    """Nominal cash flows of an inflation-indexed bond (TIPS style principal accretion)."""
    require(len(inflation_path) >= years * frequency, "inflation path is shorter than the bond")
    index = 1.0
    rows = []
    for k in range(1, years * frequency + 1):
        index *= (1 + inflation_path[k - 1]) ** (1 / frequency)
        principal = face * index
        coupon = principal * real_coupon / frequency
        final = k == years * frequency
        redemption = max(principal, face) if (final and deflation_floor) else (principal if final else 0.0)
        rows.append({"period": k, "index_ratio": index, "adjusted_principal": principal, "coupon": coupon,
                     "redemption": redemption, "cash_flow": coupon + redemption})
    return {"cash_flows": rows, "final_index_ratio": index}


def real_yield_from_price(price: float, real_coupon: float, years: float, frequency: int = 2) -> float:
    """Real yield of an inflation-linked bond quoted on a real (index-adjusted) price basis."""
    return bond_ytm(price, 100.0, real_coupon, years, frequency)


# =============================================================================
# SECTION 155. BUSINESS DAY CALENDARS
# =============================================================================


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> _dt.date:
    """n-th (1-based) given weekday of a month; n = -1 for the last."""
    if n > 0:
        d = _dt.date(year, month, 1)
        offset = (weekday - d.weekday()) % 7
        return d + _dt.timedelta(days=offset + 7 * (n - 1))
    last = _dt.date(year, month, calendar.monthrange(year, month)[1])
    return last - _dt.timedelta(days=(last.weekday() - weekday) % 7)


def easter_sunday(year: int) -> _dt.date:
    """Gregorian Easter (anonymous algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return _dt.date(year, month, day)


def _observed(d: _dt.date) -> _dt.date:
    if d.weekday() == 5:
        return d - _dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + _dt.timedelta(days=1)
    return d


def nyse_holidays(year: int) -> set[_dt.date]:
    """NYSE full-day holidays for a year (standard rules, no ad-hoc closures)."""
    hols = {
        _observed(_dt.date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),   # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),   # Presidents' Day
        easter_sunday(year) - _dt.timedelta(days=2),  # Good Friday
        _nth_weekday(year, 5, 0, -1),  # Memorial Day
        _observed(_dt.date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),   # Labor Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed(_dt.date(year, 12, 25)),
    }
    if year >= 2022:
        hols.add(_observed(_dt.date(year, 6, 19)))  # Juneteenth
    return {h for h in hols if h.year == year}


def us_federal_holidays(year: int) -> set[_dt.date]:
    """US federal (SIFMA bond market style) holidays."""
    hols = nyse_holidays(year) - {easter_sunday(year) - _dt.timedelta(days=2)}
    hols |= {_nth_weekday(year, 10, 0, 2), _observed(_dt.date(year, 11, 11))}
    return hols


class BusinessCalendar:
    """Business day arithmetic with a holiday set and roll conventions."""

    def __init__(self, name: str = "NYSE", holiday_func: Callable[[int], set[_dt.date]] = nyse_holidays) -> None:
        self.name = name
        self._holiday_func = holiday_func
        self._cache: dict[int, set[_dt.date]] = {}

    def holidays(self, year: int) -> set[_dt.date]:
        if year not in self._cache:
            self._cache[year] = self._holiday_func(year)
        return self._cache[year]

    def is_business_day(self, d: Union[str, _dt.date]) -> bool:
        day = parse_date(d)
        return day.weekday() < 5 and day not in self.holidays(day.year)

    def adjust(self, d: Union[str, _dt.date], convention: str = "following") -> _dt.date:
        """Roll a date: following, preceding, modified_following or unadjusted."""
        day = parse_date(d)
        if convention == "unadjusted" or self.is_business_day(day):
            return day
        step = -1 if convention == "preceding" else 1
        out = day
        while not self.is_business_day(out):
            out += _dt.timedelta(days=step)
        if convention == "modified_following" and out.month != day.month:
            out = day
            while not self.is_business_day(out):
                out -= _dt.timedelta(days=1)
        return out

    def add_business_days(self, d: Union[str, _dt.date], n: int) -> _dt.date:
        day = parse_date(d)
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            day += _dt.timedelta(days=step)
            if self.is_business_day(day):
                remaining -= 1
        return day

    def business_days_between(self, start: Union[str, _dt.date], end: Union[str, _dt.date]) -> int:
        a, b = parse_date(start), parse_date(end)
        count = 0
        while a < b:
            if self.is_business_day(a):
                count += 1
            a += _dt.timedelta(days=1)
        return count

    def settlement_date(self, trade_date: Union[str, _dt.date], lag: int = 1) -> _dt.date:
        """T+lag settlement (US equities settle T+1 since May 2024)."""
        return self.add_business_days(self.adjust(trade_date), lag)


# =============================================================================
# SECTION 156. FUND RATINGS
# =============================================================================


def morningstar_risk_adjusted_return(monthly_returns: ArrayLike, monthly_rf: ArrayLike, gamma: float = 2.0) -> float:
    """Annualised MRAR(gamma): certainty-equivalent geometric excess return."""
    r = as_array(monthly_returns, "monthly_returns", min_length=12)
    rf = as_array(monthly_rf, "monthly_rf")
    ensure_same_length(r, rf, names=["returns", "rf"])
    er = (1 + r) / (1 + rf)
    return float(np.mean(er ** (-gamma)) ** (-12 / gamma) - 1)


def star_ratings(category_scores: Mapping[str, float]) -> dict[str, int]:
    """Bell-curve star ratings: top 10% 5 stars, next 22.5% 4, middle 35% 3, next 22.5% 2, bottom 10% 1."""
    require(len(category_scores) >= 5, "a category needs at least five funds")
    ranked = sorted(category_scores, key=lambda k: -category_scores[k])
    n = len(ranked)
    cuts = [0.10, 0.325, 0.675, 0.90]
    out = {}
    for i, fund in enumerate(ranked):
        pct = (i + 0.5) / n
        out[fund] = 5 - sum(pct > c for c in cuts)
    return out


def category_percentile_ranks(category_returns: Mapping[str, float]) -> dict[str, int]:
    """1 (best) to 100 (worst) percentile rank of trailing returns within a category."""
    ordered = sorted(category_returns, key=lambda k: -category_returns[k])
    n = len(ordered)
    return {f: max(1, int(math.ceil((i + 1) / n * 100))) for i, f in enumerate(ordered)}


# =============================================================================
# SECTION 157. TAX-AWARE ASSET LOCATION
# =============================================================================


ASSET_TAX_EFFICIENCY: dict[str, float] = {
    # Approximate annual tax drag per unit of return in a taxable account (higher = less efficient).
    "taxable_bonds": 0.85, "high_yield": 0.90, "reits": 0.80, "tips": 0.85, "commodities": 0.6,
    "active_equity": 0.35, "small_value": 0.30, "international_equity": 0.20, "us_equity_index": 0.15,
    "municipal_bonds": 0.0, "cash": 0.9,
}


def asset_location(holdings: Mapping[str, float], expected_returns: Mapping[str, float],
                   account_capacity: Mapping[str, float]) -> dict[str, Any]:
    """Greedy asset location: least tax-efficient, highest-yield assets go to tax-advantaged accounts first.

    ``account_capacity`` keys: ``roth``, ``tax_deferred`` and ``taxable``.
    """
    require(abs(sum(holdings.values()) - sum(account_capacity.values())) < 1e-6 * max(1.0, sum(holdings.values())),
            "holdings must equal total account capacity")
    priority = sorted(holdings, key=lambda a: -ASSET_TAX_EFFICIENCY.get(a, 0.5) * expected_returns.get(a, 0.05))
    growth_first = sorted(holdings, key=lambda a: -expected_returns.get(a, 0.05))
    remaining = dict(account_capacity)
    left = dict(holdings)
    placement: dict[str, dict[str, float]] = defaultdict(dict)
    # Roth gets the highest expected growth assets (tax-free growth).
    for asset in growth_first:
        amt = min(left[asset], remaining.get("roth", 0.0))
        if amt > 0:
            placement["roth"][asset] = amt
            left[asset] -= amt
            remaining["roth"] -= amt
    for asset in priority:
        amt = min(left[asset], remaining.get("tax_deferred", 0.0))
        if amt > 0:
            placement["tax_deferred"][asset] = amt
            left[asset] -= amt
            remaining["tax_deferred"] -= amt
    for asset, amt in left.items():
        if amt > 1e-9:
            placement["taxable"][asset] = amt
    drag = sum(amt * ASSET_TAX_EFFICIENCY.get(a, 0.5) * expected_returns.get(a, 0.05) * 0.25
               for a, amt in placement.get("taxable", {}).items())
    return {"placement": {k: dict(v) for k, v in placement.items()}, "estimated_annual_tax_drag": drag}


# =============================================================================
# SECTION 158. SIMULATION-BASED RISK ATTRIBUTION
# =============================================================================


def component_expected_shortfall(scenario_returns: Any, weights: ArrayLike, confidence: float = 0.975,
                                 names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Euler allocation of expected shortfall to positions from scenarios (sums to total ES)."""
    r = as_matrix(scenario_returns, "scenario_returns", min_rows=50)
    w = as_array(weights, "weights")
    require(len(w) == r.shape[1], "weights must match scenario columns")
    port = r @ w
    q = np.quantile(port, 1 - confidence)
    tail = port <= q
    es = -float(port[tail].mean())
    contrib = -(r[tail] * w).mean(axis=0)
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(len(w))]
    return {"expected_shortfall": es, "component_es": dict(zip(labels, contrib.tolist())),
            "component_share": dict(zip(labels, (contrib / es).tolist())), "tail_scenarios": int(tail.sum())}


def marginal_var_simulation(scenario_returns: Any, weights: ArrayLike, confidence: float = 0.99, bump: float = 0.01,
                            names: Optional[Sequence[str]] = None) -> dict[str, float]:
    """Finite-difference marginal VaR per position from scenario returns."""
    r = as_matrix(scenario_returns, "scenario_returns", min_rows=50)
    w = as_array(weights, "weights")
    base = -float(np.quantile(r @ w, 1 - confidence))
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(len(w))]
    out = {}
    for i, lab in enumerate(labels):
        wb = w.copy()
        wb[i] += bump
        out[lab] = (-float(np.quantile(r @ wb, 1 - confidence)) - base) / bump
    return out


def risk_factor_shock_propagation(exposures: Mapping[str, Mapping[str, float]], factor_shocks: Mapping[str, float],
                                  weights: Mapping[str, float]) -> dict[str, Any]:
    """Portfolio return from factor shocks through each asset's factor betas."""
    asset_moves = {a: sum(betas.get(f, 0.0) * s for f, s in factor_shocks.items()) for a, betas in exposures.items()}
    contrib = {a: weights.get(a, 0.0) * m for a, m in asset_moves.items()}
    return {"asset_moves": asset_moves, "contributions": contrib, "portfolio_return": float(sum(contrib.values()))}


# =============================================================================
# SECTION 159. OPTION-IMPLIED DISTRIBUTIONS
# =============================================================================


def risk_neutral_density(strikes: ArrayLike, call_prices: ArrayLike, rate: float, t: float) -> dict[str, Any]:
    """Breeden-Litzenberger density f(K) = e^{rT} d2C/dK2 via smoothed finite differences."""
    k = as_array(strikes, "strikes", min_length=7)
    c = as_array(call_prices, "call_prices", min_length=7)
    ensure_same_length(k, c, names=["strikes", "call_prices"])
    order = np.argsort(k)
    k, c = k[order], c[order]
    spline = natural_cubic_spline(k, c)
    grid = np.linspace(k[0], k[-1], 200)
    h = grid[1] - grid[0]
    vals = spline(grid)
    second = np.gradient(np.gradient(vals, h), h)
    density = np.maximum(math.exp(rate * t) * second, 0.0)
    area = np.trapezoid(density, grid)
    density = density / area if area > 0 else density
    mean = float(np.trapezoid(grid * density, grid))
    var = float(np.trapezoid((grid - mean) ** 2 * density, grid))
    skew = float(np.trapezoid((grid - mean) ** 3 * density, grid) / var**1.5) if var > 0 else 0.0
    return {"strikes": grid.tolist(), "density": density.tolist(), "mean": mean, "std": math.sqrt(var), "skewness": skew}


def implied_move(straddle_price: float, spot: float) -> dict[str, float]:
    """Market-implied expected absolute move from an ATM straddle (~0.8 x straddle / spot)."""
    ensure_positive(spot, "spot")
    # For a normal move, E|X| = sigma * sqrt(2/pi), and an ATM straddle prices E|X|.
    expected_abs = straddle_price / spot
    return {"expected_move_pct": expected_abs,
            "one_sd_move_pct": expected_abs * math.sqrt(math.pi / 2), "breakeven_up": spot + straddle_price,
            "breakeven_down": spot - straddle_price}


# =============================================================================
# SECTION 160. DEFAULT PROBABILITY TERM STRUCTURE
# =============================================================================


def bootstrap_hazard_rates(cds_spreads: Mapping[float, float], recovery: float = 0.4, risk_free: float = 0.03,
                           payments_per_year: int = 4) -> dict[str, Any]:
    """Piecewise-constant hazard rates matching a CDS curve (by tenor)."""
    tenors = sorted(cds_spreads)
    hazards: list[float] = []

    def survival(t: float) -> float:
        total, prev = 0.0, 0.0
        for tenor, lam in zip(tenors, hazards):
            seg = min(t, tenor) - prev
            if seg <= 0:
                break
            total += lam * seg
            prev = tenor
        return math.exp(-total)

    for tenor in tenors:
        target = cds_spreads[tenor]

        def mispricing(lam: float, tenor: float = tenor, target: float = target) -> float:
            hazards.append(lam)
            dt = 1 / payments_per_year
            times = np.arange(dt, tenor + 1e-9, dt)
            surv = np.array([survival(x) for x in times])
            prev_s = np.concatenate([[1.0], surv[:-1]])
            df = np.exp(-risk_free * times)
            premium = np.sum(df * dt * (surv + prev_s) / 2)
            protection = (1 - recovery) * np.sum(df * (prev_s - surv))
            hazards.pop()
            return protection / premium - target

        lam = float(sopt.brentq(mispricing, 1e-8, 5.0))
        hazards.append(lam)
    return {"tenors": tenors, "hazard_rates": hazards,
            "survival": {t: survival(t) for t in tenors},
            "cumulative_pd": {t: 1 - survival(t) for t in tenors}}


# =============================================================================
# SECTION 161. PRIVATE CREDIT AND PROJECT FINANCE
# =============================================================================


def yield_to_three_year(price: float, coupon_rate: float, upfront_fee: float, maturity_years: float,
                        frequency: int = 4) -> float:
    """Private credit convention: yield assuming repayment at par after three years (fees amortised)."""
    horizon = min(3.0, maturity_years)
    effective_price = price - upfront_fee
    return bond_ytm(effective_price, 100.0, coupon_rate, horizon, frequency)


def floating_rate_coupon(base_rate: float, spread: float, floor: float = 0.0) -> float:
    """All-in coupon of a floating rate loan with a base-rate floor."""
    return max(base_rate, floor) + spread


def covenant_headroom(actual: Mapping[str, float], covenants: Mapping[str, tuple[str, float]]) -> list[dict[str, Any]]:
    """Distance to each financial covenant. ``covenants`` map metric -> ("max"|"min", threshold)."""
    rows = []
    for metric, (kind, limit) in covenants.items():
        value = actual.get(metric)
        if value is None:
            continue
        if kind == "max":
            headroom = (limit - value) / limit
            ebitda_cushion = 1 - value / limit if metric.endswith("ebitda") else None
        else:
            headroom = (value - limit) / limit
            ebitda_cushion = 1 - limit / value if value else None
        rows.append({"metric": metric, "value": value, "limit": limit, "type": kind, "headroom": headroom,
                     "breached": headroom < 0, "ebitda_cushion": ebitda_cushion,
                     "status": "breach" if headroom < 0 else "tight" if headroom < 0.15 else "comfortable"})
    return rows


def unitranche_returns(principal: float, spread: float, base_rates: Sequence[float], oid: float, years: int,
                       *, default_probability: float = 0.02, recovery: float = 0.7) -> dict[str, float]:
    """Expected annual return of a unitranche loan after expected losses."""
    coupons = [floating_rate_coupon(b, spread) for b in base_rates[:years]]
    gross = float(np.mean(coupons)) + oid / years
    loss = default_probability * (1 - recovery)
    return {"gross_yield": gross, "expected_loss_rate": loss, "net_expected_return": gross - loss}


def cfads_sculpting(cfads: ArrayLike, target_dscr: float, debt_rate: float) -> dict[str, Any]:
    """Debt sculpting: debt service = CFADS / target DSCR; debt sized as the PV of that service."""
    c = as_array(cfads, "cfads", min_length=1)
    ensure_positive(target_dscr, "target_dscr")
    service = c / target_dscr
    debt = float(np.sum(service / (1 + debt_rate) ** np.arange(1, len(c) + 1)))
    bal = debt
    rows = []
    for t, s in enumerate(service, start=1):
        interest = bal * debt_rate
        principal = s - interest
        bal -= principal
        rows.append({"year": t, "cfads": float(c[t - 1]), "debt_service": float(s), "interest": interest,
                     "principal": principal, "balance": max(bal, 0.0), "dscr": target_dscr})
    return {"debt_capacity": debt, "schedule": rows}


def project_finance_ratios(cfads: ArrayLike, debt_service: ArrayLike, debt_outstanding: float, discount_rate: float) -> dict[str, float]:
    """Minimum/average DSCR, LLCR and PLCR of a project."""
    c = as_array(cfads, "cfads")
    s = as_array(debt_service, "debt_service")
    ensure_same_length(c, s, names=["cfads", "debt_service"])
    dscr = c / np.where(s == 0, np.nan, s)
    disc = (1 + discount_rate) ** -np.arange(1, len(c) + 1)
    pv_cfads = float(np.sum(c * disc))
    return {"minimum_dscr": float(np.nanmin(dscr)), "average_dscr": float(np.nanmean(dscr)),
            "llcr": pv_cfads / debt_outstanding, "plcr": pv_cfads / debt_outstanding}


# =============================================================================
# SECTION 162. CORPORATE CREDIT RATING MODEL
# =============================================================================


RATING_SCALE: list[str] = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
                           "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]

_RATING_GRID: dict[str, list[tuple[float, int]]] = {
    # metric -> list of (threshold, notch) checked in order; higher_is_better implied by ordering.
    "debt_to_ebitda": [(1.0, 1), (1.5, 3), (2.0, 5), (3.0, 8), (4.0, 11), (5.0, 13), (6.0, 15), (1e9, 17)],
    "ebitda_interest_coverage": [(-1e9, 17), (1.5, 15), (2.5, 13), (4.0, 11), (6.0, 8), (9.0, 5), (13.0, 3), (20.0, 1)],
    "ffo_to_debt": [(-1e9, 17), (0.06, 15), (0.12, 13), (0.20, 11), (0.30, 8), (0.45, 5), (0.60, 3), (0.80, 1)],
    "ebitda_margin": [(-1e9, 15), (0.05, 13), (0.10, 11), (0.15, 9), (0.20, 7), (0.30, 5), (0.40, 3)],
}


def _notch_for(metric: str, value: float) -> int:
    grid = _RATING_GRID[metric]
    if metric == "debt_to_ebitda":
        for threshold, notch in grid:
            if value <= threshold:
                return notch
        return grid[-1][1]
    notch = grid[0][1]
    for threshold, n in grid:
        if value >= threshold:
            notch = n
    return notch


def credit_rating_model(metrics: Mapping[str, float], *, business_risk: str = "satisfactory",
                        size_revenue: Optional[float] = None) -> dict[str, Any]:
    """Indicative issuer rating from financial ratios and a business risk anchor."""
    notches = {}
    for m in _RATING_GRID:
        if m in metrics and metrics[m] is not None and math.isfinite(metrics[m]):
            notches[m] = _notch_for(m, metrics[m])
    require(bool(notches), "at least one rating metric is required", allowed=sorted(_RATING_GRID))
    weights = {"debt_to_ebitda": 0.35, "ebitda_interest_coverage": 0.25, "ffo_to_debt": 0.25, "ebitda_margin": 0.15}
    total_w = sum(weights[m] for m in notches)
    financial = sum(notches[m] * weights[m] for m in notches) / total_w
    adj = {"excellent": -2, "strong": -1, "satisfactory": 0, "fair": 1, "weak": 2, "vulnerable": 3}[business_risk]
    if size_revenue is not None:
        adj += -1 if size_revenue > 10e9 else 1 if size_revenue < 500e6 else 0
    idx = int(round(clamp(financial + adj, 0, len(RATING_SCALE) - 2)))
    rating = RATING_SCALE[idx]
    return {"rating": rating, "investment_grade": idx <= RATING_SCALE.index("BBB-"), "notch_index": idx,
            "metric_notches": {m: RATING_SCALE[n] for m, n in notches.items()}, "business_risk": business_risk}


# =============================================================================
# SECTION 163. EARNINGS ESTIMATES AND CONSENSUS
# =============================================================================


def earnings_surprise(actual: float, consensus: float, estimates: Optional[ArrayLike] = None) -> dict[str, float]:
    """Surprise in percent and in units of estimate dispersion."""
    pct = safe_divide(actual - consensus, abs(consensus))
    out = {"surprise": actual - consensus, "surprise_pct": pct}
    if estimates is not None:
        e = as_array(estimates, "estimates", min_length=2)
        sd = float(e.std(ddof=1))
        out["dispersion"] = sd
        out["surprise_zscore"] = safe_divide(actual - consensus, sd)
    return out


def standardized_unexpected_earnings(eps_history: ArrayLike, seasonal_lag: int = 4) -> float:
    """SUE: (EPS_t - EPS_{t-4}) / std of past seasonal differences."""
    e = as_array(eps_history, "eps_history", min_length=seasonal_lag + 5)
    diffs = e[seasonal_lag:] - e[:-seasonal_lag]
    sd = float(diffs[:-1].std(ddof=1))
    return safe_divide(float(diffs[-1]), sd)


def estimate_revision_momentum(estimate_history: ArrayLike, window: int = 3) -> dict[str, Any]:
    """Direction and breadth of consensus revisions over recent snapshots."""
    e = as_array(estimate_history, "estimate_history", min_length=window + 1)
    changes = np.diff(e[-(window + 1):])
    return {"net_revision_pct": float(e[-1] / e[-(window + 1)] - 1), "up_revisions": int((changes > 0).sum()),
            "down_revisions": int((changes < 0).sum()),
            "signal": "positive" if changes.sum() > 0 and (changes > 0).sum() >= window - 1 else
            "negative" if changes.sum() < 0 and (changes < 0).sum() >= window - 1 else "mixed"}


def beat_rate(actuals: ArrayLike, consensus: ArrayLike) -> dict[str, float]:
    a = as_array(actuals, "actuals")
    c = as_array(consensus, "consensus")
    ensure_same_length(a, c, names=["actuals", "consensus"])
    surprise = (a - c) / np.abs(np.where(c == 0, np.nan, c))
    return {"beat_rate": float((a > c).mean()), "average_surprise": float(np.nanmean(surprise)),
            "median_surprise": float(np.nanmedian(surprise))}


# =============================================================================
# SECTION 164. VALUATION HISTORY
# =============================================================================


def multiple_history_analysis(multiple_series: ArrayLike) -> dict[str, Any]:
    """Where today's multiple sits versus its own history, with a mean-reversion half-life."""
    m = as_array(multiple_series, "multiple_series", min_length=24)
    current = float(m[-1])
    z = float((current - m.mean()) / m.std(ddof=1)) if m.std() > 0 else 0.0
    try:
        hl = fit_ornstein_uhlenbeck(m, dt=1.0)["half_life_periods"]
    except ValidationError:
        hl = float("inf")
    return {"current": current, "mean": float(m.mean()), "median": float(np.median(m)),
            "percentile": float((m < current).mean() * 100), "zscore": z, "half_life_periods": hl,
            "assessment": "expensive vs history" if z > 1 else "cheap vs history" if z < -1 else "near historical average"}


def implied_return_from_multiple_reversion(current_multiple: float, target_multiple: float, earnings_growth: float,
                                           dividend_yield: float, years: int = 5) -> float:
    """Annual return if the multiple reverts to target over the horizon (growth + yield + re-rating)."""
    rerating = (target_multiple / current_multiple) ** (1 / years) - 1
    return (1 + earnings_growth) * (1 + rerating) - 1 + dividend_yield


# =============================================================================
# SECTION 165. PORTFOLIO HEALTH CHECK
# =============================================================================


def portfolio_health_check(portfolio: Portfolio, returns: pd.DataFrame, *, risk_profile: str = "balanced",
                           expense_ratios: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Composite 0-100 health score across diversification, risk fit, costs and cash drag."""
    target_vol = {"conservative": 0.06, "moderate": 0.09, "balanced": 0.11, "growth": 0.14, "aggressive": 0.18}[risk_profile]
    syms = [s for s in portfolio.symbols if s in returns.columns]
    require(bool(syms), "no return data for holdings")
    w = np.array([portfolio.get(s).market_value for s in syms]) / portfolio.total_value
    cov = np.atleast_2d(np.cov(returns[syms].dropna().to_numpy(), rowvar=False)) * TRADING_DAYS_PER_YEAR
    vol = portfolio_volatility(w, cov)
    hhi = herfindahl_index(w)
    cash_share = portfolio.cash / portfolio.total_value
    fees = sum(w_ * (expense_ratios or {}).get(s, 0.0) for s, w_ in zip(syms, w))
    scores = {
        "diversification": clamp(100 * (1 - (hhi - 0.05) / 0.45), 0, 100),
        "risk_fit": clamp(100 - abs(vol - target_vol) / target_vol * 100, 0, 100),
        "costs": clamp(100 - fees * 10_000 / 1.0, 0, 100),
        "cash_drag": clamp(100 - max(cash_share - 0.05, 0) * 400, 0, 100),
    }
    overall = 0.35 * scores["diversification"] + 0.35 * scores["risk_fit"] + 0.15 * scores["costs"] + 0.15 * scores["cash_drag"]
    tips = []
    if scores["diversification"] < 60:
        tips.append("Holdings are concentrated; consider broadening exposure.")
    if vol > target_vol * 1.25:
        tips.append(f"Volatility of {vol:.1%} is above the {risk_profile} target of {target_vol:.0%}.")
    elif vol < target_vol * 0.75:
        tips.append(f"Volatility of {vol:.1%} is below what a {risk_profile} profile can accept.")
    if fees > 0.0075:
        tips.append(f"Weighted expense ratio of {fees:.2%} is high; lower-cost funds may be available.")
    if cash_share > 0.1:
        tips.append(f"Cash is {cash_share:.0%} of the portfolio and may drag on returns.")
    return {"score": overall, "components": scores, "volatility": vol, "target_volatility": target_vol,
            "weighted_expense_ratio": fees, "tips": tips}


# =============================================================================
# SECTION 166. DEFINED BENEFIT PENSION PROJECTION
# =============================================================================


def db_pension_projection(salary: float, salary_growth: float, years_of_service: int, years_to_retirement: int,
                          accrual_rate: float = 0.015, discount_rate: float = 0.05, *, retirement_age: int = 65,
                          table: Optional[pd.DataFrame] = None, indexation: float = 0.0) -> dict[str, float]:
    """Projected final-salary benefit and its present value (projected unit credit)."""
    final_salary = salary * (1 + salary_growth) ** years_to_retirement
    total_service = years_of_service + years_to_retirement
    annual_benefit = final_salary * accrual_rate * total_service
    accrued_benefit = final_salary * accrual_rate * years_of_service
    lt = table if table is not None else life_table()
    eff = (1 + discount_rate) / (1 + indexation) - 1
    annuity = life_annuity_value(lt, retirement_age, eff, 1.0, due=True)
    pv_factor = (1 + discount_rate) ** -years_to_retirement
    survival_to_retirement = 1.0
    return {"projected_final_salary": final_salary, "projected_annual_benefit": annual_benefit,
            "accrued_annual_benefit": accrued_benefit, "annuity_factor": annuity,
            "projected_benefit_obligation": accrued_benefit * annuity * pv_factor * survival_to_retirement,
            "service_cost": final_salary * accrual_rate * annuity * pv_factor}


# =============================================================================
# SECTION 167. VENTURE PORTFOLIO SIMULATION
# =============================================================================


def venture_portfolio_simulation(n_companies: int, check_size: float, *, loss_rate: float = 0.5, alpha: float = 1.9,
                                 min_multiple: float = 1.0, simulations: int = 10_000, seed: Optional[int] = None) -> dict[str, float]:
    """Power-law outcomes: a share of companies return zero, survivors draw Pareto multiples."""
    rng = np.random.default_rng(seed)
    alive = rng.random((simulations, n_companies)) > loss_rate
    multiples = min_multiple * (1 - rng.random((simulations, n_companies))) ** (-1 / alpha)
    multiples = np.minimum(multiples, 500.0)
    fund_multiple = (alive * multiples).sum(axis=1) / n_companies
    return {"median_multiple": float(np.median(fund_multiple)), "mean_multiple": float(fund_multiple.mean()),
            "probability_lose_money": float((fund_multiple < 1).mean()),
            "probability_3x": float((fund_multiple >= 3).mean()), "p90_multiple": float(np.quantile(fund_multiple, 0.9)),
            "invested": n_companies * check_size}


# =============================================================================
# SECTION 168. NEXT BEST ANALYSIS
# =============================================================================


ANALYSIS_FOLLOW_UPS: dict[str, list[tuple[str, str]]] = {
    "ratios": [("dupont", "Decompose ROE with DuPont analysis"), ("earnings_quality", "Check earnings quality"),
               ("dcf", "Value the company with a DCF")],
    "dcf": [("sensitivity", "Run a WACC / terminal growth sensitivity grid"), ("comparables", "Cross-check with peer multiples"),
            ("reverse_dcf", "Find the growth the market price implies")],
    "optimization": [("frontier", "Plot the efficient frontier"), ("var", "Measure VaR of the optimised portfolio"),
                     ("backtest", "Backtest the allocation with rebalancing")],
    "var": [("stress_test", "Run historical stress scenarios"), ("var_backtest", "Backtest the VaR model"),
            ("component_var", "Decompose VaR by position")],
    "backtest": [("walk_forward", "Validate with walk-forward optimisation"), ("pbo", "Estimate the probability of overfitting"),
                 ("performance", "Generate a full performance report")],
    "technical": [("support_resistance", "Find support and resistance levels"), ("backtest", "Backtest a trend strategy"),
                  ("regime", "Detect the market regime")],
    "research_report": [("compare", "Compare against peers"), ("alerts", "Set price and RSI alerts")],
}


def suggest_next_analyses(last_kind: str, context: Optional[Mapping[str, Any]] = None) -> list[dict[str, str]]:
    """Contextual follow-up suggestions after an analysis completes."""
    out = [{"kind": k, "label": label} for k, label in ANALYSIS_FOLLOW_UPS.get(last_kind, [])]
    ctx = context or {}
    if ctx.get("terminal_value_share", 0) > 0.75:
        out.insert(0, {"kind": "sensitivity", "label": "Terminal value dominates; stress test the terminal assumptions"})
    if ctx.get("limit_breaches"):
        out.insert(0, {"kind": "rebalance", "label": "Generate rebalancing orders to clear limit breaches"})
    if ctx.get("sharpe_ratio") is not None and ctx["sharpe_ratio"] < 0:
        out.append({"kind": "attribution", "label": "Attribute the negative risk-adjusted return"})
    seen, unique = set(), []
    for item in out:
        if item["kind"] not in seen:
            seen.add(item["kind"])
            unique.append(item)
    return unique[:5]


# =============================================================================
# SECTION 169. POSITION SIZING
# =============================================================================


def fixed_fractional_size(account_equity: float, risk_per_trade: float, entry_price: float, stop_price: float,
                          *, lot_size: float = 1.0, max_position_pct: float = 0.25) -> dict[str, float]:
    """Shares to buy so that hitting the stop loses ``risk_per_trade`` of equity."""
    ensure_positive(account_equity, "account_equity")
    ensure_in_range(risk_per_trade, 0.0001, 0.2, "risk_per_trade")
    risk_per_share = abs(entry_price - stop_price)
    require(risk_per_share > 0, "stop must differ from entry")
    shares = account_equity * risk_per_trade / risk_per_share
    max_shares = account_equity * max_position_pct / entry_price
    shares = math.floor(min(shares, max_shares) / lot_size) * lot_size
    return {"shares": shares, "position_value": shares * entry_price, "risk_amount": shares * risk_per_share,
            "position_pct": shares * entry_price / account_equity, "capped": shares >= math.floor(max_shares / lot_size) * lot_size}


def atr_stop_size(account_equity: float, risk_per_trade: float, entry_price: float, atr_value: float,
                  atr_multiple: float = 2.0, side: str = "long") -> dict[str, float]:
    """Volatility-based stop at entry -/+ k * ATR with matching position size."""
    stop = entry_price - atr_multiple * atr_value if side == "long" else entry_price + atr_multiple * atr_value
    sized = fixed_fractional_size(account_equity, risk_per_trade, entry_price, stop)
    sized["stop_price"] = stop
    return sized


def volatility_parity_sizes(capital: float, prices: Mapping[str, float], volatilities: Mapping[str, float],
                            target_risk_per_position: float = 0.01) -> dict[str, float]:
    """Units per instrument such that each contributes equal daily volatility."""
    out = {}
    for sym, price in prices.items():
        vol = volatilities[sym]
        ensure_positive(vol, f"volatility of {sym}")
        dollar_vol_per_unit = price * vol / math.sqrt(TRADING_DAYS_PER_YEAR)
        out[sym] = capital * target_risk_per_position / dollar_vol_per_unit
    return out


def kelly_fraction(win_probability: float, win_loss_ratio: float, fraction: float = 1.0) -> float:
    """Kelly bet size f* = p - (1 - p) / b (optionally fractional)."""
    ensure_probability(win_probability, "win_probability")
    ensure_positive(win_loss_ratio, "win_loss_ratio")
    return max(0.0, (win_probability - (1 - win_probability) / win_loss_ratio) * fraction)


# =============================================================================
# SECTION 170. TRADE JOURNAL ANALYTICS
# =============================================================================


@dataclass
class JournalTrade(ResultBase):
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    stop_price: Optional[float] = None
    max_favorable: Optional[float] = None
    max_adverse: Optional[float] = None
    setup: str = "unspecified"

    @property
    def pnl(self) -> float:
        sign = 1 if self.side == "long" else -1
        return sign * (self.exit_price - self.entry_price) * self.quantity

    @property
    def r_multiple(self) -> Optional[float]:
        if self.stop_price is None or self.stop_price == self.entry_price:
            return None
        risk = abs(self.entry_price - self.stop_price) * self.quantity
        return self.pnl / risk


def journal_statistics(trades: Sequence[JournalTrade]) -> dict[str, Any]:
    """Expectancy, R-multiple distribution, MAE/MFE efficiency and per-setup breakdown."""
    require(len(trades) >= 1, "journal has no trades")
    pnls = np.array([t.pnl for t in trades])
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]
    win_rate = float((pnls > 0).mean())
    avg_win = float(wins.mean()) if wins.size else 0.0
    avg_loss = float(losses.mean()) if losses.size else 0.0
    rs = [t.r_multiple for t in trades if t.r_multiple is not None]
    efficiency = []
    for t in trades:
        if t.max_favorable is not None and t.max_favorable != t.entry_price:
            sign = 1 if t.side == "long" else -1
            captured = sign * (t.exit_price - t.entry_price)
            available = sign * (t.max_favorable - t.entry_price)
            if available > 0:
                efficiency.append(captured / available)
    by_setup: dict[str, list[float]] = defaultdict(list)
    for t in trades:
        by_setup[t.setup].append(t.pnl)
    streak = longest = 0
    for p in pnls:
        streak = streak + 1 if p < 0 else 0
        longest = max(longest, streak)
    return {"trades": len(trades), "net_pnl": float(pnls.sum()), "win_rate": win_rate, "average_win": avg_win,
            "average_loss": avg_loss, "payoff_ratio": safe_divide(avg_win, abs(avg_loss), float("inf")),
            "expectancy": win_rate * avg_win + (1 - win_rate) * avg_loss,
            "average_r": float(np.mean(rs)) if rs else None, "sqn": float(np.mean(rs) / np.std(rs, ddof=1) * math.sqrt(len(rs))) if len(rs) > 2 else None,
            "exit_efficiency": float(np.mean(efficiency)) if efficiency else None,
            "longest_losing_streak": longest,
            "by_setup": {k: {"trades": len(v), "net_pnl": float(sum(v)), "win_rate": float(np.mean(np.array(v) > 0))}
                         for k, v in by_setup.items()}}


# =============================================================================
# SECTION 171. STRESS SCENARIO DISCOVERY
# =============================================================================


def worst_historical_windows(returns: pd.Series, window: int = 21, top_n: int = 5, min_gap: Optional[int] = None) -> list[dict[str, Any]]:
    """Non-overlapping worst rolling-window returns (candidate historical stress scenarios)."""
    require(len(returns) > window, "series is shorter than the window")
    gap = min_gap or window
    roll = (1 + returns).rolling(window).apply(np.prod, raw=True) - 1
    roll = roll.dropna().sort_values()
    picked: list[Any] = []
    out = []
    positions = {d: i for i, d in enumerate(returns.index)}
    for date, value in roll.items():
        pos = positions[date]
        if all(abs(pos - positions[p]) >= gap for p in picked):
            picked.append(date)
            out.append({"end": str(date.date()) if hasattr(date, "date") else str(date),
                        "start": str(returns.index[pos - window + 1].date()) if hasattr(returns.index[0], "date") else str(returns.index[pos - window + 1]),
                        "return": float(value)})
        if len(out) >= top_n:
            break
    return out


def scenarios_from_history(asset_returns: pd.DataFrame, anchor: str, window: int = 21, top_n: int = 3) -> list[StressScenario]:
    """Build stress scenarios from the anchor asset's worst windows, recording every asset's move."""
    require(anchor in asset_returns.columns, f"anchor '{anchor}' not in returns")
    windows = worst_historical_windows(asset_returns[anchor], window, top_n)
    out = []
    for w in windows:
        sl = asset_returns.loc[w["start"]:w["end"]]
        moves = ((1 + sl).prod() - 1).to_dict()
        out.append(StressScenario(f"{anchor} drawdown ending {w['end']}", {k: float(v) for k, v in moves.items()},
                                  f"Replay of the {window}-day window {w['start']} to {w['end']}.", True))
    return out


# =============================================================================
# SECTION 172. TICK AGGREGATION
# =============================================================================


def ticks_to_bars(timestamps: Sequence[Any], prices: ArrayLike, sizes: ArrayLike, interval: str = "1min") -> pd.DataFrame:
    """Aggregate trade ticks into OHLCV bars with VWAP and trade counts."""
    p = as_array(prices, "prices")
    s = as_array(sizes, "sizes")
    ensure_same_length(p, s, names=["prices", "sizes"])
    frame = pd.DataFrame({"price": p, "size": s, "pv": p * s}, index=pd.to_datetime(list(timestamps)))
    grouped = frame.resample(interval)
    bars = grouped["price"].ohlc()
    bars["volume"] = grouped["size"].sum()
    bars["vwap"] = grouped["pv"].sum() / bars["volume"].replace(0, np.nan)
    bars["trades"] = grouped["price"].count()
    return bars.dropna(subset=["open"])


def volume_bars(prices: ArrayLike, sizes: ArrayLike, bar_volume: float) -> pd.DataFrame:
    """Bars that close every ``bar_volume`` units traded (information-driven sampling)."""
    p = as_array(prices, "prices")
    s = as_array(sizes, "sizes")
    rows, cur = [], None
    acc = 0.0
    for price, size in zip(p, s):
        if cur is None:
            cur = {"open": price, "high": price, "low": price, "close": price, "volume": 0.0}
        cur["high"] = max(cur["high"], price)
        cur["low"] = min(cur["low"], price)
        cur["close"] = price
        cur["volume"] += size
        acc += size
        if acc >= bar_volume:
            rows.append(cur)
            cur, acc = None, 0.0
    return pd.DataFrame(rows)
