"""Exotic options, accounting schedules, DeFi, state-space models, treasury, manager selection and numerics.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import datetime as _dt
import math
from collections import defaultdict
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sstats

from .credit_rates import (
    DiscountCurve,
)
from .foundations import (
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    ValidationError,
    add_months,
    as_array,
    as_matrix,
    clamp,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_same_length,
    nearest_psd,
    parse_date,
    periods_per_year,
    pv_annuity,
    require,
    safe_divide,
)
from .portfolio import (
    capture_ratios,
    information_ratio,
    jensens_alpha,
)
from .risk import (
    RiskReport,
    max_drawdown,
)
from .simulation import (
    simulate_gbm,
    vasicek_zero_coupon_price,
)
from .valuation import (
    OptionType,
    _d1_d2,
    black_scholes_price,
    bond_ytm,
)

# =============================================================================
# SECTION 118. EXOTIC OPTIONS
# =============================================================================


def digital_option_price(spot: float, strike: float, t: float, rate: float, vol: float,
                         option_type: Union[OptionType, str] = OptionType.CALL, payout: float = 1.0,
                         dividend: float = 0.0) -> float:
    """Cash-or-nothing digital option (closed form)."""
    _, d2 = _d1_d2(spot, strike, t, rate, vol, dividend)
    kind = OptionType(option_type)
    prob = sstats.norm.cdf(d2) if kind is OptionType.CALL else sstats.norm.cdf(-d2)
    return float(payout * math.exp(-rate * t) * prob)


def barrier_option_price(spot: float, strike: float, barrier: float, t: float, rate: float, vol: float, *,
                         kind: str = "down-and-out", option_type: Union[OptionType, str] = OptionType.CALL,
                         dividend: float = 0.0, rebate: float = 0.0) -> float:
    """Continuously monitored single-barrier options (Reiner-Rubinstein formulas, zero rebate by default)."""
    ensure_positive(barrier, "barrier")
    require(kind in {"down-and-out", "down-and-in", "up-and-out", "up-and-in"}, "unknown barrier type")
    cp = OptionType(option_type)
    phi = 1 if cp is OptionType.CALL else -1
    eta = 1 if kind.startswith("down") else -1
    if (eta == 1 and spot <= barrier) or (eta == -1 and spot >= barrier):
        knocked_in = kind.endswith("in")
        vanilla = black_scholes_price(spot, strike, t, rate, vol, cp, dividend)
        return vanilla if knocked_in else rebate * math.exp(-rate * t)
    s, k, h, r, q, v = spot, strike, barrier, rate, dividend, vol
    mu = (r - q - 0.5 * v**2) / v**2
    sqt = v * math.sqrt(t)
    x1 = math.log(s / k) / sqt + (1 + mu) * sqt
    x2 = math.log(s / h) / sqt + (1 + mu) * sqt
    y1 = math.log(h**2 / (s * k)) / sqt + (1 + mu) * sqt
    y2 = math.log(h / s) / sqt + (1 + mu) * sqt
    N = sstats.norm.cdf
    A = phi * s * math.exp(-q * t) * N(phi * x1) - phi * k * math.exp(-r * t) * N(phi * x1 - phi * sqt)
    B = phi * s * math.exp(-q * t) * N(phi * x2) - phi * k * math.exp(-r * t) * N(phi * x2 - phi * sqt)
    C = (phi * s * math.exp(-q * t) * (h / s) ** (2 * (mu + 1)) * N(eta * y1)
         - phi * k * math.exp(-r * t) * (h / s) ** (2 * mu) * N(eta * y1 - eta * sqt))
    D = (phi * s * math.exp(-q * t) * (h / s) ** (2 * (mu + 1)) * N(eta * y2)
         - phi * k * math.exp(-r * t) * (h / s) ** (2 * mu) * N(eta * y2 - eta * sqt))
    vanilla = black_scholes_price(spot, strike, t, rate, vol, cp, dividend)
    if cp is OptionType.CALL:
        if kind == "down-and-in":
            price = C if k >= h else A - B + D
        elif kind == "up-and-in":
            price = A if k >= h else B - C + D
        elif kind == "down-and-out":
            price = A - C if k >= h else B - D
        else:
            price = 0.0 if k >= h else A - B + C - D
    else:
        if kind == "down-and-in":
            price = B - C + D if k >= h else A
        elif kind == "up-and-in":
            price = A - B + D if k >= h else C
        elif kind == "down-and-out":
            price = A - B + C - D if k >= h else 0.0
        else:
            price = B - D if k >= h else A - C
    return float(max(min(price, vanilla), 0.0))


def barrier_option_mc(spot: float, strike: float, barrier: float, t: float, rate: float, vol: float, *,
                      kind: str = "down-and-out", option_type: Union[OptionType, str] = OptionType.CALL,
                      steps: int = 252, paths: int = 50_000, seed: Optional[int] = None) -> dict[str, float]:
    """Monte Carlo barrier option with Brownian-bridge crossing correction."""
    cp = OptionType(option_type)
    rng = np.random.default_rng(seed)
    dt = t / steps
    s = np.full(paths, float(spot))
    hit = np.zeros(paths, dtype=bool)
    down = kind.startswith("down")
    for _ in range(steps):
        s_next = s * np.exp((rate - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * rng.standard_normal(paths))
        if down:
            crossed = (s_next <= barrier) | (np.exp(-2 * np.log(np.maximum(s, barrier) / barrier) *
                                                    np.log(np.maximum(s_next, barrier) / barrier) / (vol**2 * dt)) > rng.random(paths))
        else:
            crossed = (s_next >= barrier) | (np.exp(-2 * np.log(barrier / np.minimum(s, barrier)) *
                                                    np.log(barrier / np.minimum(s_next, barrier)) / (vol**2 * dt)) > rng.random(paths))
        hit |= crossed
        s = s_next
    payoff = np.maximum(s - strike, 0) if cp is OptionType.CALL else np.maximum(strike - s, 0)
    payoff = payoff * (~hit if kind.endswith("out") else hit)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths)),
            "knock_probability": float(hit.mean())}


def lookback_option_mc(spot: float, t: float, rate: float, vol: float, *, floating: bool = True,
                       option_type: Union[OptionType, str] = OptionType.CALL, strike: Optional[float] = None,
                       steps: int = 252, paths: int = 30_000, seed: Optional[int] = None) -> dict[str, float]:
    """Lookback option by simulation (floating or fixed strike)."""
    cp = OptionType(option_type)
    p = simulate_gbm(spot, rate, vol, t, steps, paths, seed=seed)
    if floating:
        payoff = p[:, -1] - p.min(axis=1) if cp is OptionType.CALL else p.max(axis=1) - p[:, -1]
    else:
        require(strike is not None, "fixed-strike lookbacks need a strike")
        payoff = np.maximum(p.max(axis=1) - strike, 0) if cp is OptionType.CALL else np.maximum(strike - p.min(axis=1), 0)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths))}


def basket_option_mc(spots: ArrayLike, weights: ArrayLike, strike: float, t: float, rate: float, cov: Any, *,
                     option_type: Union[OptionType, str] = OptionType.CALL, paths: int = 50_000,
                     seed: Optional[int] = None) -> dict[str, float]:
    """European option on a weighted basket of correlated assets."""
    s0 = as_array(spots, "spots")
    w = as_array(weights, "weights")
    c = nearest_psd(as_matrix(cov, "cov", square=True))
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(c + 1e-14 * np.eye(len(s0)))
    z = rng.standard_normal((paths, len(s0))) @ chol.T
    st = s0 * np.exp((rate - 0.5 * np.diag(c)) * t + math.sqrt(t) * z)
    basket = st @ w
    payoff = np.maximum(basket - strike, 0) if OptionType(option_type) is OptionType.CALL else np.maximum(strike - basket, 0)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths))}


# =============================================================================
# SECTION 119. ACCOUNTING SCHEDULES
# =============================================================================


def depreciation_schedule(cost: float, salvage: float, life_years: int, method: str = "straight_line",
                          *, units: Optional[Sequence[float]] = None, total_units: Optional[float] = None) -> list[dict[str, float]]:
    """Straight-line, double-declining (switching to SL), sum-of-years-digits or units-of-production."""
    ensure_positive(cost, "cost")
    ensure_int(life_years, "life_years", minimum=1)
    require(0 <= salvage < cost, "salvage must be below cost")
    base = cost - salvage
    rows = []
    book = cost
    syd = life_years * (life_years + 1) / 2
    for year in range(1, life_years + 1):
        if method == "straight_line":
            dep = base / life_years
        elif method == "double_declining":
            ddb = book * 2 / life_years
            sl = (book - salvage) / (life_years - year + 1)
            dep = max(ddb, sl)
            dep = min(dep, book - salvage)
        elif method == "sum_of_years":
            dep = base * (life_years - year + 1) / syd
        elif method == "units_of_production":
            require(units is not None and total_units, "units and total_units are required")
            dep = base * units[year - 1] / total_units
        else:
            raise ValidationError(f"unknown depreciation method '{method}'")
        book -= dep
        rows.append({"year": year, "depreciation": dep, "accumulated": cost - book, "book_value": book})
    return rows


def inventory_costing(purchases: Sequence[tuple[float, float]], units_sold: float, method: str = "fifo") -> dict[str, float]:
    """Cost of goods sold and ending inventory under FIFO, LIFO or weighted average.

    ``purchases`` are (units, unit_cost) in chronological order.
    """
    total_units = sum(u for u, _ in purchases)
    require(0 <= units_sold <= total_units, "cannot sell more units than purchased")
    total_cost = sum(u * c for u, c in purchases)
    if method == "weighted_average":
        avg = total_cost / total_units
        cogs = units_sold * avg
    elif method in {"fifo", "lifo"}:
        layers = list(purchases) if method == "fifo" else list(reversed(purchases))
        remaining, cogs = units_sold, 0.0
        for u, c in layers:
            take = min(u, remaining)
            cogs += take * c
            remaining -= take
            if remaining <= 0:
                break
    else:
        raise ValidationError(f"unknown inventory method '{method}'")
    return {"cogs": cogs, "ending_inventory": total_cost - cogs, "units_remaining": total_units - units_sold,
            "average_unit_cost_sold": cogs / units_sold if units_sold else 0.0}


def lease_liability_schedule(payment: float, rate: float, years: int, *, in_advance: bool = False) -> dict[str, Any]:
    """IFRS 16 / ASC 842 style lease liability and right-of-use asset amortisation."""
    pv = pv_annuity(payment, rate, years, due=in_advance)
    liability = pv
    rou = pv
    rows = []
    for year in range(1, years + 1):
        if in_advance:
            liability -= payment
            interest = liability * rate
            liability += interest
        else:
            interest = liability * rate
            liability = liability + interest - payment
        amort = pv / years
        rou -= amort
        rows.append({"year": year, "interest": interest, "payment": payment, "closing_liability": max(liability, 0.0),
                     "rou_amortization": amort, "rou_asset": max(rou, 0.0), "total_expense": interest + amort})
    return {"initial_liability": pv, "schedule": rows}


def revenue_recognition_schedule(contract_value: float, start: Union[str, _dt.date], months: int,
                                 milestones: Optional[Sequence[tuple[int, float]]] = None) -> list[dict[str, Any]]:
    """Ratable (straight-line) or milestone-based revenue recognition with deferred revenue balance."""
    ensure_int(months, "months", minimum=1)
    d0 = parse_date(start)
    recognized = 0.0
    rows = []
    for m in range(months):
        if milestones:
            amount = sum(contract_value * share for month, share in milestones if month == m + 1)
        else:
            amount = contract_value / months
        recognized += amount
        rows.append({"month": add_months(d0, m).isoformat(), "revenue": amount, "cumulative": recognized,
                     "deferred_revenue": contract_value - recognized})
    return rows


def effective_interest_amortization(face: float, coupon_rate: float, price: float, years: int,
                                    frequency: int = 1) -> list[dict[str, float]]:
    """Amortised cost schedule of a bond bought at a premium or discount."""
    y = bond_ytm(price, face, coupon_rate, years, frequency) / frequency
    carrying = price
    rows = []
    for period in range(1, years * frequency + 1):
        interest_income = carrying * y
        coupon = face * coupon_rate / frequency
        carrying += interest_income - coupon
        rows.append({"period": period, "interest_income": interest_income, "coupon": coupon,
                     "amortization": interest_income - coupon, "carrying_value": carrying})
    return rows


# =============================================================================
# SECTION 120. DECENTRALISED FINANCE ANALYTICS
# =============================================================================


def impermanent_loss(price_ratio_change: float) -> float:
    """Impermanent loss of a 50/50 constant-product LP position versus holding (negative = loss)."""
    ensure_positive(price_ratio_change, "price_ratio_change")
    r = price_ratio_change
    return 2 * math.sqrt(r) / (1 + r) - 1


def constant_product_swap(reserve_in: float, reserve_out: float, amount_in: float, fee: float = 0.003) -> dict[str, float]:
    """Output amount and price impact for an x*y=k automated market maker."""
    ensure_positive(reserve_in, "reserve_in")
    ensure_positive(reserve_out, "reserve_out")
    ensure_positive(amount_in, "amount_in")
    effective_in = amount_in * (1 - fee)
    out = reserve_out * effective_in / (reserve_in + effective_in)
    spot = reserve_out / reserve_in
    exec_price = out / amount_in
    return {"amount_out": out, "spot_price": spot, "execution_price": exec_price,
            "price_impact": 1 - exec_price / spot, "fee_paid": amount_in * fee}


def lp_position_value(initial_value: float, price_ratio_change: float, fee_apr: float, days: float) -> dict[str, float]:
    """LP value including fee income versus simply holding the two assets."""
    hold = initial_value * (1 + price_ratio_change) / 2
    il = impermanent_loss(price_ratio_change)
    lp_no_fees = hold * (1 + il)
    fees = lp_no_fees * fee_apr * days / 365
    return {"hold_value": hold, "lp_value": lp_no_fees + fees, "impermanent_loss": il, "fee_income": fees,
            "net_vs_hold": (lp_no_fees + fees) / hold - 1}


def staking_yield(nominal_apr: float, compounding_per_year: int = 365, inflation_rate: float = 0.0,
                  commission: float = 0.0) -> dict[str, float]:
    """Effective staking APY net of validator commission and token inflation dilution."""
    net_apr = nominal_apr * (1 - commission)
    apy = (1 + net_apr / compounding_per_year) ** compounding_per_year - 1
    return {"apy": apy, "real_yield": (1 + apy) / (1 + inflation_rate) - 1}


def liquidation_price(collateral_amount: float, debt_value: float, liquidation_threshold: float) -> float:
    """Collateral price at which a lending position becomes liquidatable."""
    ensure_positive(collateral_amount, "collateral_amount")
    ensure_in_range(liquidation_threshold, 0.01, 1.0, "liquidation_threshold")
    return debt_value / (collateral_amount * liquidation_threshold)


def health_factor(collateral_value: float, debt_value: float, liquidation_threshold: float) -> dict[str, Any]:
    hf = safe_divide(collateral_value * liquidation_threshold, debt_value, float("inf"))
    return {"health_factor": hf, "status": "liquidatable" if hf < 1 else "at risk" if hf < 1.2 else "healthy"}


# =============================================================================
# SECTION 121. STATE-SPACE MODELS AND BAYESIAN ESTIMATION
# =============================================================================


def local_level_kalman(values: ArrayLike, *, q: Optional[float] = None, r: Optional[float] = None) -> dict[str, Any]:
    """Local level model y_t = mu_t + e_t, mu_t = mu_{t-1} + w_t with MLE noise variances when not given."""
    y = as_array(values, "values", min_length=10)

    def filt(qv: float, rv: float) -> tuple[np.ndarray, np.ndarray, float]:
        n = len(y)
        mu = np.empty(n)
        p = np.empty(n)
        m, pv = y[0], rv * 10
        ll = 0.0
        for t in range(n):
            pv = pv + qv
            f = pv + rv
            e = y[t] - m
            ll += -0.5 * (math.log(2 * math.pi * f) + e**2 / f)
            k = pv / f
            m = m + k * e
            pv = (1 - k) * pv
            mu[t], p[t] = m, pv
        return mu, p, ll

    if q is None or r is None:
        var = float(np.var(np.diff(y)))
        res = sopt.minimize(lambda x: -filt(math.exp(x[0]), math.exp(x[1]))[2], [math.log(var / 2 + 1e-12)] * 2,
                            method="Nelder-Mead")
        q, r = math.exp(res.x[0]), math.exp(res.x[1])
    mu, p, ll = filt(q, r)
    return {"level": mu.tolist(), "variance": p.tolist(), "q": q, "r": r, "signal_to_noise": q / r,
            "log_likelihood": ll, "forecast": float(mu[-1]), "forecast_std": float(math.sqrt(p[-1] + q + r))}


def bayesian_mean_return(returns: ArrayLike, prior_mean: float = 0.0, prior_std: float = 0.01,
                         periods: Union[int, str] = "daily") -> dict[str, float]:
    """Normal-normal conjugate update of the mean return (known variance = sample variance)."""
    r = as_array(returns, "returns", min_length=5)
    n = len(r)
    s2 = float(r.var(ddof=1))
    prior_prec = 1 / prior_std**2
    data_prec = n / s2
    post_var = 1 / (prior_prec + data_prec)
    post_mean = post_var * (prior_prec * prior_mean + data_prec * float(r.mean()))
    k = periods_per_year(periods)
    return {"posterior_mean": post_mean, "posterior_std": math.sqrt(post_var),
            "annualized_posterior_mean": post_mean * k, "shrinkage_to_prior": prior_prec / (prior_prec + data_prec),
            "probability_positive": float(sstats.norm.sf(0, post_mean, math.sqrt(post_var)))}


def bayesian_sharpe_probability(returns: ArrayLike, threshold_annual: float = 0.0, periods: Union[int, str] = "daily",
                                draws: int = 20_000, seed: Optional[int] = None) -> dict[str, float]:
    """Posterior probability that the annualised Sharpe ratio exceeds a threshold (Jeffreys prior)."""
    r = as_array(returns, "returns", min_length=10)
    n = len(r)
    rng = np.random.default_rng(seed)
    s2 = float(r.var(ddof=1))
    sigma2 = (n - 1) * s2 / rng.chisquare(n - 1, draws)
    mu = rng.normal(float(r.mean()), np.sqrt(sigma2 / n))
    k = periods_per_year(periods)
    sr = mu / np.sqrt(sigma2) * math.sqrt(k)
    return {"posterior_median_sharpe": float(np.median(sr)), "probability_above_threshold": float((sr > threshold_annual).mean()),
            "credible_interval_95": [float(np.quantile(sr, 0.025)), float(np.quantile(sr, 0.975))]}


def beta_binomial_hit_rate(wins: int, trials: int, prior_alpha: float = 1.0, prior_beta: float = 1.0) -> dict[str, float]:
    """Posterior of a strategy's hit rate under a Beta prior."""
    ensure_int(wins, "wins", minimum=0)
    ensure_int(trials, "trials", minimum=wins)
    a, b = prior_alpha + wins, prior_beta + trials - wins
    return {"posterior_mean": a / (a + b), "ci_low": float(sstats.beta.ppf(0.025, a, b)),
            "ci_high": float(sstats.beta.ppf(0.975, a, b)), "probability_above_half": float(sstats.beta.sf(0.5, a, b))}


# =============================================================================
# SECTION 122. TREASURY AND CASH MANAGEMENT
# =============================================================================


def direct_cash_forecast(opening_cash: float, receipts: Mapping[str, Sequence[float]], disbursements: Mapping[str, Sequence[float]],
                         *, minimum_balance: float = 0.0, credit_line: float = 0.0) -> dict[str, Any]:
    """Period-by-period cash forecast from categorised receipts and payments with credit line usage."""
    periods = max([len(v) for v in list(receipts.values()) + list(disbursements.values())] or [0])
    require(periods > 0, "no cash flows supplied")
    cash = opening_cash
    drawn = 0.0
    rows = []
    for t in range(periods):
        inflow = sum(v[t] for v in receipts.values() if t < len(v))
        outflow = sum(v[t] for v in disbursements.values() if t < len(v))
        cash += inflow - outflow
        draw = 0.0
        if cash < minimum_balance:
            draw = min(minimum_balance - cash, credit_line - drawn)
            drawn += draw
            cash += draw
        elif drawn > 0 and cash > minimum_balance:
            repay = min(drawn, cash - minimum_balance)
            drawn -= repay
            cash -= repay
            draw = -repay
        rows.append({"period": t + 1, "inflows": inflow, "outflows": outflow, "net": inflow - outflow,
                     "credit_draw": draw, "credit_balance": drawn, "closing_cash": cash,
                     "shortfall": max(minimum_balance - cash, 0.0)})
    return {"periods": rows, "peak_credit_usage": max(r["credit_balance"] for r in rows),
            "funding_gap": max(r["shortfall"] for r in rows), "ending_cash": cash}


def multilateral_netting(payables: Sequence[tuple[str, str, float]]) -> dict[str, Any]:
    """Net intercompany payables (payer, payee, amount) into minimal settlement flows."""
    net: dict[str, float] = defaultdict(float)
    gross = 0.0
    for payer, payee, amt in payables:
        require(amt >= 0, "amounts must be non-negative")
        net[payer] -= amt
        net[payee] += amt
        gross += amt
    debtors = sorted([(e, -v) for e, v in net.items() if v < -1e-9], key=lambda x: -x[1])
    creditors = sorted([(e, v) for e, v in net.items() if v > 1e-9], key=lambda x: -x[1])
    settlements = []
    i = j = 0
    debtors = [list(d) for d in debtors]
    creditors = [list(c) for c in creditors]
    while i < len(debtors) and j < len(creditors):
        amt = min(debtors[i][1], creditors[j][1])
        settlements.append({"from": debtors[i][0], "to": creditors[j][0], "amount": amt})
        debtors[i][1] -= amt
        creditors[j][1] -= amt
        if debtors[i][1] <= 1e-9:
            i += 1
        if creditors[j][1] <= 1e-9:
            j += 1
    settled = sum(s["amount"] for s in settlements)
    return {"net_positions": dict(net), "settlements": settlements, "gross_flows": gross, "net_flows": settled,
            "reduction": 1 - safe_divide(settled, gross, 1.0)}


def short_term_investment_ladder(cash: float, needs: Mapping[int, float], yields: Mapping[int, float]) -> dict[str, Any]:
    """Allocate surplus cash to maturities (days) that match known outflows, rest to the longest tenor."""
    tenors = sorted(yields)
    remaining = cash
    allocations = []
    for day in sorted(needs):
        tenor = max([t for t in tenors if t <= day] or [tenors[0]])
        amt = min(needs[day], remaining)
        if amt <= 0:
            continue
        allocations.append({"tenor_days": tenor, "amount": amt, "yield": yields[tenor], "for_need_on_day": day})
        remaining -= amt
    if remaining > 0:
        allocations.append({"tenor_days": tenors[-1], "amount": remaining, "yield": yields[tenors[-1]], "for_need_on_day": None})
    income = sum(a["amount"] * a["yield"] * a["tenor_days"] / 360 for a in allocations)
    return {"allocations": allocations, "expected_interest": income,
            "weighted_yield": safe_divide(sum(a["amount"] * a["yield"] for a in allocations), cash, 0.0)}


def cash_conversion_metrics(dso: float, dio: float, dpo: float, daily_revenue: float) -> dict[str, float]:
    ccc = dso + dio - dpo
    return {"cash_conversion_cycle": ccc, "working_capital_tied_up": ccc * daily_revenue}


# =============================================================================
# SECTION 123. MANAGER SELECTION AND PERFORMANCE PERSISTENCE
# =============================================================================


def persistence_contingency(period1_returns: Mapping[str, float], period2_returns: Mapping[str, float]) -> dict[str, Any]:
    """Winner/loser contingency table and cross-product ratio test of performance persistence."""
    common = sorted(set(period1_returns) & set(period2_returns))
    require(len(common) >= 8, "need at least eight managers in both periods")
    m1 = np.median([period1_returns[k] for k in common])
    m2 = np.median([period2_returns[k] for k in common])
    ww = wl = lw = ll = 0
    for k in common:
        w1, w2 = period1_returns[k] > m1, period2_returns[k] > m2
        ww += w1 and w2
        wl += w1 and not w2
        lw += (not w1) and w2
        ll += (not w1) and (not w2)
    cpr = safe_divide(ww * ll, wl * lw, float("inf"))
    se = math.sqrt(sum(1 / max(x, 0.5) for x in (ww, wl, lw, ll)))
    z = math.log(cpr) / se if math.isfinite(cpr) and cpr > 0 else float("nan")
    return {"table": {"WW": ww, "WL": wl, "LW": lw, "LL": ll}, "cross_product_ratio": cpr, "z_score": z,
            "persistent": bool(math.isfinite(z) and z > 1.96), "p_value": float(2 * sstats.norm.sf(abs(z))) if math.isfinite(z) else float("nan")}


def style_drift(rolling_exposures: pd.DataFrame, threshold: float = 0.3) -> dict[str, Any]:
    """Detect drift in factor/style exposures across rolling windows."""
    require(len(rolling_exposures) >= 2, "need at least two exposure snapshots")
    first, last = rolling_exposures.iloc[0], rolling_exposures.iloc[-1]
    change = (last - first)
    vol = rolling_exposures.std()
    drifting = [c for c in rolling_exposures.columns if abs(change[c]) > threshold]
    return {"change": change.to_dict(), "exposure_volatility": vol.to_dict(), "drifting_factors": drifting,
            "drift_score": float(np.sqrt((change**2).sum()))}


def manager_scorecard(returns: ArrayLike, benchmark_returns: ArrayLike, *, fees: float = 0.0,
                      periods: Union[int, str] = "monthly") -> dict[str, Any]:
    """Quantitative manager due diligence score (0-100)."""
    r = as_array(returns, "returns", min_length=24)
    b = as_array(benchmark_returns, "benchmark_returns", min_length=24)
    ensure_same_length(r, b, names=["returns", "benchmark"])
    k = periods_per_year(periods)
    net = r - fees / k
    ir = information_ratio(net, b, k)
    cap = capture_ratios(net, b)
    alpha = jensens_alpha(net, b, 0.0, k)
    dd = max_drawdown(net)["max_drawdown"]
    bdd = max_drawdown(b)["max_drawdown"]
    halves = len(net) // 2
    consistency = float(np.mean([np.sum(net[i:i + 12]) > np.sum(b[i:i + 12]) for i in range(0, len(net) - 11)]))
    score = (clamp(ir / 0.75, -1, 1) * 30 + 30 + clamp(alpha["alpha_t_stat"] / 2, -1, 1) * 15
             + clamp((cap["capture_ratio"] - 1) * 2, -1, 1) * 10 + clamp((bdd - dd) * -5 if dd < bdd else 0.1, -1, 1) * 5
             + consistency * 20)
    return {"score": float(clamp(score, 0, 100)), "information_ratio": ir, "alpha": alpha["alpha"],
            "alpha_t_stat": alpha["alpha_t_stat"], "capture": cap, "max_drawdown": dd, "benchmark_max_drawdown": bdd,
            "rolling_12m_win_rate": consistency,
            "first_half_excess": float(np.sum(net[:halves] - b[:halves])), "second_half_excess": float(np.sum(net[halves:] - b[halves:]))}


def fund_overlap(holdings_a: Mapping[str, float], holdings_b: Mapping[str, float]) -> dict[str, Any]:
    """Weight overlap between two funds (sum of minimum weights) and common holdings."""
    common = set(holdings_a) & set(holdings_b)
    overlap = sum(min(holdings_a[k], holdings_b[k]) for k in common)
    return {"overlap": overlap, "common_holdings": len(common),
            "top_common": sorted(common, key=lambda k: -min(holdings_a[k], holdings_b[k]))[:10]}


def fee_drag(initial: float, gross_return: float, expense_ratio: float, years: int) -> dict[str, float]:
    """Wealth lost to fees over a horizon."""
    gross = initial * (1 + gross_return) ** years
    net = initial * (1 + gross_return - expense_ratio) ** years
    return {"gross_ending_value": gross, "net_ending_value": net, "fee_cost": gross - net,
            "fee_share_of_gains": safe_divide(gross - net, gross - initial, 0.0)}


# =============================================================================
# SECTION 124. GIPS-STYLE COMPOSITE REPORTING
# =============================================================================


def composite_return(account_returns: Mapping[str, float], beginning_values: Mapping[str, float],
                     flows: Optional[Mapping[str, float]] = None) -> float:
    """Asset-weighted composite return using beginning value plus weighted flows."""
    flows = flows or {}
    weights = {k: beginning_values[k] + 0.5 * flows.get(k, 0.0) for k in account_returns}
    total = sum(weights.values())
    require(total > 0, "composite has no assets")
    return sum(account_returns[k] * w for k, w in weights.items()) / total


def internal_dispersion(account_returns: Mapping[str, float], beginning_values: Optional[Mapping[str, float]] = None,
                        method: str = "equal_weighted_std") -> float:
    """Dispersion of account returns within a composite (equal or asset-weighted standard deviation, or range)."""
    r = np.array(list(account_returns.values()), dtype=float)
    require(len(r) >= 2, "dispersion needs at least two accounts")
    if method == "equal_weighted_std":
        return float(r.std(ddof=0))
    if method == "asset_weighted_std":
        require(beginning_values is not None, "beginning values are required for asset weighting")
        w = np.array([beginning_values[k] for k in account_returns], dtype=float)
        w /= w.sum()
        mean = float(w @ r)
        return float(math.sqrt(w @ (r - mean) ** 2))
    if method == "high_low":
        return float(r.max() - r.min())
    raise ValidationError(f"unknown dispersion method '{method}'")


def composite_report(monthly_account_returns: Mapping[str, Sequence[float]], monthly_values: Mapping[str, Sequence[float]],
                     benchmark_monthly: Sequence[float]) -> dict[str, Any]:
    """Annual composite statistics: return, benchmark, dispersion, account count and 3-year risk."""
    accounts = list(monthly_account_returns)
    n = min(len(v) for v in monthly_account_returns.values())
    require(n >= 12, "need at least 12 months")
    comp = []
    for t in range(n):
        rets = {a: monthly_account_returns[a][t] for a in accounts}
        vals = {a: monthly_values[a][t] for a in accounts}
        comp.append(composite_return(rets, vals))
    comp_arr = np.array(comp)
    bench = as_array(benchmark_monthly, "benchmark_monthly")[:n]
    years = []
    for y in range(n // 12):
        sl = slice(12 * y, 12 * (y + 1))
        annual_by_account = {a: float(np.prod(1 + np.asarray(monthly_account_returns[a][sl])) - 1) for a in accounts}
        years.append({"year": y + 1, "composite_return": float(np.prod(1 + comp_arr[sl]) - 1),
                      "benchmark_return": float(np.prod(1 + bench[sl]) - 1),
                      "dispersion": internal_dispersion(annual_by_account) if len(accounts) >= 6 else None,
                      "accounts": len(accounts),
                      "composite_assets": float(sum(monthly_values[a][min(12 * (y + 1), n) - 1] for a in accounts))})
    out = {"annual": years}
    if n >= 36:
        out["three_year_std_composite"] = float(comp_arr[-36:].std(ddof=1) * math.sqrt(12))
        out["three_year_std_benchmark"] = float(bench[-36:].std(ddof=1) * math.sqrt(12))
    return out


# =============================================================================
# SECTION 125. VOLATILITY TRADING
# =============================================================================


def gamma_scalping_simulation(spot: float, strike: float, t: float, rate: float, implied_vol: float, realized_vol: float,
                              *, hedges_per_day: int = 1, paths: int = 2_000, seed: Optional[int] = None) -> dict[str, float]:
    """P&L of a delta-hedged long straddle when realised volatility differs from implied."""
    rng = np.random.default_rng(seed)
    steps = max(1, int(round(t * TRADING_DAYS_PER_YEAR * hedges_per_day)))
    dt = t / steps
    pnl = np.zeros(paths)
    s = np.full(paths, float(spot))
    call0 = black_scholes_price(spot, strike, t, rate, implied_vol, OptionType.CALL)
    put0 = black_scholes_price(spot, strike, t, rate, implied_vol, OptionType.PUT)
    cash = -(call0 + put0) * np.ones(paths)
    delta = np.zeros(paths)
    for i in range(steps):
        tau = t - i * dt
        d1 = (np.log(s / strike) + (rate + 0.5 * implied_vol**2) * tau) / (implied_vol * math.sqrt(tau))
        new_delta = -(sstats.norm.cdf(d1) + sstats.norm.cdf(d1) - 1)  # short the straddle delta
        cash -= (new_delta - delta) * s
        delta = new_delta
        cash *= math.exp(rate * dt)
        s = s * np.exp((rate - 0.5 * realized_vol**2) * dt + realized_vol * math.sqrt(dt) * rng.standard_normal(paths))
    payoff = np.abs(s - strike)
    pnl = cash + delta * s + payoff
    return {"mean_pnl": float(pnl.mean()), "pnl_std": float(pnl.std(ddof=1)), "probability_profit": float((pnl > 0).mean()),
            "premium_paid": call0 + put0, "vol_edge": realized_vol - implied_vol}


def variance_swap_pnl(notional_vega: float, strike_vol: float, realized_returns: ArrayLike,
                      periods: Union[int, str] = "daily") -> dict[str, float]:
    """Variance swap payoff with vega notional convention."""
    r = as_array(realized_returns, "realized_returns", min_length=2)
    realized_var = float(np.mean(r**2) * periods_per_year(periods))
    variance_notional = notional_vega / (2 * strike_vol)
    pnl = variance_notional * (realized_var - strike_vol**2)
    return {"realized_vol": math.sqrt(realized_var), "strike_vol": strike_vol, "variance_notional": variance_notional,
            "pnl": pnl}


def volatility_risk_premium(implied_vols: ArrayLike, subsequent_realized_vols: ArrayLike) -> dict[str, float]:
    """Average implied minus subsequently realised volatility."""
    iv = as_array(implied_vols, "implied_vols")
    rv = as_array(subsequent_realized_vols, "subsequent_realized_vols")
    ensure_same_length(iv, rv, names=["implied", "realized"])
    spread = iv - rv
    return {"mean_premium": float(spread.mean()), "median_premium": float(np.median(spread)),
            "positive_share": float((spread > 0).mean()), "t_stat": float(spread.mean() / (spread.std(ddof=1) / math.sqrt(len(spread))))}


# =============================================================================
# SECTION 126. SHORT-RATE MODEL CALIBRATION
# =============================================================================


def vasicek_yield(r0: float, kappa: float, theta: float, sigma: float, t: float) -> float:
    """Continuously compounded zero yield implied by the Vasicek model."""
    return -math.log(vasicek_zero_coupon_price(r0, kappa, theta, sigma, t)) / t


def cir_zero_coupon_price(r0: float, kappa: float, theta: float, sigma: float, t: float) -> float:
    """Closed-form CIR zero-coupon bond price."""
    gamma = math.sqrt(kappa**2 + 2 * sigma**2)
    denom = (gamma + kappa) * (math.exp(gamma * t) - 1) + 2 * gamma
    a = (2 * gamma * math.exp((kappa + gamma) * t / 2) / denom) ** (2 * kappa * theta / sigma**2)
    b = 2 * (math.exp(gamma * t) - 1) / denom
    return a * math.exp(-b * r0)


def calibrate_short_rate_model(maturities: ArrayLike, zero_yields: ArrayLike, model: str = "vasicek") -> dict[str, Any]:
    """Fit Vasicek or CIR parameters to an observed zero curve (least squares on yields)."""
    m = as_array(maturities, "maturities", min_length=4)
    y = as_array(zero_yields, "zero_yields", min_length=4)
    require(model in {"vasicek", "cir"}, "model must be vasicek or cir")

    def model_yield(params: np.ndarray, t: float) -> float:
        r0, kappa, theta, sigma = params
        if model == "vasicek":
            return vasicek_yield(r0, kappa, theta, sigma, t)
        return -math.log(cir_zero_coupon_price(max(r0, 1e-8), kappa, theta, sigma, t)) / t

    def loss(params: np.ndarray) -> float:
        if params[1] <= 0 or params[3] <= 0 or (model == "cir" and params[2] <= 0):
            return 1e6
        try:
            return float(sum((model_yield(params, t) - yy) ** 2 for t, yy in zip(m, y)))
        except (OverflowError, ValueError):
            return 1e6

    x0 = np.array([y[0], 0.3, y[-1], 0.01])
    res = sopt.minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-10, "fatol": 1e-14})
    r0, kappa, theta, sigma = res.x
    fitted = [model_yield(res.x, t) for t in m]
    return {"model": model, "r0": float(r0), "kappa": float(kappa), "theta": float(theta), "sigma": float(sigma),
            "rmse_bp": float(math.sqrt(res.fun / len(m)) * 1e4), "fitted_yields": fitted,
            "feller_satisfied": bool(2 * kappa * theta > sigma**2) if model == "cir" else None}


def hull_white_theta(curve: DiscountCurve, a: float, sigma: float, t: float, h: float = 1e-4) -> float:
    """Hull-White drift term theta(t) fitting the initial forward curve exactly."""
    def inst_fwd(x: float) -> float:
        x = max(x, h)
        return -(math.log(curve.discount(x + h)) - math.log(curve.discount(x - h if x > h else x))) / (2 * h if x > h else h)

    f = inst_fwd(t)
    dfdt = (inst_fwd(t + h) - inst_fwd(max(t - h, h))) / (2 * h)
    return dfdt + a * f + sigma**2 / (2 * a) * (1 - math.exp(-2 * a * t))


def hull_white_zcb_option(curve: DiscountCurve, a: float, sigma: float, option_expiry: float, bond_maturity: float,
                          strike: float, call: bool = True) -> float:
    """European option on a zero-coupon bond under Hull-White (Jamshidian closed form)."""
    p_t = curve.discount(option_expiry)
    p_s = curve.discount(bond_maturity)
    b = (1 - math.exp(-a * (bond_maturity - option_expiry))) / a
    sigma_p = sigma * math.sqrt((1 - math.exp(-2 * a * option_expiry)) / (2 * a)) * b
    h = math.log(p_s / (p_t * strike)) / sigma_p + sigma_p / 2
    if call:
        return p_s * sstats.norm.cdf(h) - strike * p_t * sstats.norm.cdf(h - sigma_p)
    return strike * p_t * sstats.norm.cdf(-h + sigma_p) - p_s * sstats.norm.cdf(-h)


# =============================================================================
# SECTION 127. UTILITY-BASED PORTFOLIO CHOICE
# =============================================================================


def crra_utility(wealth: ArrayLike, gamma: float) -> np.ndarray:
    """Constant relative risk aversion utility."""
    w = as_array(wealth, "wealth")
    require(bool(np.all(w > 0)), "wealth must be positive for CRRA utility")
    return np.log(w) if abs(gamma - 1) < 1e-12 else (w ** (1 - gamma) - 1) / (1 - gamma)


def certainty_equivalent(wealth_outcomes: ArrayLike, gamma: float) -> float:
    """Sure wealth giving the same expected CRRA utility as a distribution of outcomes."""
    w = as_array(wealth_outcomes, "wealth_outcomes")
    eu = float(np.mean(crra_utility(w, gamma)))
    if abs(gamma - 1) < 1e-12:
        return math.exp(eu)
    return (eu * (1 - gamma) + 1) ** (1 / (1 - gamma))


def expected_utility_optimize(scenario_returns: Any, gamma: float = 3.0, *, names: Optional[Sequence[str]] = None,
                              max_weight: float = 1.0) -> dict[str, Any]:
    """Maximise expected CRRA utility over scenarios (captures skew and fat tails, unlike MVO)."""
    r = as_matrix(scenario_returns, "scenario_returns", min_rows=50)
    n = r.shape[1]
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(n)]

    def neg_eu(w: np.ndarray) -> float:
        wealth = 1 + r @ w
        if np.any(wealth <= 0):
            return 1e6
        return -float(np.mean(crra_utility(wealth, gamma)))

    res = sopt.minimize(neg_eu, np.full(n, 1 / n), method="SLSQP", bounds=[(0, max_weight)] * n,
                        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"ftol": 1e-12})
    w = res.x
    wealth = 1 + r @ w
    return {"weights": dict(zip(labels, w.tolist())), "expected_return": float(wealth.mean() - 1),
            "certainty_equivalent_return": certainty_equivalent(wealth, gamma) - 1, "success": bool(res.success)}


def merton_optimal_share(expected_excess_return: float, volatility: float, gamma: float) -> float:
    """Merton's optimal constant risky share (mu - r) / (gamma sigma^2)."""
    ensure_positive(volatility, "volatility")
    ensure_positive(gamma, "gamma")
    return expected_excess_return / (gamma * volatility**2)


def omega_optimize(scenario_returns: Any, threshold: float = 0.0, *, names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Maximise the Omega ratio over scenarios (long-only, fully invested)."""
    r = as_matrix(scenario_returns, "scenario_returns", min_rows=30)
    n = r.shape[1]
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(n)]

    def neg_omega(w: np.ndarray) -> float:
        p = r @ w
        gains = np.maximum(p - threshold, 0).sum()
        losses = np.maximum(threshold - p, 0).sum()
        return -gains / max(losses, 1e-12)

    res = sopt.minimize(neg_omega, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return {"weights": dict(zip(labels, res.x.tolist())), "omega": float(-res.fun)}


def stochastic_dominance(a: ArrayLike, b: ArrayLike, grid_points: int = 200) -> dict[str, bool]:
    """First and second order stochastic dominance of return distribution a over b."""
    x, y = as_array(a, "a", min_length=10), as_array(b, "b", min_length=10)
    grid = np.linspace(min(x.min(), y.min()), max(x.max(), y.max()), grid_points)
    fa = np.searchsorted(np.sort(x), grid, side="right") / len(x)
    fb = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    first = bool(np.all(fa <= fb + 1e-12) and np.any(fa < fb - 1e-12))
    step = grid[1] - grid[0]
    ia, ib = np.cumsum(fa) * step, np.cumsum(fb) * step
    second = bool(np.all(ia <= ib + 1e-12) and np.any(ia < ib - 1e-12))
    return {"first_order": first, "second_order": second}


# =============================================================================
# SECTION 128. SMALL BUSINESS VALUATION AND MERGER MODELLING
# =============================================================================


def sellers_discretionary_earnings(net_income: float, owner_compensation: float, interest: float, depreciation: float,
                                   one_off_expenses: float = 0.0, non_operating_income: float = 0.0) -> float:
    """SDE: earnings available to one full-time owner-operator."""
    return net_income + owner_compensation + interest + depreciation + one_off_expenses - non_operating_income


def small_business_valuation(sde: float, ebitda: float, revenue: float, *, industry_sde_multiple: float = 2.5,
                             industry_ebitda_multiple: float = 4.5, industry_revenue_multiple: float = 0.6,
                             owner_dependence: float = 0.5, customer_concentration: float = 0.2,
                             growth: float = 0.03) -> dict[str, Any]:
    """Blended multiple valuation with qualitative risk adjustments (0-1 scales)."""
    risk_adj = 1 - 0.25 * clamp(owner_dependence, 0, 1) - 0.3 * clamp(customer_concentration, 0, 1) + clamp(growth, -0.2, 0.3)
    values = {"sde_method": sde * industry_sde_multiple * risk_adj,
              "ebitda_method": ebitda * industry_ebitda_multiple * risk_adj,
              "revenue_method": revenue * industry_revenue_multiple * risk_adj}
    weights = {"sde_method": 0.5, "ebitda_method": 0.35, "revenue_method": 0.15}
    blended = sum(values[k] * weights[k] for k in values)
    return {"values": values, "risk_adjustment": risk_adj, "blended_value": blended,
            "range": [min(values.values()), max(values.values())]}


def merger_synergy_npv(revenue_synergies: Sequence[float], cost_synergies: Sequence[float], integration_costs: Sequence[float],
                       margin_on_revenue_synergies: float, tax_rate: float, discount_rate: float,
                       terminal_growth: float = 0.02) -> dict[str, float]:
    """NPV of synergies net of integration costs, with a terminal value on the final year."""
    n = max(len(revenue_synergies), len(cost_synergies), len(integration_costs))
    pad = lambda s: list(s) + [s[-1] if s else 0.0] * (n - len(s))  # noqa: E731
    rev, cost, integ = pad(revenue_synergies), pad(cost_synergies), pad(integration_costs) if integration_costs else [0.0] * n
    flows = [(rev[t] * margin_on_revenue_synergies + cost[t]) * (1 - tax_rate) - integ[t] * (1 - tax_rate) for t in range(n)]
    pv = sum(f / (1 + discount_rate) ** (t + 1) for t, f in enumerate(flows))
    steady = (rev[-1] * margin_on_revenue_synergies + cost[-1]) * (1 - tax_rate)
    tv = steady * (1 + terminal_growth) / (discount_rate - terminal_growth) / (1 + discount_rate) ** n
    return {"pv_explicit": pv, "pv_terminal": tv, "synergy_npv": pv + tv, "annual_run_rate_after_tax": steady}


def exchange_ratio_analysis(acquirer_price: float, target_price: float, premium: float, acquirer_shares: float,
                            target_shares: float) -> dict[str, float]:
    """All-stock deal exchange ratio and pro forma ownership."""
    ratio = target_price * (1 + premium) / acquirer_price
    new_shares = ratio * target_shares
    return {"exchange_ratio": ratio, "new_shares": new_shares,
            "target_ownership": new_shares / (acquirer_shares + new_shares),
            "deal_value": new_shares * acquirer_price}


def contribution_analysis(acquirer: Mapping[str, float], target: Mapping[str, float]) -> dict[str, float]:
    """Relative contribution of each party to combined revenue, EBITDA, net income, etc."""
    return {k: safe_divide(target[k], acquirer[k] + target[k]) for k in acquirer if k in target}


# =============================================================================
# SECTION 129. RETIREMENT INCOME STRATEGIES
# =============================================================================


def guardrails_withdrawal(portfolio_value: float, initial_rate: float, years: int, expected_return: float,
                          volatility: float, *, inflation: float = 0.025, upper_guard: float = 0.8, lower_guard: float = 1.2,
                          adjustment: float = 0.1, simulations: int = 3_000, seed: Optional[int] = 0) -> dict[str, Any]:
    """Guyton-Klinger style guardrails: cut spending after bad years, raise after good ones."""
    rng = np.random.default_rng(seed)
    log_mu = math.log1p(expected_return) - 0.5 * volatility**2
    shocks = np.exp(log_mu + volatility * rng.standard_normal((simulations, years)))
    bal = np.full(simulations, portfolio_value, dtype=float)
    spend = np.full(simulations, portfolio_value * initial_rate)
    min_spend = spend.copy()
    total_income = np.zeros(simulations)
    depleted = np.zeros(simulations, dtype=bool)
    for y in range(years):
        rate_now = np.divide(spend, bal, out=np.full(simulations, np.inf), where=bal > 0)
        spend = np.where(rate_now > initial_rate * lower_guard, spend * (1 - adjustment), spend)
        spend = np.where(rate_now < initial_rate * upper_guard, spend * (1 + adjustment), spend)
        paid = np.minimum(spend, bal)
        total_income += paid
        bal = (bal - paid) * shocks[:, y]
        depleted |= bal <= 1e-6
        min_spend = np.minimum(min_spend, spend)
        spend *= 1 + inflation
    return {"success_probability": float((~depleted).mean()), "median_lifetime_income": float(np.median(total_income)),
            "median_ending_balance": float(np.median(bal)),
            "p10_minimum_spending": float(np.quantile(min_spend, 0.1))}


def bucket_strategy(portfolio_value: float, annual_spending: float, *, cash_years: int = 2, bond_years: int = 5) -> dict[str, float]:
    """Three-bucket retirement allocation: cash, bonds and growth."""
    cash = min(portfolio_value, annual_spending * cash_years)
    bonds = min(portfolio_value - cash, annual_spending * bond_years)
    growth = portfolio_value - cash - bonds
    return {"cash_bucket": cash, "bond_bucket": bonds, "growth_bucket": growth,
            "years_covered_without_equities": (cash + bonds) / annual_spending if annual_spending else float("inf")}


def social_security_breakeven(benefit_early: float, benefit_late: float, age_early: int, age_late: int) -> float:
    """Age at which delaying benefits pays off (undiscounted)."""
    require(benefit_late > benefit_early and age_late > age_early, "late benefit must be larger and later")
    foregone = benefit_early * 12 * (age_late - age_early)
    return age_late + foregone / ((benefit_late - benefit_early) * 12)


def required_minimum_distribution(balance: float, age: int) -> dict[str, float]:
    """RMD using the IRS Uniform Lifetime Table (2022+) distribution periods for ages 73-100."""
    table = {73: 26.5, 74: 25.5, 75: 24.6, 76: 23.7, 77: 22.9, 78: 22.0, 79: 21.1, 80: 20.2, 81: 19.4, 82: 18.5,
             83: 17.7, 84: 16.8, 85: 16.0, 86: 15.2, 87: 14.4, 88: 13.7, 89: 12.9, 90: 12.2, 91: 11.5, 92: 10.8,
             93: 10.1, 94: 9.5, 95: 8.9, 96: 8.4, 97: 7.8, 98: 7.3, 99: 6.8, 100: 6.4}
    if age < 73:
        return {"rmd": 0.0, "distribution_period": float("nan")}
    period = table.get(min(age, 100), 6.4)
    return {"rmd": balance / period, "distribution_period": period}


# =============================================================================
# SECTION 130. COUNTRY RISK
# =============================================================================


def sovereign_risk_score(debt_to_gdp: float, fiscal_balance: float, current_account: float, fx_reserves_months: float,
                         inflation: float, gdp_growth: float, governance: float) -> dict[str, Any]:
    """0-100 sovereign risk score (higher = riskier) from macro fundamentals (ratios as decimals)."""
    components = {
        "debt": clamp((debt_to_gdp - 0.4) / 0.8, 0, 1) * 25,
        "fiscal": clamp(-fiscal_balance / 0.08, 0, 1) * 15,
        "external": clamp(-current_account / 0.06, 0, 1) * 15,
        "reserves": clamp((6 - fx_reserves_months) / 6, 0, 1) * 10,
        "inflation": clamp((inflation - 0.03) / 0.2, 0, 1) * 15,
        "growth": clamp((0.03 - gdp_growth) / 0.06, 0, 1) * 10,
        "governance": clamp(1 - governance, 0, 1) * 10,
    }
    score = float(sum(components.values()))
    bucket = "low" if score < 25 else "moderate" if score < 45 else "elevated" if score < 65 else "high"
    return {"score": score, "risk": bucket, "components": components}


def country_risk_premium(sovereign_default_spread: float, equity_vol: float, bond_vol: float) -> float:
    """Damodaran-style country risk premium: default spread scaled by relative equity volatility."""
    ensure_positive(bond_vol, "bond_vol")
    return sovereign_default_spread * equity_vol / bond_vol


def lambda_exposure(revenue_share_in_country: float, average_company_share: float) -> float:
    """Company-specific exposure to country risk relative to the average local firm."""
    ensure_positive(average_company_share, "average_company_share")
    return revenue_share_in_country / average_company_share


# =============================================================================
# SECTION 131. COMMENTARY GENERATION
# =============================================================================


def _direction_word(value: float, up: str = "rose", down: str = "fell", flat: str = "was flat") -> str:
    if value > 0.0005:
        return up
    if value < -0.0005:
        return down
    return flat


def portfolio_commentary(portfolio_return: float, benchmark_return: float, top_contributors: Sequence[tuple[str, float]],
                         bottom_contributors: Sequence[tuple[str, float]], period: str = "the month",
                         market_context: Optional[str] = None) -> str:
    """Client-letter style performance commentary built from computed figures."""
    active = portfolio_return - benchmark_return
    parts = [f"Over {period} the portfolio {_direction_word(portfolio_return, 'returned', 'lost', 'was flat at')} "
             f"{abs(portfolio_return):.2%}, {'ahead of' if active >= 0 else 'behind'} the benchmark's "
             f"{benchmark_return:+.2%} by {abs(active) * 1e4:.0f} basis points."]
    if market_context:
        parts.append(market_context.strip().rstrip(".") + ".")
    if top_contributors:
        names = ", ".join(f"{s} ({c * 1e4:+.0f} bp)" for s, c in top_contributors[:3])
        parts.append(f"The largest positive contributions came from {names}.")
    if bottom_contributors:
        names = ", ".join(f"{s} ({c * 1e4:+.0f} bp)" for s, c in bottom_contributors[:3])
        parts.append(f"Detractors included {names}.")
    parts.append("Past performance does not guarantee future results.")
    return " ".join(parts)


def market_commentary(tiles: Sequence[Mapping[str, Any]]) -> str:
    """Short cross-asset market wrap from dashboard tiles."""
    if not tiles:
        return "No market data available."
    best = max(tiles, key=lambda t: t["change_1d"])
    worst = min(tiles, key=lambda t: t["change_1d"])
    eq = next((t for t in tiles if t["symbol"] in ("SPY", "QQQ")), None)
    text = []
    if eq:
        text.append(f"US equities ({eq['symbol']}) {_direction_word(eq['change_1d'])} {abs(eq['change_1d']):.2%} on the day.")
    text.append(f"{best['symbol']} led with {best['change_1d']:+.2%} while {worst['symbol']} lagged at {worst['change_1d']:+.2%}.")
    high_vol = [t["symbol"] for t in tiles if t.get("volatility_30d", 0) > 0.4]
    if high_vol:
        text.append(f"Volatility is elevated in {', '.join(high_vol)}.")
    return " ".join(text)


def risk_commentary(report: RiskReport) -> str:
    """Narrative paragraph for a risk report."""
    lines = list(report.commentary)
    if report.limit_breaches:
        lines.append(f"Action required: {len(report.limit_breaches)} limit breach(es) need review.")
    else:
        lines.append("All monitored risk limits are within tolerance.")
    return " ".join(lines)


# =============================================================================
# SECTION 132. NUMERICAL METHODS
# =============================================================================


def natural_cubic_spline(x: ArrayLike, y: ArrayLike) -> Callable[[ArrayLike], np.ndarray]:
    """Natural cubic spline interpolant (second derivative zero at the ends)."""
    xs = as_array(x, "x", min_length=3)
    ys = as_array(y, "y", min_length=3)
    ensure_same_length(xs, ys, names=["x", "y"])
    require(bool(np.all(np.diff(xs) > 0)), "x must be strictly increasing")
    n = len(xs)
    h = np.diff(xs)
    a = np.zeros((n, n))
    rhs = np.zeros(n)
    a[0, 0] = a[-1, -1] = 1.0
    for i in range(1, n - 1):
        a[i, i - 1] = h[i - 1]
        a[i, i] = 2 * (h[i - 1] + h[i])
        a[i, i + 1] = h[i]
        rhs[i] = 3 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    c = np.linalg.solve(a, rhs)
    b = (ys[1:] - ys[:-1]) / h - h * (2 * c[:-1] + c[1:]) / 3
    d = (c[1:] - c[:-1]) / (3 * h)

    def evaluate(points: ArrayLike) -> np.ndarray:
        p = np.atleast_1d(np.asarray(points, dtype=float))
        idx = np.clip(np.searchsorted(xs, p) - 1, 0, n - 2)
        dx = p - xs[idx]
        return ys[idx] + b[idx] * dx + c[idx] * dx**2 + d[idx] * dx**3

    return evaluate


def simpson_integrate(func: Callable[[float], float], a: float, b: float, n: int = 200) -> float:
    """Composite Simpson's rule (n is rounded up to an even number)."""
    n = n + (n % 2)
    h = (b - a) / n
    total = func(a) + func(b)
    for i in range(1, n):
        total += (4 if i % 2 else 2) * func(a + i * h)
    return total * h / 3


def gauss_legendre_integrate(func: Callable[[np.ndarray], np.ndarray], a: float, b: float, order: int = 32) -> float:
    """Gauss-Legendre quadrature on [a, b] for vectorised integrands."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = 0.5 * (b - a) * nodes + 0.5 * (b + a)
    return float(0.5 * (b - a) * np.sum(weights * func(x)))


def finite_difference_greeks(price_func: Callable[[float, float], float], spot: float, vol: float,
                             ds: Optional[float] = None, dv: float = 1e-4) -> dict[str, float]:
    """Central-difference delta, gamma and vega for any pricer f(spot, vol)."""
    h = ds or spot * 1e-4
    p0 = price_func(spot, vol)
    up, down = price_func(spot + h, vol), price_func(spot - h, vol)
    vup, vdown = price_func(spot, vol + dv), price_func(spot, vol - dv)
    return {"price": p0, "delta": (up - down) / (2 * h), "gamma": (up - 2 * p0 + down) / h**2, "vega": (vup - vdown) / (2 * dv)}


def crank_nicolson_option(spot: float, strike: float, t: float, rate: float, vol: float, *,
                          option_type: Union[OptionType, str] = OptionType.PUT, american: bool = True,
                          s_max_multiple: float = 4.0, space_steps: int = 200, time_steps: int = 200,
                          dividend: float = 0.0) -> float:
    """Crank-Nicolson finite difference solver of the Black-Scholes PDE (American via projected SOR)."""
    kind = OptionType(option_type)
    s_max = spot * s_max_multiple
    m, n = space_steps, time_steps
    ds = s_max / m
    dt = t / n
    s = np.arange(m + 1) * ds
    payoff = np.maximum(s - strike, 0) if kind is OptionType.CALL else np.maximum(strike - s, 0)
    v = payoff.copy()
    j = np.arange(1, m)
    alpha = 0.25 * dt * (vol**2 * j**2 - (rate - dividend) * j)
    beta = -0.5 * dt * (vol**2 * j**2 + rate)
    gamma = 0.25 * dt * (vol**2 * j**2 + (rate - dividend) * j)
    a_mat = np.diag(1 - beta) + np.diag(-alpha[1:], -1) + np.diag(-gamma[:-1], 1)
    b_mat = np.diag(1 + beta) + np.diag(alpha[1:], -1) + np.diag(gamma[:-1], 1)
    lu = sla.lu_factor(a_mat)
    for step in range(n):
        tau = (step + 1) * dt
        rhs = b_mat @ v[1:m]
        if kind is OptionType.CALL:
            upper = s_max - strike * math.exp(-rate * tau)
            lower = 0.0
        else:
            upper = 0.0
            lower = strike * math.exp(-rate * tau) if not american else strike
        rhs[0] += alpha[0] * (v[0] + lower)
        rhs[-1] += gamma[-1] * (v[m] + upper)
        if american:
            x = v[1:m].copy()
            omega = 1.2
            for _ in range(200):
                x_old = x.copy()
                for i in range(len(x)):
                    # Projected SOR: boundary terms are already folded into rhs.
                    left = x[i - 1] if i > 0 else 0.0
                    right = x_old[i + 1] if i < len(x) - 1 else 0.0
                    if i == 0:
                        gs = (rhs[i] + gamma[i] * right) / (1 - beta[i])
                    elif i == len(x) - 1:
                        gs = (rhs[i] + alpha[i] * left) / (1 - beta[i])
                    else:
                        gs = (rhs[i] + alpha[i] * left + gamma[i] * right) / (1 - beta[i])
                    x[i] = max(payoff[i + 1], x_old[i] + omega * (gs - x_old[i]))
                if np.max(np.abs(x - x_old)) < 1e-8:
                    break
            v[1:m] = x
        else:
            v[1:m] = sla.lu_solve(lu, rhs)
        v[0], v[m] = lower, upper
    return float(np.interp(spot, s, v))


def longstaff_schwartz_american(spot: float, strike: float, t: float, rate: float, vol: float, *,
                                option_type: Union[OptionType, str] = OptionType.PUT, steps: int = 50,
                                paths: int = 20_000, seed: Optional[int] = None, degree: int = 3) -> dict[str, float]:
    """Least-squares Monte Carlo (Longstaff-Schwartz) American option price."""
    kind = OptionType(option_type)
    p = simulate_gbm(spot, rate, vol, t, steps, paths, seed=seed, antithetic=True)
    dt = t / steps
    payoff = (lambda s: np.maximum(s - strike, 0)) if kind is OptionType.CALL else (lambda s: np.maximum(strike - s, 0))
    cash = payoff(p[:, -1])
    for i in range(steps - 1, 0, -1):
        cash *= math.exp(-rate * dt)
        exercise = payoff(p[:, i])
        itm = exercise > 0
        if itm.sum() > degree + 1:
            x = p[itm, i] / strike
            basis = np.vander(x, degree + 1)
            coef, *_ = np.linalg.lstsq(basis, cash[itm], rcond=None)
            continuation = basis @ coef
            ex_now = exercise[itm] > continuation
            idx = np.where(itm)[0][ex_now]
            cash[idx] = exercise[itm][ex_now]
    price = float(np.mean(cash * math.exp(-rate * dt)))
    european = black_scholes_price(spot, strike, t, rate, vol, kind)
    return {"price": max(price, float(payoff(np.array([spot]))[0])), "standard_error": float(cash.std(ddof=1) / math.sqrt(paths)),
            "early_exercise_premium": price - european}


# =============================================================================
# SECTION 133. STRUCTURED PRODUCTS
# =============================================================================


def capital_protected_note(notional: float, protection: float, participation: Optional[float], t: float, rate: float,
                           vol: float, *, cap: Optional[float] = None, dividend: float = 0.0, issuer_margin: float = 0.01) -> dict[str, float]:
    """Zero-coupon bond plus call (spread) structure; solves participation when not given."""
    zcb = notional * protection * math.exp(-rate * t)
    budget = notional * (1 - issuer_margin) - zcb
    atm_call = black_scholes_price(1.0, 1.0, t, rate, vol, OptionType.CALL, dividend)
    if cap is not None:
        atm_call -= black_scholes_price(1.0, 1.0 + cap, t, rate, vol, OptionType.CALL, dividend)
    max_participation = budget / (notional * atm_call)
    part = max_participation if participation is None else participation
    fair = zcb + part * notional * atm_call
    return {"zero_coupon_cost": zcb, "option_budget": budget, "participation": part,
            "max_participation": max_participation, "fair_value": fair, "issuer_margin_value": notional - fair}


def reverse_convertible(notional: float, coupon_rate: float, strike_pct: float, t: float, rate: float, vol: float,
                        dividend: float = 0.0) -> dict[str, float]:
    """Bond plus short put: fair coupon versus offered coupon."""
    put = black_scholes_price(1.0, strike_pct, t, rate, vol, OptionType.PUT, dividend) / strike_pct
    bond = notional * math.exp(-rate * t)
    coupon_pv = notional * coupon_rate * t * math.exp(-rate * t)
    fair_coupon = (notional - bond + put * notional) / (notional * t * math.exp(-rate * t))
    return {"put_value": put * notional, "coupon_pv": coupon_pv, "note_value": bond + coupon_pv - put * notional,
            "fair_coupon_rate": fair_coupon, "excess_coupon": coupon_rate - fair_coupon}


def autocallable_mc(spot: float, t_years: int, rate: float, vol: float, coupon: float, *, autocall_barrier: float = 1.0,
                    coupon_barrier: float = 0.7, protection_barrier: float = 0.6, observations_per_year: int = 1,
                    paths: int = 20_000, seed: Optional[int] = None, memory: bool = True) -> dict[str, Any]:
    """Phoenix autocallable valued by Monte Carlo (notional 1)."""
    rng = np.random.default_rng(seed)
    n_obs = t_years * observations_per_year
    dt = 1 / observations_per_year
    z = rng.standard_normal((paths, n_obs))
    levels = np.exp(np.cumsum((rate - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * z, axis=1))
    pv = np.zeros(paths)
    alive = np.ones(paths, dtype=bool)
    missed = np.zeros(paths)
    call_times = np.full(paths, np.nan)
    for k in range(n_obs):
        tk = (k + 1) * dt
        df = math.exp(-rate * tk)
        lvl = levels[:, k]
        pay_coupon = alive & (lvl >= coupon_barrier)
        coupons = coupon * dt * (1 + (missed if memory else 0))
        pv += np.where(pay_coupon, coupons * df, 0.0)
        missed = np.where(pay_coupon, 0, missed + (alive & ~pay_coupon))
        called = alive & (lvl >= autocall_barrier) & (k < n_obs - 1)
        pv += np.where(called, df, 0.0)
        call_times[called] = tk
        alive &= ~called
    final = levels[:, -1]
    df_t = math.exp(-rate * t_years)
    redemption = np.where(final >= protection_barrier, 1.0, final)
    pv += np.where(alive, redemption * df_t, 0.0)
    return {"fair_value": float(pv.mean()), "standard_error": float(pv.std(ddof=1) / math.sqrt(paths)),
            "probability_autocall": float(np.isfinite(call_times).mean()),
            "expected_life_years": float(np.nanmean(np.where(np.isfinite(call_times), call_times, t_years))),
            "probability_capital_loss": float((alive & (final < protection_barrier)).mean())}
