"""Tax schedules, activity costing, forecast evaluation, Islamic finance, microfinance and savings groups.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .foundations import (
    EPSILON,
    ArrayLike,
    ResultBase,
    ValidationError,
    annuity_payment,
    as_array,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    irr,
    require,
    safe_divide,
)

# =============================================================================
# SECTION 199. PROGRESSIVE TAX COMPUTATION
# =============================================================================


@dataclass
class TaxBracket(ResultBase):
    lower: float
    rate: float


@dataclass
class TaxSchedule(ResultBase):
    """A progressive income tax schedule.  Brackets are (lower bound, marginal rate) pairs."""

    name: str
    brackets: list[TaxBracket]
    standard_deduction: float = 0.0
    personal_relief: float = 0.0  # credit subtracted from tax (e.g. a flat personal relief)
    social_contribution_rate: float = 0.0
    social_contribution_cap: Optional[float] = None

    @classmethod
    def from_pairs(cls, name: str, pairs: Sequence[tuple[float, float]], **kwargs: Any) -> "TaxSchedule":
        brackets = sorted((TaxBracket(float(lo), float(r)) for lo, r in pairs), key=lambda b: b.lower)
        require(brackets and brackets[0].lower == 0.0, "the first bracket must start at zero")
        for b in brackets:
            require(0.0 <= b.rate < 1.0, "bracket rates must be in [0, 1)")
        return cls(name=name, brackets=brackets, **kwargs)


def schedule_tax(taxable_income: float, schedule: TaxSchedule) -> dict[str, Any]:
    """Tax on taxable income, with per-bracket detail, marginal and average rates."""
    income = max(float(taxable_income), 0.0)
    detail, tax = [], 0.0
    brackets = schedule.brackets
    for i, b in enumerate(brackets):
        upper = brackets[i + 1].lower if i + 1 < len(brackets) else float("inf")
        if income <= b.lower:
            break
        portion = min(income, upper) - b.lower
        t = portion * b.rate
        tax += t
        detail.append({"from": b.lower, "to": upper, "rate": b.rate, "taxable": portion, "tax": t})
    marginal = next((b.rate for b in reversed(brackets) if income > b.lower), brackets[0].rate)
    tax_after_relief = max(tax - schedule.personal_relief, 0.0)
    return {"taxable_income": income, "tax_before_relief": tax, "relief": min(schedule.personal_relief, tax),
            "tax": tax_after_relief, "marginal_rate": marginal, "average_rate": safe_divide(tax_after_relief, income, 0.0),
            "brackets": detail}


def income_tax_calculation(gross_income: float, schedule: TaxSchedule, *, pre_tax_contributions: float = 0.0,
                           itemised_deductions: float = 0.0, credits: float = 0.0) -> dict[str, Any]:
    """Gross-to-net: deductions, income tax, social contributions and take-home pay."""
    gross = ensure_positive(gross_income, "gross_income", allow_zero=True)
    deduction = max(schedule.standard_deduction, itemised_deductions)
    taxable = max(gross - pre_tax_contributions - deduction, 0.0)
    it = schedule_tax(taxable, schedule)
    income_tax = max(it["tax"] - credits, 0.0)
    social_base = min(gross, schedule.social_contribution_cap) if schedule.social_contribution_cap else gross
    social = social_base * schedule.social_contribution_rate
    total = income_tax + social
    net = gross - pre_tax_contributions - total
    return {"gross_income": gross, "deduction": deduction, "taxable_income": taxable, "income_tax": income_tax,
            "social_contributions": social, "total_tax": total, "net_income": net,
            "effective_rate": safe_divide(total, gross, 0.0), "marginal_income_tax_rate": it["marginal_rate"],
            "brackets": it["brackets"]}


def gross_up_for_net(target_net: float, schedule: TaxSchedule, **kwargs: Any) -> dict[str, float]:
    """Gross income required to take home ``target_net`` (bisection on the gross-to-net function)."""
    ensure_positive(target_net, "target_net")
    lo, hi = target_net, target_net * 3 + 1
    while income_tax_calculation(hi, schedule, **kwargs)["net_income"] < target_net:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if income_tax_calculation(mid, schedule, **kwargs)["net_income"] < target_net:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.005:
            break
    return {"gross_income": hi, "net_income": income_tax_calculation(hi, schedule, **kwargs)["net_income"]}


def effective_marginal_rate_curve(schedule: TaxSchedule, incomes: Sequence[float], *, step: float = 100.0) -> list[dict[str, float]]:
    """Tax on the next ``step`` of income at each income level, including social contributions."""
    out = []
    for y in incomes:
        a = income_tax_calculation(float(y), schedule)["total_tax"]
        b = income_tax_calculation(float(y) + step, schedule)["total_tax"]
        out.append({"income": float(y), "effective_marginal_rate": (b - a) / step,
                    "average_rate": income_tax_calculation(float(y), schedule)["effective_rate"] if y > 0 else 0.0})
    return out


def estimated_quarterly_payments(projected_income: float, schedule: TaxSchedule, *, withholding_to_date: float = 0.0,
                                 prior_year_tax: Optional[float] = None, safe_harbour_multiple: float = 1.0,
                                 quarters_remaining: int = 4) -> dict[str, Any]:
    """Instalments for self-employed income: the lower of 100% current-year projection or the prior-year safe harbour."""
    current = income_tax_calculation(projected_income, schedule)["total_tax"]
    required = current if prior_year_tax is None else min(current, prior_year_tax * safe_harbour_multiple)
    remaining = max(required - withholding_to_date, 0.0)
    q = ensure_int(quarters_remaining, "quarters_remaining", minimum=1)
    return {"projected_tax": current, "required_annual_payment": required, "already_paid": withholding_to_date,
            "remaining": remaining, "per_quarter": remaining / q, "quarters": q}


def capital_gains_tax(gains: Sequence[Mapping[str, Any]], *, short_term_rate: float, long_term_rate: float,
                      loss_carryforward: float = 0.0, annual_loss_offset_limit: float = 3000.0) -> dict[str, Any]:
    """Net short- and long-term gains (losses offset within then across terms) and apply rates."""
    st = sum(float(g["gain"]) for g in gains if g.get("term", "long") == "short")
    lt = sum(float(g["gain"]) for g in gains if g.get("term", "long") != "short")
    lt -= loss_carryforward
    if st < 0 < lt:
        lt, st = lt + st, 0.0
        if lt < 0:
            st, lt = lt, 0.0
    elif lt < 0 < st:
        st, lt = st + lt, 0.0
        if st < 0:
            lt, st = st, 0.0
    net = st + lt
    offset = 0.0
    carry = 0.0
    if net < 0:
        offset = min(-net, annual_loss_offset_limit)
        carry = -net - offset
    tax = max(st, 0.0) * short_term_rate + max(lt, 0.0) * long_term_rate
    return {"net_short_term": st, "net_long_term": lt, "net_gain": net, "tax": tax, "ordinary_income_offset": offset,
            "loss_carryforward_next_year": carry}


# =============================================================================
# SECTION 200. ACTIVITY-BASED COSTING AND CUSTOMER PROFITABILITY
# =============================================================================


def activity_based_costing(activity_costs: Mapping[str, float], driver_volumes: Mapping[str, Mapping[str, float]],
                           direct_costs: Mapping[str, float], revenue: Mapping[str, float]) -> dict[str, Any]:
    """Assign overhead to cost objects (products or customers) through activity drivers.

    ``driver_volumes[activity][object]`` is the driver quantity each object consumes.
    """
    rates = {}
    for act, cost in activity_costs.items():
        vols = driver_volumes.get(act, {})
        total = float(sum(vols.values()))
        require(total > 0, f"activity '{act}' has no driver volume")
        rates[act] = cost / total
    objects = sorted(set(revenue) | set(direct_costs) | {o for v in driver_volumes.values() for o in v})
    rows = []
    for obj in objects:
        assigned = {act: rates[act] * float(driver_volumes.get(act, {}).get(obj, 0.0)) for act in activity_costs}
        overhead = sum(assigned.values())
        rev = float(revenue.get(obj, 0.0))
        direct = float(direct_costs.get(obj, 0.0))
        profit = rev - direct - overhead
        rows.append({"object": obj, "revenue": rev, "direct_costs": direct, "activity_costs": overhead, "by_activity": assigned,
                     "profit": profit, "margin": safe_divide(profit, rev)})
    rows.sort(key=lambda r: -r["profit"])
    return {"activity_rates": rates, "objects": rows, "total_profit": sum(r["profit"] for r in rows),
            "unallocated": sum(activity_costs.values()) - sum(r["activity_costs"] for r in rows)}


def traditional_vs_abc(activity_costs: Mapping[str, float], driver_volumes: Mapping[str, Mapping[str, float]],
                       direct_costs: Mapping[str, float], revenue: Mapping[str, float], *, allocation_base: Mapping[str, float]
                       ) -> list[dict[str, float]]:
    """Contrast a single-base overhead allocation (e.g. labour hours) with activity-based costing."""
    abc = {r["object"]: r for r in activity_based_costing(activity_costs, driver_volumes, direct_costs, revenue)["objects"]}
    total_overhead = sum(activity_costs.values())
    base_total = float(sum(allocation_base.values()))
    require(base_total > 0, "allocation base must be positive")
    out = []
    for obj, r in abc.items():
        trad_overhead = total_overhead * float(allocation_base.get(obj, 0.0)) / base_total
        trad_profit = r["revenue"] - r["direct_costs"] - trad_overhead
        out.append({"object": obj, "traditional_overhead": trad_overhead, "abc_overhead": r["activity_costs"],
                    "traditional_profit": trad_profit, "abc_profit": r["profit"], "distortion": trad_overhead - r["activity_costs"]})
    return sorted(out, key=lambda r: r["distortion"])


def customer_profitability_whale_curve(profits: Mapping[str, float]) -> dict[str, Any]:
    """Cumulative profit by customer ranked from most to least profitable (the "whale curve")."""
    ranked = sorted(profits.items(), key=lambda kv: -kv[1])
    total = sum(v for _, v in ranked)
    cum, curve = 0.0, []
    peak, peak_idx = -float("inf"), 0
    for i, (cust, p) in enumerate(ranked, start=1):
        cum += p
        curve.append({"rank": i, "customer": cust, "profit": p, "cumulative_profit": cum,
                      "cumulative_share_of_total": safe_divide(cum, total)})
        if cum > peak:
            peak, peak_idx = cum, i
    unprofitable = [c for c, p in ranked if p < 0]
    return {"curve": curve, "total_profit": total, "peak_profit": peak, "peak_as_share_of_total": safe_divide(peak, total),
            "customers_at_peak": peak_idx, "unprofitable_customers": unprofitable,
            "profit_destroyed_by_unprofitable": -sum(p for _, p in ranked if p < 0)}


def cost_to_serve(orders: Sequence[Mapping[str, Any]], rates: Mapping[str, float]) -> pd.DataFrame:
    """Per-customer cost to serve from order attributes (lines, deliveries, returns, support tickets ...).

    ``rates`` maps an order attribute to a cost per unit of that attribute.
    """
    df = pd.DataFrame(list(orders))
    require("customer" in df.columns, "orders need a 'customer' column")
    for attr in rates:
        if attr not in df.columns:
            df[attr] = 0.0
    df["cost_to_serve"] = sum(df[a].astype(float) * r for a, r in rates.items())
    agg = {"cost_to_serve": "sum"}
    if "revenue" in df.columns:
        agg["revenue"] = "sum"
    if "gross_margin" in df.columns:
        agg["gross_margin"] = "sum"
    out = df.groupby("customer").agg(agg)
    out["orders"] = df.groupby("customer").size()
    if "gross_margin" in out.columns:
        out["net_margin_after_service"] = out["gross_margin"] - out["cost_to_serve"]
    if "revenue" in out.columns:
        out["cost_to_serve_pct_revenue"] = out["cost_to_serve"] / out["revenue"].replace(0, np.nan)
    return out.sort_values("cost_to_serve", ascending=False)


# =============================================================================
# SECTION 201. DEMAND FORECAST EVALUATION
# =============================================================================


def forecast_error_metrics(actual: ArrayLike, forecast: ArrayLike, *, seasonal_period: int = 1, training: Optional[ArrayLike] = None
                      ) -> dict[str, float]:
    """MAE, RMSE, MAPE, sMAPE, WAPE, bias and MASE (scaled by the in-sample seasonal naive error)."""
    a = as_array(actual, "actual")
    f = as_array(forecast, "forecast")
    ensure_same_length(a, f, names=["actual", "forecast"])
    e = a - f
    nz = a != 0
    out = {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
           "mape": float(np.mean(np.abs(e[nz] / a[nz]))) if nz.any() else float("nan"),
           "smape": float(np.mean(2 * np.abs(e) / np.where(np.abs(a) + np.abs(f) == 0, 1, np.abs(a) + np.abs(f)))),
           "wape": safe_divide(float(np.sum(np.abs(e))), float(np.sum(np.abs(a)))),
           "bias": float(np.mean(f - a)), "tracking_signal": safe_divide(float(np.sum(-e)), float(np.mean(np.abs(e))) or float("nan"))}
    base = as_array(training, "training") if training is not None else a
    m = ensure_int(seasonal_period, "seasonal_period", minimum=1)
    if len(base) > m:
        scale = float(np.mean(np.abs(base[m:] - base[:-m])))
        out["mase"] = safe_divide(out["mae"], scale)
    return out


def naive_benchmarks(history: ArrayLike, horizon: int, *, seasonal_period: int = 12) -> dict[str, np.ndarray]:
    """Benchmark forecasts every model should beat: naive, seasonal naive, mean and drift."""
    y = as_array(history, "history", min_length=2)
    h = ensure_int(horizon, "horizon", minimum=1)
    m = seasonal_period
    seasonal = np.array([y[len(y) - m + (k % m)] for k in range(h)]) if len(y) >= m else np.full(h, y[-1])
    slope = (y[-1] - y[0]) / (len(y) - 1)
    return {"naive": np.full(h, y[-1]), "seasonal_naive": seasonal, "mean": np.full(h, y.mean()),
            "drift": y[-1] + slope * np.arange(1, h + 1)}


def forecast_rolling_origin(history: ArrayLike, model: Callable[[np.ndarray, int], ArrayLike], *, initial: int,
                              horizon: int = 1, step: int = 1, seasonal_period: int = 1) -> dict[str, Any]:
    """Time-series cross-validation: refit at each origin and score the next ``horizon`` points."""
    y = as_array(history, "history")
    require(initial >= 2 and initial + horizon <= len(y), "initial window and horizon must fit inside the history")
    actuals, preds, origins = [], [], []
    for origin in range(initial, len(y) - horizon + 1, step):
        fc = as_array(model(y[:origin], horizon), "forecast")
        actuals.append(y[origin:origin + horizon])
        preds.append(fc[:horizon])
        origins.append(origin)
    A = np.concatenate(actuals)
    P = np.concatenate(preds)
    return {"origins": origins, "metrics": forecast_error_metrics(A, P, seasonal_period=seasonal_period, training=y[:initial]),
            "errors_by_step": [float(np.mean(np.abs(np.array([a[k] - p[k] for a, p in zip(actuals, preds)]))))
                               for k in range(horizon)]}


def forecast_value_added(actual: ArrayLike, stages: Mapping[str, ArrayLike]) -> list[dict[str, float]]:
    """Forecast value added: how much each process step (statistical, planner override ...) improves WAPE."""
    a = as_array(actual, "actual")
    rows, prev = [], None
    for name, fc in stages.items():
        w = forecast_error_metrics(a, fc)["wape"]
        rows.append({"stage": name, "wape": w, "value_added": None if prev is None else prev - w})
        prev = w
    return rows


def prediction_interval_coverage(actual: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, nominal: float = 0.9) -> dict[str, float]:
    """Empirical coverage and the Winkler interval score."""
    a = as_array(actual, "actual")
    lo = as_array(lower, "lower")
    hi = as_array(upper, "upper")
    ensure_same_length(a, lo, hi, names=["actual", "lower", "upper"])
    inside = (a >= lo) & (a <= hi)
    alpha = 1 - nominal
    width = hi - lo
    penalty = np.where(a < lo, 2 / alpha * (lo - a), 0.0) + np.where(a > hi, 2 / alpha * (a - hi), 0.0)
    return {"coverage": float(inside.mean()), "nominal": nominal, "average_width": float(width.mean()),
            "winkler_score": float(np.mean(width + penalty))}


# =============================================================================
# SECTION 202. ISLAMIC FINANCE INSTRUMENTS
# =============================================================================


def murabaha_schedule(cost_price: float, profit_rate: float, months: int, *, down_payment: float = 0.0,
                      method: str = "flat") -> dict[str, Any]:
    """Cost-plus sale with deferred instalments.

    The profit is fixed at contract inception and does not compound.  ``flat`` spreads the profit
    evenly; ``rule_of_78`` recognises more profit in early instalments (sum-of-digits).
    """
    ensure_positive(cost_price, "cost_price")
    months = ensure_int(months, "months", minimum=1)
    financed = cost_price - down_payment
    require(financed > 0, "down payment must be below the cost price")
    profit = financed * profit_rate * months / 12
    sale_price = financed + profit
    instalment = sale_price / months
    digits = months * (months + 1) / 2
    rows, outstanding = [], sale_price
    for k in range(1, months + 1):
        if method == "flat":
            p = profit / months
        elif method == "rule_of_78":
            p = profit * (months - k + 1) / digits
        else:
            raise ValidationError("method must be 'flat' or 'rule_of_78'")
        outstanding -= instalment
        rows.append({"instalment": k, "payment": instalment, "profit_recognised": p, "cost_recovered": instalment - p,
                     "outstanding_receivable": max(outstanding, 0.0)})
    eff = irr(np.r_[-financed, np.full(months, instalment)]) * 12
    return {"financed_amount": financed, "total_profit": profit, "deferred_sale_price": sale_price, "instalment": instalment,
            "schedule": rows, "equivalent_annual_rate": eff}


def ijara_rentals(asset_cost: float, term_months: int, benchmark_rate: float, *, residual_value: float = 0.0,
                  margin: float = 0.0, ownership_transfer: bool = True) -> dict[str, Any]:
    """Lease (ijara) rentals that recover the asset cost and a return; under ijara wa iqtina the
    residual is a token transfer price at the end."""
    term_months = ensure_int(term_months, "term_months", minimum=1)
    r = (benchmark_rate + margin) / 12
    pv_residual = residual_value / (1 + r) ** term_months if r else residual_value
    rental = annuity_payment(asset_cost - pv_residual, r, term_months) if r else (asset_cost - residual_value) / term_months
    total = rental * term_months
    return {"monthly_rental": rental, "total_rentals": total, "residual_value": residual_value,
            "return_component": total + residual_value - asset_cost, "ownership_transfer": ownership_transfer,
            "lessor_bears_ownership_risk": True}


def diminishing_musharaka(property_value: float, client_equity: float, term_months: int, rental_rate: float) -> dict[str, Any]:
    """Co-ownership home finance: the client buys the bank's units monthly and pays rent on the bank's share."""
    ensure_positive(property_value, "property_value")
    term_months = ensure_int(term_months, "term_months", minimum=1)
    bank_share = property_value - client_equity
    require(bank_share > 0, "client equity must be below the property value")
    r = rental_rate / 12
    total_payment = annuity_payment(bank_share, r, term_months)
    rows, bank = [], bank_share
    for m in range(1, term_months + 1):
        rent = bank * r
        acquisition = total_payment - rent
        bank -= acquisition
        rows.append({"month": m, "rent": rent, "unit_purchase": acquisition, "bank_share_value": max(bank, 0.0),
                     "client_ownership": 1 - max(bank, 0.0) / property_value})
    return {"monthly_payment": total_payment, "total_rent": sum(r_["rent"] for r_ in rows), "schedule": rows}


def sukuk_ijara_pricing(face: float, periodic_rental_rate: float, years: int, market_yield: float, *, frequency: int = 2) -> dict[str, float]:
    """Price an asset-backed ijara sukuk whose periodic distributions come from lease rentals."""
    n = ensure_int(years * frequency, "periods", minimum=1)
    dist = face * periodic_rental_rate / frequency
    y = market_yield / frequency
    cfs = np.full(n, dist)
    cfs[-1] += face
    t = np.arange(1, n + 1)
    price = float(np.sum(cfs / (1 + y) ** t))
    duration = float(np.sum(t * cfs / (1 + y) ** t) / price / frequency)
    return {"price": price, "price_per_100": price / face * 100, "macaulay_duration": duration,
            "modified_duration": duration / (1 + y), "periodic_distribution": dist}


def mudaraba_profit_sharing(capital: float, period_profit: float, *, investor_share: float, manager_share: Optional[float] = None,
                            loss_absorbed_by_capital: bool = True) -> dict[str, float]:
    """Split a mudaraba profit by pre-agreed ratios; financial losses fall on the capital provider."""
    ensure_probability(investor_share, "investor_share")
    ms = 1 - investor_share if manager_share is None else manager_share
    require(abs(investor_share + ms - 1) < 1e-9, "shares must sum to 1")
    if period_profit >= 0:
        return {"investor": period_profit * investor_share, "manager": period_profit * ms,
                "investor_return_on_capital": period_profit * investor_share / capital, "capital_loss": 0.0}
    loss = -period_profit
    return {"investor": -loss if loss_absorbed_by_capital else 0.0, "manager": 0.0,
            "investor_return_on_capital": -loss / capital if loss_absorbed_by_capital else 0.0, "capital_loss": loss}


def shariah_screen(company: Mapping[str, float], *, debt_limit: float = 0.33, cash_limit: float = 0.33,
                   receivables_limit: float = 0.49, impermissible_income_limit: float = 0.05,
                   denominator: str = "market_cap") -> dict[str, Any]:
    """AAOIFI/index-style financial ratio screens. ``company`` supplies debt, cash, receivables,
    impermissible_income, revenue and the denominator (market capitalisation or total assets)."""
    denom = float(company.get(denominator, 0.0))
    require(denom > 0, f"company needs a positive '{denominator}'")
    tests = {
        "debt": (float(company.get("debt", 0.0)) / denom, debt_limit),
        "cash_and_interest_bearing": (float(company.get("cash", 0.0)) / denom, cash_limit),
        "receivables": (float(company.get("receivables", 0.0)) / denom, receivables_limit),
        "impermissible_income": (safe_divide(float(company.get("impermissible_income", 0.0)), float(company.get("revenue", 0.0)), 0.0),
                                 impermissible_income_limit),
    }
    results = {k: {"ratio": v, "limit": lim, "pass": v < lim} for k, (v, lim) in tests.items()}
    purification = float(company.get("impermissible_income", 0.0)) / float(company.get("shares_outstanding", 1.0))
    return {"tests": results, "compliant": all(r["pass"] for r in results.values()),
            "dividend_purification_per_share": purification}


# =============================================================================
# SECTION 203. MICROFINANCE PORTFOLIO METRICS
# =============================================================================


def portfolio_at_risk(loans: Sequence[Mapping[str, Any]], *, thresholds: Sequence[int] = (1, 30, 90)) -> dict[str, Any]:
    """PAR-n: outstanding balance of loans with any instalment overdue more than n days, over the gross portfolio."""
    gross = sum(float(l["outstanding"]) for l in loans)
    require(gross > 0, "portfolio must have outstanding balances")
    par = {}
    for n in thresholds:
        at_risk = sum(float(l["outstanding"]) for l in loans if int(l.get("days_overdue", 0)) >= n)
        par[f"par_{n}"] = at_risk / gross
    return {"gross_loan_portfolio": gross, "active_borrowers": len(loans), **par,
            "average_loan_size": gross / len(loans)}


def microfinance_sustainability(*, financial_revenue: float, financial_expense: float, loan_loss_provision: float,
                                operating_expense: float, average_portfolio: float, average_equity: float,
                                average_assets: float, inflation: float = 0.0, subsidies: float = 0.0,
                                market_cost_of_funds: Optional[float] = None, average_borrowings: float = 0.0) -> dict[str, float]:
    """Operational and financial self-sufficiency, yield, efficiency and adjusted returns."""
    oss = safe_divide(financial_revenue, financial_expense + loan_loss_provision + operating_expense)
    inflation_adj = average_equity * inflation
    subsidy_adj = 0.0
    if market_cost_of_funds is not None:
        subsidy_adj = max(average_borrowings * market_cost_of_funds - financial_expense, 0.0)
    fss = safe_divide(financial_revenue - subsidies,
                      financial_expense + loan_loss_provision + operating_expense + inflation_adj + subsidy_adj)
    net = financial_revenue - financial_expense - loan_loss_provision - operating_expense
    return {"operational_self_sufficiency": oss, "financial_self_sufficiency": fss,
            "portfolio_yield": safe_divide(financial_revenue, average_portfolio),
            "operating_expense_ratio": safe_divide(operating_expense, average_portfolio),
            "return_on_assets": safe_divide(net, average_assets), "return_on_equity": safe_divide(net, average_equity),
            "adjusted_return_on_assets": safe_divide(net - inflation_adj - subsidy_adj - subsidies, average_assets)}


def flat_to_effective_rate(principal: float, flat_rate: float, months: int, *, upfront_fee: float = 0.0,
                           compulsory_savings: float = 0.0) -> dict[str, float]:
    """Effective APR and EIR of a flat-rate microloan, including fees and compulsory savings held back."""
    months = ensure_int(months, "months", minimum=1)
    interest = principal * flat_rate * months / 12
    instalment = (principal + interest) / months
    received = principal - upfront_fee - compulsory_savings
    cfs = np.r_[-received, np.full(months, instalment)]
    cfs[-1] -= compulsory_savings  # savings returned at the end
    monthly = irr(cfs)
    return {"instalment": instalment, "net_disbursed": received, "monthly_effective_rate": monthly,
            "apr": monthly * 12, "effective_annual_rate": (1 + monthly) ** 12 - 1}


def loan_officer_productivity(officers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Caseload, portfolio size and PAR30 per loan officer, ranked by quality-adjusted portfolio."""
    out = []
    for o in officers:
        loans = o.get("loans", [])
        gross = sum(float(l["outstanding"]) for l in loans)
        par30 = sum(float(l["outstanding"]) for l in loans if int(l.get("days_overdue", 0)) >= 30)
        out.append({"officer": o["name"], "borrowers": len(loans), "portfolio": gross, "par_30": safe_divide(par30, gross, 0.0),
                    "quality_adjusted_portfolio": gross - 2 * par30})
    return sorted(out, key=lambda r: -r["quality_adjusted_portfolio"])


def group_lending_repayment_probability(individual_repayment_probs: Sequence[float], *, joint_liability_cover: int = 1) -> dict[str, float]:
    """Probability a joint-liability group repays in full when members can cover up to ``joint_liability_cover`` defaulters."""
    p = np.array([ensure_probability(x, "repayment probability") for x in individual_repayment_probs])
    n = len(p)
    require(n >= 2, "a group needs at least two members")
    # Poisson-binomial distribution of the number of defaulters by dynamic programming.
    dist = np.zeros(n + 1)
    dist[0] = 1.0
    for q in 1 - p:
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= 1 - q
    covered = float(dist[: joint_liability_cover + 1].sum())
    return {"probability_all_repay_individually": float(np.prod(p)), "probability_group_repays": covered,
            "expected_defaulters": float(np.sum(1 - p))}


# =============================================================================
# SECTION 204. ROTATING SAVINGS GROUPS (CHAMAS AND ROSCAS)
# =============================================================================


def rosca_schedule(members: Sequence[str], contribution: float, *, order: Optional[Sequence[str]] = None,
                   frequency_per_year: int = 12, member_rate: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Payout rota for a rotating savings group and each member's implicit borrowing or saving.

    Early recipients effectively borrow from later ones.  With an opportunity ``member_rate`` per member
    (annual), the NPV of participation shows who gains from their position in the rota.
    """
    n = len(members)
    require(n >= 2, "a ROSCA needs at least two members")
    rota = list(order or members)
    require(sorted(rota) == sorted(members), "order must be a permutation of members")
    pot = contribution * n
    rows = []
    for k, m in enumerate(rota):
        r = (member_rate or {}).get(m, 0.0) / frequency_per_year
        flows = np.full(n, -contribution)
        flows[k] += pot
        npv_val = float(np.sum(flows / (1 + r) ** np.arange(n)))
        position = "borrower" if k < (n - 1) / 2 else "saver" if k > (n - 1) / 2 else "neutral"
        rows.append({"round": k + 1, "member": m, "receives": pot, "npv_of_participation": npv_val, "position": position,
                     "net_borrowed_at_payout": pot - contribution * (k + 1)})
    return {"pot_size": pot, "rounds": n, "duration_years": n / frequency_per_year, "schedule": rows}


def chama_investment_ledger(contributions: Sequence[Mapping[str, Any]], *, investment_return: float = 0.0,
                            periods_per_year: int = 12) -> dict[str, Any]:
    """Unitised ledger for an investment group: each contribution buys units at the current NAV per unit."""
    units: dict[str, float] = defaultdict(float)
    nav, total_units, history = 0.0, 0.0, []
    g = (1 + investment_return) ** (1 / periods_per_year) - 1
    by_period: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for c in contributions:
        by_period[int(c["period"])].append(c)
    for period in sorted(by_period):
        nav *= 1 + g
        price = nav / total_units if total_units > 0 else 1.0
        for c in by_period[period]:
            amount = float(c["amount"])
            if amount >= 0:
                u = amount / price
            else:
                u = amount / price  # withdrawal redeems units at NAV
                require(units[c["member"]] + u >= -1e-9, f"{c['member']} cannot withdraw more than they own")
            units[c["member"]] += u
            total_units += u
            nav += amount
        history.append({"period": period, "nav": nav, "units": total_units, "unit_price": nav / total_units if total_units else 1.0})
    price = nav / total_units if total_units else 1.0
    members = [{"member": m, "units": u, "value": u * price, "share": safe_divide(u, total_units, 0.0)} for m, u in units.items()]
    return {"nav": nav, "unit_price": price, "members": sorted(members, key=lambda r: -r["value"]), "history": history}


def table_banking_loan(principal: float, monthly_rate: float, months: int, *, method: str = "reducing") -> dict[str, Any]:
    """Loans from a group's pooled savings, on a flat or reducing-balance basis."""
    months = ensure_int(months, "months", minimum=1)
    if method == "flat":
        interest = principal * monthly_rate * months
        pmt = (principal + interest) / months
    elif method == "reducing":
        pmt = annuity_payment(principal, monthly_rate, months)
        interest = pmt * months - principal
    else:
        raise ValidationError("method must be 'flat' or 'reducing'")
    return {"monthly_payment": pmt, "total_interest": interest, "total_repaid": principal + interest,
            "interest_to_group_pool": interest}


# =============================================================================
# SECTION 205. PERSONAL NET WORTH AND BALANCE SHEET
# =============================================================================


def personal_balance_sheet(assets: Sequence[Mapping[str, Any]], liabilities: Sequence[Mapping[str, Any]], *,
                           annual_income: Optional[float] = None, annual_expenses: Optional[float] = None,
                           age: Optional[int] = None) -> dict[str, Any]:
    """Net worth with liquidity tiers and the standard household ratios."""
    tiers = {"cash": 0.0, "investments": 0.0, "retirement": 0.0, "property": 0.0, "business": 0.0, "personal": 0.0, "other": 0.0}
    for a in assets:
        kind = str(a.get("type", "other"))
        tiers[kind if kind in tiers else "other"] += float(a["value"])
    total_assets = sum(tiers.values())
    debt_kinds: dict[str, float] = defaultdict(float)
    monthly_debt_payments = 0.0
    for l in liabilities:
        debt_kinds[str(l.get("type", "other"))] += float(l["balance"])
        monthly_debt_payments += float(l.get("monthly_payment", 0.0))
    total_liabilities = float(sum(debt_kinds.values()))
    net = total_assets - total_liabilities
    out: dict[str, Any] = {"assets_by_type": tiers, "liabilities_by_type": dict(debt_kinds), "total_assets": total_assets,
                           "total_liabilities": total_liabilities, "net_worth": net,
                           "liquid_net_worth": tiers["cash"] + tiers["investments"] - debt_kinds.get("credit_card", 0.0),
                           "debt_to_assets": safe_divide(total_liabilities, total_assets, 0.0),
                           "solvency_ratio": safe_divide(net, total_assets, 0.0)}
    if annual_expenses:
        out["emergency_months"] = safe_divide(tiers["cash"], annual_expenses / 12)
    if annual_income:
        out["debt_service_ratio"] = monthly_debt_payments * 12 / annual_income
        out["net_worth_to_income"] = net / annual_income
        if age is not None:
            # Stanley and Danko "expected net worth" benchmark: age x income / 10.
            expected = age * annual_income / 10
            out["expected_net_worth_benchmark"] = expected
            out["wealth_accumulator_status"] = ("prodigious" if net >= 2 * expected else "average" if net >= 0.5 * expected
                                                else "under")
    return out


def net_worth_trend(snapshots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Change in net worth over time, split into saving contributions and market growth when flows are supplied."""
    require(len(snapshots) >= 2, "at least two snapshots are needed")
    snaps = sorted(snapshots, key=lambda s: str(s["date"]))
    rows = []
    for prev, cur in zip(snaps[:-1], snaps[1:]):
        change = float(cur["net_worth"]) - float(prev["net_worth"])
        saved = float(cur.get("net_contributions", 0.0))
        rows.append({"from": str(prev["date"]), "to": str(cur["date"]), "change": change, "from_saving": saved,
                     "from_growth_and_other": change - saved,
                     "growth_rate": safe_divide(change - saved, float(prev["net_worth"]), float("nan"))})
    first, last = float(snaps[0]["net_worth"]), float(snaps[-1]["net_worth"])
    years = max((pd.Timestamp(snaps[-1]["date"]) - pd.Timestamp(snaps[0]["date"])).days / 365.25, 1e-9)
    cagr = (last / first) ** (1 / years) - 1 if first > 0 and last > 0 else float("nan")
    return {"periods": rows, "total_change": last - first, "annualised_growth": cagr}


def financial_independence_number(annual_expenses: float, *, withdrawal_rate: float = 0.04, current_assets: float = 0.0,
                                  annual_savings: float = 0.0, real_return: float = 0.04) -> dict[str, Any]:
    """Assets needed to live off a portfolio and the years to reach it at the current saving pace."""
    target = ensure_positive(annual_expenses, "annual_expenses") / ensure_positive(withdrawal_rate, "withdrawal_rate")
    if current_assets >= target:
        return {"target": target, "years_to_target": 0.0, "progress": current_assets / target}
    if annual_savings <= 0 and real_return <= 0:
        return {"target": target, "years_to_target": float("inf"), "progress": current_assets / target}
    r = real_return
    if abs(r) < EPSILON:
        years = (target - current_assets) / annual_savings
    else:
        # Solve A*(1+r)^n + S*((1+r)^n - 1)/r = target for n.
        years = math.log((target * r + annual_savings) / (current_assets * r + annual_savings)) / math.log(1 + r)
    return {"target": target, "years_to_target": years, "progress": current_assets / target}
