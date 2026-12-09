"""Gig income, mobile money float, energy appraisal, subscriber survival and extended reference checks.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sstats

from .corporate_finance import (
    ShareClass,
    cvp_analysis,
    liquidation_waterfall,
    order_quantity_plan,
)
from .corporate_operations import (
    aggregate_loss_summary,
    discretise_severity,
    panjer_recursion,
)
from .foundations import (
    ArrayLike,
    as_array,
    discounted_payback_period,
    ensure_int,
    ensure_positive,
    ensure_same_length,
    irr,
    npv,
    require,
    safe_divide,
)
from .personal_finance import (
    grat_remainder,
    social_security_claiming_factor,
)
from .research_extensions import (
    _check,
    run_reference_checks,
)
from .tax_inclusive_finance import (
    TaxSchedule,
    flat_to_effective_rate,
    group_lending_repayment_probability,
    murabaha_schedule,
    schedule_tax,
    sukuk_ijara_pricing,
)

# =============================================================================
# SECTION 218. GIG AND SELF-EMPLOYED INCOME ANALYSIS
# =============================================================================


def gig_trip_profitability(trips: Sequence[Mapping[str, Any]], *, cost_per_km: float, platform_commission: float = 0.25,
                           hourly_floor: Optional[float] = None) -> dict[str, Any]:
    """Net earnings of ride-hailing or delivery work after commission and vehicle running costs.

    Each trip: ``fare``, ``km`` (including dead kilometres to the pickup), ``minutes`` and optional ``tip``
    and ``hour`` (0-23) so earnings can be compared by time of day.
    """
    require(len(trips) > 0, "at least one trip is required")
    rows = []
    for t in trips:
        fare = float(t["fare"])
        km = float(t.get("km", 0.0))
        minutes = max(float(t.get("minutes", 0.0)), 1e-9)
        tip = float(t.get("tip", 0.0))
        net = fare * (1 - platform_commission) + tip - km * cost_per_km
        rows.append({"hour": t.get("hour"), "gross": fare + tip, "net": net, "km": km, "minutes": minutes,
                     "net_per_hour": net / minutes * 60, "net_per_km": safe_divide(net, km, float("nan"))})
    df = pd.DataFrame(rows)
    hours = float(df["minutes"].sum()) / 60
    out: dict[str, Any] = {"trips": len(rows), "gross_earnings": float(df["gross"].sum()), "net_earnings": float(df["net"].sum()),
                           "hours": hours, "net_per_hour": safe_divide(float(df["net"].sum()), hours),
                           "net_per_km": safe_divide(float(df["net"].sum()), float(df["km"].sum())),
                           "commission_paid": float(sum(float(t["fare"]) for t in trips) * platform_commission),
                           "vehicle_costs": float(df["km"].sum() * cost_per_km),
                           "loss_making_trips": int((df["net"] < 0).sum())}
    if df["hour"].notna().any():
        by_hour = df.dropna(subset=["hour"]).groupby("hour").agg(net=("net", "sum"), minutes=("minutes", "sum"))
        by_hour["net_per_hour"] = by_hour["net"] / by_hour["minutes"] * 60
        out["by_hour"] = by_hour.reset_index().to_dict(orient="records")
        out["best_hours"] = by_hour["net_per_hour"].sort_values(ascending=False).head(3).index.tolist()
    if hourly_floor is not None:
        out["meets_hourly_floor"] = out["net_per_hour"] >= hourly_floor
    return out


def vehicle_cost_per_km(*, purchase_price: float, resale_value: float, years_owned: float, km_per_year: float,
                        fuel_price: float, litres_per_100km: float, insurance_per_year: float, maintenance_per_km: float,
                        financing_rate: float = 0.0, licences_per_year: float = 0.0) -> dict[str, float]:
    """Full running cost per kilometre, splitting fixed and variable costs."""
    km_total = ensure_positive(km_per_year, "km_per_year") * ensure_positive(years_owned, "years_owned")
    depreciation = (purchase_price - resale_value) / km_total
    capital_cost = purchase_price * financing_rate * years_owned / km_total
    fuel = fuel_price * litres_per_100km / 100
    fixed = (insurance_per_year + licences_per_year) / km_per_year
    total = depreciation + capital_cost + fuel + fixed + maintenance_per_km
    return {"depreciation": depreciation, "capital_cost": capital_cost, "fuel": fuel, "insurance_and_licences": fixed,
            "maintenance": maintenance_per_km, "total_per_km": total, "variable_per_km": fuel + maintenance_per_km,
            "annual_total": total * km_per_year}


def self_employed_profit_and_loss(income: Sequence[Mapping[str, Any]], expenses: Sequence[Mapping[str, Any]], *,
                                  home_office_share: float = 0.0, vehicle_business_share: float = 1.0) -> dict[str, Any]:
    """Business profit with mixed-use costs apportioned between business and private use."""
    revenue = sum(float(i["amount"]) for i in income)
    lines: dict[str, float] = defaultdict(float)
    for e in expenses:
        category = str(e.get("category", "other"))
        amount = float(e["amount"])
        if category == "home":
            amount *= home_office_share
        elif category == "vehicle":
            amount *= vehicle_business_share
        elif category == "personal":
            amount = 0.0
        lines[category] += amount
    allowable = float(sum(lines.values()))
    profit = revenue - allowable
    return {"revenue": revenue, "allowable_expenses": dict(lines), "total_allowable": allowable, "profit": profit,
            "profit_margin": safe_divide(profit, revenue, 0.0)}


# =============================================================================
# SECTION 219. MOBILE MONEY AGENT FLOAT MANAGEMENT
# =============================================================================


def agent_float_requirements(transactions: Sequence[Mapping[str, Any]], *, service_level: float = 0.95,
                             rebalance_cost: float = 0.0) -> dict[str, Any]:
    """Opening e-float and cash an agent needs to serve a day's deposits and withdrawals.

    A customer deposit (cash in) consumes the agent's e-float and adds cash; a withdrawal (cash out)
    consumes cash and adds e-float.  Each transaction: ``day``, ``type`` ("deposit"/"withdrawal"), ``amount``
    and optional ``time`` for ordering within the day.
    """
    require(len(transactions) > 0, "no transactions supplied")
    df = pd.DataFrame(list(transactions))
    for col in ("day", "type", "amount"):
        require(col in df.columns, f"transactions need a '{col}' column")
    if "time" not in df.columns:
        df["time"] = range(len(df))
    need_float, need_cash, rows = [], [], []
    for day, g in df.sort_values(["day", "time"]).groupby("day"):
        sign = np.where(g["type"].str.lower() == "deposit", 1.0, -1.0)
        amounts = g["amount"].astype(float).to_numpy()
        float_path = np.cumsum(-sign * amounts)  # e-float falls on deposits
        cash_path = np.cumsum(sign * amounts)
        f_need = max(-float(float_path.min()), 0.0)
        c_need = max(-float(cash_path.min()), 0.0)
        need_float.append(f_need)
        need_cash.append(c_need)
        rows.append({"day": day, "deposits": float(amounts[sign > 0].sum()), "withdrawals": float(amounts[sign < 0].sum()),
                     "peak_float_needed": f_need, "peak_cash_needed": c_need, "net_cash_change": float(cash_path[-1])})
    q = service_level * 100
    return {"days": rows, "recommended_opening_float": float(np.percentile(need_float, q)),
            "recommended_opening_cash": float(np.percentile(need_cash, q)),
            "average_daily_deposits": float(np.mean([r["deposits"] for r in rows])),
            "average_daily_withdrawals": float(np.mean([r["withdrawals"] for r in rows])),
            "days_needing_rebalance": int(sum(1 for f, c in zip(need_float, need_cash) if f > 0 and c > 0)),
            "estimated_rebalance_cost": rebalance_cost * len(rows)}


def agent_commission_income(transactions: Sequence[Mapping[str, Any]], tariff: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Commission earned under a tiered tariff (``min``, ``max``, ``deposit``, ``withdrawal`` per band)."""
    bands = sorted(tariff, key=lambda b: b["min"])
    total = 0.0
    by_type: dict[str, float] = defaultdict(float)
    unmatched = 0
    for t in transactions:
        amount = float(t["amount"])
        kind = str(t["type"]).lower()
        band = next((b for b in bands if b["min"] <= amount <= b["max"]), None)
        if band is None or kind not in band:
            unmatched += 1
            continue
        c = float(band[kind])
        total += c
        by_type[kind] += c
    return {"total_commission": total, "by_type": dict(by_type), "transactions_outside_tariff": unmatched,
            "average_commission": safe_divide(total, len(transactions) - unmatched, 0.0)}


def agent_float_return(commission_income: float, average_float: float, average_cash: float, *, days: int = 30,
                       operating_costs: float = 0.0) -> dict[str, float]:
    """Return on the working capital an agent ties up in e-float and cash."""
    capital = average_float + average_cash
    net = commission_income - operating_costs
    period_return = safe_divide(net, capital, 0.0)
    return {"working_capital": capital, "net_income": net, "period_return": period_return,
            "annualised_return": (1 + period_return) ** (365 / days) - 1 if period_return > -1 else -1.0}


# =============================================================================
# SECTION 220. ENERGY INVESTMENT APPRAISAL
# =============================================================================


def levelised_cost_of_energy(*, capex: float, annual_opex: float, annual_output_kwh: float, years: int, discount_rate: float,
                             degradation: float = 0.005, fuel_cost_per_kwh: float = 0.0, opex_escalation: float = 0.0) -> dict[str, float]:
    """LCOE: discounted lifetime cost divided by discounted lifetime energy."""
    years = ensure_int(years, "years", minimum=1)
    t = np.arange(1, years + 1)
    output = annual_output_kwh * (1 - degradation) ** (t - 1)
    costs = annual_opex * (1 + opex_escalation) ** (t - 1) + output * fuel_cost_per_kwh
    disc = (1.0 + discount_rate) ** -t.astype(float)
    pv_costs = capex + float(np.sum(costs * disc))
    pv_energy = float(np.sum(output * disc))
    return {"lcoe": pv_costs / pv_energy, "pv_costs": pv_costs, "pv_energy_kwh": pv_energy, "lifetime_output_kwh": float(output.sum())}


def solar_system_appraisal(*, system_kw: float, cost_per_kw: float, yield_kwh_per_kw: float, tariff: float,
                           self_consumption: float = 0.7, export_tariff: float = 0.0, tariff_escalation: float = 0.03,
                           degradation: float = 0.005, years: int = 25, discount_rate: float = 0.08,
                           annual_maintenance: float = 0.0, battery_cost: float = 0.0, battery_replacement_year: Optional[int] = None,
                           generator_fuel_saving: float = 0.0) -> dict[str, Any]:
    """Cash flows, payback, NPV and IRR of a rooftop solar system against grid (and generator) costs."""
    capex = system_kw * cost_per_kw + battery_cost
    years = ensure_int(years, "years", minimum=1)
    rows, cfs = [], [-capex]
    for y in range(1, years + 1):
        output = system_kw * yield_kwh_per_kw * (1 - degradation) ** (y - 1)
        price = tariff * (1 + tariff_escalation) ** (y - 1)
        savings = output * self_consumption * price + output * (1 - self_consumption) * export_tariff
        savings += generator_fuel_saving * (1 + tariff_escalation) ** (y - 1)
        cost = annual_maintenance + (battery_cost if battery_replacement_year == y else 0.0)
        cfs.append(savings - cost)
        rows.append({"year": y, "output_kwh": output, "savings": savings, "costs": cost, "net": savings - cost})
    cumulative, payback = -capex, None
    for r in rows:
        prev = cumulative
        cumulative += r["net"]
        if payback is None and cumulative >= 0 and r["net"] > 0:
            payback = r["year"] - 1 + (-prev / r["net"])
    lcoe = levelised_cost_of_energy(capex=capex, annual_opex=annual_maintenance, annual_output_kwh=system_kw * yield_kwh_per_kw,
                                    years=years, discount_rate=discount_rate, degradation=degradation)["lcoe"]
    return {"capex": capex, "years": rows, "payback_years": payback, "npv": npv(discount_rate, cfs), "irr": irr(cfs),
            "lcoe": lcoe, "grid_tariff": tariff, "cheaper_than_grid": lcoe < tariff}


def energy_efficiency_payback(upgrade_cost: float, annual_kwh_saved: float, tariff: float, *, life_years: int = 10,
                              discount_rate: float = 0.08, tariff_escalation: float = 0.0) -> dict[str, float]:
    """Simple and discounted payback of an efficiency upgrade (lighting, motors, insulation)."""
    life_years = ensure_int(life_years, "life_years", minimum=1)
    savings = np.array([annual_kwh_saved * tariff * (1 + tariff_escalation) ** (y - 1) for y in range(1, life_years + 1)])
    cfs = np.r_[-upgrade_cost, savings]
    return {"annual_saving_year1": float(savings[0]), "simple_payback_years": safe_divide(upgrade_cost, float(savings[0])),
            "discounted_payback_years": discounted_payback_period(cfs, discount_rate), "npv": npv(discount_rate, cfs),
            "cost_of_saved_energy": upgrade_cost / float(np.sum(annual_kwh_saved * (1.0 + discount_rate) ** -np.arange(1.0, life_years + 1)))}


# =============================================================================
# SECTION 221. SUBSCRIBER SURVIVAL ANALYSIS
# =============================================================================


def subscriber_survival_curve(durations: ArrayLike, churned: ArrayLike) -> pd.DataFrame:
    """Kaplan-Meier survival of subscribers with Greenwood confidence bands.

    ``durations`` are tenures (in months) and ``churned`` is 1 if the subscriber cancelled, 0 if still active
    (right-censored).
    """
    d = as_array(durations, "durations")
    e = as_array(churned, "churned")
    ensure_same_length(d, e, names=["durations", "churned"])
    require(np.all(d >= 0), "durations must be non-negative")
    times = np.unique(d[e == 1])
    surv, var_sum, rows = 1.0, 0.0, []
    for t in times:
        at_risk = int(np.sum(d >= t))
        events = int(np.sum((d == t) & (e == 1)))
        if at_risk == 0:
            continue
        surv *= 1 - events / at_risk
        if at_risk > events:
            var_sum += events / (at_risk * (at_risk - events))
        se = surv * math.sqrt(var_sum)
        rows.append({"tenure": float(t), "at_risk": at_risk, "churned": events, "survival": surv,
                     "lower_95": max(surv - 1.96 * se, 0.0), "upper_95": min(surv + 1.96 * se, 1.0)})
    return pd.DataFrame(rows)


def median_subscriber_lifetime(curve: pd.DataFrame) -> Optional[float]:
    """First tenure at which survival falls to 50% or below (None if never reached)."""
    hit = curve[curve["survival"] <= 0.5]
    return float(hit["tenure"].iloc[0]) if len(hit) else None


def restricted_mean_lifetime(curve: pd.DataFrame, horizon: float) -> float:
    """Area under the survival step function up to ``horizon`` (expected tenure capped at the horizon)."""
    area, last_t, last_s = 0.0, 0.0, 1.0
    for _, r in curve.iterrows():
        t = min(float(r["tenure"]), horizon)
        area += (t - last_t) * last_s
        last_t, last_s = t, float(r["survival"])
        if t >= horizon:
            break
    if last_t < horizon:
        area += (horizon - last_t) * last_s
    return area


def compare_survival_groups(durations: ArrayLike, churned: ArrayLike, groups: Sequence[Any]) -> dict[str, Any]:
    """Log-rank test that churn differs between plans, channels or cohorts."""
    d = as_array(durations, "durations")
    e = as_array(churned, "churned")
    g = np.asarray(list(groups), dtype=object)
    require(len(g) == len(d), "groups must match durations")
    labels = sorted(set(g.tolist()), key=str)
    require(len(labels) >= 2, "need at least two groups")
    times = np.unique(d[e == 1])
    observed = {l: 0.0 for l in labels}
    expected = {l: 0.0 for l in labels}
    k = len(labels)
    V = np.zeros((k, k))
    for t in times:
        n = np.array([np.sum((d >= t) & (g == l)) for l in labels], dtype=float)
        o = np.array([np.sum((d == t) & (e == 1) & (g == l)) for l in labels], dtype=float)
        N, O = n.sum(), o.sum()
        if N <= 1:
            continue
        exp = O * n / N
        for i, l in enumerate(labels):
            observed[l] += o[i]
            expected[l] += exp[i]
        factor = O * (N - O) / (N ** 2 * (N - 1))
        V += factor * (np.diag(n * N) - np.outer(n, n))
    diff = np.array([observed[l] - expected[l] for l in labels])[:-1]
    stat = float(diff @ np.linalg.pinv(V[:-1, :-1]) @ diff)
    p = float(sstats.chi2.sf(stat, k - 1))
    return {"groups": [{"group": l, "observed_churn": observed[l], "expected_churn": expected[l]} for l in labels],
            "chi_square": stat, "degrees_of_freedom": k - 1, "p_value": p, "different": p < 0.05}


# =============================================================================
# SECTION 222. EXTENDED REFERENCE CHECKS
# =============================================================================


def run_extended_reference_checks() -> dict[str, Any]:
    """Reference checks for the planning, corporate and actuarial sections.

    Expected values are closed forms, statutory tables or hand-worked textbook
    examples, independent of the code under test.
    """
    us_2025 = TaxSchedule.from_pairs("US single 2025", [(0, 0.10), (11_925, 0.12), (48_475, 0.22), (103_350, 0.24),
                                                         (197_300, 0.32), (250_525, 0.35), (626_350, 0.37)])
    exponential_sev = discretise_severity("exponential", {"scale": 1000.0}, unit=50.0, max_units=4000)
    poisson_pmf = panjer_recursion("poisson", {"lam": 2.0}, exponential_sev, max_loss=4000)
    waterfall = liquidation_waterfall(30e6, [ShareClass("common", 8e6, is_preferred=False),
                                             ShareClass("series_a", 2e6, invested=5e6),
                                             ShareClass("series_b", 1e6, invested=10e6, seniority=1, participating=True)])
    payouts = {d["class"]: d["payout"] for d in waterfall["distributions"]}
    km = subscriber_survival_curve([1, 2, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1])
    grat = grat_remainder(1_000_000, 2, 0.05, 0.12)
    checks = [
        _check("US 2025 single tax on 85,000 taxable", schedule_tax(85_000, us_2025)["tax"], 13_614.0, 1e-6,
               "IRS 2025 rate schedule, worked by hand"),
        _check("Social Security factor claiming at 62 (FRA 67)", social_security_claiming_factor(62, 67), 0.70, 1e-12,
               "SSA early retirement reduction: 5/9% x 36 + 5/12% x 24"),
        _check("Social Security factor claiming at 70 (FRA 67)", social_security_claiming_factor(70, 67), 1.24, 1e-12,
               "SSA delayed retirement credit of 8% a year"),
        _check("EOQ D=1200, S=100, H=6", order_quantity_plan(1200, 100, 6)["eoq"], 200.0, 1e-9, "sqrt(2DS/H)"),
        _check("Break-even units P=50, V=30, F=100k", cvp_analysis(50, 30, 100_000)["breakeven_units"], 5000.0, 1e-9, "F/(P-V)"),
        _check("Zeroed-out GRAT annuity, 1m, 2y, 5%", grat["first_annuity_payment"], 1_000_000 / (1 / 1.05 + 1 / 1.05 ** 2), 1e-6,
               "annuity whose PV equals the principal"),
        _check("Compound Poisson mean, lam=2, mean severity 1000", aggregate_loss_summary(poisson_pmf, 50.0)["mean"], 2000.0, 5.0,
               "E[S] = E[N] E[X] (discretisation tolerance)"),
        _check("Waterfall at 30m: participating series B payout", payouts["series_b"], 10e6 + 15e6 / 9, 1e-3,
               "preference 10m plus 1/9 of the 15m residual"),
        _check("Kaplan-Meier S(3) for a six-subscriber sample", float(km.loc[km["tenure"] == 3, "survival"].iloc[0]),
               (5 / 6) * (4 / 5) * (2 / 3), 1e-12, "product-limit estimator by hand"),
        _check("Group repayment, 5 members at 90%, cover 1 default",
               group_lending_repayment_probability([0.9] * 5)["probability_group_repays"], 0.9 ** 5 + 5 * 0.1 * 0.9 ** 4, 1e-12,
               "binomial probability of at most one default"),
        _check("Murabaha total profit, 10,000 at 10% flat over 12 months",
               murabaha_schedule(10_000, 0.10, 12)["total_profit"], 1000.0, 1e-9, "cost x rate x term"),
        _check("Ijara sukuk priced at its distribution rate", sukuk_ijara_pricing(100, 0.06, 7, 0.06)["price"], 100.0, 1e-9,
               "a bond priced at its coupon yield trades at par"),
        _check("Flat-rate loan instalment, 10,000 at 20% flat over 12 months",
               flat_to_effective_rate(10_000, 0.20, 12)["instalment"], 1_000.0, 1e-9, "(P + P r n) / n"),
    ]
    passed = sum(c.passed for c in checks)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


def run_all_reference_checks() -> dict[str, Any]:
    """Core and extended reference checks combined."""
    core = run_reference_checks()
    extended = run_extended_reference_checks()
    checks = list(core["checks"]) + list(extended["checks"])
    passed = sum(c.passed for c in checks)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks,
            "core": {"passed": core["passed"], "total": core["total"]},
            "extended": {"passed": extended["passed"], "total": extended["total"]}}
