"""Wealth planning, private equity, real estate, banking, ESG, corporate finance, FP&A and data import.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import enum
import math
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .enterprise import (
    NotificationPriority,
    NotificationService,
    rows_to_csv,
)
from .foundations import (
    EPSILON,
    ArrayLike,
    InsufficientDataError,
    NotFoundError,
    ResultBase,
    ValidationError,
    annuity_payment,
    as_array,
    clamp,
    ensure_int,
    ensure_positive,
    ensure_same_length,
    fv_annuity,
    irr,
    logger,
    parse_date,
    pct_change,
    require,
    safe_divide,
    xirr,
    zscore,
)
from .market import (
    MarketDataProvider,
    analyze_equity,
    get_market_data_provider,
    ohlc_frame,
    parse_currency_pair,
    relative_volume,
    rsi,
    sma,
)
from .portfolio import (
    Holding,
    Portfolio,
)
from .risk import (
    days_to_liquidate,
    market_impact_cost,
)
from .simulation import (
    holt_linear,
    holt_winters_additive,
    optimize_smoothing,
)
from .statements import (
    CompanyFinancials,
    _coerce_amount,
)
from .statistics import (
    rolling_volatility,
    simple_returns,
)
from .valuation import (
    OptionType,
    binomial_tree_price,
    black_scholes_price,
)

# =============================================================================
# SECTION 78. WEALTH AND FINANCIAL PLANNING
# =============================================================================


@dataclass
class FinancialGoal(ResultBase):
    name: str
    target_amount: float
    years: float
    current_savings: float = 0.0
    priority: int = 1
    inflation_adjusted: bool = True


def required_monthly_saving(goal: FinancialGoal, expected_return: float, inflation: float = 0.025) -> dict[str, float]:
    """Monthly contribution needed to reach a goal (in today's money if inflation adjusted)."""
    ensure_positive(goal.years, "years")
    target = goal.target_amount * ((1 + inflation) ** goal.years if goal.inflation_adjusted else 1.0)
    n = int(round(goal.years * 12))
    r = (1 + expected_return) ** (1 / 12) - 1
    fv_current = goal.current_savings * (1 + r) ** n
    gap = max(target - fv_current, 0.0)
    payment = gap / fv_annuity(1.0, r, n) if n > 0 else gap
    return {"nominal_target": target, "future_value_of_savings": fv_current, "monthly_saving": payment,
            "total_contributions": payment * n, "growth_share": 1 - safe_divide(payment * n + goal.current_savings, target, 1.0)}


def goal_success_probability(goal: FinancialGoal, monthly_saving: float, expected_return: float, volatility: float,
                             inflation: float = 0.025, simulations: int = 5_000, seed: Optional[int] = None) -> dict[str, float]:
    """Monte Carlo probability of reaching a goal with monthly contributions."""
    rng = np.random.default_rng(seed)
    n = int(round(goal.years * 12))
    mu = math.log1p(expected_return) / 12 - 0.5 * (volatility**2) / 12
    sd = volatility / math.sqrt(12)
    balance = np.full(simulations, goal.current_savings, dtype=float)
    for _ in range(n):
        balance = balance * np.exp(mu + sd * rng.standard_normal(simulations)) + monthly_saving
    target = goal.target_amount * ((1 + inflation) ** goal.years if goal.inflation_adjusted else 1.0)
    return {"success_probability": float((balance >= target).mean()), "median_outcome": float(np.median(balance)),
            "p10_outcome": float(np.quantile(balance, 0.1)), "target": target}


def prioritize_goals(goals: Sequence[FinancialGoal], monthly_budget: float, expected_return: float) -> list[dict[str, Any]]:
    """Fund goals in priority order from a monthly savings budget."""
    remaining = monthly_budget
    plan = []
    for g in sorted(goals, key=lambda g: (g.priority, g.years)):
        need = required_monthly_saving(g, expected_return)["monthly_saving"]
        allocated = min(need, remaining)
        remaining -= allocated
        plan.append({"goal": g.name, "required": need, "allocated": allocated,
                     "funded_share": safe_divide(allocated, need, 1.0)})
    return plan


def safe_withdrawal_rate(portfolio_value: float, years: int, expected_return: float, volatility: float,
                         inflation: float = 0.025, target_success: float = 0.9, simulations: int = 3_000,
                         seed: Optional[int] = 0) -> dict[str, float]:
    """Highest inflation-adjusted withdrawal rate meeting a success probability."""
    rng = np.random.default_rng(seed)
    log_mu = math.log1p(expected_return) - 0.5 * volatility**2
    shocks = np.exp(log_mu + volatility * rng.standard_normal((simulations, years)))

    def success(rate: float) -> float:
        bal = np.full(simulations, portfolio_value, dtype=float)
        alive = np.ones(simulations, dtype=bool)
        for y in range(years):
            bal = bal - portfolio_value * rate * (1 + inflation) ** y
            alive &= bal > 0
            bal = np.maximum(bal, 0) * shocks[:, y]
        return float(alive.mean())

    lo, hi = 0.0, 0.2
    for _ in range(30):
        mid = (lo + hi) / 2
        if success(mid) >= target_success:
            lo = mid
        else:
            hi = mid
    return {"safe_withdrawal_rate": lo, "annual_income": lo * portfolio_value, "success_probability": success(lo)}


def mortgage_affordability(annual_income: float, monthly_debts: float, rate: float, years: int = 30, *,
                           down_payment: float = 0.0, front_end_ratio: float = 0.28, back_end_ratio: float = 0.36,
                           property_tax_rate: float = 0.012, insurance_rate: float = 0.004) -> dict[str, float]:
    """Maximum home price under front-end and back-end debt-to-income limits."""
    monthly_income = annual_income / 12
    max_housing = min(front_end_ratio * monthly_income, back_end_ratio * monthly_income - monthly_debts)
    require(max_housing > 0, "existing debts already exceed the back-end ratio")
    r = rate / 12
    n = years * 12
    # Solve price: P&I(price - down) + (tax+ins)*price/12 = max_housing
    pi_factor = r / (1 - (1 + r) ** -n) if r > 0 else 1 / n
    escrow = (property_tax_rate + insurance_rate) / 12
    price = (max_housing + down_payment * pi_factor) / (pi_factor + escrow)
    loan = max(price - down_payment, 0.0)
    return {"max_home_price": price, "loan_amount": loan, "monthly_payment": max_housing,
            "principal_and_interest": loan * pi_factor, "escrow": price * escrow,
            "loan_to_value": safe_divide(loan, price)}


def refinance_breakeven(balance: float, current_rate: float, new_rate: float, remaining_years: int,
                        closing_costs: float) -> dict[str, float]:
    """Months to recover refinancing costs from lower payments."""
    n = remaining_years * 12
    old = annuity_payment(balance, current_rate / 12, n)
    new = annuity_payment(balance + 0.0, new_rate / 12, n)
    saving = old - new
    return {"current_payment": old, "new_payment": new, "monthly_saving": saving,
            "breakeven_months": closing_costs / saving if saving > 0 else float("inf"),
            "lifetime_saving": saving * n - closing_costs}


def progressive_tax(income: float, brackets: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Tax under progressive brackets given as (upper_limit, rate); last limit may be inf."""
    tax = 0.0
    lower = 0.0
    detail = []
    for upper, rate in brackets:
        taxable = max(0.0, min(income, upper) - lower)
        tax += taxable * rate
        if taxable > 0:
            detail.append({"band": f"{lower:,.0f}-{upper:,.0f}" if math.isfinite(upper) else f"{lower:,.0f}+",
                           "rate": rate, "tax": taxable * rate})
        lower = upper
        if income <= upper:
            break
    marginal = next((r for u, r in brackets if income <= u), brackets[-1][1])
    return {"tax": tax, "effective_rate": safe_divide(tax, income, 0.0), "marginal_rate": marginal, "bands": detail}


def after_tax_return(pre_tax_return: float, tax_rate: float, *, tax_drag_on: str = "all") -> float:
    """Approximate after-tax return for a given tax treatment."""
    require(tax_drag_on in {"all", "none"}, "tax_drag_on must be all or none")
    return pre_tax_return * (1 - tax_rate) if tax_drag_on == "all" else pre_tax_return


def net_worth_statement(assets: Mapping[str, float], liabilities: Mapping[str, float]) -> dict[str, Any]:
    """Personal balance sheet with liquidity and leverage ratios."""
    total_a = float(sum(assets.values()))
    total_l = float(sum(liabilities.values()))
    liquid = sum(v for k, v in assets.items() if any(w in k.lower() for w in ("cash", "checking", "savings", "money market")))
    return {"total_assets": total_a, "total_liabilities": total_l, "net_worth": total_a - total_l,
            "debt_to_assets": safe_divide(total_l, total_a, 0.0), "liquid_assets": liquid,
            "largest_asset": max(assets, key=assets.get) if assets else None}


def emergency_fund_status(liquid_savings: float, monthly_expenses: float, target_months: float = 6.0) -> dict[str, float]:
    ensure_positive(monthly_expenses, "monthly_expenses")
    months = liquid_savings / monthly_expenses
    return {"months_covered": months, "target_months": target_months,
            "shortfall": max(0.0, (target_months - months) * monthly_expenses)}


def debt_payoff_plan(debts: Sequence[Mapping[str, float]], monthly_budget: float, method: str = "avalanche",
                     max_months: int = 600) -> dict[str, Any]:
    """Simulate avalanche (highest rate first) or snowball (smallest balance first) payoff."""
    require(method in {"avalanche", "snowball"}, "method must be avalanche or snowball")
    book = [{"name": d.get("name", f"debt{i}"), "balance": float(d["balance"]), "rate": float(d["rate"]),
             "minimum": float(d.get("minimum", 0.0))} for i, d in enumerate(debts)]
    require(monthly_budget >= sum(d["minimum"] for d in book), "budget does not cover minimum payments")
    month = 0
    interest_paid = 0.0
    payoff_order = []
    while any(d["balance"] > 0.005 for d in book) and month < max_months:
        month += 1
        for d in book:
            if d["balance"] > 0:
                i = d["balance"] * d["rate"] / 12
                d["balance"] += i
                interest_paid += i
        budget = monthly_budget
        for d in book:
            pay = min(d["minimum"], d["balance"])
            d["balance"] -= pay
            budget -= pay
        active = [d for d in book if d["balance"] > 0.005]
        active.sort(key=(lambda d: -d["rate"]) if method == "avalanche" else (lambda d: d["balance"]))
        for d in active:
            if budget <= 0:
                break
            pay = min(budget, d["balance"])
            d["balance"] -= pay
            budget -= pay
        for d in book:
            if d["balance"] <= 0.005 and d["name"] not in payoff_order:
                payoff_order.append(d["name"])
    return {"months_to_debt_free": month, "total_interest": interest_paid, "payoff_order": payoff_order,
            "method": method, "completed": all(d["balance"] <= 0.005 for d in book)}


# =============================================================================
# SECTION 79. PRIVATE EQUITY, LBO AND VENTURE VALUATION
# =============================================================================


@dataclass
class LBOAssumptions(ResultBase):
    entry_ebitda: float
    entry_multiple: float
    exit_multiple: float
    holding_years: int
    ebitda_growth: float
    senior_debt_multiple: float = 4.0
    subordinated_debt_multiple: float = 1.0
    senior_rate: float = 0.07
    subordinated_rate: float = 0.11
    tax_rate: float = 0.25
    capex_pct_ebitda: float = 0.2
    nwc_pct_ebitda: float = 0.05
    da_pct_ebitda: float = 0.15
    transaction_fees_pct: float = 0.02
    cash_sweep: float = 1.0
    management_rollover: float = 0.0


@dataclass
class LBOResult(ResultBase):
    entry_enterprise_value: float
    equity_invested: float
    debt_schedule: list[dict[str, float]]
    exit_enterprise_value: float
    exit_net_debt: float
    exit_equity_value: float
    moic: float
    irr: float
    value_creation: dict[str, float]


def lbo_model(a: LBOAssumptions) -> LBOResult:
    """Simplified leveraged buyout with cash sweep of senior debt.

    Value creation is split into EBITDA growth, multiple expansion and
    deleveraging so investment committees can see what drives returns.
    """
    ensure_positive(a.entry_ebitda, "entry_ebitda")
    ensure_int(a.holding_years, "holding_years", minimum=1)
    ev = a.entry_ebitda * a.entry_multiple
    fees = ev * a.transaction_fees_pct
    senior = a.entry_ebitda * a.senior_debt_multiple
    sub = a.entry_ebitda * a.subordinated_debt_multiple
    equity = ev + fees - senior - sub
    require(equity > 0, "debt exceeds the purchase price")
    ebitda = a.entry_ebitda
    prev_nwc = ebitda * a.nwc_pct_ebitda
    schedule = []
    cash = 0.0
    for year in range(1, a.holding_years + 1):
        ebitda *= 1 + a.ebitda_growth
        da = ebitda * a.da_pct_ebitda
        interest = senior * a.senior_rate + sub * a.subordinated_rate
        taxes = max(ebitda - da - interest, 0.0) * a.tax_rate
        nwc = ebitda * a.nwc_pct_ebitda
        fcf = ebitda - interest - taxes - ebitda * a.capex_pct_ebitda - (nwc - prev_nwc)
        prev_nwc = nwc
        repay = min(senior, max(fcf, 0.0) * a.cash_sweep)
        senior -= repay
        cash += fcf - repay
        schedule.append({"year": year, "ebitda": ebitda, "interest": interest, "taxes": taxes, "free_cash_flow": fcf,
                         "senior_repaid": repay, "senior_debt": senior, "subordinated_debt": sub, "cash": cash,
                         "leverage": (senior + sub - cash) / ebitda})
    exit_ev = ebitda * a.exit_multiple
    net_debt = senior + sub - cash
    exit_equity = exit_ev - net_debt
    moic = exit_equity / equity
    irr_val = moic ** (1 / a.holding_years) - 1 if moic > 0 else -1.0
    growth_part = (ebitda - a.entry_ebitda) * a.entry_multiple
    multiple_part = (a.exit_multiple - a.entry_multiple) * ebitda
    debt_part = (a.entry_ebitda * (a.senior_debt_multiple + a.subordinated_debt_multiple)) - net_debt
    total_gain = exit_equity - equity
    return LBOResult(entry_enterprise_value=ev, equity_invested=equity, debt_schedule=schedule,
                     exit_enterprise_value=exit_ev, exit_net_debt=net_debt, exit_equity_value=exit_equity, moic=moic,
                     irr=irr_val, value_creation={"ebitda_growth": growth_part, "multiple_expansion": multiple_part,
                                                  "deleveraging": debt_part, "fees_and_other": total_gain - growth_part
                                                  - multiple_part - debt_part, "total": total_gain})


def lbo_sensitivity(a: LBOAssumptions, exit_multiples: Sequence[float], growth_rates: Sequence[float]) -> pd.DataFrame:
    """IRR grid across exit multiples (rows) and EBITDA growth (columns)."""
    data = {g: {m: lbo_model(dataclasses.replace(a, exit_multiple=m, ebitda_growth=g)).irr for m in exit_multiples}
            for g in growth_rates}
    frame = pd.DataFrame(data)
    frame.index.name, frame.columns.name = "exit_multiple", "ebitda_growth"
    return frame


def fund_performance_metrics(contributions: ArrayLike, distributions: ArrayLike, nav: float,
                             dates: Optional[Sequence[Union[str, _dt.date]]] = None) -> dict[str, float]:
    """Private fund TVPI, DPI, RVPI and IRR (cash flows per period, nav at the end)."""
    c = np.abs(as_array(contributions, "contributions"))
    d = as_array(distributions, "distributions")
    ensure_same_length(c, d, names=["contributions", "distributions"])
    paid_in = float(c.sum())
    require(paid_in > 0, "no capital has been called")
    flows = d - c
    flows = flows.copy()
    flows[-1] += nav
    if dates is not None:
        fund_irr = xirr(flows, dates)
    else:
        fund_irr = irr(flows)
    return {"paid_in": paid_in, "distributed": float(d.sum()), "nav": nav, "dpi": float(d.sum()) / paid_in,
            "rvpi": nav / paid_in, "tvpi": (float(d.sum()) + nav) / paid_in, "irr": fund_irr}


def kaplan_schoar_pme(fund_contributions: ArrayLike, fund_distributions: ArrayLike, nav: float,
                      index_levels: ArrayLike) -> float:
    """Kaplan-Schoar public market equivalent (>1 means the fund beat the index)."""
    c = np.abs(as_array(fund_contributions, "contributions"))
    d = as_array(fund_distributions, "distributions")
    idx = as_array(index_levels, "index_levels")
    ensure_same_length(c, d, idx, names=["contributions", "distributions", "index"])
    growth = idx[-1] / idx
    return float((np.sum(d * growth) + nav) / np.sum(c * growth))


def waterfall_distribution(proceeds: float, contributed: float, *, hurdle: float = 0.08, years: float = 5.0,
                           carry: float = 0.2, catch_up: float = 1.0) -> dict[str, float]:
    """European waterfall: return of capital, preferred return, GP catch-up and carried interest split."""
    remaining = proceeds
    lp = gp = 0.0
    roc = min(remaining, contributed)
    lp += roc
    remaining -= roc
    pref_amount = contributed * ((1 + hurdle) ** years - 1)
    pref = min(remaining, pref_amount)
    lp += pref
    remaining -= pref
    target_gp = pref * carry / (1 - carry)
    cu = min(remaining, target_gp / catch_up if catch_up > 0 else 0.0)
    gp += cu * catch_up
    lp += cu * (1 - catch_up)
    remaining -= cu
    gp += remaining * carry
    lp += remaining * (1 - carry)
    return {"lp_total": lp, "gp_total": gp, "gp_share_of_profit": safe_divide(gp, proceeds - contributed, 0.0),
            "lp_multiple": safe_divide(lp, contributed, 0.0)}


def venture_capital_method(exit_value: float, target_multiple: float, investment: float,
                           dilution_per_round: Sequence[float] = ()) -> dict[str, float]:
    """VC method: post-money = exit value / target multiple, adjusted for future dilution."""
    ensure_positive(target_multiple, "target_multiple")
    retention = math.prod(1 - d for d in dilution_per_round) if dilution_per_round else 1.0
    post_money = exit_value / target_multiple
    ownership_needed = investment / post_money / retention
    require(ownership_needed < 1, "investment cannot buy enough ownership at this valuation")
    adjusted_post = investment / ownership_needed
    return {"post_money": adjusted_post, "pre_money": adjusted_post - investment,
            "ownership_at_close": ownership_needed, "ownership_at_exit": ownership_needed * retention,
            "retention_ratio": retention}


def cap_table_round(cap_table: Mapping[str, float], new_investor: str, investment: float, pre_money: float,
                    option_pool_top_up: float = 0.0) -> dict[str, Any]:
    """Pro forma cap table after a priced round (option pool created pre-money)."""
    shares_pre = float(sum(cap_table.values()))
    require(shares_pre > 0 and pre_money > 0, "cap table and pre-money valuation must be positive")
    price_per_share_naive = pre_money / shares_pre
    pool_shares = 0.0
    if option_pool_top_up > 0:
        # Pool target is a share of the post-money fully diluted capitalisation.
        post_money = pre_money + investment
        total_post = shares_pre / (1 - option_pool_top_up - investment / post_money)
        pool_shares = option_pool_top_up * total_post
    price = pre_money / (shares_pre + pool_shares)
    new_shares = investment / price
    table = dict(cap_table)
    if pool_shares:
        table["option_pool"] = table.get("option_pool", 0.0) + pool_shares
    table[new_investor] = table.get(new_investor, 0.0) + new_shares
    total = sum(table.values())
    return {"price_per_share": price, "naive_price_per_share": price_per_share_naive, "new_shares": new_shares,
            "ownership": {k: v / total for k, v in table.items()}, "shares": table,
            "post_money": price * total}


def saas_metrics(mrr: ArrayLike, new_customers: ArrayLike, churned_customers: ArrayLike, customers: ArrayLike,
                 sales_marketing_spend: ArrayLike, gross_margin: float = 0.75) -> dict[str, float]:
    """Unit economics for subscription businesses (monthly series)."""
    m = as_array(mrr, "mrr", min_length=2)
    new = as_array(new_customers, "new_customers")
    churn = as_array(churned_customers, "churned_customers")
    cust = as_array(customers, "customers")
    sm = as_array(sales_marketing_spend, "sales_marketing_spend")
    monthly_churn = float(np.mean(churn[1:] / np.maximum(cust[:-1], 1)))
    arpa = float(m[-1] / max(cust[-1], 1))
    cac = float(sm.sum() / max(new.sum(), 1))
    lifetime = 1 / monthly_churn if monthly_churn > 0 else float("inf")
    ltv = arpa * gross_margin * lifetime
    growth = float(m[-1] / m[-13] - 1) if len(m) >= 13 else float((m[-1] / m[0]) ** (12 / (len(m) - 1)) - 1)
    return {"arr": float(m[-1] * 12), "arpa": arpa, "monthly_churn": monthly_churn, "cac": cac, "ltv": ltv,
            "ltv_to_cac": safe_divide(ltv, cac), "cac_payback_months": safe_divide(cac, arpa * gross_margin),
            "annual_growth": growth, "rule_of_40": growth * 100 + 0.0}


# =============================================================================
# SECTION 80. REAL ESTATE ANALYTICS
# =============================================================================


@dataclass
class PropertyAssumptions(ResultBase):
    purchase_price: float
    gross_rent: float
    vacancy_rate: float = 0.05
    operating_expense_ratio: float = 0.35
    rent_growth: float = 0.025
    expense_growth: float = 0.025
    exit_cap_rate: float = 0.06
    holding_years: int = 10
    loan_to_value: float = 0.65
    interest_rate: float = 0.06
    amortization_years: int = 30
    closing_costs_pct: float = 0.02
    selling_costs_pct: float = 0.03
    capex_reserve_pct: float = 0.02


def net_operating_income(gross_rent: float, vacancy_rate: float, operating_expense_ratio: float,
                         other_income: float = 0.0) -> dict[str, float]:
    egi = gross_rent * (1 - vacancy_rate) + other_income
    opex = egi * operating_expense_ratio
    return {"effective_gross_income": egi, "operating_expenses": opex, "noi": egi - opex}


def cap_rate_valuation(noi: float, cap_rate: float) -> float:
    ensure_positive(cap_rate, "cap_rate")
    return noi / cap_rate


def property_investment_analysis(a: PropertyAssumptions) -> dict[str, Any]:
    """Levered and unlevered returns of a property investment with annual projections."""
    loan = a.purchase_price * a.loan_to_value
    equity = a.purchase_price * (1 - a.loan_to_value) + a.purchase_price * a.closing_costs_pct
    debt_service = annuity_payment(loan, a.interest_rate, a.amortization_years) if loan > 0 else 0.0
    balance = loan
    rent = a.gross_rent
    rows = []
    unlevered = [-(a.purchase_price * (1 + a.closing_costs_pct))]
    levered = [-equity]
    noi_first = None
    for year in range(1, a.holding_years + 1):
        if year > 1:
            rent *= 1 + a.rent_growth
        n = net_operating_income(rent, a.vacancy_rate, a.operating_expense_ratio)
        noi = n["noi"]
        noi_first = noi_first if noi_first is not None else noi
        reserve = n["effective_gross_income"] * a.capex_reserve_pct
        interest = balance * a.interest_rate
        principal = min(debt_service - interest, balance) if loan > 0 else 0.0
        balance -= principal
        cfads = noi - reserve
        cash_flow = cfads - debt_service
        rows.append({"year": year, "noi": noi, "debt_service": debt_service, "cash_flow": cash_flow,
                     "dscr": safe_divide(noi, debt_service, float("inf")), "loan_balance": balance})
        unlevered.append(cfads)
        levered.append(cash_flow)
    exit_noi = rows[-1]["noi"] * (1 + a.rent_growth)
    sale = exit_noi / a.exit_cap_rate
    net_sale = sale * (1 - a.selling_costs_pct)
    unlevered[-1] += net_sale
    levered[-1] += net_sale - balance
    return {
        "going_in_cap_rate": noi_first / a.purchase_price,
        "cash_on_cash_year1": rows[0]["cash_flow"] / equity,
        "minimum_dscr": min(r["dscr"] for r in rows),
        "unlevered_irr": irr(unlevered),
        "levered_irr": irr(levered),
        "equity_multiple": sum(levered[1:]) / equity,
        "sale_price": sale,
        "equity_invested": equity,
        "projections": rows,
    }


def debt_yield(noi: float, loan_amount: float) -> float:
    return safe_divide(noi, loan_amount)


def max_loan_by_constraints(noi: float, value: float, rate: float, years: int = 30, *, max_ltv: float = 0.75,
                            min_dscr: float = 1.25, min_debt_yield: float = 0.08) -> dict[str, float]:
    """Largest loan satisfying LTV, DSCR and debt yield tests."""
    by_ltv = value * max_ltv
    pmt_factor = annuity_payment(1.0, rate, years)
    by_dscr = noi / min_dscr / pmt_factor
    by_dy = noi / min_debt_yield
    loan = min(by_ltv, by_dscr, by_dy)
    binding = min((("ltv", by_ltv), ("dscr", by_dscr), ("debt_yield", by_dy)), key=lambda kv: kv[1])[0]
    return {"max_loan": loan, "binding_constraint": binding, "by_ltv": by_ltv, "by_dscr": by_dscr, "by_debt_yield": by_dy}


def rent_vs_buy(home_price: float, monthly_rent: float, years: int, *, down_payment_pct: float = 0.2,
                mortgage_rate: float = 0.065, appreciation: float = 0.03, rent_growth: float = 0.03,
                investment_return: float = 0.06, ownership_cost_pct: float = 0.02, selling_cost_pct: float = 0.06) -> dict[str, float]:
    """Compare net worth after renting (investing the difference) versus buying."""
    down = home_price * down_payment_pct
    loan = home_price - down
    pmt = annuity_payment(loan, mortgage_rate / 12, 360)
    balance = loan
    renter_portfolio = down
    rent = monthly_rent
    mr = (1 + investment_return) ** (1 / 12) - 1
    for month in range(1, years * 12 + 1):
        interest = balance * mortgage_rate / 12
        balance -= pmt - interest
        owner_cost = pmt + home_price * (1 + appreciation) ** (month / 12) * ownership_cost_pct / 12
        renter_portfolio = renter_portfolio * (1 + mr) + (owner_cost - rent)
        if month % 12 == 0:
            rent *= 1 + rent_growth
    home_value = home_price * (1 + appreciation) ** years
    owner_equity = home_value * (1 - selling_cost_pct) - balance
    return {"owner_net_worth": owner_equity, "renter_net_worth": renter_portfolio,
            "advantage": "buy" if owner_equity > renter_portfolio else "rent",
            "difference": owner_equity - renter_portfolio}


# =============================================================================
# SECTION 81. BANKING AND FINANCIAL INSTITUTION METRICS
# =============================================================================


def net_interest_margin(interest_income: float, interest_expense: float, average_earning_assets: float) -> float:
    ensure_positive(average_earning_assets, "average_earning_assets")
    return (interest_income - interest_expense) / average_earning_assets


def efficiency_ratio_bank(noninterest_expense: float, net_interest_income: float, noninterest_income: float) -> float:
    """Cost-to-income ratio (lower is better)."""
    return safe_divide(noninterest_expense, net_interest_income + noninterest_income)


def capital_ratios(cet1: float, additional_tier1: float, tier2: float, risk_weighted_assets: float,
                   total_exposure: float) -> dict[str, Any]:
    """Basel III capital and leverage ratios with minimum requirement checks."""
    ensure_positive(risk_weighted_assets, "risk_weighted_assets")
    cet1_r = cet1 / risk_weighted_assets
    t1_r = (cet1 + additional_tier1) / risk_weighted_assets
    total_r = (cet1 + additional_tier1 + tier2) / risk_weighted_assets
    lev = (cet1 + additional_tier1) / total_exposure
    return {"cet1_ratio": cet1_r, "tier1_ratio": t1_r, "total_capital_ratio": total_r, "leverage_ratio": lev,
            "meets_minimums": cet1_r >= 0.07 and t1_r >= 0.085 and total_r >= 0.105 and lev >= 0.03,
            "cet1_buffer": cet1_r - 0.07}


def risk_weighted_assets(exposures: Mapping[str, float], weights: Optional[Mapping[str, float]] = None) -> float:
    """Standardised approach RWA from exposure classes."""
    default = {"sovereign": 0.0, "bank": 0.2, "mortgage": 0.35, "retail": 0.75, "corporate": 1.0,
               "past_due": 1.5, "equity": 2.5}
    w = {**default, **(weights or {})}
    unknown = set(exposures) - set(w)
    require(not unknown, "unknown exposure classes", classes=sorted(unknown))
    return float(sum(v * w[k] for k, v in exposures.items()))


def liquidity_coverage_ratio(hqla_level1: float, hqla_level2a: float, hqla_level2b: float,
                             net_outflows_30d: float) -> dict[str, float]:
    """LCR with level 2 haircuts and caps."""
    l2a = hqla_level2a * 0.85
    l2b = hqla_level2b * 0.5
    l2b = min(l2b, 15 / 85 * (hqla_level1 + l2a + l2b))
    l2 = min(l2a + l2b, 40 / 60 * hqla_level1)
    hqla = hqla_level1 + l2
    ensure_positive(net_outflows_30d, "net_outflows_30d")
    return {"hqla": hqla, "lcr": hqla / net_outflows_30d, "compliant": hqla / net_outflows_30d >= 1.0}


def loan_book_quality(gross_loans: float, nonperforming: float, allowance: float, net_charge_offs: float,
                      average_loans: float) -> dict[str, float]:
    return {"npl_ratio": safe_divide(nonperforming, gross_loans), "coverage_ratio": safe_divide(allowance, nonperforming),
            "allowance_to_loans": safe_divide(allowance, gross_loans),
            "net_charge_off_rate": safe_divide(net_charge_offs, average_loans)}


def repricing_gap_analysis(assets_by_bucket: Mapping[str, float], liabilities_by_bucket: Mapping[str, float],
                           rate_shock: float = 0.01, bucket_midpoints: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Interest rate repricing gap and earnings-at-risk over one year."""
    buckets = list(dict.fromkeys(list(assets_by_bucket) + list(liabilities_by_bucket)))
    mids = bucket_midpoints or {}
    rows = []
    cumulative = 0.0
    nii_change = 0.0
    for b in buckets:
        gap = assets_by_bucket.get(b, 0.0) - liabilities_by_bucket.get(b, 0.0)
        cumulative += gap
        mid = mids.get(b)
        if mid is not None and mid < 1.0:
            nii_change += gap * rate_shock * (1 - mid)
        rows.append({"bucket": b, "gap": gap, "cumulative_gap": cumulative})
    return {"buckets": rows, "one_year_nii_change": nii_change}


def camels_style_score(capital_ratio: float, npl_ratio: float, efficiency: float, roa: float,
                       lcr: float, rate_sensitivity: float) -> dict[str, Any]:
    """Indicative 1 (strong) to 5 (weak) composite in the spirit of supervisory ratings."""
    def band(value: float, cuts: Sequence[float], higher_better: bool) -> int:
        for i, c in enumerate(cuts, start=1):
            if (value >= c) if higher_better else (value <= c):
                return i
        return 5

    scores = {"capital": band(capital_ratio, [0.14, 0.12, 0.10, 0.08], True),
              "asset_quality": band(npl_ratio, [0.01, 0.02, 0.04, 0.07], False),
              "management_efficiency": band(efficiency, [0.5, 0.6, 0.7, 0.8], False),
              "earnings": band(roa, [0.013, 0.01, 0.006, 0.002], True),
              "liquidity": band(lcr, [1.5, 1.25, 1.1, 1.0], True),
              "sensitivity": band(abs(rate_sensitivity), [0.02, 0.05, 0.1, 0.15], False)}
    composite = round(float(np.mean(list(scores.values()))))
    return {"components": scores, "composite": composite}


# =============================================================================
# SECTION 82. ESG AND CLIMATE ANALYTICS
# =============================================================================


ESG_PILLAR_WEIGHTS: dict[str, dict[str, float]] = {
    # sector -> pillar weights (environmental, social, governance)
    "Energy": {"E": 0.5, "S": 0.25, "G": 0.25},
    "Utilities": {"E": 0.5, "S": 0.2, "G": 0.3},
    "Materials": {"E": 0.45, "S": 0.25, "G": 0.3},
    "Industrials": {"E": 0.35, "S": 0.35, "G": 0.3},
    "Financials": {"E": 0.15, "S": 0.4, "G": 0.45},
    "Technology": {"E": 0.2, "S": 0.4, "G": 0.4},
    "Health Care": {"E": 0.15, "S": 0.5, "G": 0.35},
    "default": {"E": 0.33, "S": 0.33, "G": 0.34},
}


@dataclass
class ESGScore(ResultBase):
    company: str
    sector: str
    environmental: float
    social: float
    governance: float
    composite: float
    rating: str
    controversy_penalty: float
    flags: list[str]


def esg_score(company: str, sector: str, metrics: Mapping[str, float], *, controversies: int = 0) -> ESGScore:
    """Rule-based ESG score (0-100) from normalised indicator inputs.

    Expected inputs (0-1 unless noted): renewable_share, emissions_intensity
    (tCO2e per $m revenue), water_intensity_score, employee_turnover,
    safety_incident_rate (per 200k hours), board_independence,
    female_board_share, ceo_pay_ratio (multiple), audit_independence.
    """
    flags: list[str] = []
    em = metrics.get("emissions_intensity")
    e_parts = [100 * metrics.get("renewable_share", 0.3)]
    if em is not None:
        e_parts.append(100 * math.exp(-em / 250))
        if em > 500:
            flags.append("high carbon intensity")
    if "water_intensity_score" in metrics:
        e_parts.append(100 * metrics["water_intensity_score"])
    s_parts = [100 * (1 - clamp(metrics.get("employee_turnover", 0.15) / 0.4, 0, 1))]
    if "safety_incident_rate" in metrics:
        s_parts.append(100 * math.exp(-metrics["safety_incident_rate"] / 2))
        if metrics["safety_incident_rate"] > 3:
            flags.append("elevated workplace incident rate")
    if "female_board_share" in metrics:
        s_parts.append(100 * clamp(metrics["female_board_share"] / 0.4, 0, 1))
    g_parts = [100 * metrics.get("board_independence", 0.6)]
    if "ceo_pay_ratio" in metrics:
        g_parts.append(100 * math.exp(-metrics["ceo_pay_ratio"] / 300))
        if metrics["ceo_pay_ratio"] > 400:
            flags.append("very high CEO pay ratio")
    if "audit_independence" in metrics:
        g_parts.append(100 * metrics["audit_independence"])
    e, s, g = (float(np.mean(p)) for p in (e_parts, s_parts, g_parts))
    w = ESG_PILLAR_WEIGHTS.get(sector, ESG_PILLAR_WEIGHTS["default"])
    penalty = min(controversies * 5.0, 30.0)
    if controversies:
        flags.append(f"{controversies} controversy event(s)")
    composite = clamp(w["E"] * e + w["S"] * s + w["G"] * g - penalty, 0, 100)
    rating = next(r for cut, r in ((85, "AAA"), (71, "AA"), (57, "A"), (43, "BBB"), (29, "BB"), (14, "B"), (-1, "CCC"))
                  if composite >= cut)
    return ESGScore(company, sector, e, s, g, composite, rating, penalty, flags)


def portfolio_carbon_metrics(weights: Mapping[str, float], emissions: Mapping[str, float], revenues: Mapping[str, float],
                             enterprise_values: Mapping[str, float], portfolio_value: float) -> dict[str, float]:
    """TCFD metrics: weighted average carbon intensity, financed emissions and carbon footprint."""
    waci = sum(w * safe_divide(emissions[k], revenues[k] / 1e6, 0.0) for k, w in weights.items())
    financed = sum(w * portfolio_value / enterprise_values[k] * emissions[k] for k, w in weights.items())
    return {"weighted_average_carbon_intensity": waci, "financed_emissions": financed,
            "carbon_footprint_per_million": financed / (portfolio_value / 1e6)}


def portfolio_esg_profile(weights: Mapping[str, float], scores: Mapping[str, ESGScore]) -> dict[str, Any]:
    """Weighted ESG pillar scores and coverage of a portfolio."""
    covered = {k: w for k, w in weights.items() if k in scores}
    cov_w = sum(covered.values())
    require(cov_w > 0, "no holdings have ESG scores")
    agg = {p: sum(w * getattr(scores[k], p) for k, w in covered.items()) / cov_w
           for p in ("environmental", "social", "governance", "composite")}
    laggards = sorted(covered, key=lambda k: scores[k].composite)[:5]
    return {**agg, "coverage": cov_w / sum(weights.values()), "laggards": laggards,
            "flags": {k: scores[k].flags for k in covered if scores[k].flags}}


def esg_tilted_weights(weights: Mapping[str, float], scores: Mapping[str, float], tilt: float = 0.5,
                       exclude_below: Optional[float] = None) -> dict[str, float]:
    """Tilt weights towards higher ESG scores (and optionally exclude laggards)."""
    w = {k: v for k, v in weights.items() if exclude_below is None or scores.get(k, 0) >= exclude_below}
    require(bool(w), "every holding was excluded")
    z = zscore(np.array([scores.get(k, np.mean(list(scores.values()))) for k in w])) if len(w) > 1 else np.zeros(len(w))
    raw = np.array(list(w.values())) * np.exp(tilt * z)
    raw /= raw.sum()
    return dict(zip(w, raw.tolist()))


def carbon_budget_alignment(current_emissions: float, base_year_emissions: float, years_since_base: int,
                            annual_reduction_target: float = 0.042) -> dict[str, Any]:
    """Compare emissions with a linear science-based reduction pathway."""
    pathway = base_year_emissions * (1 - annual_reduction_target * years_since_base)
    gap = current_emissions / max(pathway, EPSILON) - 1
    return {"pathway_emissions": pathway, "gap": gap,
            "status": "aligned" if gap <= 0 else "within 10%" if gap <= 0.1 else "misaligned"}


def carbon_price_impact(emissions: float, ebitda: float, carbon_price: float, pass_through: float = 0.0) -> dict[str, float]:
    """EBITDA impact of a carbon price with partial cost pass-through."""
    cost = emissions * carbon_price * (1 - pass_through)
    return {"carbon_cost": cost, "ebitda_after": ebitda - cost, "ebitda_impact_pct": safe_divide(-cost, ebitda)}


# =============================================================================
# SECTION 83. CORPORATE FINANCE DECISIONS
# =============================================================================


def lease_vs_buy(asset_cost: float, lease_payment: float, years: int, pre_tax_cost_of_debt: float, tax_rate: float,
                 *, depreciation_years: Optional[int] = None, salvage_value: float = 0.0,
                 lease_in_advance: bool = True) -> dict[str, float]:
    """Net advantage to leasing using the after-tax cost of debt as the discount rate."""
    r = pre_tax_cost_of_debt * (1 - tax_rate)
    dep_years = depreciation_years or years
    dep = asset_cost / dep_years
    pv_buy = asset_cost
    for t in range(1, years + 1):
        pv_buy -= (dep * tax_rate if t <= dep_years else 0.0) / (1 + r) ** t
    pv_buy -= salvage_value * (1 - tax_rate) / (1 + r) ** years
    pv_lease = sum(lease_payment * (1 - tax_rate) / (1 + r) ** (t - 1 if lease_in_advance else t)
                   for t in range(1, years + 1))
    return {"pv_cost_buy": pv_buy, "pv_cost_lease": pv_lease, "net_advantage_to_leasing": pv_buy - pv_lease,
            "decision": "lease" if pv_lease < pv_buy else "buy", "discount_rate": r}


def real_option_expand(underlying_value: float, expansion_cost: float, years: float, volatility: float,
                       risk_free: float) -> dict[str, float]:
    """Option to expand valued as a call (Black-Scholes)."""
    value = black_scholes_price(underlying_value, expansion_cost, years, risk_free, volatility, OptionType.CALL)
    return {"option_value": value, "static_npv": max(underlying_value - expansion_cost, 0.0),
            "flexibility_value": value - max(underlying_value - expansion_cost * math.exp(-risk_free * years), 0.0)}


def real_option_abandon(project_value: float, salvage_value: float, years: float, volatility: float,
                        risk_free: float, steps: int = 200) -> dict[str, float]:
    """Option to abandon valued as an American put on project value (binomial)."""
    value = binomial_tree_price(project_value, salvage_value, years, risk_free, volatility, steps,
                                OptionType.PUT, american=True)
    return {"option_value": value, "expanded_npv_uplift": value}


def real_option_delay(project_value: float, investment: float, years: float, volatility: float, risk_free: float,
                      dividend_yield: float = 0.0, steps: int = 200) -> dict[str, Any]:
    """Option to delay: American call where cash flows lost while waiting act as a dividend yield."""
    value = binomial_tree_price(project_value, investment, years, risk_free, volatility, steps, OptionType.CALL,
                                american=True, dividend=dividend_yield)
    npv_now = project_value - investment
    return {"option_value": value, "invest_now_npv": npv_now,
            "recommendation": "wait" if value > max(npv_now, 0) + 1e-9 else "invest now" if npv_now > 0 else "do not invest"}


def modigliani_miller(unlevered_value: float, debt: float, tax_rate: float, *, cost_of_distress: float = 0.0) -> dict[str, float]:
    """Trade-off theory firm value: V_L = V_U + tD - PV(distress)."""
    vl = unlevered_value + tax_rate * debt - cost_of_distress
    return {"levered_value": vl, "tax_shield_value": tax_rate * debt, "equity_value": vl - debt}


def levered_cost_of_equity_mm(unlevered_cost: float, cost_of_debt: float, debt_to_equity: float, tax_rate: float) -> float:
    """MM proposition II with taxes."""
    return unlevered_cost + (unlevered_cost - cost_of_debt) * (1 - tax_rate) * debt_to_equity


def working_capital_optimization(revenue: float, cogs: float, dso: float, dio: float, dpo: float,
                                 target_dso: float, target_dio: float, target_dpo: float, cost_of_capital: float) -> dict[str, float]:
    """Cash released and annual financing saving from working capital targets."""
    def nwc(s: float, i: float, p: float) -> float:
        return revenue * s / 365 + cogs * i / 365 - cogs * p / 365

    current = nwc(dso, dio, dpo)
    target = nwc(target_dso, target_dio, target_dpo)
    released = current - target
    return {"current_nwc": current, "target_nwc": target, "cash_released": released,
            "annual_financing_saving": released * cost_of_capital,
            "ccc_current": dso + dio - dpo, "ccc_target": target_dso + target_dio - target_dpo}


def economic_order_quantity(annual_demand: float, order_cost: float, holding_cost_per_unit: float) -> dict[str, float]:
    """EOQ with resulting order frequency and total inventory cost."""
    ensure_positive(holding_cost_per_unit, "holding_cost_per_unit")
    q = math.sqrt(2 * annual_demand * order_cost / holding_cost_per_unit)
    return {"eoq": q, "orders_per_year": annual_demand / q,
            "total_cost": annual_demand / q * order_cost + q / 2 * holding_cost_per_unit}


def trade_credit_cost(discount_pct: float, discount_days: int, net_days: int) -> dict[str, float]:
    """Effective annual cost of forgoing an early-payment discount (e.g. 2/10 net 30)."""
    require(net_days > discount_days, "net days must exceed discount days")
    periods = 365 / (net_days - discount_days)
    nominal = discount_pct / (1 - discount_pct) * periods
    effective = (1 + discount_pct / (1 - discount_pct)) ** periods - 1
    return {"nominal_annual_cost": nominal, "effective_annual_cost": effective}


def breakeven_analysis(fixed_costs: float, price: float, variable_cost: float, target_profit: float = 0.0) -> dict[str, float]:
    """Breakeven units/revenue, contribution margin and operating leverage at target."""
    cm = price - variable_cost
    require(cm > 0, "price must exceed variable cost")
    units = (fixed_costs + target_profit) / cm
    q = units if units > 0 else 1.0
    dol = q * cm / (q * cm - fixed_costs) if q * cm != fixed_costs else float("inf")
    return {"breakeven_units": fixed_costs / cm, "target_units": units, "breakeven_revenue": fixed_costs / cm * price,
            "contribution_margin": cm, "contribution_margin_ratio": cm / price, "degree_of_operating_leverage": dol}


def leverage_degrees(sales: float, variable_costs: float, fixed_costs: float, interest: float) -> dict[str, float]:
    """Degrees of operating, financial and combined leverage."""
    contribution = sales - variable_costs
    ebit = contribution - fixed_costs
    ebt = ebit - interest
    dol = safe_divide(contribution, ebit)
    dfl = safe_divide(ebit, ebt)
    return {"dol": dol, "dfl": dfl, "dcl": dol * dfl, "ebit": ebit}


def dividend_policy_analysis(net_income: float, capex_needs: float, target_debt_ratio: float, shares: float) -> dict[str, float]:
    """Residual dividend policy: pay out what equity-financed investment leaves over."""
    equity_needed = capex_needs * (1 - target_debt_ratio)
    residual = max(net_income - equity_needed, 0.0)
    return {"equity_financed_capex": equity_needed, "residual_dividend": residual,
            "dividend_per_share": residual / shares if shares else 0.0, "payout_ratio": safe_divide(residual, net_income, 0.0)}


def share_buyback_impact(net_income: float, shares: float, price: float, buyback_amount: float,
                         cash_yield: float, tax_rate: float, debt_funded: bool = False, debt_rate: float = 0.06) -> dict[str, float]:
    """EPS effect of a share repurchase funded by cash or new debt."""
    repurchased = buyback_amount / price
    cost = buyback_amount * (debt_rate if debt_funded else cash_yield) * (1 - tax_rate)
    new_eps = (net_income - cost) / (shares - repurchased)
    return {"shares_repurchased": repurchased, "eps_before": net_income / shares, "eps_after": new_eps,
            "eps_accretion": new_eps / (net_income / shares) - 1,
            "breakeven_pe": price / (cost / repurchased) if cost > 0 else float("inf")}


# =============================================================================
# SECTION 84. EXECUTION ANALYTICS
# =============================================================================


def twap_schedule(quantity: float, slices: int) -> list[float]:
    """Equal-sized child orders that sum exactly to the parent quantity."""
    ensure_int(slices, "slices", minimum=1)
    base = quantity / slices
    return [base] * slices


def vwap_schedule(quantity: float, volume_profile: ArrayLike) -> list[float]:
    """Child orders proportional to an intraday volume profile."""
    prof = as_array(volume_profile, "volume_profile")
    require(bool(np.all(prof >= 0)) and prof.sum() > 0, "volume profile must be non-negative with positive total")
    return (quantity * prof / prof.sum()).tolist()


def almgren_chriss_schedule(quantity: float, periods: int, volatility: float, eta: float, risk_aversion: float,
                            gamma: float = 0.0) -> dict[str, Any]:
    """Almgren-Chriss optimal liquidation trajectory (discrete, linear impact)."""
    ensure_int(periods, "periods", minimum=1)
    ensure_positive(eta, "eta")
    tau = 1.0
    eta_tilde = eta - 0.5 * gamma * tau
    kappa_sq = risk_aversion * volatility**2 / eta_tilde
    kappa = math.acosh(0.5 * kappa_sq * tau**2 + 1) / tau if kappa_sq > 0 else 0.0
    times = np.arange(periods + 1)
    if kappa == 0:
        holdings = quantity * (1 - times / periods)
    else:
        holdings = quantity * np.sinh(kappa * (periods - times) * tau) / math.sinh(kappa * periods * tau)
    trades = -np.diff(holdings)
    expected_cost = 0.5 * gamma * quantity**2 + eta_tilde / tau * float(np.sum(trades**2))
    variance = volatility**2 * tau * float(np.sum(holdings[1:] ** 2))
    return {"holdings": holdings.tolist(), "trades": trades.tolist(), "expected_cost": expected_cost,
            "cost_variance": variance, "kappa": kappa}


def implementation_shortfall(decision_price: float, executions: Sequence[tuple[float, float]], side: str = "buy",
                             final_price: Optional[float] = None, intended_quantity: Optional[float] = None,
                             commissions: float = 0.0) -> dict[str, float]:
    """Perold implementation shortfall split into execution, opportunity and fee costs (in bps)."""
    require(side in {"buy", "sell"}, "side must be buy or sell")
    sign = 1 if side == "buy" else -1
    filled = sum(q for q, _ in executions)
    require(filled > 0, "no executions")
    avg = sum(q * p for q, p in executions) / filled
    intended = intended_quantity or filled
    exec_cost = sign * (avg - decision_price) * filled
    unfilled = intended - filled
    opp = sign * ((final_price or avg) - decision_price) * unfilled if unfilled > 0 else 0.0
    notional = decision_price * intended
    total = exec_cost + opp + commissions
    return {"average_price": avg, "fill_rate": filled / intended, "execution_cost_bps": exec_cost / notional * 1e4,
            "opportunity_cost_bps": opp / notional * 1e4, "fees_bps": commissions / notional * 1e4,
            "total_shortfall_bps": total / notional * 1e4}


def vwap_slippage(executions: Sequence[tuple[float, float]], market_vwap: float, side: str = "buy") -> float:
    """Execution price versus market VWAP in basis points (positive = cost)."""
    filled = sum(q for q, _ in executions)
    avg = sum(q * p for q, p in executions) / filled
    sign = 1 if side == "buy" else -1
    return sign * (avg / market_vwap - 1) * 1e4


def participation_rate_duration(quantity: float, adv: float, participation: float = 0.1) -> dict[str, float]:
    """Trading time needed at a target participation rate."""
    days = days_to_liquidate(quantity, adv, participation)
    return {"days": days, "hours": days * 6.5, "share_of_adv": quantity / adv}


def pre_trade_cost_estimate(quantity: float, price: float, adv: float, daily_volatility: float, spread_bps: float,
                            participation: float = 0.1, impact_coefficient: float = 0.1) -> dict[str, float]:
    """Pre-trade estimate: half spread plus square-root impact plus timing risk."""
    notional = quantity * price
    half_spread = spread_bps / 2
    impact = market_impact_cost(notional, adv * price, daily_volatility, impact_coefficient)["impact_pct"] * 1e4
    duration = days_to_liquidate(quantity, adv, participation)
    timing_risk = daily_volatility * math.sqrt(max(duration, 1 / 6.5) / 3) * 1e4
    return {"spread_cost_bps": half_spread, "impact_cost_bps": impact, "timing_risk_bps": timing_risk,
            "expected_cost_bps": half_spread + impact, "expected_cost": notional * (half_spread + impact) / 1e4,
            "duration_days": duration}


# =============================================================================
# SECTION 85. CORPORATE ACTIONS AND PRICE ADJUSTMENT
# =============================================================================


class CorporateActionType(str, enum.Enum):
    SPLIT = "split"
    CASH_DIVIDEND = "cash_dividend"
    STOCK_DIVIDEND = "stock_dividend"
    SPIN_OFF = "spin_off"
    RIGHTS_ISSUE = "rights_issue"
    SYMBOL_CHANGE = "symbol_change"


@dataclass
class CorporateAction(ResultBase):
    symbol: str
    action: CorporateActionType
    ex_date: str
    ratio: float = 1.0          # split ratio (2 for 2-for-1) or stock dividend rate
    amount: float = 0.0         # cash dividend per share or spun-off value per share
    subscription_price: float = 0.0
    rights_per_share: float = 0.0
    new_symbol: Optional[str] = None


def adjustment_factor(action: CorporateAction, close_before_ex: float) -> float:
    """Multiplicative factor applied to prices before the ex-date (CRSP style)."""
    a = CorporateActionType(action.action)
    ensure_positive(close_before_ex, "close_before_ex")
    if a is CorporateActionType.SPLIT:
        ensure_positive(action.ratio, "ratio")
        return 1.0 / action.ratio
    if a is CorporateActionType.STOCK_DIVIDEND:
        return 1.0 / (1.0 + action.ratio)
    if a in (CorporateActionType.CASH_DIVIDEND, CorporateActionType.SPIN_OFF):
        require(action.amount < close_before_ex, "distribution exceeds the share price")
        return (close_before_ex - action.amount) / close_before_ex
    if a is CorporateActionType.RIGHTS_ISSUE:
        n = action.rights_per_share
        terp = (close_before_ex + n * action.subscription_price) / (1 + n)
        return terp / close_before_ex
    return 1.0


def adjust_prices(prices: pd.DataFrame, actions: Sequence[CorporateAction], *, adjust_volume: bool = True) -> pd.DataFrame:
    """Back-adjust an OHLCV frame for splits and distributions."""
    f = ohlc_frame(prices).copy()
    require(isinstance(f.index, pd.DatetimeIndex), "prices need a DatetimeIndex")
    for act in sorted(actions, key=lambda a: a.ex_date, reverse=True):
        ex = pd.Timestamp(parse_date(act.ex_date))
        before = f.index < ex
        if not before.any():
            continue
        prev_close = float(f.loc[before, "close"].iloc[-1])
        factor = adjustment_factor(act, prev_close)
        f.loc[before, ["open", "high", "low", "close"]] *= factor
        if adjust_volume and CorporateActionType(act.action) in (CorporateActionType.SPLIT, CorporateActionType.STOCK_DIVIDEND):
            f.loc[before, "volume"] /= factor
    return f


def apply_split_to_holding(holding: Holding, ratio: float) -> Holding:
    """Holding after a split: quantity scales up, price and cost basis down."""
    ensure_positive(ratio, "ratio")
    return dataclasses.replace(holding, quantity=holding.quantity * ratio, price=holding.price / ratio,
                               cost_basis=holding.cost_basis / ratio if holding.cost_basis is not None else None)


def dividend_income_projection(holdings: Sequence[Holding], dividends_per_share: Mapping[str, float],
                               growth: Mapping[str, float], years: int = 5) -> dict[str, Any]:
    """Projected annual dividend income and yield on cost."""
    rows = []
    for y in range(1, years + 1):
        total = 0.0
        for h in holdings:
            dps = dividends_per_share.get(h.symbol, 0.0) * (1 + growth.get(h.symbol, 0.0)) ** (y - 1)
            total += dps * h.quantity
        rows.append({"year": y, "income": total})
    cost = sum((h.cost_basis or h.price) * h.quantity for h in holdings)
    return {"projection": rows, "current_yield_on_cost": safe_divide(rows[0]["income"], cost, 0.0),
            "current_yield": safe_divide(rows[0]["income"], sum(h.market_value for h in holdings), 0.0)}


def dividend_calendar(actions: Sequence[CorporateAction], holdings: Mapping[str, float], start: str, end: str) -> list[dict[str, Any]]:
    """Upcoming cash dividends for held symbols within a date window."""
    s, e = parse_date(start), parse_date(end)
    out = []
    for a in actions:
        if CorporateActionType(a.action) is not CorporateActionType.CASH_DIVIDEND:
            continue
        d = parse_date(a.ex_date)
        if s <= d <= e and a.symbol in holdings:
            out.append({"symbol": a.symbol, "ex_date": a.ex_date, "per_share": a.amount,
                        "expected_income": a.amount * holdings[a.symbol]})
    return sorted(out, key=lambda r: r["ex_date"])


# =============================================================================
# SECTION 86. FINANCIAL PLANNING AND ANALYSIS
# =============================================================================


@dataclass
class VarianceLine(ResultBase):
    line_item: str
    budget: float
    actual: float
    variance: float
    variance_pct: float
    favourable: bool
    material: bool


def budget_variance(budget: Mapping[str, float], actual: Mapping[str, float], *, revenue_items: Iterable[str] = ("revenue",),
                    materiality_pct: float = 0.05, materiality_abs: float = 0.0) -> list[VarianceLine]:
    """Budget vs actual with favourability (revenue up is good, cost up is bad)."""
    rev = set(revenue_items)
    rows = []
    for item in sorted(set(budget) | set(actual)):
        b, a = float(budget.get(item, 0.0)), float(actual.get(item, 0.0))
        var = a - b
        fav = var >= 0 if item in rev else var <= 0
        pct = safe_divide(var, abs(b), 0.0)
        material = abs(pct) >= materiality_pct and abs(var) >= materiality_abs
        rows.append(VarianceLine(item, b, a, var, pct, fav, material))
    return sorted(rows, key=lambda r: -abs(r.variance))


def price_volume_mix(budget_price: float, budget_volume: float, actual_price: float, actual_volume: float) -> dict[str, float]:
    """Decompose a revenue variance into price and volume effects."""
    price_effect = (actual_price - budget_price) * actual_volume
    volume_effect = (actual_volume - budget_volume) * budget_price
    return {"price_effect": price_effect, "volume_effect": volume_effect,
            "total_variance": actual_price * actual_volume - budget_price * budget_volume}


def multi_product_mix_variance(budget: Mapping[str, tuple[float, float]], actual: Mapping[str, tuple[float, float]]) -> dict[str, Any]:
    """Price, mix and quantity variances across products given (price, volume) pairs."""
    products = sorted(set(budget) | set(actual))
    bt_vol = sum(budget.get(p, (0, 0))[1] for p in products)
    at_vol = sum(actual.get(p, (0, 0))[1] for p in products)
    rows = {}
    totals = {"price": 0.0, "mix": 0.0, "quantity": 0.0}
    for p in products:
        bp, bv = budget.get(p, (0.0, 0.0))
        ap, av = actual.get(p, (0.0, 0.0))
        b_mix = bv / bt_vol if bt_vol else 0.0
        a_mix = av / at_vol if at_vol else 0.0
        price = (ap - bp) * av
        mix = (a_mix - b_mix) * at_vol * bp
        qty = (at_vol - bt_vol) * b_mix * bp
        rows[p] = {"price": price, "mix": mix, "quantity": qty}
        totals["price"] += price
        totals["mix"] += mix
        totals["quantity"] += qty
    totals["total"] = sum(totals.values())
    return {"by_product": rows, "totals": totals}


def rolling_forecast(actuals: ArrayLike, horizon: int = 12, *, method: str = "holt", season_length: int = 12) -> dict[str, Any]:
    """Rolling forecast extending actuals with an exponential smoothing model."""
    x = as_array(actuals, "actuals", min_length=6)
    if method == "holt_winters" and len(x) >= 2 * season_length:
        fit = optimize_smoothing(x, "holt_winters", season_length)
        fc = holt_winters_additive(x, season_length, fit["alpha"], fit["beta"], fit["gamma"], horizon)["forecast"]
    elif method == "holt":
        fit = optimize_smoothing(x, "holt")
        fc = holt_linear(x, fit["alpha"], fit["beta"], horizon)["forecast"]
    else:
        fit = optimize_smoothing(x, "ses")
        fc = [fit["forecast"][0]] * horizon
    resid_sd = float(np.std(x[1:] - np.asarray(fit["fitted"])[:-1] if method == "ses" else x - np.asarray(fit["fitted"])[: len(x)], ddof=1))
    return {"forecast": fc, "lower_80": [v - 1.28 * resid_sd for v in fc], "upper_80": [v + 1.28 * resid_sd for v in fc],
            "method": method}


def driver_based_budget(drivers: Mapping[str, float], periods: int = 12) -> list[dict[str, float]]:
    """Monthly P&L budget from unit economics drivers.

    Drivers: start_customers, monthly_growth, churn, price, cogs_pct, fixed_costs,
    marketing_pct, hires_per_month, cost_per_hire.
    """
    d = {"monthly_growth": 0.03, "churn": 0.02, "cogs_pct": 0.3, "fixed_costs": 50_000.0, "marketing_pct": 0.1,
         "hires_per_month": 0.0, "cost_per_hire": 8_000.0, **drivers}
    require("start_customers" in d and "price" in d, "start_customers and price drivers are required")
    customers = float(d["start_customers"])
    headcount_cost = 0.0
    rows = []
    for m in range(1, periods + 1):
        customers = customers * (1 + d["monthly_growth"] - d["churn"])
        revenue = customers * d["price"]
        cogs = revenue * d["cogs_pct"]
        marketing = revenue * d["marketing_pct"]
        headcount_cost += d["hires_per_month"] * d["cost_per_hire"]
        opex = d["fixed_costs"] + marketing + headcount_cost
        ebitda = revenue - cogs - opex
        rows.append({"month": m, "customers": customers, "revenue": revenue, "cogs": cogs, "opex": opex, "ebitda": ebitda})
    return rows


def cash_runway_forecast(cash: float, monthly_ebitda: Sequence[float], capex: float = 0.0) -> dict[str, Any]:
    """Months until cash runs out given a monthly EBITDA path."""
    balance = cash
    for i, e in enumerate(monthly_ebitda, start=1):
        balance += e - capex
        if balance < 0:
            return {"runway_months": i, "ending_cash": balance, "runs_out": True}
    return {"runway_months": None, "ending_cash": balance, "runs_out": False}


def kpi_dashboard(actual: Mapping[str, float], target: Mapping[str, float], prior: Optional[Mapping[str, float]] = None,
                  lower_is_better: Iterable[str] = ()) -> list[dict[str, Any]]:
    """KPI status versus target with RAG colouring and period-over-period change."""
    lib = set(lower_is_better)
    out = []
    for k, a in actual.items():
        t = target.get(k)
        status = "n/a"
        attainment = None
        if t:
            attainment = (t / a if k in lib else a / t) if a else 0.0
            status = "green" if attainment >= 1 else "amber" if attainment >= 0.9 else "red"
        out.append({"kpi": k, "actual": a, "target": t, "attainment": attainment, "status": status,
                    "change": pct_change(a, prior[k]) if prior and k in prior else None})
    return out


# =============================================================================
# SECTION 87. MULTI-CURRENCY VALUATION
# =============================================================================


class FXRateBook:
    """Holds spot rates and converts amounts between currencies via a pivot currency."""

    def __init__(self, pivot: str = "USD") -> None:
        self.pivot = pivot.upper()
        self._to_pivot: dict[str, float] = {self.pivot: 1.0}
        self.as_of: Optional[str] = None

    def set_rate(self, pair: str, rate: float) -> None:
        """Register a quote such as ``EURUSD = 1.09`` (base priced in quote)."""
        ensure_positive(rate, "rate")
        base, quote = parse_currency_pair(pair)
        if quote == self.pivot:
            self._to_pivot[base] = rate
        elif base == self.pivot:
            self._to_pivot[quote] = 1.0 / rate
        elif quote in self._to_pivot:
            self._to_pivot[base] = rate * self._to_pivot[quote]
        elif base in self._to_pivot:
            self._to_pivot[quote] = self._to_pivot[base] / rate
        else:
            raise ValidationError(f"cannot link {pair} to pivot {self.pivot}; add a rate involving a known currency")

    def rate(self, from_ccy: str, to_ccy: str) -> float:
        f, t = from_ccy.upper(), to_ccy.upper()
        if f == t:
            return 1.0
        for c in (f, t):
            if c not in self._to_pivot:
                raise NotFoundError(f"no FX rate available for {c}")
        return self._to_pivot[f] / self._to_pivot[t]

    def convert(self, amount: float, from_ccy: str, to_ccy: str) -> float:
        return amount * self.rate(from_ccy, to_ccy)

    @property
    def currencies(self) -> list[str]:
        return sorted(self._to_pivot)

    @classmethod
    def from_provider(cls, provider: MarketDataProvider, pairs: Sequence[str] = ("EURUSD", "GBPUSD", "USDJPY")) -> "FXRateBook":
        book = cls("USD")
        for p in pairs:
            book.set_rate(p, float(provider.get_history(p)["close"].iloc[-1]))
        return book


def multi_currency_valuation(portfolio: Portfolio, fx: FXRateBook, base_currency: Optional[str] = None) -> dict[str, Any]:
    """Value holdings quoted in different currencies in one base currency."""
    base = (base_currency or portfolio.base_currency).upper()
    rows = []
    total = fx.convert(portfolio.cash, portfolio.base_currency, base)
    by_ccy: dict[str, float] = defaultdict(float)
    by_ccy[portfolio.base_currency] += total
    for h in portfolio.holdings:
        value_base = fx.convert(h.market_value, h.currency, base)
        total += value_base
        by_ccy[h.currency] += value_base
        rows.append({"symbol": h.symbol, "currency": h.currency, "local_value": h.market_value,
                     "fx_rate": fx.rate(h.currency, base), "base_value": value_base})
    return {"base_currency": base, "total_value": total, "positions": rows,
            "currency_weights": {k: v / total for k, v in by_ccy.items()} if total else {}}


def fx_translation_pnl(local_value_start: float, local_value_end: float, fx_start: float, fx_end: float) -> dict[str, float]:
    """Split base-currency P&L into local asset and FX translation components."""
    base_start = local_value_start * fx_start
    base_end = local_value_end * fx_end
    local = (local_value_end - local_value_start) * fx_start
    fx_effect = local_value_end * (fx_end - fx_start)
    return {"total_pnl": base_end - base_start, "local_pnl": local, "fx_pnl": fx_effect}


# =============================================================================
# SECTION 88. WATCHLISTS AND ALERT RULES
# =============================================================================


class AlertOperator(str, enum.Enum):
    GT = ">"
    GE = ">="
    LT = "<"
    LE = "<="
    CROSSES_ABOVE = "crosses_above"
    CROSSES_BELOW = "crosses_below"
    PCT_CHANGE_ABOVE = "pct_change_above"
    PCT_CHANGE_BELOW = "pct_change_below"


ALERT_METRICS = ("price", "change_1d", "rsi_14", "volatility_30d", "volume_ratio", "distance_from_high",
                 "sma_50", "sma_200", "drawdown")


@dataclass
class AlertRule(ResultBase):
    rule_id: str
    owner_id: str
    symbol: str
    metric: str
    operator: AlertOperator
    threshold: float
    reference_metric: Optional[str] = None
    cooldown_minutes: int = 240
    active: bool = True
    note: str = ""
    last_triggered: Optional[str] = None

    def describe(self) -> str:
        target = self.reference_metric or f"{self.threshold:g}"
        return f"{self.symbol} {self.metric.replace('_', ' ')} {AlertOperator(self.operator).value.replace('_', ' ')} {target}"


def metric_snapshot(ohlcv: pd.DataFrame) -> dict[str, list[float]]:
    """Last two values of every alertable metric (for crossing detection)."""
    f = ohlc_frame(ohlcv)
    c = f["close"].to_numpy(float)
    require(len(c) >= 30, "at least 30 bars are needed to evaluate alerts")
    r = simple_returns(c)
    vol = rolling_volatility(r, 21)
    rel = relative_volume(f["volume"].to_numpy(float)) if f["volume"].sum() > 0 else np.full(len(c), np.nan)
    hi = pd.Series(c).rolling(252, min_periods=1).max().to_numpy()
    s50, s200 = sma(c, min(50, len(c))), sma(c, min(200, len(c)))
    rs = rsi(c)
    dd = c / np.maximum.accumulate(c) - 1

    def last2(arr: np.ndarray) -> list[float]:
        return [float(arr[-2]), float(arr[-1])]

    chg = np.concatenate([[np.nan], r])
    return {"price": last2(c), "change_1d": last2(chg), "rsi_14": last2(rs), "volatility_30d": last2(np.concatenate([[np.nan], vol])),
            "volume_ratio": last2(rel), "distance_from_high": last2(c / hi - 1), "sma_50": last2(s50), "sma_200": last2(s200),
            "drawdown": last2(dd)}


def evaluate_rule(rule: AlertRule, snapshot: Mapping[str, list[float]]) -> tuple[bool, float]:
    """Return (triggered, current value) for a rule against a metric snapshot."""
    require(rule.metric in snapshot, f"unknown alert metric '{rule.metric}'")
    prev, curr = snapshot[rule.metric]
    if rule.reference_metric:
        require(rule.reference_metric in snapshot, f"unknown reference metric '{rule.reference_metric}'")
        ref_prev, ref_curr = snapshot[rule.reference_metric]
    else:
        ref_prev = ref_curr = rule.threshold
    op = AlertOperator(rule.operator)
    if not math.isfinite(curr):
        return False, curr
    checks = {
        AlertOperator.GT: lambda: curr > ref_curr,
        AlertOperator.GE: lambda: curr >= ref_curr,
        AlertOperator.LT: lambda: curr < ref_curr,
        AlertOperator.LE: lambda: curr <= ref_curr,
        AlertOperator.CROSSES_ABOVE: lambda: math.isfinite(prev) and prev <= ref_prev and curr > ref_curr,
        AlertOperator.CROSSES_BELOW: lambda: math.isfinite(prev) and prev >= ref_prev and curr < ref_curr,
        AlertOperator.PCT_CHANGE_ABOVE: lambda: math.isfinite(prev) and prev != 0 and curr / prev - 1 > rule.threshold,
        AlertOperator.PCT_CHANGE_BELOW: lambda: math.isfinite(prev) and prev != 0 and curr / prev - 1 < rule.threshold,
    }
    return bool(checks[op]()), curr


class AlertEngine:
    """Stores user alert rules and evaluates them against market data."""

    def __init__(self, provider: Optional[MarketDataProvider] = None,
                 notifier: Optional[NotificationService] = None) -> None:
        self.provider = provider or get_market_data_provider()
        self.notifier = notifier
        self._rules: dict[str, AlertRule] = {}

    def add_rule(self, owner_id: str, symbol: str, metric: str, operator: Union[AlertOperator, str], threshold: float = 0.0,
                 *, reference_metric: Optional[str] = None, note: str = "", cooldown_minutes: int = 240) -> AlertRule:
        require(metric in ALERT_METRICS, f"unknown metric '{metric}'", allowed=list(ALERT_METRICS))
        if reference_metric is not None:
            require(reference_metric in ALERT_METRICS, f"unknown reference metric '{reference_metric}'")
        owner_rules = [r for r in self._rules.values() if r.owner_id == owner_id]
        require(len(owner_rules) < 200, "alert rule limit reached (200 per user)")
        rule = AlertRule(str(uuid.uuid4()), owner_id, symbol.upper(), metric, AlertOperator(operator), float(threshold),
                         reference_metric, cooldown_minutes, True, note[:280])
        self._rules[rule.rule_id] = rule
        return rule

    def remove_rule(self, rule_id: str, owner_id: str) -> None:
        rule = self._rules.get(rule_id)
        if rule is None or rule.owner_id != owner_id:
            raise NotFoundError("alert rule not found")
        del self._rules[rule_id]

    def rules(self, owner_id: Optional[str] = None) -> list[AlertRule]:
        return [r for r in self._rules.values() if owner_id is None or r.owner_id == owner_id]

    def run(self, now: Optional[_dt.datetime] = None) -> list[dict[str, Any]]:
        ts = now or _dt.datetime.now(_dt.timezone.utc)
        fired = []
        snapshots: dict[str, dict[str, list[float]]] = {}
        for rule in self._rules.values():
            if not rule.active:
                continue
            if rule.last_triggered:
                last = _dt.datetime.fromisoformat(rule.last_triggered)
                if ts - last < _dt.timedelta(minutes=rule.cooldown_minutes):
                    continue
            if rule.symbol not in snapshots:
                try:
                    snapshots[rule.symbol] = metric_snapshot(self.provider.get_history(rule.symbol))
                except (NotFoundError, InsufficientDataError, ValidationError) as exc:
                    logger.debug("alert data unavailable for %s: %s", rule.symbol, exc)
                    continue
            triggered, value = evaluate_rule(rule, snapshots[rule.symbol])
            if triggered:
                rule.last_triggered = ts.isoformat()
                event = {"rule_id": rule.rule_id, "owner_id": rule.owner_id, "symbol": rule.symbol,
                         "description": rule.describe(), "value": value, "triggered_at": rule.last_triggered}
                fired.append(event)
                if self.notifier:
                    self.notifier.notify(rule.owner_id, f"Alert: {rule.symbol}", f"{rule.describe()} (now {value:,.4g})",
                                         category="alerts", priority=NotificationPriority.HIGH, data=event)
        return fired


@dataclass
class Watchlist(ResultBase):
    watchlist_id: str
    owner_id: str
    name: str
    symbols: list[str]
    created_at: str

    def add(self, symbol: str) -> None:
        s = symbol.upper()
        require(re.fullmatch(r"[A-Z0-9.\-^=]{1,15}", s) is not None, f"invalid symbol '{symbol}'")
        if s not in self.symbols:
            require(len(self.symbols) < 500, "watchlist is full (500 symbols)")
            self.symbols.append(s)

    def remove(self, symbol: str) -> None:
        self.symbols = [x for x in self.symbols if x != symbol.upper()]


def watchlist_overview(watchlist: Watchlist, provider: Optional[MarketDataProvider] = None) -> list[dict[str, Any]]:
    """Quote, momentum and technical summary for every symbol on a watchlist."""
    prov = provider or get_market_data_provider()
    rows = []
    for sym in watchlist.symbols:
        try:
            hist = prov.get_history(sym)
            snap = analyze_equity(sym, hist)
            rows.append({"symbol": sym, "price": snap.last_price, "change_1d": snap.change_1d,
                         "change_1m": snap.change_1m, "rsi_14": snap.rsi_14, "trend": snap.trend,
                         "volatility_30d": snap.volatility_30d, "signals": snap.signals[:3]})
        except (NotFoundError, InsufficientDataError, ValidationError) as exc:
            rows.append({"symbol": sym, "error": str(exc)})
    return rows


# =============================================================================
# SECTION 89. DATA IMPORT, EXPORT AND SCHEMA VALIDATION
# =============================================================================


@dataclass
class FieldSpec:
    name: str
    kind: type
    required: bool = True
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[Sequence[Any]] = None
    pattern: Optional[str] = None


def validate_record(record: Mapping[str, Any], schema: Sequence[FieldSpec]) -> list[str]:
    """Validate one mapping against a light schema; returns error messages."""
    errors = []
    for spec in schema:
        if spec.name not in record or record[spec.name] in (None, ""):
            if spec.required:
                errors.append(f"{spec.name}: required")
            continue
        value = record[spec.name]
        try:
            if spec.kind is float:
                value = _coerce_amount(value)
            elif spec.kind is int:
                value = int(value)
            elif spec.kind is str:
                value = str(value)
        except (ValueError, ValidationError):
            errors.append(f"{spec.name}: expected {spec.kind.__name__}")
            continue
        if spec.minimum is not None and value < spec.minimum:
            errors.append(f"{spec.name}: below minimum {spec.minimum}")
        if spec.maximum is not None and value > spec.maximum:
            errors.append(f"{spec.name}: above maximum {spec.maximum}")
        if spec.choices is not None and value not in spec.choices:
            errors.append(f"{spec.name}: must be one of {list(spec.choices)}")
        if spec.pattern is not None and not re.fullmatch(spec.pattern, str(value)):
            errors.append(f"{spec.name}: invalid format")
    return errors


HOLDING_SCHEMA: list[FieldSpec] = [
    FieldSpec("symbol", str, pattern=r"[A-Za-z0-9.\-^=]{1,15}"),
    FieldSpec("quantity", float),
    FieldSpec("price", float, minimum=0.0),
    FieldSpec("asset_class", str, required=False,
              choices=("equity", "fixed_income", "commodity", "crypto", "fx", "real_assets", "cash", "credit")),
    FieldSpec("sector", str, required=False),
    FieldSpec("country", str, required=False, pattern=r"[A-Za-z]{2,3}"),
    FieldSpec("currency", str, required=False, pattern=r"[A-Za-z]{3}"),
    FieldSpec("cost_basis", float, required=False, minimum=0.0),
]


def parse_csv_text(text: str, *, max_rows: int = 100_000) -> list[dict[str, str]]:
    """Parse CSV text (from an upload) into dict rows with normalised headers."""
    import csv
    import io

    require(bool(text and text.strip()), "CSV is empty")
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    require(reader.fieldnames is not None, "CSV has no header row")
    rows = []
    for i, row in enumerate(reader):
        if i >= max_rows:
            raise ValidationError(f"CSV exceeds {max_rows} rows")
        rows.append({re.sub(r"\s+", "_", (k or "").strip().lower()): (v or "").strip() for k, v in row.items()})
    return rows


def import_holdings_csv(text: str, portfolio_name: str = "Imported") -> dict[str, Any]:
    """Build a portfolio from a holdings CSV, reporting row-level errors."""
    rows = parse_csv_text(text)
    portfolio = Portfolio(portfolio_name)
    errors = []
    for i, row in enumerate(rows, start=2):
        if row.get("symbol", "").upper() == "CASH":
            portfolio.cash += _coerce_amount(row.get("quantity") or row.get("value") or 0)
            continue
        problems = validate_record(row, HOLDING_SCHEMA)
        if problems:
            errors.append({"line": i, "errors": problems})
            continue
        portfolio.add(Holding(symbol=row["symbol"].upper(), quantity=_coerce_amount(row["quantity"]),
                              price=_coerce_amount(row["price"]), asset_class=row.get("asset_class") or "equity",
                              sector=row.get("sector") or "unclassified", country=(row.get("country") or "US").upper(),
                              currency=(row.get("currency") or "USD").upper(),
                              cost_basis=_coerce_amount(row["cost_basis"]) if row.get("cost_basis") else None))
    return {"portfolio": portfolio, "imported": len(portfolio.holdings), "errors": errors, "rows": len(rows)}


def import_statements_csv(text: str, ticker: str, name: str = "") -> CompanyFinancials:
    """Import statements from a long CSV with columns period, statement, item, value."""
    rows = parse_csv_text(text)
    require(bool(rows) and {"period", "statement", "item", "value"} <= set(rows[0]),
            "CSV must have period, statement, item and value columns")
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: {"income": {}, "balance": {}, "cash_flow": {}})
    prices: dict[str, float] = {}
    for r in rows:
        stmt = r["statement"].lower().replace(" ", "_")
        stmt = {"is": "income", "income_statement": "income", "bs": "balance", "balance_sheet": "balance",
                "cf": "cash_flow", "cashflow": "cash_flow", "cash_flow_statement": "cash_flow"}.get(stmt, stmt)
        if stmt == "market" and r["item"].lower() in {"share_price", "price"}:
            prices[r["period"]] = _coerce_amount(r["value"])
            continue
        require(stmt in {"income", "balance", "cash_flow"}, f"unknown statement '{r['statement']}'")
        grouped[r["period"]][stmt][r["item"]] = r["value"]
    payload = {"ticker": ticker, "name": name, "periods": [
        {"period": p, **stmts, "share_price": prices.get(p, 0.0)} for p, stmts in grouped.items()]}
    return CompanyFinancials.from_dict(payload)


def export_holdings_csv(portfolio: Portfolio) -> str:
    """Export holdings (and cash) as CSV."""
    rows = [{"symbol": h.symbol, "quantity": h.quantity, "price": h.price, "market_value": h.market_value,
             "asset_class": h.asset_class, "sector": h.sector, "country": h.country, "currency": h.currency,
             "cost_basis": h.cost_basis} for h in portfolio.holdings]
    rows.append({"symbol": "CASH", "quantity": portfolio.cash, "price": 1.0, "market_value": portfolio.cash})
    return rows_to_csv(rows)


def returns_from_csv(text: str, date_column: str = "date") -> pd.DataFrame:
    """Parse a wide CSV of prices (date + one column per asset) into a returns frame."""
    rows = parse_csv_text(text)
    frame = pd.DataFrame(rows)
    require(date_column in frame.columns, f"missing '{date_column}' column")
    frame.index = pd.to_datetime(frame.pop(date_column))
    frame = frame.apply(pd.to_numeric, errors="coerce").sort_index().dropna(how="all")
    return frame.pct_change().iloc[1:].dropna(how="any")
