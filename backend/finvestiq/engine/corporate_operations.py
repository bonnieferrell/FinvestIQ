"""Reconciliation, supply chain finance, loss models, fees, payroll, project risk, crop finance and covenants.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import optimize as sopt
from scipy import stats as sstats

from .foundations import (
    ArrayLike,
    ResultBase,
    ValidationError,
    annuity_payment,
    as_array,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    irr,
    npv,
    require,
    safe_divide,
)
from .quant_extensions import (
    life_table,
    survival_curve,
)
from .tax_inclusive_finance import (
    TaxSchedule,
    income_tax_calculation,
)
from .valuation import (
    black_scholes_price,
)

# =============================================================================
# SECTION 206. BANK RECONCILIATION
# =============================================================================


def _token_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def bank_reconciliation(bank_lines: Sequence[Mapping[str, Any]], ledger_lines: Sequence[Mapping[str, Any]], *,
                        date_window_days: int = 5, amount_tolerance: float = 0.01, min_score: float = 0.5,
                        allow_many_to_one: bool = True) -> dict[str, Any]:
    """Match bank statement lines to ledger entries.

    Pass 1 matches on exact reference; pass 2 scores candidates on amount, date distance and
    description similarity and assigns greedily by score; pass 3 (optional) looks for a group of
    ledger items on the same day that sum to one bank line (e.g. a batched deposit).
    """
    bank = [dict(b, _i=i) for i, b in enumerate(bank_lines)]
    ledger = [dict(l, _i=i) for i, l in enumerate(ledger_lines)]
    for row in bank + ledger:
        require("date" in row and "amount" in row, "every line needs a date and an amount")
        row["_d"] = pd.Timestamp(row["date"])
        row["_a"] = float(row["amount"])
    matched: list[dict[str, Any]] = []
    used_b: set[int] = set()
    used_l: set[int] = set()
    # Pass 1: shared reference numbers.
    by_ref = defaultdict(list)
    for l in ledger:
        if l.get("reference"):
            by_ref[str(l["reference"]).strip().lower()].append(l)
    for b in bank:
        ref = str(b.get("reference", "")).strip().lower()
        for l in by_ref.get(ref, []) if ref else []:
            if l["_i"] not in used_l and abs(l["_a"] - b["_a"]) <= amount_tolerance:
                matched.append({"bank": b["_i"], "ledger": [l["_i"]], "method": "reference", "score": 1.0})
                used_b.add(b["_i"])
                used_l.add(l["_i"])
                break
    # Pass 2: scored one-to-one candidates.
    candidates = []
    for b in bank:
        if b["_i"] in used_b:
            continue
        for l in ledger:
            if l["_i"] in used_l or abs(l["_a"] - b["_a"]) > amount_tolerance:
                continue
            gap = abs((b["_d"] - l["_d"]).days)
            if gap > date_window_days:
                continue
            sim = _token_similarity(str(b.get("description", "")), str(l.get("description", "")))
            score = 0.5 + 0.3 * (1 - gap / max(date_window_days, 1)) + 0.2 * sim
            if score >= min_score:
                candidates.append((score, b["_i"], l["_i"]))
    for score, bi, li in sorted(candidates, reverse=True):
        if bi in used_b or li in used_l:
            continue
        matched.append({"bank": bi, "ledger": [li], "method": "scored", "score": round(score, 4)})
        used_b.add(bi)
        used_l.add(li)
    # Pass 3: one bank line equal to the sum of several same-day ledger lines.
    if allow_many_to_one:
        for b in bank:
            if b["_i"] in used_b:
                continue
            pool = [l for l in ledger if l["_i"] not in used_l and abs((b["_d"] - l["_d"]).days) <= 1
                    and np.sign(l["_a"]) == np.sign(b["_a"])]
            if not 2 <= len(pool) <= 12:
                continue
            found = None
            for size in range(2, min(len(pool), 6) + 1):
                for combo in itertools.combinations(pool, size):
                    if abs(sum(c["_a"] for c in combo) - b["_a"]) <= amount_tolerance:
                        found = combo
                        break
                if found:
                    break
            if found:
                matched.append({"bank": b["_i"], "ledger": [c["_i"] for c in found], "method": "many_to_one", "score": 0.8})
                used_b.add(b["_i"])
                used_l.update(c["_i"] for c in found)
    unmatched_bank = [{k: v for k, v in b.items() if not k.startswith("_")} | {"index": b["_i"]} for b in bank if b["_i"] not in used_b]
    unmatched_ledger = [{k: v for k, v in l.items() if not k.startswith("_")} | {"index": l["_i"]} for l in ledger if l["_i"] not in used_l]
    return {"matches": matched, "match_rate_bank": safe_divide(len(used_b), len(bank), 1.0),
            "unmatched_bank": unmatched_bank, "unmatched_ledger": unmatched_ledger}


def reconciliation_statement(bank_balance: float, book_balance: float, recon: Mapping[str, Any]) -> dict[str, Any]:
    """Classic two-sided reconciliation from unmatched items.

    Unmatched ledger items are timing differences on the bank side (deposits in transit are positive,
    outstanding cheques negative).  Unmatched bank items need booking (fees, interest, direct debits).
    """
    in_transit = sum(float(l["amount"]) for l in recon["unmatched_ledger"] if float(l["amount"]) > 0)
    outstanding = sum(float(l["amount"]) for l in recon["unmatched_ledger"] if float(l["amount"]) < 0)
    to_book = sum(float(b["amount"]) for b in recon["unmatched_bank"])
    adjusted_bank = bank_balance + in_transit + outstanding
    adjusted_book = book_balance + to_book
    return {"bank_balance": bank_balance, "deposits_in_transit": in_transit, "outstanding_payments": outstanding,
            "adjusted_bank_balance": adjusted_bank, "book_balance": book_balance, "unbooked_bank_items": to_book,
            "adjusted_book_balance": adjusted_book, "difference": adjusted_bank - adjusted_book,
            "reconciled": abs(adjusted_bank - adjusted_book) < 0.005}


# =============================================================================
# SECTION 207. RECEIVABLES FINANCE AND SUPPLY CHAIN FINANCE
# =============================================================================


def factoring_cost(invoice_amount: float, *, advance_rate: float, discount_fee_rate: float, days_outstanding: int,
                   service_fee_rate: float = 0.0, recourse: bool = True) -> dict[str, Any]:
    """Cash advanced and the annualised cost of factoring an invoice."""
    ensure_positive(invoice_amount, "invoice_amount")
    ensure_in_range(advance_rate, 0.0, 1.0, "advance_rate")
    advance = invoice_amount * advance_rate
    discount = advance * discount_fee_rate * days_outstanding / 365
    service = invoice_amount * service_fee_rate
    rebate = invoice_amount - advance - discount - service
    total_cost = discount + service
    apr = safe_divide(total_cost, advance) * 365 / max(days_outstanding, 1)
    return {"advance": advance, "discount_fee": discount, "service_fee": service, "rebate_on_collection": rebate,
            "total_cost": total_cost, "effective_annual_rate": apr, "credit_risk_retained": recourse}


def reverse_factoring_benefits(invoice_amount: float, *, supplier_cost_of_funds: float, buyer_rating_rate: float,
                               bank_margin: float, original_terms_days: int, extended_terms_days: int,
                               buyer_cost_of_funds: float, days_paid_after_invoice: int = 10) -> dict[str, float]:
    """Gains for buyer and supplier when a supplier finance programme lets the buyer extend terms.

    The supplier is paid ``days_paid_after_invoice`` days after invoicing by the bank, at a discount priced
    off the buyer's credit, instead of waiting for the extended terms and funding the gap itself.
    """
    require(extended_terms_days >= original_terms_days, "extended terms must be at least the original terms")
    require(0 <= days_paid_after_invoice <= extended_terms_days, "early payment must fall within the extended terms")
    per_day = invoice_amount / 365
    programme_rate = buyer_rating_rate + bank_margin
    financed_days = extended_terms_days - days_paid_after_invoice
    with_programme = per_day * (programme_rate * financed_days + supplier_cost_of_funds * days_paid_after_invoice)
    extended_without = per_day * supplier_cost_of_funds * extended_terms_days
    original_cost = per_day * supplier_cost_of_funds * original_terms_days
    buyer_gain = per_day * buyer_cost_of_funds * (extended_terms_days - original_terms_days)
    return {"programme_rate": programme_rate, "supplier_cost_original_terms": original_cost,
            "supplier_cost_extended_terms_without_programme": extended_without,
            "supplier_cost_with_programme": with_programme,
            "supplier_saving_vs_extended_terms": extended_without - with_programme,
            "supplier_saving_vs_original_terms": original_cost - with_programme,
            "buyer_working_capital_gain": buyer_gain, "days_payables_extended": float(extended_terms_days - original_terms_days),
            "win_win": buyer_gain > 0 and original_cost - with_programme >= 0}


def dynamic_discounting_offer(invoice_amount: float, days_early: int, *, target_apr: float) -> dict[str, float]:
    """Sliding discount for paying early at a target annual return to the buyer."""
    discount_rate = target_apr * days_early / 365
    return {"discount": invoice_amount * discount_rate, "payment": invoice_amount * (1 - discount_rate),
            "discount_rate": discount_rate, "supplier_effective_cost": (1 / (1 - discount_rate)) ** (365 / max(days_early, 1)) - 1}


def borrowing_base(receivables: Mapping[str, float], inventory: float, *, eligible_buckets: Sequence[str] = ("current", "1-30", "31-60"),
                   ar_advance_rate: float = 0.85, inventory_advance_rate: float = 0.5, concentration_limit: Optional[float] = None,
                   customer_balances: Optional[Mapping[str, float]] = None, reserves: float = 0.0) -> dict[str, float]:
    """Asset-based lending availability from eligible receivables and inventory."""
    eligible_ar = sum(v for k, v in receivables.items() if k in eligible_buckets)
    excess = 0.0
    if concentration_limit and customer_balances:
        total = sum(customer_balances.values())
        excess = sum(max(v - concentration_limit * total, 0.0) for v in customer_balances.values())
    eligible_ar = max(eligible_ar - excess, 0.0)
    available = eligible_ar * ar_advance_rate + inventory * inventory_advance_rate - reserves
    return {"eligible_receivables": eligible_ar, "concentration_excess": excess, "receivables_availability": eligible_ar * ar_advance_rate,
            "inventory_availability": inventory * inventory_advance_rate, "reserves": reserves, "borrowing_base": max(available, 0.0)}


# =============================================================================
# SECTION 208. AGGREGATE LOSS MODELS
# =============================================================================


def panjer_recursion(frequency: str, frequency_params: Mapping[str, float], severity_pmf: ArrayLike, *, max_loss: int) -> np.ndarray:
    """Compound distribution of aggregate losses on a discretised severity grid (Panjer 1981).

    ``frequency`` is ``poisson`` (lam), ``negative_binomial`` (r, p) or ``binomial`` (n, p).
    ``severity_pmf[k]`` is the probability of a loss of ``k`` grid units.
    """
    f = as_array(severity_pmf, "severity_pmf")
    require(abs(f.sum() - 1) < 1e-6, "severity pmf must sum to 1")
    max_loss = ensure_int(max_loss, "max_loss", minimum=1)
    f = np.pad(f, (0, max(max_loss + 1 - len(f), 0)))[: max_loss + 1]
    if frequency == "poisson":
        lam = frequency_params["lam"]
        a, b = 0.0, lam
        g0 = math.exp(lam * (f[0] - 1))
    elif frequency == "negative_binomial":
        r, p = frequency_params["r"], frequency_params["p"]
        a, b = 1 - p, (r - 1) * (1 - p)
        g0 = (p / (1 - (1 - p) * f[0])) ** r
    elif frequency == "binomial":
        n, p = frequency_params["n"], frequency_params["p"]
        a, b = -p / (1 - p), (n + 1) * p / (1 - p)
        g0 = (1 - p + p * f[0]) ** n
    else:
        raise ValidationError("frequency must be poisson, negative_binomial or binomial")
    g = np.zeros(max_loss + 1)
    g[0] = g0
    denom = 1 - a * f[0]
    for s in range(1, max_loss + 1):
        j = np.arange(1, s + 1)
        g[s] = float(np.sum((a + b * j / s) * f[j] * g[s - j])) / denom
    return g


def discretise_severity(distribution: str, params: Mapping[str, float], *, unit: float, max_units: int) -> np.ndarray:
    """Mass-dispersal (rounding) discretisation of a continuous severity onto multiples of ``unit``."""
    dists = {"lognormal": lambda: sstats.lognorm(s=params["sigma"], scale=math.exp(params["mu"])),
             "gamma": lambda: sstats.gamma(a=params["shape"], scale=params["scale"]),
             "pareto": lambda: sstats.lomax(c=params["alpha"], scale=params["scale"]),
             "exponential": lambda: sstats.expon(scale=params["scale"])}
    require(distribution in dists, f"unsupported severity distribution '{distribution}'")
    d = dists[distribution]()
    edges = (np.arange(max_units + 1) + 0.5) * unit
    cdf = d.cdf(edges)
    pmf = np.diff(np.r_[0.0, cdf])
    pmf[-1] += 1 - cdf[-1]
    return pmf


def aggregate_loss_summary(pmf: ArrayLike, unit: float, *, confidence_levels: Sequence[float] = (0.95, 0.99, 0.995),
                           retention: Optional[float] = None, limit: Optional[float] = None) -> dict[str, Any]:
    """Mean, VaR and TVaR of an aggregate loss pmf, plus stop-loss layer pricing."""
    g = as_array(pmf, "pmf")
    x = np.arange(len(g)) * unit
    mean = float(np.sum(x * g))
    cdf = np.cumsum(g)
    out: dict[str, Any] = {"mean": mean, "std": float(math.sqrt(max(np.sum(x ** 2 * g) - mean ** 2, 0.0))),
                           "truncation_mass": float(max(1 - cdf[-1], 0.0))}
    for c in confidence_levels:
        idx = int(np.searchsorted(cdf, c))
        idx = min(idx, len(g) - 1)
        var = float(x[idx])
        tail = g[idx:]
        tvar = float(np.sum(x[idx:] * tail) / tail.sum()) if tail.sum() > 0 else var
        out[f"var_{c}"] = var
        out[f"tvar_{c}"] = tvar
    if retention is not None:
        layer = np.clip(x - retention, 0.0, (limit if limit is not None else float("inf")))
        out["stop_loss_premium"] = float(np.sum(layer * g))
    return out


def simulate_aggregate_losses(lam: float, severity: str, params: Mapping[str, float], *, years: int = 50_000,
                              seed: Optional[int] = 1, deductible: float = 0.0, per_claim_limit: Optional[float] = None) -> dict[str, Any]:
    """Monte Carlo compound Poisson losses with per-claim deductible and limit (checks Panjer and adds terms)."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(lam, size=years)
    n = int(counts.sum())
    if severity == "lognormal":
        sev = rng.lognormal(params["mu"], params["sigma"], size=n)
    elif severity == "gamma":
        sev = rng.gamma(params["shape"], params["scale"], size=n)
    elif severity == "pareto":
        sev = (rng.pareto(params["alpha"], size=n)) * params["scale"]
    elif severity == "exponential":
        sev = rng.exponential(params["scale"], size=n)
    else:
        raise ValidationError(f"unsupported severity '{severity}'")
    paid = np.maximum(sev - deductible, 0.0)
    if per_claim_limit is not None:
        paid = np.minimum(paid, per_claim_limit)
    owners = np.repeat(np.arange(years), counts)
    annual = np.bincount(owners, weights=paid, minlength=years)
    return {"mean": float(annual.mean()), "std": float(annual.std(ddof=1)), "p95": float(np.percentile(annual, 95)),
            "p99": float(np.percentile(annual, 99)), "p995": float(np.percentile(annual, 99.5)),
            "probability_of_no_loss": float(np.mean(annual == 0)), "loss_elimination_ratio": 1 - safe_divide(float(paid.sum()), float(sev.sum()), 1.0)}


# =============================================================================
# SECTION 209. FUND FEES AND SHARE CLASS SELECTION
# =============================================================================


def fee_drag_projection(amount: float, years: int, gross_return: float, *, ongoing_charge: float, entry_load: float = 0.0,
                        exit_load: float = 0.0, platform_fee: float = 0.0, annual_contribution: float = 0.0) -> dict[str, Any]:
    """Ending value with and without fees and the cumulative cost of fees in money terms."""
    years = ensure_int(years, "years", minimum=1)
    net_r = (1 + gross_return) * (1 - ongoing_charge - platform_fee) - 1
    no_fee = with_fee = amount
    with_fee *= 1 - entry_load
    rows = []
    for y in range(1, years + 1):
        no_fee = no_fee * (1 + gross_return) + annual_contribution
        with_fee = with_fee * (1 + net_r) + annual_contribution * (1 - entry_load)
        rows.append({"year": y, "without_fees": no_fee, "with_fees": with_fee, "fee_cost": no_fee - with_fee})
    final = with_fee * (1 - exit_load)
    return {"final_without_fees": no_fee, "final_with_fees": final, "total_fee_cost": no_fee - final,
            "share_of_gains_lost": safe_divide(no_fee - final, no_fee - amount - annual_contribution * years),
            "reduction_in_yield": (final / (amount + 0.0)) ** (1 / years) - (no_fee / amount) ** (1 / years) if annual_contribution == 0 else None,
            "path": rows}


def share_class_breakeven(class_a: Mapping[str, float], class_b: Mapping[str, float], *, amount: float, gross_return: float,
                          max_years: int = 30) -> dict[str, Any]:
    """Which share class is cheaper over each holding period (front load + lower OCF versus no load + higher OCF)."""
    rows = []
    switch = None
    for y in range(1, max_years + 1):
        va = fee_drag_projection(amount, y, gross_return, ongoing_charge=class_a.get("ongoing_charge", 0.0),
                                 entry_load=class_a.get("entry_load", 0.0), exit_load=class_a.get("exit_load", 0.0))["final_with_fees"]
        vb = fee_drag_projection(amount, y, gross_return, ongoing_charge=class_b.get("ongoing_charge", 0.0),
                                 entry_load=class_b.get("entry_load", 0.0), exit_load=class_b.get("exit_load", 0.0))["final_with_fees"]
        better = "A" if va > vb else "B"
        if rows and rows[-1]["better"] != better and switch is None:
            switch = y
        rows.append({"years": y, "value_a": va, "value_b": vb, "better": better})
    return {"by_holding_period": rows, "breakeven_years": switch}


def total_cost_of_ownership(*, ongoing_charge: float, transaction_costs: float = 0.0, platform_fee: float = 0.0,
                            advice_fee: float = 0.0, performance_fee: float = 0.0, expected_alpha: float = 0.0) -> dict[str, float]:
    """All-in annual cost and the gross alpha a manager must earn to justify it."""
    total = ongoing_charge + transaction_costs + platform_fee + advice_fee + performance_fee
    return {"total_annual_cost": total, "net_expected_alpha": expected_alpha - total, "required_gross_alpha": total}


# =============================================================================
# SECTION 210. PENSION DECISIONS AND PAYROLL
# =============================================================================


def lump_sum_vs_annuity(lump_sum: float, annual_annuity: float, *, age: int, cola: float = 0.0, discount_rate: float = 0.05,
                        qx_func: Optional[Callable[[int], float]] = None, guaranteed_years: int = 0) -> dict[str, Any]:
    """Compare a pension lump-sum offer with the actuarial value of the lifetime annuity it replaces."""
    table = life_table(start_age=age, qx_func=qx_func)
    years = int(table.index.max() - age)
    surv = survival_curve(table, age, years)
    t = np.arange(1, years + 1)
    payments = annual_annuity * (1 + cola) ** (t - 1)
    probs = surv[1:].copy()
    probs[: guaranteed_years] = 1.0
    apv = float(np.sum(payments * probs / (1 + discount_rate) ** t))
    # Implied discount rate at which the lump sum equals the annuity's APV.
    def gap(r: float) -> float:
        return float(np.sum(payments * probs / (1 + r) ** t)) - lump_sum
    try:
        implied = float(sopt.brentq(gap, -0.05, 0.5))
    except ValueError:
        implied = float("nan")
    breakeven_age = None
    cum = 0.0
    for k, p in enumerate(payments, start=1):
        cum += p
        if cum >= lump_sum:
            breakeven_age = age + k
            break
    return {"annuity_actuarial_value": apv, "lump_sum": lump_sum, "lump_sum_to_value": safe_divide(lump_sum, apv),
            "implied_discount_rate": implied, "undiscounted_breakeven_age": breakeven_age,
            "life_expectancy": float(table.loc[age, "ex"]) + age,
            "favours": "lump sum" if lump_sum > apv else "annuity"}


def payroll_calculation(gross_pay: float, schedule: TaxSchedule, *, periods_per_year: int = 12,
                        pre_tax_deductions: float = 0.0, post_tax_deductions: float = 0.0,
                        employer_contribution_rate: float = 0.0, employer_contribution_cap: Optional[float] = None) -> dict[str, float]:
    """Per-period payslip using annualised withholding on the progressive schedule."""
    annual = gross_pay * periods_per_year
    annual_calc = income_tax_calculation(annual, schedule, pre_tax_contributions=pre_tax_deductions * periods_per_year)
    income_tax = annual_calc["income_tax"] / periods_per_year
    social = annual_calc["social_contributions"] / periods_per_year
    employer_base = min(gross_pay, employer_contribution_cap) if employer_contribution_cap else gross_pay
    employer = employer_base * employer_contribution_rate
    net = gross_pay - pre_tax_deductions - income_tax - social - post_tax_deductions
    return {"gross_pay": gross_pay, "pre_tax_deductions": pre_tax_deductions, "income_tax_withheld": income_tax,
            "employee_social_contributions": social, "post_tax_deductions": post_tax_deductions, "net_pay": net,
            "employer_contributions": employer, "total_employment_cost": gross_pay + employer}


def remittance_cost_comparison(amount: float, providers: Sequence[Mapping[str, float]], *, mid_market_rate: float) -> list[dict[str, Any]]:
    """Total cost of sending money abroad: fixed fee plus the FX margin against the mid-market rate."""
    out = []
    for p in providers:
        rate = float(p["rate"])
        fee = float(p.get("fee", 0.0)) + amount * float(p.get("fee_pct", 0.0))
        received = (amount - fee) * rate
        ideal = amount * mid_market_rate
        fx_margin = safe_divide(mid_market_rate - rate, mid_market_rate)
        out.append({"provider": p.get("name", "provider"), "recipient_gets": received, "fee": fee, "fx_margin": fx_margin,
                    "total_cost_pct": safe_divide(ideal - received, ideal), "total_cost_in_send_currency": safe_divide(ideal - received, mid_market_rate)})
    return sorted(out, key=lambda r: -r["recipient_gets"])


# =============================================================================
# SECTION 211. PROJECT COST CONTROL AND SCHEDULE RISK
# =============================================================================


def earned_value_metrics(*, budget_at_completion: float, planned_value: float, earned_value: float, actual_cost: float,
                         elapsed_periods: Optional[float] = None, planned_duration: Optional[float] = None) -> dict[str, Any]:
    """Earned value management: variances, indices and estimates at completion."""
    bac = ensure_positive(budget_at_completion, "budget_at_completion")
    pv, ev, ac = float(planned_value), float(earned_value), float(actual_cost)
    cpi = safe_divide(ev, ac)
    spi = safe_divide(ev, pv)
    out: dict[str, Any] = {
        "cost_variance": ev - ac, "schedule_variance": ev - pv, "cpi": cpi, "spi": spi,
        "percent_complete": ev / bac, "percent_spent": ac / bac,
        "eac_typical": safe_divide(bac, cpi), "eac_atypical": ac + (bac - ev),
        "eac_cpi_spi": ac + safe_divide(bac - ev, cpi * spi),
    }
    out["etc"] = out["eac_typical"] - ac
    out["vac"] = bac - out["eac_typical"]
    out["tcpi_to_bac"] = safe_divide(bac - ev, bac - ac)
    if elapsed_periods is not None and planned_duration:
        # Earned schedule: the time at which PV equalled today's EV (linear PV assumption).
        es = planned_duration * ev / bac
        out["earned_schedule"] = es
        out["spi_t"] = safe_divide(es, elapsed_periods)
        out["forecast_duration"] = safe_divide(planned_duration, out["spi_t"])
    status = []
    if cpi < 0.95:
        status.append("over budget")
    if spi < 0.95:
        status.append("behind schedule")
    out["status"] = ", ".join(status) if status else "on track"
    return out


def pert_estimate(optimistic: float, most_likely: float, pessimistic: float) -> dict[str, float]:
    """Three-point (beta-PERT) mean and standard deviation."""
    require(optimistic <= most_likely <= pessimistic, "estimates must satisfy optimistic <= most likely <= pessimistic")
    mean = (optimistic + 4 * most_likely + pessimistic) / 6
    sd = (pessimistic - optimistic) / 6
    return {"mean": mean, "std": sd}


def _pert_sample(rng: np.random.Generator, o: float, m: float, p: float, size: int, lam: float = 4.0) -> np.ndarray:
    if p == o:
        return np.full(size, o)
    a = 1 + lam * (m - o) / (p - o)
    b = 1 + lam * (p - m) / (p - o)
    return o + rng.beta(a, b, size=size) * (p - o)


def project_schedule_monte_carlo(tasks: Sequence[Mapping[str, Any]], *, n: int = 20_000, seed: Optional[int] = 5,
                                 deadline: Optional[float] = None, correlation: float = 0.0) -> dict[str, Any]:
    """Monte Carlo of a task network with beta-PERT durations.

    Each task: ``name``, ``optimistic``, ``most_likely``, ``pessimistic`` and optional ``depends_on`` and
    ``cost_per_period``.  Returns completion percentiles, deadline probability and criticality indices.
    """
    names = [t["name"] for t in tasks]
    require(len(set(names)) == len(names), "task names must be unique")
    index = {name: i for i, name in enumerate(names)}
    deps = {t["name"]: list(t.get("depends_on", [])) for t in tasks}
    for name, ds in deps.items():
        for d in ds:
            require(d in index, f"task '{name}' depends on unknown task '{d}'")
    order, seen, temp = [], set(), set()

    def visit(node: str) -> None:
        if node in seen:
            return
        require(node not in temp, "task dependencies contain a cycle")
        temp.add(node)
        for d in deps[node]:
            visit(d)
        temp.discard(node)
        seen.add(node)
        order.append(node)

    for name in names:
        visit(name)
    rng = np.random.default_rng(seed)
    durations = np.zeros((n, len(tasks)))
    common = rng.standard_normal(n)
    for i, t in enumerate(tasks):
        o, m, p = float(t["optimistic"]), float(t["most_likely"]), float(t["pessimistic"])
        draws = _pert_sample(rng, o, m, p, n)
        if correlation > 0:
            # Induce rank correlation through a shared factor (Iman-Conover style re-ordering).
            score = math.sqrt(correlation) * common + math.sqrt(1 - correlation) * rng.standard_normal(n)
            draws = np.sort(draws)[np.argsort(np.argsort(score))]
        durations[:, i] = draws
    finish = np.zeros_like(durations)
    critical_parent = {}
    for name in order:
        i = index[name]
        if deps[name]:
            dep_idx = [index[d] for d in deps[name]]
            dep_finish = finish[:, dep_idx]
            start = dep_finish.max(axis=1)
            critical_parent[name] = (dep_idx, dep_finish.argmax(axis=1))
        else:
            start = np.zeros(n)
        finish[:, i] = start + durations[:, i]
    total = finish.max(axis=1)
    last = finish.argmax(axis=1)
    # Criticality: walk back from the final task along the binding predecessor in each run.
    critical = np.zeros(len(tasks))
    for run in range(min(n, 5000)):
        node = names[last[run]]
        while True:
            critical[index[node]] += 1
            if node not in critical_parent:
                break
            dep_idx, arg = critical_parent[node]
            node = names[dep_idx[arg[run]]]
    critical /= min(n, 5000)
    out: dict[str, Any] = {"mean_duration": float(total.mean()),
                           "percentiles": {f"p{q}": float(np.percentile(total, q)) for q in (10, 50, 80, 90, 95)},
                           "deterministic_duration": float(_deterministic_duration(tasks, order, deps, index)),
                           "criticality_index": {name: float(critical[index[name]]) for name in names}}
    if deadline is not None:
        out["probability_on_time"] = float(np.mean(total <= deadline))
    costs = np.array([float(t.get("cost_per_period", 0.0)) for t in tasks])
    if costs.any():
        cost = durations @ costs
        out["cost"] = {"mean": float(cost.mean()), "p80": float(np.percentile(cost, 80)), "p95": float(np.percentile(cost, 95))}
        out["contingency_p80"] = out["cost"]["p80"] - float(sum(float(t["most_likely"]) * c for t, c in zip(tasks, costs)))
    return out


def _deterministic_duration(tasks: Sequence[Mapping[str, Any]], order: Sequence[str], deps: Mapping[str, Sequence[str]],
                            index: Mapping[str, int]) -> float:
    finish: dict[str, float] = {}
    for name in order:
        t = tasks[index[name]]
        start = max((finish[d] for d in deps[name]), default=0.0)
        finish[name] = start + float(t["most_likely"])
    return max(finish.values())


# =============================================================================
# SECTION 212. HOUSEHOLD CASH MANAGEMENT TOOLS
# =============================================================================


def sinking_fund_plan(goals: Sequence[Mapping[str, Any]], *, as_of: str, savings_rate: float = 0.0) -> dict[str, Any]:
    """Monthly set-asides for known future expenses (insurance renewals, car service, school fees ...)."""
    asof = pd.Timestamp(as_of)
    r = savings_rate / 12
    rows = []
    for g in goals:
        due = pd.Timestamp(g["due_date"])
        months = max((due.year - asof.year) * 12 + due.month - asof.month, 1)
        target = ensure_positive(g["amount"], "amount") - float(g.get("saved", 0.0))
        if target <= 0:
            monthly = 0.0
        elif r > 0:
            monthly = target * r / ((1 + r) ** months - 1)
        else:
            monthly = target / months
        rows.append({"name": g.get("name", "goal"), "due_date": due.date().isoformat(), "months_left": months,
                     "remaining": max(target, 0.0), "monthly": monthly})
    rows.sort(key=lambda r_: r_["due_date"])
    return {"goals": rows, "total_monthly": sum(r_["monthly"] for r_ in rows)}


def variable_income_smoothing(monthly_income: ArrayLike, *, baseline_percentile: float = 25.0, buffer_months: float = 3.0
                              ) -> dict[str, Any]:
    """Pay-yourself-a-salary plan for irregular earners: a conservative baseline and a buffer to fill first."""
    inc = as_array(monthly_income, "monthly_income", min_length=3)
    baseline = float(np.percentile(inc, baseline_percentile))
    buffer_target = baseline * buffer_months
    buffer, paid, rows = 0.0, [], []
    for m, x in enumerate(inc, start=1):
        buffer += x
        salary = min(baseline, buffer)
        buffer -= salary
        surplus = 0.0
        if buffer > buffer_target:
            surplus = buffer - buffer_target
            buffer = buffer_target
        paid.append(salary)
        rows.append({"month": m, "income": float(x), "salary_paid": salary, "buffer": buffer, "surplus_to_goals": surplus})
    shortfalls = sum(1 for p in paid if p < baseline - 1e-9)
    return {"baseline_salary": baseline, "buffer_target": buffer_target, "income_cv": float(inc.std(ddof=1) / inc.mean()),
            "months_below_baseline": shortfalls, "plan": rows}


def credit_card_minimum_payment_trap(balance: float, apr: float, *, min_pct: float = 0.02, min_floor: float = 25.0,
                                     fixed_payment: Optional[float] = None, max_months: int = 1200) -> dict[str, Any]:
    """Months and interest to clear a card paying only the minimum, compared with a fixed payment."""
    def run(pay: Callable[[float, float], float]) -> tuple[int, float]:
        bal, interest, m = float(balance), 0.0, 0
        while bal > 0.005 and m < max_months:
            m += 1
            charge = bal * apr / 12
            interest += charge
            bal += charge
            bal -= min(pay(bal, charge), bal)
        return m, interest

    m_min, i_min = run(lambda b, c: max(b * min_pct, min_floor, c + 1.0))
    result: dict[str, Any] = {"minimum_only_months": m_min, "minimum_only_interest": i_min,
                              "minimum_only_years": m_min / 12, "paid_off": m_min < max_months}
    if fixed_payment:
        m_fix, i_fix = run(lambda b, c: fixed_payment)
        result.update({"fixed_payment": fixed_payment, "fixed_months": m_fix, "fixed_interest": i_fix,
                       "interest_saved": i_min - i_fix, "months_saved": m_min - m_fix})
    return result


def vehicle_financing_options(price: float, *, cash_available: float, loan_rate: float, loan_months: int,
                              lease_monthly: float, lease_months: int, lease_due_at_signing: float, residual_value: float,
                              opportunity_rate: float = 0.04, expected_value_at_end: Optional[float] = None) -> list[dict[str, Any]]:
    """Net present cost of paying cash, financing and leasing a vehicle over the lease term."""
    r = opportunity_rate / 12
    horizon = lease_months
    resale = expected_value_at_end if expected_value_at_end is not None else residual_value

    def pv(cfs: np.ndarray) -> float:
        return float(np.sum(cfs / (1 + r) ** np.arange(len(cfs))))

    cash = np.zeros(horizon + 1)
    cash[0] = -price
    cash[-1] += resale
    down = min(cash_available, price * 0.2)
    loan_amt = price - down
    pmt = annuity_payment(loan_amt, loan_rate / 12, loan_months)
    fin = np.zeros(horizon + 1)
    fin[0] = -down
    fin[1:] -= pmt
    # Balance still owed at the end of the horizon is repaid from the sale.
    rr = loan_rate / 12
    owed = loan_amt * (1 + rr) ** horizon - pmt * ((1 + rr) ** horizon - 1) / rr if rr else loan_amt - pmt * horizon
    fin[-1] += resale - max(owed, 0.0)
    lease = np.zeros(horizon + 1)
    lease[0] = -lease_due_at_signing
    lease[1:] -= lease_monthly
    options = [("pay cash", cash), ("finance", fin), ("lease", lease)]
    rows = [{"option": n, "net_present_cost": -pv(c), "total_outlay": float(-c[c < 0].sum())} for n, c in options]
    rows.sort(key=lambda r_: r_["net_present_cost"])
    rows[0]["cheapest"] = True
    return rows


# =============================================================================
# SECTION 213. SEASONAL AGRICULTURAL FINANCE
# =============================================================================


def seasonal_crop_budget(*, area: float, expected_yield_per_area: float, price: float, input_costs: Mapping[str, float],
                         labour_cost: float = 0.0, other_costs: float = 0.0, yield_cv: float = 0.25, price_cv: float = 0.15,
                         price_yield_correlation: float = -0.3, n: int = 20_000, seed: Optional[int] = 13) -> dict[str, Any]:
    """Enterprise budget for one crop season with joint price-yield risk (lognormal, correlated)."""
    costs = float(sum(input_costs.values())) * area + labour_cost + other_costs
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, price_yield_correlation], [price_yield_correlation, 1.0]])
    z = rng.multivariate_normal([0, 0], cov, size=n)
    sy = math.sqrt(math.log(1 + yield_cv ** 2))
    sp = math.sqrt(math.log(1 + price_cv ** 2))
    yields = expected_yield_per_area * np.exp(sy * z[:, 0] - sy ** 2 / 2)
    prices = price * np.exp(sp * z[:, 1] - sp ** 2 / 2)
    revenue = yields * area * prices
    margin = revenue - costs
    breakeven_yield = costs / (area * price)
    return {"expected_revenue": float(revenue.mean()), "total_costs": costs, "expected_margin": float(margin.mean()),
            "probability_of_loss": float(np.mean(margin < 0)), "margin_p5": float(np.percentile(margin, 5)),
            "breakeven_yield_per_area": breakeven_yield, "breakeven_price": costs / (area * expected_yield_per_area),
            "cost_per_unit_output": costs / (area * expected_yield_per_area)}


def seasonal_loan_repayment(principal: float, annual_rate: float, *, disbursement_month: int, harvest_month: int,
                            grace_interest: bool = True, instalments_after_harvest: int = 1) -> dict[str, Any]:
    """Balloon-style seasonal loan aligned to the harvest: interest accrues (or is paid) until harvest."""
    months_to_harvest = (harvest_month - disbursement_month) % 12 or 12
    r = annual_rate / 12
    rows = []
    balance = principal
    for m in range(1, months_to_harvest + 1):
        interest = balance * r
        if grace_interest:
            balance += interest
            rows.append({"month": m, "payment": 0.0, "interest": interest, "balance": balance})
        else:
            rows.append({"month": m, "payment": interest, "interest": interest, "balance": balance})
    k = ensure_int(instalments_after_harvest, "instalments_after_harvest", minimum=1)
    pmt = annuity_payment(balance, r, k) if k > 1 else balance * (1 + r)
    for j in range(1, k + 1):
        interest = balance * r
        principal_paid = pmt - interest
        balance = max(balance - principal_paid, 0.0)
        rows.append({"month": months_to_harvest + j, "payment": pmt, "interest": interest, "balance": balance})
    total_paid = sum(r_["payment"] for r_ in rows)
    return {"schedule": rows, "total_paid": total_paid, "total_interest": total_paid - principal,
            "months_to_harvest": months_to_harvest}


def warehouse_receipt_financing(quantity: float, spot_price: float, *, loan_to_value: float, storage_cost_per_unit_month: float,
                                annual_rate: float, months: int, expected_price_at_sale: float) -> dict[str, float]:
    """Store the harvest, borrow against the receipt and sell later: is the seasonal price rise worth it?"""
    loan = quantity * spot_price * loan_to_value
    interest = loan * annual_rate * months / 12
    storage = quantity * storage_cost_per_unit_month * months
    sell_now = quantity * spot_price
    sell_later = quantity * expected_price_at_sale - interest - storage
    return {"loan_available": loan, "interest": interest, "storage": storage, "proceeds_sell_now": sell_now,
            "net_proceeds_store_and_sell": sell_later, "gain_from_storing": sell_later - sell_now,
            "breakeven_sale_price": (sell_now + interest + storage) / quantity}


# =============================================================================
# SECTION 214. EQUITY COMPENSATION PLANNING
# =============================================================================


@dataclass
class EquityGrant(ResultBase):
    grant_type: str  # "rsu", "iso", "nso" or "espp"
    shares: float
    grant_date: str
    strike: float = 0.0
    cliff_months: int = 12
    vesting_months: int = 48
    vesting_frequency_months: int = 1
    already_exercised: float = 0.0


def vesting_schedule(grant: EquityGrant, *, as_of: Optional[str] = None) -> dict[str, Any]:
    """Cliff plus periodic vesting: tranche dates, vested and unvested shares at ``as_of``."""
    require(grant.vesting_months >= grant.cliff_months >= 0, "vesting period must cover the cliff")
    start = pd.Timestamp(grant.grant_date)
    per_month = grant.shares / grant.vesting_months
    tranches = []
    if grant.cliff_months > 0:
        tranches.append({"date": (start + pd.DateOffset(months=grant.cliff_months)).date().isoformat(),
                         "shares": per_month * grant.cliff_months})
    m = grant.cliff_months + grant.vesting_frequency_months
    while m <= grant.vesting_months:
        tranches.append({"date": (start + pd.DateOffset(months=m)).date().isoformat(), "shares": per_month * grant.vesting_frequency_months})
        m += grant.vesting_frequency_months
    leftover = grant.shares - sum(t["shares"] for t in tranches)
    if abs(leftover) > 1e-9 and tranches:
        tranches[-1]["shares"] += leftover
    asof = pd.Timestamp(as_of) if as_of else pd.Timestamp.today().normalize()
    vested = sum(t["shares"] for t in tranches if pd.Timestamp(t["date"]) <= asof)
    return {"tranches": tranches, "vested": vested, "unvested": grant.shares - vested,
            "exercisable": max(vested - grant.already_exercised, 0.0) if grant.grant_type in {"iso", "nso"} else 0.0,
            "fully_vested_on": tranches[-1]["date"] if tranches else grant.grant_date}


def equity_compensation_value(grants: Sequence[EquityGrant], share_price: float, *, as_of: Optional[str] = None,
                              volatility: float = 0.4, rate: float = 0.04, years_to_expiry: float = 10.0) -> dict[str, Any]:
    """Intrinsic and Black-Scholes value of an equity package, split into vested and unvested."""
    rows = []
    for g in grants:
        sched = vesting_schedule(g, as_of=as_of)
        if g.grant_type in {"rsu", "espp"}:
            per_share_intrinsic = share_price
            per_share_fair = share_price
        else:
            per_share_intrinsic = max(share_price - g.strike, 0.0)
            per_share_fair = black_scholes_price(share_price, g.strike, years_to_expiry, rate, volatility, "call")
        rows.append({"type": g.grant_type, "grant_date": g.grant_date, "shares": g.shares, "strike": g.strike,
                     "vested": sched["vested"], "unvested": sched["unvested"],
                     "vested_intrinsic": sched["vested"] * per_share_intrinsic, "unvested_intrinsic": sched["unvested"] * per_share_intrinsic,
                     "fair_value": g.shares * per_share_fair})
    return {"grants": rows, "total_intrinsic": sum(r["vested_intrinsic"] + r["unvested_intrinsic"] for r in rows),
            "vested_intrinsic": sum(r["vested_intrinsic"] for r in rows), "total_fair_value": sum(r["fair_value"] for r in rows)}


def option_exercise_tax(shares: float, strike: float, fmv_at_exercise: float, sale_price: float, *, option_type: str,
                        ordinary_rate: float, long_term_rate: float, amt_rate: float = 0.28, held_long_term: bool = True,
                        amt_exemption_remaining: float = 0.0) -> dict[str, Any]:
    """Tax on exercising and selling stock options.

    NSOs: the spread at exercise is ordinary income; later growth is a capital gain.  ISOs: no regular
    tax at exercise but the spread is an AMT preference item; a qualifying disposition taxes the whole
    gain at long-term rates, a disqualifying one taxes the spread as ordinary income.
    """
    spread = max(fmv_at_exercise - strike, 0.0) * shares
    gain_after = (sale_price - fmv_at_exercise) * shares
    total_gain = (sale_price - strike) * shares
    cg_rate = long_term_rate if held_long_term else ordinary_rate
    if option_type == "nso":
        at_exercise = spread * ordinary_rate
        at_sale = gain_after * cg_rate
        amt = 0.0
    elif option_type == "iso":
        amt = max(spread - amt_exemption_remaining, 0.0) * amt_rate
        at_exercise = 0.0
        if held_long_term:
            at_sale = total_gain * long_term_rate
        else:
            # Disqualifying disposition: the spread (capped at the actual gain) is ordinary income.
            ordinary_part = min(spread, max(total_gain, 0.0))
            at_sale = ordinary_part * ordinary_rate + (total_gain - ordinary_part) * cg_rate
    else:
        raise ValidationError("option_type must be 'nso' or 'iso'")
    total_tax = at_exercise + at_sale
    return {"exercise_cost": shares * strike, "spread_at_exercise": spread, "tax_at_exercise": at_exercise,
            "potential_amt": amt, "tax_at_sale": at_sale, "total_regular_tax": total_tax,
            "net_proceeds": shares * sale_price - shares * strike - total_tax,
            "effective_tax_rate_on_gain": safe_divide(total_tax, total_gain, 0.0)}


def espp_return(purchase_price_basis: float, price_at_purchase: float, *, discount: float = 0.15, lookback: bool = True,
                offering_months: int = 6, sale_price: Optional[float] = None) -> dict[str, float]:
    """Return on an employee stock purchase plan with a discount and an optional lookback."""
    base = min(purchase_price_basis, price_at_purchase) if lookback else price_at_purchase
    cost = base * (1 - discount)
    exit_price = price_at_purchase if sale_price is None else sale_price
    ret = exit_price / cost - 1
    # Contributions are spread over the offering, so the average dollar is invested for half the period.
    annualised = (1 + ret) ** (12 / max(offering_months / 2, 1e-9)) - 1
    return {"purchase_price": cost, "gain_per_share": exit_price - cost, "return": ret, "annualised_return": annualised}


def concentration_diversification_plan(position_value: float, total_wealth: float, *, target_share: float = 0.1,
                                       cost_basis: float = 0.0, cg_rate: float = 0.2, years: int = 3) -> dict[str, Any]:
    """Staged selling of a concentrated employer-stock position down to a target share of wealth."""
    excess = max(position_value - target_share * total_wealth, 0.0)
    years = ensure_int(years, "years", minimum=1)
    per_year = excess / years
    basis_share = safe_divide(cost_basis, position_value, 0.0)
    tax_per_year = per_year * (1 - basis_share) * cg_rate
    return {"current_share": safe_divide(position_value, total_wealth), "target_share": target_share, "excess_to_sell": excess,
            "sell_per_year": per_year, "estimated_tax_per_year": tax_per_year, "total_tax": tax_per_year * years}


# =============================================================================
# SECTION 215. MULTI-UNIT RETAIL AND FRANCHISE ECONOMICS
# =============================================================================


def store_unit_economics(*, build_out_cost: float, opening_costs: float, annual_sales: float, gross_margin: float,
                         occupancy_cost: float, labour_cost: float, other_operating_costs: float, royalty_rate: float = 0.0,
                         marketing_fund_rate: float = 0.0, ramp_years: int = 2, ramp_start_share: float = 0.7,
                         sales_growth: float = 0.02, years: int = 10, discount_rate: float = 0.12, terminal_multiple: float = 3.0
                         ) -> dict[str, Any]:
    """Four-wall EBITDA, cash-on-cash return, payback and NPV for a new store or franchise unit."""
    years = ensure_int(years, "years", minimum=1)
    investment = build_out_cost + opening_costs
    rows, cfs = [], [-investment]
    for y in range(1, years + 1):
        ramp = ramp_start_share + (1 - ramp_start_share) * min((y - 1) / max(ramp_years, 1), 1.0) if ramp_years else 1.0
        sales = annual_sales * ramp * (1 + sales_growth) ** (y - 1)
        fees = sales * (royalty_rate + marketing_fund_rate)
        ebitda = sales * gross_margin - occupancy_cost - labour_cost - other_operating_costs - fees
        cfs.append(ebitda)
        rows.append({"year": y, "sales": sales, "fees": fees, "four_wall_ebitda": ebitda, "margin": safe_divide(ebitda, sales)})
    cfs[-1] += max(rows[-1]["four_wall_ebitda"], 0.0) * terminal_multiple
    cum, payback = -investment, None
    for y, r in enumerate(rows, start=1):
        prev = cum
        cum += r["four_wall_ebitda"]
        if payback is None and cum >= 0:
            payback = y - 1 + (-prev / r["four_wall_ebitda"])
    mature = rows[min(ramp_years, years - 1)]["four_wall_ebitda"]
    return {"investment": investment, "years": rows, "mature_four_wall_ebitda": mature,
            "cash_on_cash_return": safe_divide(mature, investment), "sales_to_investment": safe_divide(annual_sales, investment),
            "payback_years": payback, "npv": npv(discount_rate, cfs), "irr": irr(cfs)}


def cannibalisation_adjusted_sales(new_store_sales: float, nearby_stores: Sequence[Mapping[str, float]], *,
                                   decay_km: float = 3.0, max_transfer: float = 0.25) -> dict[str, Any]:
    """Net incremental sales of a new site after transfer from existing stores (exponential distance decay)."""
    transfers = []
    for s in nearby_stores:
        share = max_transfer * math.exp(-float(s["distance_km"]) / decay_km)
        transfers.append({"store": s.get("name", "store"), "distance_km": float(s["distance_km"]),
                          "transfer_share": share, "sales_lost": float(s["sales"]) * share})
    lost = sum(t["sales_lost"] for t in transfers)
    return {"gross_sales": new_store_sales, "cannibalised": lost, "net_incremental_sales": new_store_sales - lost,
            "cannibalisation_rate": safe_divide(lost, new_store_sales, 0.0), "by_store": transfers}


def same_store_sales_growth(sales: pd.DataFrame, *, store_col: str = "store", period_col: str = "period", value_col: str = "sales",
                            min_age_periods: int = 12) -> pd.DataFrame:
    """Comparable-store growth: only stores open at least ``min_age_periods`` before both periods count."""
    df = sales[[store_col, period_col, value_col]].copy()
    df[period_col] = pd.PeriodIndex(df[period_col], freq="M")
    opened = df.groupby(store_col)[period_col].min()
    out = []
    periods = sorted(df[period_col].unique())
    for p in periods:
        prior = p - 12
        if prior not in set(periods):
            continue
        eligible = [s for s, o in opened.items() if (prior - o).n >= min_age_periods]
        cur = df[(df[period_col] == p) & df[store_col].isin(eligible)].set_index(store_col)[value_col]
        old = df[(df[period_col] == prior) & df[store_col].isin(eligible)].set_index(store_col)[value_col]
        common = cur.index.intersection(old.index)
        if len(common) == 0:
            continue
        out.append({"period": str(p), "comparable_stores": int(len(common)),
                    "same_store_growth": float(cur[common].sum() / old[common].sum() - 1),
                    "total_growth": float(df[df[period_col] == p][value_col].sum() / df[df[period_col] == prior][value_col].sum() - 1)})
    return pd.DataFrame(out)


def franchise_system_economics(units: int, average_unit_sales: float, *, royalty_rate: float, franchise_fee: float,
                               new_units_per_year: int, support_cost_per_unit: float, corporate_overhead: float,
                               years: int = 5, unit_growth_in_sales: float = 0.02) -> list[dict[str, float]]:
    """Franchisor P&L: royalties and initial fees against support costs as the system grows."""
    rows = []
    n = units
    for y in range(1, years + 1):
        n += new_units_per_year
        auv = average_unit_sales * (1 + unit_growth_in_sales) ** (y - 1)
        royalties = n * auv * royalty_rate
        fees = new_units_per_year * franchise_fee
        costs = n * support_cost_per_unit + corporate_overhead
        rows.append({"year": y, "units": n, "system_sales": n * auv, "royalties": royalties, "initial_fees": fees,
                     "franchisor_ebitda": royalties + fees - costs, "royalty_share_of_revenue": safe_divide(royalties, royalties + fees)})
    return rows


# =============================================================================
# SECTION 216. LOAN COVENANT FORECASTING
# =============================================================================


def covenant_compliance_forecast(projections: Sequence[Mapping[str, float]], covenants: Mapping[str, tuple[str, float]], *,
                                 ebitda_volatility: float = 0.15, n: int = 10_000, seed: Optional[int] = 17) -> dict[str, Any]:
    """Probability of breaching leverage and coverage covenants in each projected period.

    Each projection has ``ebitda``, ``net_debt`` and ``interest``.  Supported covenants:
    ``max_leverage`` (net debt / EBITDA), ``min_interest_cover`` (EBITDA / interest) and
    ``min_ebitda``.  EBITDA is shocked with a lognormal factor that is persistent across periods.
    """
    require(len(projections) > 0, "at least one projected period is required")
    rng = np.random.default_rng(seed)
    s = math.sqrt(math.log(1 + ebitda_volatility ** 2))
    shocks = np.exp(np.cumsum(rng.normal(-s ** 2 / 2, s, size=(n, len(projections))), axis=1) / np.sqrt(np.arange(1, len(projections) + 1)))
    rows = []
    any_breach = np.zeros(n, dtype=bool)
    for t, proj in enumerate(projections):
        e = float(proj["ebitda"]) * shocks[:, t]
        breach = np.zeros(n, dtype=bool)
        detail = {}
        for name, (_direction, limit) in covenants.items():
            if name == "max_leverage":
                metric = np.where(e > 0, float(proj["net_debt"]) / np.maximum(e, 1e-9), np.inf)
                b = metric > limit
                base = safe_divide(float(proj["net_debt"]), float(proj["ebitda"]))
                headroom = 1 - base / limit
            elif name == "min_interest_cover":
                metric = e / max(float(proj["interest"]), 1e-9)
                b = metric < limit
                base = safe_divide(float(proj["ebitda"]), float(proj["interest"]))
                headroom = 1 - limit / base if base > 0 else -1.0
            elif name == "min_ebitda":
                b = e < limit
                base = float(proj["ebitda"])
                headroom = 1 - limit / base if base > 0 else -1.0
            else:
                raise ValidationError(f"unsupported covenant '{name}'")
            breach |= b
            detail[name] = {"base_case": base, "limit": limit, "headroom": headroom, "breach_probability": float(b.mean()),
                            "ebitda_cushion": float(proj["ebitda"]) * headroom if name != "min_interest_cover" else
                            float(proj["ebitda"]) - limit * float(proj["interest"])}
        any_breach |= breach
        rows.append({"period": proj.get("period", t + 1), "breach_probability": float(breach.mean()), "covenants": detail})
    return {"periods": rows, "cumulative_breach_probability": float(any_breach.mean()),
            "first_period_at_risk": next((r["period"] for r in rows if r["breach_probability"] > 0.1), None)}


def equity_cure_amount(ebitda: float, net_debt: float, max_leverage: float, *, cure_applied_to: str = "debt") -> dict[str, float]:
    """Equity injection needed to cure a leverage breach, applied to debt paydown or added to EBITDA."""
    current = safe_divide(net_debt, ebitda)
    if current <= max_leverage:
        return {"current_leverage": current, "cure_needed": 0.0}
    if cure_applied_to == "debt":
        cure = net_debt - max_leverage * ebitda
    elif cure_applied_to == "ebitda":
        cure = net_debt / max_leverage - ebitda
    else:
        raise ValidationError("cure_applied_to must be 'debt' or 'ebitda'")
    return {"current_leverage": current, "cure_needed": cure}


# =============================================================================
# SECTION 217. NONPROFIT FUND ACCOUNTING AND GRANTS
# =============================================================================


def grant_budget_tracking(budget: Mapping[str, float], actuals: Mapping[str, float], *, award_amount: float,
                          indirect_rate: float = 0.0, months_elapsed: int, months_total: int,
                          rebudget_tolerance: float = 0.10) -> dict[str, Any]:
    """Spend against a restricted grant budget, indirect cost recovery and rebudgeting flags."""
    direct_budget = sum(budget.values())
    direct_spent = sum(actuals.get(k, 0.0) for k in budget)
    indirect = direct_spent * indirect_rate
    total_spent = direct_spent + indirect
    elapsed = months_elapsed / months_total
    lines = []
    for k, b in budget.items():
        a = float(actuals.get(k, 0.0))
        variance = safe_divide(a - b * elapsed, b * elapsed, 0.0) if b > 0 and elapsed > 0 else 0.0
        lines.append({"line": k, "budget": b, "spent": a, "remaining": b - a, "burn_vs_time": variance,
                      "needs_rebudget_approval": abs(a - b) > rebudget_tolerance * award_amount and a > b})
    burn_rate = safe_divide(total_spent, elapsed, 0.0)
    return {"award": award_amount, "direct_budget": direct_budget, "direct_spent": direct_spent, "indirect_recovered": indirect,
            "total_spent": total_spent, "remaining_award": award_amount - total_spent, "time_elapsed": elapsed,
            "spend_rate_vs_time": safe_divide(total_spent / award_amount, elapsed, 0.0),
            "projected_unspent_at_end": award_amount - burn_rate, "lines": lines,
            "status": "underspending" if total_spent / award_amount < elapsed - 0.15 else
                      "overspending" if total_spent / award_amount > elapsed + 0.15 else "on pace"}


def net_asset_classification(transactions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Roll contributions, expenses and releases into net assets with and without donor restrictions."""
    without, with_r = 0.0, defaultdict(float)
    for t in transactions:
        kind = t["kind"]
        amount = float(t["amount"])
        purpose = t.get("restriction")
        if kind == "contribution":
            if purpose:
                with_r[purpose] += amount
            else:
                without += amount
        elif kind == "release":
            require(purpose is not None, "a release needs the restriction it satisfies")
            take = min(amount, with_r[purpose])
            with_r[purpose] -= take
            without += take
        elif kind == "expense":
            without -= amount
        else:
            raise ValidationError(f"unknown transaction kind '{kind}'")
    return {"without_donor_restrictions": without, "with_donor_restrictions": dict(with_r),
            "total_net_assets": without + sum(with_r.values())}


def program_efficiency_ratios(program_expenses: float, management_general: float, fundraising: float, contributions: float,
                              *, unrestricted_net_assets: Optional[float] = None) -> dict[str, float]:
    """Program expense ratio, fundraising efficiency and months of operating reserve."""
    total = program_expenses + management_general + fundraising
    out = {"program_expense_ratio": safe_divide(program_expenses, total), "overhead_ratio": safe_divide(management_general + fundraising, total),
           "cost_to_raise_one_dollar": safe_divide(fundraising, contributions), "fundraising_efficiency": safe_divide(contributions, fundraising)}
    if unrestricted_net_assets is not None:
        out["operating_reserve_months"] = safe_divide(unrestricted_net_assets, total / 12)
    return out
