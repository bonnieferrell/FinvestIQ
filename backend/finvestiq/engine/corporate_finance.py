"""Subscription cohorts, venture financing, scorecards, journal testing, CVP, inventory, CLV and refinancing.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Union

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
    as_matrix,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    require,
    safe_divide,
)

# =============================================================================
# SECTION 191. SUBSCRIPTION REVENUE AND COHORT MODELLING
# =============================================================================


@dataclass
class SubscriptionEvent(ResultBase):
    customer_id: str
    month: str  # YYYY-MM
    mrr: float  # customer's MRR in that month (0 = not a customer)


def mrr_bridge(events: Sequence[Union[SubscriptionEvent, Mapping[str, Any]]]) -> pd.DataFrame:
    """Monthly MRR movements: new, expansion, contraction, churn and reactivation per month."""
    rows = [e.to_dict() if isinstance(e, SubscriptionEvent) else dict(e) for e in events]
    require(len(rows) > 0, "no subscription events supplied")
    df = pd.DataFrame(rows)
    require({"customer_id", "month", "mrr"} <= set(df.columns), "events need customer_id, month and mrr")
    grid = df.pivot_table(index="customer_id", columns="month", values="mrr", aggfunc="sum", fill_value=0.0)
    months = sorted(grid.columns)
    grid = grid[months]
    ever_active = pd.Series(False, index=grid.index)
    out = []
    for i, m in enumerate(months):
        cur = grid[m]
        prev = grid[months[i - 1]] if i > 0 else pd.Series(0.0, index=grid.index)
        started = (prev <= 0) & (cur > 0)
        new = float(cur[started & ~ever_active].sum())
        reactivation = float(cur[started & ever_active].sum())
        both = (prev > 0) & (cur > 0)
        delta = cur[both] - prev[both]
        expansion = float(delta[delta > 0].sum())
        contraction = float(-delta[delta < 0].sum())
        churn = float(prev[(prev > 0) & (cur <= 0)].sum())
        ever_active |= cur > 0
        out.append({"month": m, "starting_mrr": float(prev.sum()), "new": new, "expansion": expansion,
                    "contraction": contraction, "churn": churn, "reactivation": reactivation, "ending_mrr": float(cur.sum()),
                    "customers": int((cur > 0).sum())})
    bridge = pd.DataFrame(out)
    bridge["net_new_mrr"] = bridge["new"] + bridge["expansion"] + bridge["reactivation"] - bridge["contraction"] - bridge["churn"]
    starting = bridge["starting_mrr"].replace(0, np.nan)
    bridge["gross_revenue_retention"] = 1 - (bridge["contraction"] + bridge["churn"]) / starting
    bridge["net_revenue_retention"] = 1 + (bridge["expansion"] - bridge["contraction"] - bridge["churn"]) / starting
    bridge["quick_ratio"] = (bridge["new"] + bridge["expansion"] + bridge["reactivation"]) / \
        (bridge["contraction"] + bridge["churn"]).replace(0, np.nan)
    return bridge


def revenue_cohort_matrix(events: Sequence[Union[SubscriptionEvent, Mapping[str, Any]]], *, normalise: bool = True) -> pd.DataFrame:
    """MRR by acquisition cohort (rows) and months since acquisition (columns), optionally as % of month 0."""
    rows = [e.to_dict() if isinstance(e, SubscriptionEvent) else dict(e) for e in events]
    df = pd.DataFrame(rows)
    df = df[df["mrr"] > 0].copy()
    require(len(df) > 0, "no positive MRR events")
    df["period"] = pd.PeriodIndex(df["month"], freq="M")
    first = df.groupby("customer_id")["period"].min().rename("cohort")
    df = df.join(first, on="customer_id")
    df["age"] = (df["period"] - df["cohort"]).apply(lambda x: x.n)
    matrix = df.pivot_table(index=df["cohort"].astype(str), columns="age", values="mrr", aggfunc="sum")
    if normalise:
        matrix = matrix.div(matrix[0], axis=0)
    return matrix.sort_index()


def fit_retention_curve(cohort_matrix: pd.DataFrame, *, model: str = "power") -> dict[str, Any]:
    """Fit a decay curve to average cohort revenue retention.

    ``power``: r(t) = a * (t+1)^-b,  ``exponential``: r(t) = a * exp(-b t),
    ``shifted_beta_geometric`` uses the sBG survival on logo-style retention.
    """
    avg = cohort_matrix.mean(axis=0, skipna=True)
    avg = avg[avg.index > 0].dropna()
    require(len(avg) >= 3, "need at least three months of cohort history")
    t = avg.index.to_numpy(dtype=float)
    y = np.clip(avg.to_numpy(dtype=float), 1e-6, None)
    if model == "power":
        slope, intercept = np.polyfit(np.log(t + 1), np.log(y), 1)
        params = {"a": float(math.exp(intercept)), "b": float(-slope)}
        fn = lambda s: params["a"] * (np.asarray(s, dtype=float) + 1) ** -params["b"]
    elif model == "exponential":
        slope, intercept = np.polyfit(t, np.log(y), 1)
        params = {"a": float(math.exp(intercept)), "b": float(-slope)}
        fn = lambda s: params["a"] * np.exp(-params["b"] * np.asarray(s, dtype=float))
    elif model == "shifted_beta_geometric":
        yy = np.minimum(y, 1.0)

        def sbg_survival(s: np.ndarray, a: float, b: float) -> np.ndarray:
            s = np.asarray(s, dtype=float)
            return np.exp(_betaln(a, b + s) - _betaln(a, b))

        def loss(theta: np.ndarray) -> float:
            a, b = np.exp(theta)
            return float(np.sum((sbg_survival(t, a, b) - yy) ** 2))

        res = sopt.minimize(loss, x0=np.log([1.0, 3.0]), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-12})
        a, b = np.exp(res.x)
        params = {"alpha": float(a), "beta": float(b)}
        fn = lambda s: sbg_survival(np.asarray(s, dtype=float), params["alpha"], params["beta"])
    else:
        raise ValidationError("model must be 'power', 'exponential' or 'shifted_beta_geometric'")
    fitted = fn(t)
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"model": model, "parameters": params, "r_squared": 1 - safe_divide(ss_res, ss_tot, 0.0),
            "observed": dict(zip(t.astype(int).tolist(), y.tolist())), "curve": fn}


def _betaln(a: Any, b: Any) -> Any:
    from scipy.special import betaln
    return betaln(a, b)


def project_subscription_revenue(new_mrr_per_month: ArrayLike, retention: Callable[[Any], Any], *, existing_cohorts: Optional[Mapping[int, float]] = None,
                                 months: Optional[int] = None) -> pd.DataFrame:
    """Layer-cake revenue forecast: each month's new MRR decays along the retention curve.

    ``existing_cohorts`` maps cohort age (months) to its current MRR; future MRR follows the curve
    relative to its current age.
    """
    new = as_array(new_mrr_per_month, "new_mrr_per_month")
    horizon = int(months or len(new))
    total = np.zeros(horizon)
    from_new = np.zeros(horizon)
    for start, amount in enumerate(new[:horizon]):
        ages = np.arange(horizon - start)
        layer = amount * np.concatenate([[1.0], np.asarray(retention(ages[1:]), dtype=float)])
        from_new[start:] += layer
    total += from_new
    from_existing = np.zeros(horizon)
    for age, mrr in (existing_cohorts or {}).items():
        base = float(retention(np.array([age]))[0]) if age > 0 else 1.0
        future = np.asarray(retention(np.arange(age + 1, age + 1 + horizon)), dtype=float)
        from_existing += mrr * future / max(base, 1e-9)
    total += from_existing
    return pd.DataFrame({"month": np.arange(1, horizon + 1), "mrr_from_new": from_new, "mrr_from_existing": from_existing,
                         "total_mrr": total, "arr": total * 12})


def customer_lifetime_value_from_curve(arpa: float, gross_margin: float, retention: Callable[[Any], Any], *,
                                       discount_rate_annual: float = 0.10, horizon_months: int = 120) -> dict[str, float]:
    """Discounted gross-margin LTV using a fitted retention curve instead of a constant churn rate."""
    t = np.arange(horizon_months)
    surv = np.concatenate([[1.0], np.asarray(retention(t[1:]), dtype=float)])
    disc = (1 + discount_rate_annual) ** (-t / 12)
    ltv = float(np.sum(arpa * gross_margin * surv * disc))
    return {"ltv": ltv, "expected_lifetime_months": float(np.sum(surv)), "horizon_months": float(horizon_months)}


def saas_efficiency_metrics(*, net_new_arr: float, sales_marketing_spend: float, gross_margin: float, revenue_growth: float,
                            fcf_margin: float, burn: float = 0.0, new_arr_from_new_customers: Optional[float] = None,
                            new_customers: Optional[int] = None) -> dict[str, Any]:
    """Board-level efficiency KPIs: magic number, burn multiple, Rule of 40, CAC payback."""
    magic = safe_divide(net_new_arr, sales_marketing_spend)
    burn_multiple = safe_divide(burn, net_new_arr) if burn > 0 else 0.0
    rule_of_40 = (revenue_growth + fcf_margin) * 100
    payback = None
    if new_arr_from_new_customers and new_customers:
        cac = sales_marketing_spend / new_customers
        monthly_gm_per_customer = new_arr_from_new_customers / new_customers / 12 * gross_margin
        payback = safe_divide(cac, monthly_gm_per_customer)
    grade = ("excellent" if burn_multiple < 1 else "good" if burn_multiple < 1.5 else "suspect" if burn_multiple < 2 else "bad") if burn > 0 else "self-funding"
    return {"magic_number": magic, "burn_multiple": burn_multiple, "burn_multiple_grade": grade, "rule_of_40": rule_of_40,
            "passes_rule_of_40": rule_of_40 >= 40, "cac_payback_months": payback,
            "sales_efficiency_grade": "efficient" if magic >= 0.75 else "average" if magic >= 0.5 else "inefficient"}


def startup_runway_model(cash: float, *, starting_mrr: float, mrr_growth: float, gross_margin: float, fixed_costs: float,
                         cost_growth: float = 0.0, headcount_plan: Optional[Mapping[int, float]] = None, months: int = 36,
                         min_cash: float = 0.0) -> dict[str, Any]:
    """Monthly cash model: when does cash run out and when does the company reach break-even?"""
    months = ensure_int(months, "months", minimum=1)
    rows, c, mrr, costs = [], float(cash), float(starting_mrr), float(fixed_costs)
    zero_month = breakeven_month = None
    for m in range(1, months + 1):
        if m > 1:
            mrr *= 1 + mrr_growth
            costs *= 1 + cost_growth
        costs += float((headcount_plan or {}).get(m, 0.0))
        gross_profit = mrr * gross_margin
        net = gross_profit - costs
        c += net
        if breakeven_month is None and net >= 0:
            breakeven_month = m
        if zero_month is None and c < min_cash:
            zero_month = m
        rows.append({"month": m, "mrr": mrr, "gross_profit": gross_profit, "operating_costs": costs, "net_burn": -net, "cash": c})
    first_burn = rows[0]["net_burn"]
    return {"months": rows, "cash_out_month": zero_month, "breakeven_month": breakeven_month,
            "default_alive": breakeven_month is not None and (zero_month is None or breakeven_month < zero_month),
            "initial_runway_months": safe_divide(cash, first_burn, float("inf")) if first_burn > 0 else float("inf")}


def required_growth_to_breakeven(cash: float, *, starting_mrr: float, gross_margin: float, fixed_costs: float,
                                 months: int = 24) -> dict[str, float]:
    """Lowest constant monthly MRR growth that reaches break-even before cash runs out (bisection)."""
    def alive(g: float) -> bool:
        return bool(startup_runway_model(cash, starting_mrr=starting_mrr, mrr_growth=g, gross_margin=gross_margin,
                                         fixed_costs=fixed_costs, months=months)["default_alive"])
    if alive(0.0):
        return {"required_monthly_growth": 0.0, "annualised": 0.0}
    lo, hi = 0.0, 2.0
    if not alive(hi):
        return {"required_monthly_growth": float("nan"), "annualised": float("nan")}
    for _ in range(60):
        mid = (lo + hi) / 2
        if alive(mid):
            hi = mid
        else:
            lo = mid
    return {"required_monthly_growth": hi, "annualised": (1 + hi) ** 12 - 1}


# =============================================================================
# SECTION 192. VENTURE FINANCING INSTRUMENTS AND EXIT WATERFALLS
# =============================================================================


@dataclass
class SafeNote(ResultBase):
    holder: str
    investment: float
    valuation_cap: Optional[float] = None
    discount: float = 0.0
    post_money: bool = True


@dataclass
class ConvertibleNote(ResultBase):
    holder: str
    principal: float
    interest_rate: float
    years_outstanding: float
    valuation_cap: Optional[float] = None
    discount: float = 0.0
    compounding: bool = False

    def amount_due(self) -> float:
        if self.compounding:
            return self.principal * (1 + self.interest_rate) ** self.years_outstanding
        return self.principal * (1 + self.interest_rate * self.years_outstanding)


@dataclass
class ShareClass(ResultBase):
    name: str
    shares: float
    invested: float = 0.0
    liquidation_multiple: float = 1.0
    participating: bool = False
    participation_cap: Optional[float] = None  # total return multiple cap for participating preferred
    seniority: int = 0  # higher is paid first
    is_preferred: bool = True
    conversion_ratio: float = 1.0


def priced_round_with_conversions(common_shares: Mapping[str, float], *, pre_money: float, new_money: float,
                                  safes: Sequence[SafeNote] = (), notes: Sequence[ConvertibleNote] = (),
                                  target_pool: float = 0.0, existing_pool: float = 0.0, investor: str = "series_a"
                                  ) -> dict[str, Any]:
    """Convert SAFEs and notes into a priced round with a post-money option pool target.

    Pre-money SAFEs/notes convert at the lower of the cap price (cap / pre-money capitalisation) and the
    discounted round price; post-money SAFEs use cap / post-money-SAFE capitalisation.  The pool top-up
    is included in the pre-money (the "option pool shuffle"), so it dilutes existing holders only.
    The share price is solved by fixed-point iteration because the conversions and the pool depend on it.
    """
    ensure_positive(pre_money, "pre_money")
    ensure_positive(new_money, "new_money", allow_zero=True)
    require(0 <= target_pool < 0.5, "target_pool must be between 0 and 50%")
    base = float(sum(common_shares.values())) + existing_pool
    require(base > 0, "existing capitalisation must be positive")
    price = pre_money / base
    for _ in range(200):
        conv: dict[str, float] = {}
        for s in safes:
            if s.post_money and s.valuation_cap:
                continue
            cap_price = s.valuation_cap / base if s.valuation_cap else float("inf")
            conv[s.holder] = conv.get(s.holder, 0.0) + s.investment / min(cap_price, price * (1 - s.discount))
        for n in notes:
            cap_price = n.valuation_cap / base if n.valuation_cap else float("inf")
            conv[n.holder] = conv.get(n.holder, 0.0) + n.amount_due() / min(cap_price, price * (1 - n.discount))
        # Post-money SAFEs own investment / cap of the capitalisation just before the round, which
        # includes every converting instrument (themselves included) but not the new pool top-up.
        post_safes = [s for s in safes if s.post_money and s.valuation_cap]
        if post_safes:
            safe_share = sum(s.investment / s.valuation_cap for s in post_safes)
            require(safe_share < 1, "post-money SAFE caps imply more than 100% ownership")
            capitalisation = (base + sum(conv.values())) / (1 - safe_share)
            for s in post_safes:
                by_cap = s.investment / s.valuation_cap * capitalisation
                by_discount = s.investment / (price * (1 - s.discount)) if s.discount else 0.0
                conv[s.holder] = conv.get(s.holder, 0.0) + max(by_cap, by_discount)
        converted = sum(conv.values())
        new_shares = new_money / price
        post_total_ex_pool = base - existing_pool + converted + new_shares
        # Pool so that (existing_pool + top_up) / post_total == target_pool.
        pool_total = target_pool * post_total_ex_pool / (1 - target_pool) if target_pool > 0 else existing_pool
        top_up = max(pool_total - existing_pool, 0.0)
        pre_money_shares = base + top_up + converted
        new_price = pre_money / pre_money_shares
        if abs(new_price - price) < 1e-12 * max(price, 1.0):
            price = new_price
            break
        price = new_price
    new_shares = new_money / price
    table: dict[str, float] = dict(common_shares)
    table["option_pool"] = existing_pool + top_up
    for holder, sh in conv.items():
        table[holder] = table.get(holder, 0.0) + sh
    table[investor] = table.get(investor, 0.0) + new_shares
    total = sum(table.values())
    return {"price_per_share": price, "pre_money": pre_money, "post_money": price * total, "new_investor_shares": new_shares,
            "pool_top_up": top_up, "converted_shares": conv, "shares": table,
            "ownership": {k: v / total for k, v in table.items()}, "fully_diluted_shares": total,
            "effective_pre_money_for_founders": price * float(sum(common_shares.values()))}


def liquidation_waterfall(exit_value: float, classes: Sequence[ShareClass], *, transaction_costs: float = 0.0,
                          debt: float = 0.0, management_carve_out: float = 0.0) -> dict[str, Any]:
    """Distribute exit proceeds across preferred and common classes.

    Non-participating preferred chooses the better of its preference or converting to common;
    this choice is solved iteratively because conversion changes the common price.  Participating
    preferred takes its preference and shares pro rata as common, up to an optional cap after which
    it would rather convert.
    """
    ensure_positive(exit_value, "exit_value", allow_zero=True)
    require(len(classes) > 0, "at least one share class is required")
    proceeds = max(exit_value - transaction_costs - debt, 0.0)
    carve = min(management_carve_out, proceeds)
    distributable = proceeds - carve
    converting = {c.name: not c.is_preferred for c in classes}

    def run(conv: Mapping[str, bool]) -> dict[str, float]:
        payout = {c.name: 0.0 for c in classes}
        remaining = distributable
        prefs = sorted([c for c in classes if c.is_preferred and not conv[c.name]], key=lambda c: -c.seniority)
        for level in sorted({c.seniority for c in prefs}, reverse=True):
            tier = [c for c in prefs if c.seniority == level]
            claim = sum(c.invested * c.liquidation_multiple for c in tier)
            paid = min(claim, remaining)
            for c in tier:
                payout[c.name] += paid * safe_divide(c.invested * c.liquidation_multiple, claim, 0.0)
            remaining -= paid
        # Residual shared by common, converted preferred and participating preferred (as-converted).
        sharers = [c for c in classes if conv[c.name] or not c.is_preferred or (c.participating and not conv[c.name])]
        for _ in range(len(classes) + 1):
            as_conv = {c.name: c.shares * (c.conversion_ratio if c.is_preferred else 1.0) for c in sharers}
            total_sh = sum(as_conv.values())
            if total_sh <= 0 or remaining <= 0:
                break
            alloc = {n: remaining * s / total_sh for n, s in as_conv.items()}
            capped = []
            for c in sharers:
                if c.is_preferred and c.participating and not conv[c.name] and c.participation_cap:
                    cap_total = c.invested * c.participation_cap
                    if payout[c.name] + alloc[c.name] > cap_total:
                        capped.append((c, cap_total - payout[c.name]))
            if not capped:
                for n, a in alloc.items():
                    payout[n] += a
                remaining = 0.0
                break
            for c, room in capped:
                take = max(room, 0.0)
                payout[c.name] += take
                remaining -= take
                sharers = [s for s in sharers if s.name != c.name]
        return payout

    payout = run(converting)
    for _ in range(4 * len(classes)):
        changed = False
        for c in classes:
            if not c.is_preferred:
                continue
            trial = dict(converting)
            trial[c.name] = not converting[c.name]
            alt = run(trial)
            if alt[c.name] > payout[c.name] + 1e-9:
                converting, payout, changed = trial, alt, True
        if not changed:
            break
    rows = []
    for c in classes:
        rows.append({"class": c.name, "payout": payout[c.name], "converted": bool(converting[c.name]) if c.is_preferred else None,
                     "multiple_on_invested": safe_divide(payout[c.name], c.invested) if c.invested else None,
                     "per_share": safe_divide(payout[c.name], c.shares, 0.0), "share_of_proceeds": safe_divide(payout[c.name], proceeds, 0.0)})
    return {"exit_value": exit_value, "net_proceeds": proceeds, "management_carve_out": carve, "distributions": rows,
            "check_total": sum(payout.values()) + carve}


def waterfall_breakpoints(classes: Sequence[ShareClass], *, max_exit: float, steps: int = 200) -> pd.DataFrame:
    """Payout of every class across a grid of exit values (for payoff diagrams)."""
    grid = np.linspace(0, max_exit, ensure_int(steps, "steps", minimum=2))
    rows = []
    for v in grid:
        res = liquidation_waterfall(float(v), classes)
        row = {"exit_value": float(v)}
        row.update({d["class"]: d["payout"] for d in res["distributions"]})
        rows.append(row)
    return pd.DataFrame(rows)


def founder_dilution_path(rounds: Sequence[Mapping[str, float]], founder_shares: float, *, other_common: float = 0.0
                          ) -> list[dict[str, float]]:
    """Founder ownership after a sequence of priced rounds, each ``{pre_money, raise, pool}``."""
    shares = {"founders": float(founder_shares), "other_common": float(other_common), "option_pool": 0.0}
    out = [{"round": 0, "founder_ownership": shares["founders"] / sum(shares.values()), "post_money": float("nan")}]
    for i, r in enumerate(rounds, start=1):
        base = {k: v for k, v in shares.items() if k != "option_pool"}
        res = priced_round_with_conversions(base, pre_money=float(r["pre_money"]), new_money=float(r["raise"]),
                                            target_pool=float(r.get("pool", 0.0)), existing_pool=shares["option_pool"],
                                            investor=f"round_{i}")
        shares = dict(res["shares"])
        out.append({"round": i, "founder_ownership": res["ownership"]["founders"], "post_money": res["post_money"],
                    "price_per_share": res["price_per_share"], "founder_stake_value": res["ownership"]["founders"] * res["post_money"]})
    return out


# =============================================================================
# SECTION 193. CREDIT SCORECARD DEVELOPMENT
# =============================================================================


def _bin_edges_quantile(x: np.ndarray, bins: int) -> np.ndarray:
    qs = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if len(qs) < 2:
        qs = np.array([x.min(), x.max() + 1e-9])
    qs[0], qs[-1] = -np.inf, np.inf
    return qs


def weight_of_evidence_table(feature: ArrayLike, target: ArrayLike, *, bins: int = 10, categorical: bool = False,
                             smoothing: float = 0.5) -> pd.DataFrame:
    """WoE and information value by bin. ``target`` is 1 for bad (default), 0 for good.

    WoE = ln(%good / %bad); a Laplace-style ``smoothing`` count avoids infinite values in empty cells.
    """
    y = as_array(target, "target")
    require(set(np.unique(y)) <= {0.0, 1.0}, "target must be binary (0 good, 1 bad)")
    if categorical:
        x = pd.Series(list(feature), dtype="object").astype(str)
        require(len(x) == len(y), "feature and target lengths differ")
        groups = x
        labels = sorted(groups.unique())
    else:
        xv = as_array(feature, "feature", allow_nan=True)
        ensure_same_length(xv, y, names=["feature", "target"])
        finite = np.isfinite(xv)
        edges = _bin_edges_quantile(xv[finite], bins) if finite.any() else np.array([-np.inf, np.inf])
        idx = np.digitize(xv, edges[1:-1], right=True)
        groups = pd.Series([f"[{edges[i]:.6g}, {edges[i + 1]:.6g})" if finite[k] else "missing"
                            for k, i in enumerate(idx)])
        labels = [f"[{edges[i]:.6g}, {edges[i + 1]:.6g})" for i in range(len(edges) - 1)]
        if (~finite).any():
            labels.append("missing")
    df = pd.DataFrame({"bin": groups.to_numpy(), "bad": y})
    total_bad = float(y.sum())
    total_good = float(len(y) - total_bad)
    require(total_bad > 0 and total_good > 0, "target needs both goods and bads")
    rows = []
    for label in labels:
        g = df[df["bin"] == label]
        bad = float(g["bad"].sum())
        good = float(len(g) - bad)
        pg = (good + smoothing) / (total_good + smoothing * len(labels))
        pb = (bad + smoothing) / (total_bad + smoothing * len(labels))
        woe = math.log(pg / pb)
        rows.append({"bin": label, "count": int(len(g)), "goods": good, "bads": bad, "bad_rate": safe_divide(bad, len(g), 0.0),
                     "dist_good": pg, "dist_bad": pb, "woe": woe, "iv_contribution": (pg - pb) * woe})
    table = pd.DataFrame(rows)
    table.attrs["information_value"] = float(table["iv_contribution"].sum())
    table.attrs["edges"] = None if categorical else edges
    return table


def information_value_strength(iv: float) -> str:
    """Conventional reading of information value."""
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious (check for leakage)"


def merge_bins_monotonic(table: pd.DataFrame, *, max_iterations: int = 50) -> list[list[str]]:
    """Group adjacent numeric bins until bad rates are monotonic (pool-adjacent-violators style)."""
    groups = [[b] for b in table["bin"] if b != "missing"]
    stats = {r["bin"]: (r["goods"], r["bads"]) for _, r in table.iterrows()}

    def rate(group: list[str]) -> float:
        g = sum(stats[b][0] for b in group)
        b = sum(stats[x][1] for x in group)
        return safe_divide(b, g + b, 0.0)

    rates = [rate(g) for g in groups]
    increasing = np.corrcoef(np.arange(len(rates)), rates)[0, 1] >= 0 if len(rates) > 2 and np.std(rates) > 0 else True
    for _ in range(max_iterations):
        rates = [rate(g) for g in groups]
        violation = next((i for i in range(len(rates) - 1)
                          if (rates[i + 1] < rates[i] if increasing else rates[i + 1] > rates[i])), None)
        if violation is None:
            break
        groups[violation] = groups[violation] + groups.pop(violation + 1)
    return groups


def woe_transform(feature: ArrayLike, table: pd.DataFrame) -> np.ndarray:
    """Replace raw values with the WoE of their bin, using the edges stored on the table."""
    edges = table.attrs.get("edges")
    if edges is None:
        mapping = dict(zip(table["bin"], table["woe"]))
        return np.array([mapping.get(str(v), 0.0) for v in feature], dtype=float)
    x = as_array(feature, "feature", allow_nan=True)
    idx = np.digitize(x, edges[1:-1], right=True)
    numeric = table[table["bin"] != "missing"]["woe"].to_numpy()
    missing_woe = float(table.loc[table["bin"] == "missing", "woe"].iloc[0]) if (table["bin"] == "missing").any() else 0.0
    return np.where(np.isfinite(x), numeric[np.clip(idx, 0, len(numeric) - 1)], missing_woe)


@dataclass
class Scorecard(ResultBase):
    features: list[str]
    coefficients: dict[str, float]
    intercept: float
    tables: dict[str, list[dict[str, Any]]]
    base_score: float
    base_odds: float
    pdo: float
    points: dict[str, dict[str, float]]
    information_values: dict[str, float]


def build_scorecard(data: pd.DataFrame, target: str, features: Sequence[str], *, bins: int = 8,
                    base_score: float = 600.0, base_odds: float = 50.0, pdo: float = 20.0,
                    categorical: Sequence[str] = (), l2: float = 1e-4) -> Scorecard:
    """WoE logistic scorecard scaled so ``base_score`` points equal ``base_odds``:1 good:bad and every
    ``pdo`` points double the odds."""
    require(target in data.columns, f"target column '{target}' not found")
    y = data[target].to_numpy(dtype=float)
    tables, X = {}, []
    for f in features:
        require(f in data.columns, f"feature '{f}' not found")
        t = weight_of_evidence_table(data[f].to_numpy() if f in categorical else data[f].to_numpy(dtype=float), y,
                                     bins=bins, categorical=f in categorical)
        tables[f] = t
        X.append(woe_transform(data[f].to_numpy() if f in categorical else data[f].to_numpy(dtype=float), t))
    Xm = np.column_stack(X)
    # Logistic regression of P(bad) on WoE values (ridge-penalised Newton-Raphson).
    Z = np.column_stack([np.ones(len(y)), Xm])
    beta = np.zeros(Z.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-Z @ beta))
        W = p * (1 - p)
        grad = Z.T @ (y - p) - l2 * np.r_[0.0, beta[1:]]
        H = (Z * W[:, None]).T @ Z + l2 * np.diag(np.r_[0.0, np.ones(len(beta) - 1)])
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    n = len(features)
    # Score = offset + factor * ln(good/bad odds) = offset - factor * (b0 + sum b_i * woe_i).
    points: dict[str, dict[str, float]] = {}
    for i, f in enumerate(features):
        points[f] = {row["bin"]: float(-(beta[i + 1] * row["woe"] + beta[0] / n) * factor + offset / n)
                     for _, row in tables[f].iterrows()}
    return Scorecard(features=list(features), coefficients={f: float(beta[i + 1]) for i, f in enumerate(features)},
                     intercept=float(beta[0]), tables={f: t.to_dict(orient="records") for f, t in tables.items()},
                     base_score=base_score, base_odds=base_odds, pdo=pdo, points=points,
                     information_values={f: float(t.attrs["information_value"]) for f, t in tables.items()})


def score_applicants(card: Scorecard, data: pd.DataFrame, *, categorical: Sequence[str] = ()) -> pd.DataFrame:
    """Total points, implied odds and probability of default for each row."""
    total = np.zeros(len(data))
    for f in card.features:
        table = pd.DataFrame(card.tables[f])
        if f in categorical:
            labels = data[f].astype(str).to_numpy()
        else:
            x = data[f].to_numpy(dtype=float)
            numeric_bins = [b for b in table["bin"] if b != "missing"]
            uppers = [float(b.split(",")[1].strip(" )")) for b in numeric_bins]
            idx = np.searchsorted(np.array(uppers), x, side="left")
            labels = np.where(np.isfinite(x), np.array(numeric_bins, dtype=object)[np.clip(idx, 0, len(numeric_bins) - 1)], "missing")
        total += np.array([card.points[f].get(str(l), 0.0) for l in labels])
    factor = card.pdo / math.log(2)
    offset = card.base_score - factor * math.log(card.base_odds)
    odds = np.exp((total - offset) / factor)
    return pd.DataFrame({"score": total, "odds_good_bad": odds, "probability_of_default": 1 / (1 + odds)}, index=data.index)


def discrimination_metrics(scores: ArrayLike, target: ArrayLike, *, higher_is_better: bool = True) -> dict[str, float]:
    """AUC (Mann-Whitney), Gini and the Kolmogorov-Smirnov statistic for a score."""
    s = as_array(scores, "scores")
    y = as_array(target, "target")
    ensure_same_length(s, y, names=["scores", "target"])
    risk = -s if higher_is_better else s
    bad, good = risk[y == 1], risk[y == 0]
    require(len(bad) > 0 and len(good) > 0, "need both goods and bads")
    ranks = sstats.rankdata(np.concatenate([bad, good]))
    auc = (ranks[: len(bad)].sum() - len(bad) * (len(bad) + 1) / 2) / (len(bad) * len(good))
    order = np.argsort(risk)[::-1]
    yb = y[order]
    cum_bad = np.cumsum(yb) / yb.sum()
    cum_good = np.cumsum(1 - yb) / (1 - yb).sum()
    ks = float(np.max(np.abs(cum_bad - cum_good)))
    return {"auc": float(auc), "gini": float(2 * auc - 1), "ks": ks}


def population_stability_index(expected: ArrayLike, actual: ArrayLike, *, bins: int = 10) -> dict[str, Any]:
    """PSI between a development sample and a recent sample of the same variable or score."""
    e = as_array(expected, "expected")
    a = as_array(actual, "actual")
    edges = _bin_edges_quantile(e, bins)
    pe = np.histogram(e, bins=edges)[0] / len(e)
    pa = np.histogram(a, bins=edges)[0] / len(a)
    pe = np.clip(pe, 1e-6, None)
    pa = np.clip(pa, 1e-6, None)
    contrib = (pa - pe) * np.log(pa / pe)
    psi = float(contrib.sum())
    return {"psi": psi, "status": "stable" if psi < 0.1 else "monitor" if psi < 0.25 else "significant shift",
            "bins": [{"expected": float(x), "actual": float(z), "contribution": float(c)} for x, z, c in zip(pe, pa, contrib)]}


def cutoff_strategy(scores: ArrayLike, target: ArrayLike, cutoffs: Sequence[float], *, profit_per_good: float = 1.0,
                    loss_per_bad: float = 5.0) -> list[dict[str, float]]:
    """Approval rate, bad rate among approvals and expected profit for candidate score cut-offs."""
    s = as_array(scores, "scores")
    y = as_array(target, "target")
    out = []
    for c in cutoffs:
        approved = s >= c
        n = int(approved.sum())
        bads = float(y[approved].sum())
        goods = n - bads
        out.append({"cutoff": float(c), "approval_rate": n / len(s), "bad_rate": safe_divide(bads, n, 0.0),
                    "expected_profit": goods * profit_per_good - bads * loss_per_bad})
    return out


# =============================================================================
# SECTION 194. JOURNAL ENTRY TESTING AND FORENSIC ANALYTICS
# =============================================================================


def _je_frame(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]]) -> pd.DataFrame:
    df = entries.copy() if isinstance(entries, pd.DataFrame) else pd.DataFrame(list(entries))
    for col in ("entry_id", "date", "account", "amount"):
        require(col in df.columns, f"journal entries need a '{col}' column")
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = df["amount"].astype(float)
    if "user" not in df.columns:
        df["user"] = "unknown"
    if "description" not in df.columns:
        df["description"] = ""
    return df


def unbalanced_entries(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, tolerance: float = 0.005) -> list[dict[str, Any]]:
    """Journal entries whose debit and credit lines (signed amounts) do not net to zero."""
    df = _je_frame(entries)
    sums = df.groupby("entry_id")["amount"].sum()
    bad = sums[sums.abs() > tolerance]
    return [{"entry_id": k, "imbalance": float(v)} for k, v in bad.items()]


def round_amount_entries(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, multiple: float = 1000.0,
                         min_amount: float = 10_000.0) -> pd.DataFrame:
    """Lines with large amounts that are exact multiples of a round number."""
    df = _je_frame(entries)
    amt = df["amount"].abs()
    mask = (amt >= min_amount) & (np.isclose(np.mod(amt, multiple), 0.0) | np.isclose(np.mod(amt, multiple), multiple))
    return df[mask]


def threshold_avoidance(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], threshold: float, *,
                        band: float = 0.05) -> dict[str, Any]:
    """Look for amounts clustering just below an approval threshold compared with just above it."""
    df = _je_frame(entries)
    # One observation per entry: its largest line, which is what an approval limit applies to.
    per_entry = df.loc[df["amount"].abs().groupby(df["entry_id"]).idxmax()]
    amt = per_entry["amount"].abs()
    below = per_entry[(amt >= threshold * (1 - band)) & (amt < threshold)]
    above = per_entry[(amt >= threshold) & (amt < threshold * (1 + band))]
    ratio = safe_divide(len(below), max(len(above), 1))
    # Binomial test: under no manipulation, below/above counts in symmetric bands are roughly equal.
    n = len(below) + len(above)
    p_value = float(sstats.binomtest(len(below), n, 0.5, alternative="greater").pvalue) if n > 0 else 1.0
    by_user = below.groupby("user").size().sort_values(ascending=False).head(5).to_dict()
    return {"threshold": threshold, "just_below": int(len(below)), "just_above": int(len(above)), "ratio": ratio,
            "p_value": p_value, "suspicious": p_value < 0.05 and len(below) >= 5, "top_users_below": by_user}


def timing_anomalies(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, period_end_days: int = 3,
                     holidays: Sequence[str] = ()) -> dict[str, Any]:
    """Entries posted on weekends, holidays, outside business hours or in the period-end window."""
    df = _je_frame(entries)
    hol = {pd.Timestamp(h).date() for h in holidays}
    weekend = df["date"].dt.dayofweek >= 5
    holiday = df["date"].dt.date.isin(hol)
    has_time = (df["date"].dt.hour + df["date"].dt.minute).sum() > 0
    after_hours = ((df["date"].dt.hour < 7) | (df["date"].dt.hour >= 20)) if has_time else pd.Series(False, index=df.index)
    month_end = df["date"] + pd.offsets.MonthEnd(0)
    period_end = (month_end - df["date"]).dt.days < period_end_days
    flags = pd.DataFrame({"weekend": weekend, "holiday": holiday, "after_hours": after_hours, "period_end": period_end})
    entry_flags = flags.groupby(df["entry_id"]).any()
    return {"counts": {k: int(v) for k, v in entry_flags.sum().items()},
            "share_of_entries": {k: float(v) for k, v in entry_flags.mean().items()},
            "flagged_entries": entry_flags[entry_flags[["weekend", "holiday", "after_hours"]].any(axis=1)].index.tolist()}


def duplicate_entries(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, window_days: int = 3) -> list[dict[str, Any]]:
    """Same account and amount posted by different entries within a short window (possible duplicates)."""
    df = _je_frame(entries).sort_values("date")
    out = []
    for (account, amount), grp in df.groupby(["account", "amount"]):
        if len(grp) < 2 or grp["entry_id"].nunique() < 2:
            continue
        dates = grp["date"].to_numpy()
        ids = grp["entry_id"].to_numpy()
        for i in range(1, len(grp)):
            gap = (dates[i] - dates[i - 1]).astype("timedelta64[D]").astype(int)
            if gap <= window_days and ids[i] != ids[i - 1]:
                out.append({"account": account, "amount": float(amount), "first_entry": ids[i - 1], "second_entry": ids[i],
                            "days_apart": int(gap)})
    return out


def sequence_gaps(entry_numbers: Sequence[Union[int, str]]) -> dict[str, Any]:
    """Missing and duplicated document numbers in what should be an unbroken sequence."""
    nums = sorted(int(re.sub(r"\D", "", str(n))) for n in entry_numbers if re.sub(r"\D", "", str(n)))
    require(len(nums) > 0, "no numeric entry numbers found")
    counts = Counter(nums)
    present = set(nums)
    missing = [n for n in range(nums[0], nums[-1] + 1) if n not in present]
    return {"first": nums[0], "last": nums[-1], "missing": missing[:500], "missing_count": len(missing),
            "duplicates": sorted(n for n, c in counts.items() if c > 1)}


def user_activity_profile(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, rare_account_threshold: int = 3
                          ) -> list[dict[str, Any]]:
    """Per-user posting volume and postings to accounts that user rarely touches."""
    df = _je_frame(entries)
    out = []
    for user, grp in df.groupby("user"):
        acct_counts = grp["account"].value_counts()
        rare = acct_counts[acct_counts <= rare_account_threshold]
        global_users = df.groupby("account")["user"].nunique()
        exclusive = [a for a in grp["account"].unique() if global_users.get(a, 0) == 1]
        out.append({"user": user, "entries": int(grp["entry_id"].nunique()), "lines": int(len(grp)),
                    "total_absolute_amount": float(grp["amount"].abs().sum()),
                    "rare_accounts": rare.index.tolist()[:20], "exclusive_accounts": exclusive[:20]})
    return sorted(out, key=lambda r: -r["total_absolute_amount"])


def journal_entry_risk_scores(entries: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, approval_threshold: Optional[float] = None,
                              keywords: Sequence[str] = ("adjust", "correction", "reclass", "plug", "override", "manual", "misc")
                              ) -> pd.DataFrame:
    """Combine red flags into an entry-level risk score for audit sampling."""
    df = _je_frame(entries)
    timing = timing_anomalies(df)
    flagged_time = set(timing["flagged_entries"])
    rounds = set(round_amount_entries(df)["entry_id"])
    unbalanced = {u["entry_id"] for u in unbalanced_entries(df)}
    dups = {d["second_entry"] for d in duplicate_entries(df)}
    kw = re.compile("|".join(re.escape(k) for k in keywords), re.I) if keywords else None
    rows = []
    amount_p99 = float(df["amount"].abs().quantile(0.99)) if len(df) > 1 else float("inf")
    for eid, grp in df.groupby("entry_id"):
        flags = []
        if eid in unbalanced:
            flags.append(("unbalanced", 5))
        if eid in flagged_time:
            flags.append(("unusual_timing", 2))
        if eid in rounds:
            flags.append(("round_amount", 1))
        if eid in dups:
            flags.append(("possible_duplicate", 3))
        if kw and grp["description"].astype(str).str.contains(kw).any():
            flags.append(("keyword", 1))
        big = float(grp["amount"].abs().max())
        if big >= amount_p99:
            flags.append(("large_amount", 2))
        if approval_threshold and approval_threshold * 0.95 <= big < approval_threshold:
            flags.append(("just_below_threshold", 3))
        rows.append({"entry_id": eid, "date": grp["date"].min().date().isoformat(), "user": grp["user"].iloc[0],
                     "max_line_amount": big, "risk_score": sum(w for _, w in flags), "flags": [f for f, _ in flags]})
    return pd.DataFrame(rows).sort_values("risk_score", ascending=False).reset_index(drop=True)


# =============================================================================
# SECTION 195. COST-VOLUME-PROFIT AND PRICING ANALYTICS
# =============================================================================


def cvp_analysis(price: float, variable_cost: float, fixed_costs: float, *, volume: Optional[float] = None,
                 target_profit: float = 0.0, tax_rate: float = 0.0) -> dict[str, Any]:
    """Break-even and target volumes, margin of safety and operating leverage."""
    ensure_positive(price, "price")
    cm = price - variable_cost
    require(cm > 0, "price must exceed variable cost for a break-even to exist")
    cm_ratio = cm / price
    pre_tax_target = target_profit / (1 - tax_rate) if tax_rate < 1 else float("inf")
    out: dict[str, Any] = {"contribution_margin": cm, "contribution_margin_ratio": cm_ratio,
                           "breakeven_units": fixed_costs / cm, "breakeven_revenue": fixed_costs / cm_ratio,
                           "target_units": (fixed_costs + pre_tax_target) / cm,
                           "target_revenue": (fixed_costs + pre_tax_target) / cm_ratio}
    if volume is not None:
        revenue = price * volume
        ebit = cm * volume - fixed_costs
        out.update({"revenue": revenue, "operating_income": ebit, "net_income": ebit * (1 - tax_rate) if ebit > 0 else ebit,
                    "margin_of_safety_units": volume - out["breakeven_units"],
                    "margin_of_safety_ratio": safe_divide(volume - out["breakeven_units"], volume),
                    "degree_of_operating_leverage": safe_divide(cm * volume, ebit)})
    return out


def multi_product_breakeven(products: Mapping[str, Mapping[str, float]], fixed_costs: float) -> dict[str, Any]:
    """Break-even for a sales mix. Each product: ``price``, ``variable_cost`` and ``mix`` (unit share)."""
    mix_total = sum(p["mix"] for p in products.values())
    require(mix_total > 0, "sales mix must be positive")
    weighted_cm = sum((p["price"] - p["variable_cost"]) * p["mix"] / mix_total for p in products.values())
    require(weighted_cm > 0, "weighted contribution margin must be positive")
    total_units = fixed_costs / weighted_cm
    by_product = {name: {"units": total_units * p["mix"] / mix_total, "revenue": total_units * p["mix"] / mix_total * p["price"]}
                  for name, p in products.items()}
    return {"weighted_contribution_margin": weighted_cm, "breakeven_units": total_units,
            "breakeven_revenue": sum(v["revenue"] for v in by_product.values()), "by_product": by_product}


def estimate_price_elasticity(prices: ArrayLike, quantities: ArrayLike, *, controls: Optional[ArrayLike] = None) -> dict[str, Any]:
    """Constant-elasticity demand: ln Q = a + e ln P (+ controls), fitted by OLS."""
    p = as_array(prices, "prices", min_length=3)
    q = as_array(quantities, "quantities", min_length=3)
    ensure_same_length(p, q, names=["prices", "quantities"])
    require(np.all(p > 0) and np.all(q > 0), "prices and quantities must be positive")
    X = [np.ones(len(p)), np.log(p)]
    if controls is not None:
        C = as_matrix(controls, "controls")
        require(C.shape[0] == len(p), "controls must have one row per observation")
        X.extend(C.T)
    Xm = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(Xm, np.log(q), rcond=None)
    resid = np.log(q) - Xm @ beta
    dof = max(len(q) - Xm.shape[1], 1)
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.pinv(Xm.T @ Xm)
    e = float(beta[1])
    se = float(math.sqrt(cov[1, 1]))
    r2 = 1 - float(resid @ resid) / float(np.sum((np.log(q) - np.log(q).mean()) ** 2))
    return {"elasticity": e, "std_error": se, "t_stat": safe_divide(e, se), "intercept": float(beta[0]), "r_squared": r2,
            "interpretation": "elastic" if e < -1 else "inelastic" if e > -1 else "unit elastic"}


def optimal_price_constant_elasticity(elasticity: float, marginal_cost: float) -> dict[str, float]:
    """Profit-maximising price under constant elasticity: P* = MC * e / (1 + e), valid for e < -1."""
    require(elasticity < -1, "optimal price only exists for elastic demand (elasticity < -1)")
    markup = elasticity / (1 + elasticity)
    price = marginal_cost * markup
    return {"optimal_price": price, "markup_over_cost": markup - 1, "lerner_index": -1 / elasticity}


def price_change_impact(price: float, volume: float, variable_cost: float, price_change: float, *, elasticity: float
                        ) -> dict[str, float]:
    """Profit effect of a price change with an elasticity-driven volume response, and the break-even volume change."""
    new_price = price * (1 + price_change)
    new_volume = volume * (1 + price_change) ** elasticity
    old_cm = (price - variable_cost) * volume
    new_cm = (new_price - variable_cost) * new_volume
    breakeven_volume_change = -price_change * price / (new_price - variable_cost) if new_price > variable_cost else float("nan")
    return {"new_price": new_price, "new_volume": new_volume, "volume_change": new_volume / volume - 1,
            "contribution_before": old_cm, "contribution_after": new_cm, "contribution_change": new_cm - old_cm,
            "breakeven_volume_change": breakeven_volume_change}


def price_waterfall(list_price: float, adjustments: Mapping[str, float], *, unit_cost: Optional[float] = None) -> dict[str, Any]:
    """Walk from list price to pocket price through discounts, rebates and allowances (each a share of list)."""
    steps, current = [], float(list_price)
    for name, pct in adjustments.items():
        reduction = list_price * float(pct)
        current -= reduction
        steps.append({"step": name, "reduction": reduction, "price_after": current})
    out = {"list_price": list_price, "pocket_price": current, "leakage": list_price - current,
           "leakage_share": safe_divide(list_price - current, list_price), "steps": steps}
    if unit_cost is not None:
        out["pocket_margin"] = safe_divide(current - unit_cost, current)
    return out


def make_or_buy(volume: float, *, internal_variable_cost: float, avoidable_fixed_costs: float, purchase_price: float,
                opportunity_cost: float = 0.0) -> dict[str, Any]:
    """Relevant-cost comparison of producing in-house versus outsourcing."""
    make = internal_variable_cost * volume + avoidable_fixed_costs + opportunity_cost
    buy = purchase_price * volume
    indifference = safe_divide(avoidable_fixed_costs + opportunity_cost, purchase_price - internal_variable_cost) \
        if purchase_price > internal_variable_cost else float("inf")
    return {"cost_to_make": make, "cost_to_buy": buy, "decision": "make" if make < buy else "buy", "saving": abs(buy - make),
            "indifference_volume": indifference}


def special_order_decision(units: float, offered_price: float, variable_cost: float, *, spare_capacity: float,
                           displaced_contribution_per_unit: float = 0.0, incremental_fixed_costs: float = 0.0) -> dict[str, Any]:
    """Accept a one-off order if it adds contribution after any displaced sales and setup costs."""
    displaced = max(units - spare_capacity, 0.0)
    incremental = (offered_price - variable_cost) * units - displaced * displaced_contribution_per_unit - incremental_fixed_costs
    min_price = variable_cost + (displaced * displaced_contribution_per_unit + incremental_fixed_costs) / units
    return {"incremental_profit": incremental, "accept": incremental > 0, "displaced_units": displaced, "minimum_acceptable_price": min_price}


# =============================================================================
# SECTION 196. INVENTORY PLANNING
# =============================================================================


def order_quantity_plan(annual_demand: float, order_cost: float, holding_cost_per_unit: float, *,
                            price_breaks: Optional[Sequence[tuple[float, float]]] = None,
                            holding_rate: Optional[float] = None) -> dict[str, Any]:
    """Classic EOQ, optionally with all-units quantity discounts.

    ``price_breaks`` is a list of (minimum quantity, unit price).  With discounts, holding cost is
    ``holding_rate`` times the unit price, and the best feasible quantity at each break is compared on
    total annual cost (purchase + ordering + holding).
    """
    D = ensure_positive(annual_demand, "annual_demand")
    S = ensure_positive(order_cost, "order_cost")
    if not price_breaks:
        H = ensure_positive(holding_cost_per_unit, "holding_cost_per_unit")
        q = math.sqrt(2 * D * S / H)
        return {"eoq": q, "orders_per_year": D / q, "cycle_days": 365 * q / D, "ordering_cost": D / q * S,
                "holding_cost": q / 2 * H, "total_relevant_cost": math.sqrt(2 * D * S * H)}
    require(holding_rate is not None and holding_rate > 0, "holding_rate is required with price breaks")
    breaks = sorted((float(q), float(p)) for q, p in price_breaks)
    candidates = []
    for i, (min_q, price) in enumerate(breaks):
        max_q = breaks[i + 1][0] - 1e-9 if i + 1 < len(breaks) else float("inf")
        h = holding_rate * price
        q = min(max(math.sqrt(2 * D * S / h), min_q), max_q)
        total = D * price + D / q * S + q / 2 * h
        candidates.append({"min_quantity": min_q, "unit_price": price, "order_quantity": q, "total_annual_cost": total})
    best = min(candidates, key=lambda c: c["total_annual_cost"])
    return {"eoq": best["order_quantity"], "unit_price": best["unit_price"], "total_annual_cost": best["total_annual_cost"],
            "candidates": candidates}


def safety_stock(*, service_level: float, demand_std_per_period: float, lead_time_periods: float,
                 mean_demand_per_period: float = 0.0, lead_time_std: float = 0.0) -> dict[str, float]:
    """Safety stock and reorder point for a cycle service level with demand and lead-time uncertainty."""
    z = float(sstats.norm.ppf(ensure_probability(service_level, "service_level")))
    sigma_ltd = math.sqrt(lead_time_periods * demand_std_per_period ** 2 + (mean_demand_per_period * lead_time_std) ** 2)
    ss = z * sigma_ltd
    rop = mean_demand_per_period * lead_time_periods + ss
    return {"z": z, "lead_time_demand_std": sigma_ltd, "safety_stock": ss, "reorder_point": rop}


def fill_rate_safety_stock(*, target_fill_rate: float, order_quantity: float, demand_std_per_period: float,
                           lead_time_periods: float) -> dict[str, float]:
    """Safety stock for a fill-rate (type II service) target using the standard normal loss function."""
    ensure_probability(target_fill_rate, "target_fill_rate")
    sigma = demand_std_per_period * math.sqrt(lead_time_periods)
    target_loss = (1 - target_fill_rate) * order_quantity / sigma

    def loss(z: float) -> float:
        return float(sstats.norm.pdf(z) - z * (1 - sstats.norm.cdf(z)))

    z = float(sopt.brentq(lambda k: loss(k) - target_loss, -5, 6))
    return {"z": z, "safety_stock": z * sigma, "expected_units_short_per_cycle": target_loss * sigma,
            "implied_cycle_service_level": float(sstats.norm.cdf(z))}


def abc_xyz_classification(items: Mapping[str, ArrayLike], unit_costs: Mapping[str, float], *,
                           a_share: float = 0.8, b_share: float = 0.95, x_cv: float = 0.5, y_cv: float = 1.0) -> list[dict[str, Any]]:
    """ABC by annual consumption value and XYZ by demand variability (coefficient of variation)."""
    rows = []
    for sku, demand in items.items():
        d = as_array(demand, f"demand[{sku}]")
        value = float(d.sum()) * float(unit_costs.get(sku, 0.0))
        cv = safe_divide(float(d.std(ddof=1)) if len(d) > 1 else 0.0, float(d.mean()), float("inf"))
        rows.append({"sku": sku, "annual_value": value, "cv": cv})
    rows.sort(key=lambda r: -r["annual_value"])
    total = sum(r["annual_value"] for r in rows) or 1.0
    cum = 0.0
    for r in rows:
        cum += r["annual_value"]
        r["cumulative_share"] = cum / total
        r["abc"] = "A" if cum / total <= a_share or r is rows[0] else "B" if cum / total <= b_share else "C"
        r["xyz"] = "X" if r["cv"] <= x_cv else "Y" if r["cv"] <= y_cv else "Z"
        r["class"] = r["abc"] + r["xyz"]
    return rows


def croston_forecast(demand: ArrayLike, *, alpha: float = 0.1, variant: str = "sba") -> dict[str, Any]:
    """Croston's method for intermittent demand; ``sba`` applies the Syntetos-Boylan bias correction."""
    d = as_array(demand, "demand", min_length=2)
    require(np.all(d >= 0), "demand must be non-negative")
    nz = np.flatnonzero(d > 0)
    require(len(nz) >= 2, "need at least two non-zero demands")
    z = d[nz[0]]
    p = float(nz[0] + 1)
    q = 1
    fitted = np.full(len(d), np.nan)
    for t in range(nz[0] + 1, len(d)):
        fitted[t] = z / p
        if d[t] > 0:
            z = alpha * d[t] + (1 - alpha) * z
            p = alpha * q + (1 - alpha) * p
            q = 1
        else:
            q += 1
    rate = z / p
    if variant == "sba":
        rate *= 1 - alpha / 2
    elif variant != "classic":
        raise ValidationError("variant must be 'classic' or 'sba'")
    adi = float(np.mean(np.diff(nz))) if len(nz) > 1 else float(len(d))
    cv2 = float((d[nz].std(ddof=1) / d[nz].mean()) ** 2) if len(nz) > 1 else 0.0
    pattern = ("smooth" if adi < 1.32 and cv2 < 0.49 else "erratic" if adi < 1.32 else
               "intermittent" if cv2 < 0.49 else "lumpy")
    return {"forecast_per_period": rate, "demand_size": float(z), "interval": float(p), "fitted": fitted.tolist(),
            "average_demand_interval": adi, "cv_squared": cv2, "demand_pattern": pattern}


def inventory_simulation(demand: ArrayLike, *, reorder_point: float, order_quantity: float, lead_time: int,
                         initial_stock: float, backorders: bool = True, unit_holding_cost: float = 0.0,
                         stockout_cost: float = 0.0, order_cost: float = 0.0) -> dict[str, Any]:
    """Simulate an (s, Q) continuous-review policy over a demand path."""
    d = as_array(demand, "demand")
    lead_time = ensure_int(lead_time, "lead_time", minimum=0)
    on_hand, backlog = float(initial_stock), 0.0
    pipeline: deque = deque()
    served = short = holding = orders = 0.0
    trace = []
    for t, demand_t in enumerate(d):
        while pipeline and pipeline[0][0] <= t:
            on_hand += pipeline.popleft()[1]
        if backorders and backlog > 0:
            fill = min(backlog, on_hand)
            on_hand -= fill
            backlog -= fill
        filled = min(demand_t, on_hand)
        on_hand -= filled
        served += filled
        unmet = demand_t - filled
        short += unmet
        if backorders:
            backlog += unmet
        position = on_hand - backlog + sum(q for _, q in pipeline)
        if position <= reorder_point:
            pipeline.append((t + lead_time + 1, order_quantity))
            orders += 1
        holding += on_hand
        trace.append({"period": t, "demand": float(demand_t), "on_hand": on_hand, "backlog": backlog, "position": position})
    total_demand = float(d.sum())
    cost = holding * unit_holding_cost + short * stockout_cost + orders * order_cost
    return {"fill_rate": safe_divide(served, total_demand, 1.0), "units_short": short, "orders_placed": int(orders),
            "average_on_hand": holding / len(d), "total_cost": cost,
            "stockout_periods": int(sum(1 for r in trace if r["on_hand"] <= 0 and r["demand"] > 0)), "trace": trace}


def inventory_turnover_metrics(cogs: float, average_inventory: float, *, obsolete_inventory: float = 0.0,
                               days: int = 365) -> dict[str, float]:
    """Turns, days on hand and the share of inventory that is obsolete."""
    turns = safe_divide(cogs, average_inventory)
    return {"turnover": turns, "days_inventory_outstanding": safe_divide(days, turns), "obsolete_share": safe_divide(obsolete_inventory, average_inventory, 0.0)}


# =============================================================================
# SECTION 197. PROBABILISTIC CUSTOMER LIFETIME VALUE
# =============================================================================


def rfm_summary(transactions: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, observation_end: Optional[str] = None,
                time_unit_days: float = 7.0) -> pd.DataFrame:
    """Frequency (repeat purchases), recency and tenure T per customer, plus mean repeat order value."""
    df = transactions.copy() if isinstance(transactions, pd.DataFrame) else pd.DataFrame(list(transactions))
    for col in ("customer_id", "date", "amount"):
        require(col in df.columns, f"transactions need a '{col}' column")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    end = pd.Timestamp(observation_end) if observation_end else df["date"].max()
    daily = df.groupby(["customer_id", "date"], as_index=False)["amount"].sum()
    rows = []
    for cid, g in daily.groupby("customer_id"):
        g = g.sort_values("date")
        first, last = g["date"].iloc[0], g["date"].iloc[-1]
        repeat = g.iloc[1:]
        rows.append({"customer_id": cid, "frequency": int(len(repeat)),
                     "recency": (last - first).days / time_unit_days, "T": (end - first).days / time_unit_days,
                     "monetary_value": float(repeat["amount"].mean()) if len(repeat) else 0.0})
    return pd.DataFrame(rows).set_index("customer_id")


def fit_bg_nbd(summary: pd.DataFrame) -> dict[str, float]:
    """Maximum-likelihood BG/NBD (Fader, Hardie and Lee 2005) parameters r, alpha, a, b."""
    from scipy.special import gammaln
    x = summary["frequency"].to_numpy(dtype=float)
    tx = summary["recency"].to_numpy(dtype=float)
    T = summary["T"].to_numpy(dtype=float)
    require(len(x) >= 10, "need at least ten customers to fit BG/NBD")

    def nll(theta: np.ndarray) -> float:
        r, alpha, a, b = np.exp(theta)
        a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
        a3 = -(r + x) * np.log(alpha + T)
        a4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + tx), -np.inf)
        ll = a1 + a2 + np.logaddexp(a3, a4)
        return float(-ll.sum())

    best = None
    for start in ([0.5, 5.0, 0.5, 2.0], [1.0, 1.0, 1.0, 1.0], [0.2, 10.0, 0.8, 3.0]):
        res = sopt.minimize(nll, np.log(start), method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-7, "fatol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    r, alpha, a, b = np.exp(best.x)
    return {"r": float(r), "alpha": float(alpha), "a": float(a), "b": float(b), "log_likelihood": float(-best.fun)}


def bg_nbd_probability_alive(params: Mapping[str, float], frequency: ArrayLike, recency: ArrayLike, T: ArrayLike) -> np.ndarray:
    """P(customer still active | x, t_x, T)."""
    x = as_array(frequency, "frequency")
    tx = as_array(recency, "recency")
    t_ = as_array(T, "T")
    r, alpha, a, b = params["r"], params["alpha"], params["a"], params["b"]
    ratio = (a / (b + np.maximum(x, 1) - 1)) * ((alpha + t_) / (alpha + tx)) ** (r + x)
    return np.where(x == 0, 1.0, 1.0 / (1.0 + ratio))


def bg_nbd_expected_purchases(params: Mapping[str, float], t: float, frequency: ArrayLike, recency: ArrayLike, T: ArrayLike) -> np.ndarray:
    """Expected number of purchases in the next ``t`` periods for each customer."""
    from scipy.special import hyp2f1
    x = as_array(frequency, "frequency")
    tx = as_array(recency, "recency")
    t_ = as_array(T, "T")
    r, alpha, a, b = params["r"], params["alpha"], params["a"], params["b"]
    hyp = hyp2f1(r + x, b + x, a + b + x - 1, t / (alpha + t_ + t))
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + t_) / (alpha + t_ + t)) ** (r + x) * hyp)
    den = 1 + np.where(x > 0, a / (b + x - 1) * ((alpha + t_) / (alpha + tx)) ** (r + x), 0.0)
    return num / den


def fit_gamma_gamma(frequency: ArrayLike, monetary_value: ArrayLike) -> dict[str, float]:
    """Gamma-gamma spend model (Fader and Hardie) fitted on repeat customers: p, q, v."""
    from scipy.special import gammaln
    x = as_array(frequency, "frequency")
    m = as_array(monetary_value, "monetary_value")
    keep = (x > 0) & (m > 0)
    x, m = x[keep], m[keep]
    require(len(x) >= 10, "need at least ten repeat customers to fit gamma-gamma")

    def nll(theta: np.ndarray) -> float:
        p, q, v = np.exp(theta)
        ll = (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v) + (p * x - 1) * np.log(m)
              + (p * x) * np.log(x) - (p * x + q) * np.log(x * m + v))
        return float(-ll.sum())

    res = sopt.minimize(nll, np.log([2.0, 3.0, float(np.mean(m))]), method="Nelder-Mead", options={"maxiter": 8000})
    p, q, v = np.exp(res.x)
    return {"p": float(p), "q": float(q), "v": float(v), "log_likelihood": float(-res.fun)}


def gamma_gamma_expected_spend(params: Mapping[str, float], frequency: ArrayLike, monetary_value: ArrayLike) -> np.ndarray:
    """Posterior mean order value, shrinking observed averages toward the population mean."""
    p, q, v = params["p"], params["q"], params["v"]
    x = as_array(frequency, "frequency")
    m = as_array(monetary_value, "monetary_value")
    require(q > 1, "gamma-gamma q must exceed 1 for a finite mean")
    pop_mean = p * v / (q - 1)
    weight = (q - 1) / (p * x + q - 1)
    return weight * pop_mean + (1 - weight) * m


def customer_lifetime_values(transactions: Union[pd.DataFrame, Sequence[Mapping[str, Any]]], *, horizon_periods: float = 52.0,
                             margin: float = 0.3, discount_rate_per_period: float = 0.0019, observation_end: Optional[str] = None,
                             time_unit_days: float = 7.0) -> dict[str, Any]:
    """End-to-end CLV: RFM summary, BG/NBD + gamma-gamma fits, discounted margin over the horizon."""
    summary = rfm_summary(transactions, observation_end=observation_end, time_unit_days=time_unit_days)
    bg = fit_bg_nbd(summary)
    gg = fit_gamma_gamma(summary["frequency"], summary["monetary_value"])
    x, tx, T = summary["frequency"], summary["recency"], summary["T"]
    alive = bg_nbd_probability_alive(bg, x, tx, T)
    spend = gamma_gamma_expected_spend(gg, x, summary["monetary_value"].where(x > 0, 0.0))
    # Discount by splitting the horizon into steps and differencing cumulative expected purchases.
    steps = max(int(round(horizon_periods)), 1)
    prev = np.zeros(len(summary))
    clv = np.zeros(len(summary))
    for k in range(1, steps + 1):
        cum = bg_nbd_expected_purchases(bg, k * horizon_periods / steps, x, tx, T)
        clv += (cum - prev) * spend * margin / (1 + discount_rate_per_period) ** k
        prev = cum
    out = summary.copy()
    out["probability_alive"] = alive
    out["expected_purchases"] = prev
    out["expected_order_value"] = spend
    out["clv"] = clv
    ranked = out.sort_values("clv", ascending=False)
    return {"bg_nbd": bg, "gamma_gamma": gg, "customers": ranked.reset_index().to_dict(orient="records"),
            "total_clv": float(clv.sum()), "top_decile_share": safe_divide(float(ranked["clv"].head(max(len(ranked) // 10, 1)).sum()),
                                                                          float(clv.sum()), 0.0)}


# =============================================================================
# SECTION 198. DEBT REFINANCING AND CONSOLIDATION
# =============================================================================


def refinance_analysis(balance: float, current_rate: float, remaining_months: int, new_rate: float, *, new_term_months: Optional[int] = None,
                       closing_costs: float = 0.0, points: float = 0.0, finance_costs: bool = False,
                       investment_rate: float = 0.0, months_staying: Optional[int] = None) -> dict[str, Any]:
    """Compare keeping a loan with refinancing: payment change, break-even month and NPV of savings."""
    ensure_positive(balance, "balance")
    remaining_months = ensure_int(remaining_months, "remaining_months", minimum=1)
    term = ensure_int(new_term_months or remaining_months, "new_term_months", minimum=1)
    upfront = closing_costs + points * balance
    new_balance = balance + upfront if finance_costs else balance
    cash_upfront = 0.0 if finance_costs else upfront
    old_pmt = annuity_payment(balance, current_rate / 12, remaining_months)
    new_pmt = annuity_payment(new_balance, new_rate / 12, term)
    monthly_saving = old_pmt - new_pmt
    horizon = min(months_staying or max(remaining_months, term), max(remaining_months, term))
    r = investment_rate / 12

    def remaining_balance(principal: float, rate: float, pmt: float, months: int) -> float:
        rr = rate / 12
        if rr == 0:
            return max(principal - pmt * months, 0.0)
        return max(principal * (1 + rr) ** months - pmt * ((1 + rr) ** months - 1) / rr, 0.0)

    npv_savings = -cash_upfront
    cumulative, breakeven = -cash_upfront, None
    for m in range(1, horizon + 1):
        old = old_pmt if m <= remaining_months else 0.0
        new = new_pmt if m <= term else 0.0
        diff = old - new
        npv_savings += diff / (1 + r) ** m
        cumulative += diff
        if breakeven is None and cumulative >= 0 and m > 0 and cash_upfront > 0:
            breakeven = m
    # At the horizon, the borrower also owes the difference in outstanding balances.
    bal_old = remaining_balance(balance, current_rate, old_pmt, min(horizon, remaining_months))
    bal_new = remaining_balance(new_balance, new_rate, new_pmt, min(horizon, term))
    npv_savings += (bal_old - bal_new) / (1 + r) ** horizon
    total_old = old_pmt * remaining_months
    total_new = new_pmt * term + cash_upfront
    return {"current_payment": old_pmt, "new_payment": new_pmt, "monthly_saving": monthly_saving, "upfront_costs": upfront,
            "breakeven_month": breakeven if cash_upfront > 0 else (0 if monthly_saving > 0 else None),
            "total_paid_current": total_old, "total_paid_new": total_new, "lifetime_interest_saving": total_old - total_new,
            "npv_of_refinancing": npv_savings, "horizon_months": horizon,
            "recommendation": "refinance" if npv_savings > 0 else "keep current loan"}


def debt_consolidation_analysis(debts: Sequence[Mapping[str, float]], consolidation_rate: float, consolidation_term_months: int, *,
                                origination_fee: float = 0.0) -> dict[str, Any]:
    """Compare paying each debt on its own schedule with a single consolidation loan."""
    require(len(debts) > 0, "at least one debt is required")
    current_payment = total_current_cost = total_balance = 0.0
    lines = []
    for d in debts:
        bal = ensure_positive(d["balance"], "balance")
        rate = float(d["rate"])
        pmt = float(d.get("payment") or annuity_payment(bal, rate / 12, int(d.get("months", 60))))
        months = number_of_payments(bal, rate / 12, pmt)
        cost = pmt * months
        lines.append({"name": d.get("name", f"debt_{len(lines) + 1}"), "balance": bal, "rate": rate, "payment": pmt,
                      "months_to_payoff": months, "total_cost": cost})
        current_payment += pmt
        total_current_cost += cost
        total_balance += bal
    loan_amount = total_balance * (1 + origination_fee)
    new_pmt = annuity_payment(loan_amount, consolidation_rate / 12, consolidation_term_months)
    total_new = new_pmt * consolidation_term_months
    weighted_rate = sum(l["balance"] * l["rate"] for l in lines) / total_balance
    return {"debts": lines, "total_balance": total_balance, "weighted_average_rate": weighted_rate,
            "current_monthly_payment": current_payment, "consolidated_payment": new_pmt,
            "current_total_cost": total_current_cost, "consolidated_total_cost": total_new,
            "lifetime_saving": total_current_cost - total_new, "payment_change": new_pmt - current_payment,
            "longest_current_payoff_months": max(l["months_to_payoff"] for l in lines),
            "verdict": "consolidate" if total_new < total_current_cost else "keep separate debts"}


def number_of_payments(principal: float, rate_per_period: float, payment: float) -> float:
    """Periods needed to repay ``principal`` with a level payment (infinite if the payment only covers interest)."""
    ensure_positive(principal, "principal")
    ensure_positive(payment, "payment")
    if rate_per_period == 0:
        return principal / payment
    interest = principal * rate_per_period
    if payment <= interest:
        return float("inf")
    return -math.log(1 - interest / payment) / math.log(1 + rate_per_period)


def balance_transfer_value(balance: float, current_apr: float, *, promo_apr: float, promo_months: int, transfer_fee: float,
                           revert_apr: float, monthly_payment: float) -> dict[str, Any]:
    """Interest cost of a card balance transfer versus staying on the current card."""
    def run(start: float, schedule: Callable[[int], float]) -> tuple[float, int]:
        bal, interest, m = start, 0.0, 0
        while bal > 0.005 and m < 600:
            m += 1
            charge = bal * schedule(m) / 12
            interest += charge
            bal = bal + charge - min(monthly_payment, bal + charge)
        return interest, m
    stay_interest, stay_months = run(balance, lambda m: current_apr)
    fee = balance * transfer_fee
    move_interest, move_months = run(balance + fee, lambda m: promo_apr if m <= promo_months else revert_apr)
    return {"stay_interest": stay_interest, "stay_months": stay_months, "transfer_fee": fee,
            "transfer_interest": move_interest, "transfer_months": move_months,
            "saving": stay_interest - (move_interest + fee), "worth_it": stay_interest > move_interest + fee,
            "payment_to_clear_in_promo": (balance + fee) / promo_months if promo_months else float("nan")}
