"""Budgeting, receivables and ECL, insurance needs, education, estate and household simulation.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .foundations import (
    EPSILON,
    ArrayLike,
    ResultBase,
    annuity_payment,
    as_array,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    pv_annuity,
    pv_growing_annuity,
    require,
    safe_divide,
)
from .quant_extensions import (
    gompertz_makeham_qx,
    life_table,
    survival_curve,
    term_insurance_value,
)

# =============================================================================
# SECTION 185. TRANSACTION CATEGORISATION AND PERSONAL BUDGETING
# =============================================================================

# Ordered keyword rules: the first category whose pattern matches the merchant or
# description wins.  Patterns are matched case-insensitively on word boundaries.
TRANSACTION_CATEGORY_RULES: list[tuple[str, str, tuple[str, ...]]] = [
    ("income", "salary", ("payroll", "salary", "direct dep", "wages", "paycheck")),
    ("income", "interest", ("interest paid", "interest credit", "dividend")),
    ("income", "refund", ("refund", "reversal", "cashback", "rebate")),
    ("transfer", "savings", ("transfer to savings", "savings transfer", "to brokerage", "investment transfer")),
    ("transfer", "internal", ("transfer", "xfer", "zelle to self", "own account")),
    ("housing", "rent", ("rent", "landlord", "property management")),
    ("housing", "mortgage", ("mortgage", "home loan", "escrow")),
    ("housing", "utilities", ("electric", "power co", "water", "gas co", "sewer", "utility", "kplc")),
    ("housing", "internet_phone", ("internet", "broadband", "fiber", "wireless", "mobile", "telecom", "safaricom", "verizon", "at&t")),
    ("transport", "fuel", ("shell", "chevron", "exxon", "bp ", "fuel", "petrol", "gas station", "total energies")),
    ("transport", "rideshare", ("uber", "lyft", "bolt", "taxi")),
    ("transport", "public_transit", ("metro", "transit", "railway", "bus ")),
    ("transport", "vehicle", ("auto repair", "car wash", "parking", "toll", "dmv", "car insurance")),
    ("food", "groceries", ("grocery", "supermarket", "whole foods", "trader joe", "kroger", "carrefour", "naivas", "aldi", "costco")),
    ("food", "dining", ("restaurant", "cafe", "coffee", "starbucks", "pizza", "grill", "bistro", "kitchen", "doordash", "ubereats", "glovo")),
    ("health", "medical", ("pharmacy", "clinic", "hospital", "dental", "doctor", "medical", "cvs", "walgreens")),
    ("health", "fitness", ("gym", "fitness", "yoga", "peloton")),
    ("insurance", "insurance", ("insurance", "assurance", "premium")),
    ("debt", "credit_card", ("card payment", "credit card", "amex payment", "visa payment")),
    ("debt", "loan", ("loan payment", "student loan", "auto loan", "lending")),
    ("subscriptions", "streaming", ("netflix", "spotify", "hulu", "disney+", "youtube premium", "apple music", "showmax")),
    ("subscriptions", "software", ("adobe", "microsoft 365", "dropbox", "google storage", "icloud", "github", "notion")),
    ("shopping", "online", ("amazon", "ebay", "etsy", "jumia", "aliexpress", "shopify")),
    ("shopping", "general", ("target", "walmart", "mall", "store", "boutique")),
    ("education", "education", ("tuition", "school", "university", "course", "udemy", "coursera")),
    ("childcare", "childcare", ("daycare", "childcare", "nanny", "babysit")),
    ("travel", "travel", ("airline", "airways", "hotel", "airbnb", "booking.com", "expedia")),
    ("giving", "donations", ("donation", "charity", "church", "tithe", "foundation")),
    ("fees", "bank_fees", ("overdraft", "service fee", "atm fee", "monthly fee", "wire fee")),
    ("taxes", "taxes", ("irs", "tax payment", "revenue authority", "kra")),
]

NEEDS_CATEGORIES = frozenset({"housing", "transport", "food", "health", "insurance", "debt", "childcare", "taxes", "education"})
WANTS_CATEGORIES = frozenset({"shopping", "subscriptions", "travel", "giving", "fees"})


@dataclass
class BankTransaction(ResultBase):
    date: str
    description: str
    amount: float  # positive inflow, negative outflow
    account: str = "checking"
    category: Optional[str] = None
    subcategory: Optional[str] = None
    merchant: Optional[str] = None


@dataclass
class CategorisedTransaction(ResultBase):
    date: str
    description: str
    merchant: str
    amount: float
    category: str
    subcategory: str
    confidence: float
    rule: str


def normalise_merchant(description: str) -> str:
    """Strip card-network noise (reference numbers, store ids, dates, POS prefixes) from a description."""
    text = description.upper()
    text = re.sub(r"\b(?:POS|DEBIT|CREDIT|PURCHASE|CARD|ACH|CHECKCARD|VISA|MC|RECURRING|ONLINE|PMT|PAYMENT TO)\b", " ", text)
    text = re.sub(r"\b\d{2}/\d{2}(?:/\d{2,4})?\b", " ", text)
    text = re.sub(r"#\s?\d+|\b\d{4,}\b|\*+\w*", " ", text)
    text = re.sub(r"\b[A-Z]{2}\s*$", " ", text.strip())  # trailing state codes
    text = re.sub(r"[^A-Z&+.' ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.title() if text else description.strip()


def categorise_transaction(txn: BankTransaction, *, overrides: Optional[Mapping[str, tuple[str, str]]] = None) -> CategorisedTransaction:
    """Assign a category using user overrides first, then ordered keyword rules, then the sign."""
    merchant = txn.merchant or normalise_merchant(txn.description)
    lowered = f" {txn.description.lower()} {merchant.lower()} "
    if overrides:
        for key, (cat, sub) in overrides.items():
            if key.lower() in lowered:
                return CategorisedTransaction(txn.date, txn.description, merchant, txn.amount, cat, sub, 1.0, f"override:{key}")
    if txn.category:
        return CategorisedTransaction(txn.date, txn.description, merchant, txn.amount, txn.category, txn.subcategory or txn.category,
                                      1.0, "provided")
    for category, subcategory, keywords in TRANSACTION_CATEGORY_RULES:
        for kw in keywords:
            if kw in lowered:
                # Income rules only apply to inflows and spending rules only to outflows.
                if category == "income" and txn.amount < 0:
                    continue
                if category not in {"income", "transfer"} and txn.amount > 0:
                    if category != "debt":
                        continue
                confidence = 0.9 if len(kw) >= 5 else 0.75
                return CategorisedTransaction(txn.date, txn.description, merchant, txn.amount, category, subcategory,
                                              confidence, f"keyword:{kw.strip()}")
    fallback = ("income", "other_income") if txn.amount > 0 else ("uncategorised", "uncategorised")
    return CategorisedTransaction(txn.date, txn.description, merchant, txn.amount, fallback[0], fallback[1], 0.3, "sign")


def categorise_transactions(transactions: Sequence[Union[BankTransaction, Mapping[str, Any]]],
                            *, overrides: Optional[Mapping[str, tuple[str, str]]] = None) -> list[CategorisedTransaction]:
    """Categorise a batch of transactions given as dataclasses or dictionaries."""
    out = []
    for i, t in enumerate(transactions):
        if not isinstance(t, BankTransaction):
            require("date" in t and "amount" in t and "description" in t,
                    "each transaction needs date, description and amount", index=i)
            t = BankTransaction(date=str(t["date"]), description=str(t["description"]), amount=float(t["amount"]),
                            account=str(t.get("account", "checking")), category=t.get("category"),
                            subcategory=t.get("subcategory"), merchant=t.get("merchant"))
        out.append(categorise_transaction(t, overrides=overrides))
    return out


def learn_category_overrides(corrections: Sequence[Mapping[str, str]], *, min_count: int = 1) -> dict[str, tuple[str, str]]:
    """Turn user re-categorisations into merchant overrides (majority vote per merchant)."""
    votes: dict[str, Counter] = defaultdict(Counter)
    for c in corrections:
        merchant = normalise_merchant(c["description"]).lower()
        votes[merchant][(c["category"], c.get("subcategory", c["category"]))] += 1
    out: dict[str, tuple[str, str]] = {}
    for merchant, counter in votes.items():
        (choice, n), = counter.most_common(1)
        if n >= min_count and merchant:
            out[merchant] = choice
    return out


def _txn_frame(items: Sequence[CategorisedTransaction]) -> pd.DataFrame:
    require(len(items) > 0, "no transactions supplied")
    df = pd.DataFrame([i.to_dict() for i in items])
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df


def detect_recurring_transactions(items: Sequence[CategorisedTransaction], *, min_occurrences: int = 3,
                                  amount_tolerance: float = 0.15) -> list[dict[str, Any]]:
    """Find subscriptions and bills: same merchant, similar amount, regular spacing."""
    df = _txn_frame(items)
    out = []
    for merchant, grp in df[df["amount"] < 0].groupby("merchant"):
        if len(grp) < min_occurrences:
            continue
        grp = grp.sort_values("date")
        amounts = grp["amount"].abs().to_numpy()
        median_amt = float(np.median(amounts))
        if median_amt <= 0 or np.max(np.abs(amounts - median_amt) / median_amt) > amount_tolerance:
            continue
        gaps = np.diff(grp["date"].to_numpy()).astype("timedelta64[D]").astype(float)
        if len(gaps) == 0:
            continue
        median_gap = float(np.median(gaps))
        if median_gap <= 0 or np.max(np.abs(gaps - median_gap)) > max(4.0, 0.25 * median_gap):
            continue
        if 5 <= median_gap <= 9:
            cadence, per_year = "weekly", 52
        elif 12 <= median_gap <= 17:
            cadence, per_year = "biweekly", 26
        elif 26 <= median_gap <= 35:
            cadence, per_year = "monthly", 12
        elif 85 <= median_gap <= 95:
            cadence, per_year = "quarterly", 4
        elif 350 <= median_gap <= 380:
            cadence, per_year = "annual", 1
        else:
            continue
        last = grp["date"].iloc[-1]
        out.append({"merchant": merchant, "category": grp["category"].mode().iloc[0], "cadence": cadence,
                    "typical_amount": median_amt, "annual_cost": median_amt * per_year, "occurrences": int(len(grp)),
                    "last_date": last.date().isoformat(),
                    "next_expected": (last + pd.Timedelta(days=round(median_gap))).date().isoformat()})
    return sorted(out, key=lambda r: -r["annual_cost"])


def spending_summary(items: Sequence[CategorisedTransaction]) -> dict[str, Any]:
    """Monthly income, spending by category, savings rate and largest merchants."""
    df = _txn_frame(items)
    flows = df[df["category"] != "transfer"]
    income = flows[flows["amount"] > 0].groupby("month")["amount"].sum()
    spend = -flows[flows["amount"] < 0].groupby("month")["amount"].sum()
    months = sorted(set(income.index) | set(spend.index))
    by_month = []
    for m in months:
        inc = float(income.get(m, 0.0))
        sp = float(spend.get(m, 0.0))
        by_month.append({"month": m, "income": inc, "spending": sp, "net": inc - sp,
                         "savings_rate": safe_divide(inc - sp, inc)})
    outflows = flows[flows["amount"] < 0]
    by_cat = (-outflows.groupby("category")["amount"].sum()).sort_values(ascending=False)
    total_spend = float(by_cat.sum())
    n_months = max(len(months), 1)
    merchants = (-outflows.groupby("merchant")["amount"].sum()).sort_values(ascending=False).head(10)
    return {
        "months": by_month,
        "average_monthly_income": float(income.sum()) / n_months,
        "average_monthly_spending": total_spend / n_months,
        "savings_rate": safe_divide(float(income.sum()) - total_spend, float(income.sum())),
        "by_category": [{"category": c, "total": float(v), "monthly_average": float(v) / n_months,
                         "share": safe_divide(float(v), total_spend)} for c, v in by_cat.items()],
        "top_merchants": [{"merchant": m, "total": float(v)} for m, v in merchants.items()],
        "uncategorised_share": safe_divide(float(-outflows[outflows["category"] == "uncategorised"]["amount"].sum()), total_spend),
    }


def needs_wants_savings_split(items: Sequence[CategorisedTransaction], *, targets: tuple[float, float, float] = (0.5, 0.3, 0.2)
                              ) -> dict[str, Any]:
    """Compare actual spending with a needs/wants/savings rule (50/30/20 by default)."""
    require(abs(sum(targets) - 1.0) < 1e-9, "targets must sum to 1")
    df = _txn_frame(items)
    income = float(df[(df["amount"] > 0) & (df["category"] == "income")]["amount"].sum())
    require(income > 0, "no income found to measure the split against")
    out = df[(df["amount"] < 0) & (df["category"] != "transfer")]
    needs = float(-out[out["category"].isin(NEEDS_CATEGORIES)]["amount"].sum())
    wants = float(-out[~out["category"].isin(NEEDS_CATEGORIES)]["amount"].sum())
    savings = income - needs - wants
    actual = {"needs": needs / income, "wants": wants / income, "savings": savings / income}
    target = dict(zip(("needs", "wants", "savings"), targets))
    gaps = {k: actual[k] - target[k] for k in actual}
    advice = []
    if gaps["needs"] > 0.05:
        advice.append(f"Essential costs take {actual['needs']:.0%} of income; housing and transport are the usual levers.")
    if gaps["wants"] > 0.05:
        advice.append(f"Discretionary spending is {gaps['wants']:.0%} of income above target.")
    if gaps["savings"] < -0.05:
        advice.append(f"Saving {actual['savings']:.0%} of income against a {target['savings']:.0%} goal; "
                      f"closing the gap means about {-gaps['savings'] * income:,.0f} more saved over the period.")
    return {"income": income, "actual": actual, "target": target, "gaps": gaps, "advice": advice}


def build_budget(items: Sequence[CategorisedTransaction], *, adjustments: Optional[Mapping[str, float]] = None,
                 buffer: float = 0.05) -> dict[str, Any]:
    """Draft a monthly budget from history: trailing averages per category with a buffer and user changes."""
    summary = spending_summary(items)
    lines = []
    for row in summary["by_category"]:
        base = row["monthly_average"] * (1 + buffer)
        change = (adjustments or {}).get(row["category"], 0.0)
        lines.append({"category": row["category"], "historical": row["monthly_average"],
                      "budget": max(base * (1 + change), 0.0), "adjustment": change})
    total = sum(l["budget"] for l in lines)
    income = summary["average_monthly_income"]
    return {"lines": lines, "total_budget": total, "expected_income": income, "planned_surplus": income - total,
            "planned_savings_rate": safe_divide(income - total, income)}


def budget_tracking(budget: Mapping[str, float], items: Sequence[CategorisedTransaction], *, month: str,
                    day_of_month: Optional[int] = None) -> list[dict[str, Any]]:
    """Month-to-date spending against budget with pace projection and status flags."""
    df = _txn_frame(items)
    cur = df[(df["month"] == month) & (df["amount"] < 0)]
    spent = (-cur.groupby("category")["amount"].sum()).to_dict()
    period = pd.Period(month, "M")
    days = period.days_in_month
    day = day_of_month or (int(cur["date"].dt.day.max()) if len(cur) else days)
    elapsed = min(max(day, 1), days) / days
    rows = []
    for cat in sorted(set(budget) | set(spent)):
        b = float(budget.get(cat, 0.0))
        s = float(spent.get(cat, 0.0))
        projected = s / elapsed if elapsed > 0 else s
        if b == 0:
            status = "unbudgeted" if s > 0 else "ok"
        elif s > b + 1e-9:
            status = "over"
        elif s < b - 1e-9 and projected > b * 1.05:
            status = "at_risk"
        else:
            status = "ok"
        rows.append({"category": cat, "budget": b, "spent": s, "remaining": b - s, "used": safe_divide(s, b),
                     "projected": projected, "status": status})
    return sorted(rows, key=lambda r: ({"over": 0, "at_risk": 1, "unbudgeted": 2, "ok": 3}[r["status"]], -r["spent"]))


def emergency_fund_target(items: Sequence[CategorisedTransaction], *, months: Optional[float] = None,
                          income_stability: str = "stable", dependants: int = 0) -> dict[str, Any]:
    """Size an emergency fund from essential monthly spending and household risk factors."""
    df = _txn_frame(items)
    n_months = max(df["month"].nunique(), 1)
    essentials = float(-df[(df["amount"] < 0) & (df["category"].isin(NEEDS_CATEGORIES))]["amount"].sum()) / n_months
    if months is None:
        months = {"stable": 3.0, "variable": 6.0, "self_employed": 9.0}.get(income_stability, 6.0)
        months += min(dependants, 3)
    return {"essential_monthly_spending": essentials, "months_of_cover": months, "target": essentials * months}


# =============================================================================
# SECTION 186. RECEIVABLES, PAYABLES AND EXPECTED CREDIT LOSS
# =============================================================================

AGING_BUCKETS: tuple[tuple[str, int, Optional[int]], ...] = (
    ("current", -10_000, 0), ("1-30", 1, 30), ("31-60", 31, 60), ("61-90", 61, 90), ("91-120", 91, 120), ("120+", 121, None),
)


@dataclass
class Invoice(ResultBase):
    invoice_id: str
    counterparty: str
    issue_date: str
    due_date: str
    amount: float
    paid: float = 0.0
    paid_date: Optional[str] = None

    @property
    def outstanding(self) -> float:
        return max(self.amount - self.paid, 0.0)


def _invoices(invoices: Sequence[Union[Invoice, Mapping[str, Any]]]) -> list[Invoice]:
    out = []
    for i, inv in enumerate(invoices):
        if isinstance(inv, Invoice):
            out.append(inv)
            continue
        for k in ("invoice_id", "counterparty", "issue_date", "due_date", "amount"):
            require(k in inv, f"invoice is missing '{k}'", index=i)
        out.append(Invoice(str(inv["invoice_id"]), str(inv["counterparty"]), str(inv["issue_date"]), str(inv["due_date"]),
                           ensure_positive(inv["amount"], "amount"), float(inv.get("paid", 0.0)), inv.get("paid_date")))
    return out


def _bucket_for(days_past_due: int) -> str:
    for name, low, high in AGING_BUCKETS:
        if days_past_due >= low and (high is None or days_past_due <= high):
            return name
    return AGING_BUCKETS[-1][0]


def aging_report(invoices: Sequence[Union[Invoice, Mapping[str, Any]]], as_of: str) -> dict[str, Any]:
    """Bucket open invoices by days past due, in total and per counterparty."""
    asof = pd.Timestamp(as_of)
    rows = []
    for inv in _invoices(invoices):
        if inv.outstanding <= 0 or pd.Timestamp(inv.issue_date) > asof:
            continue
        dpd = int((asof - pd.Timestamp(inv.due_date)).days)
        rows.append({"invoice_id": inv.invoice_id, "counterparty": inv.counterparty, "outstanding": inv.outstanding,
                     "days_past_due": dpd, "bucket": _bucket_for(dpd)})
    names = [b[0] for b in AGING_BUCKETS]
    totals = {b: 0.0 for b in names}
    per_party: dict[str, dict[str, float]] = defaultdict(lambda: {b: 0.0 for b in names})
    for r in rows:
        totals[r["bucket"]] += r["outstanding"]
        per_party[r["counterparty"]][r["bucket"]] += r["outstanding"]
    grand = sum(totals.values())
    weighted_dpd = safe_divide(sum(max(r["days_past_due"], 0) * r["outstanding"] for r in rows), grand, 0.0)
    parties = []
    for name, buckets in per_party.items():
        tot = sum(buckets.values())
        overdue = tot - buckets["current"]
        parties.append({"counterparty": name, "total": tot, "overdue": overdue, "overdue_share": safe_divide(overdue, tot),
                        "buckets": buckets})
    parties.sort(key=lambda p: -p["overdue"])
    return {"as_of": asof.date().isoformat(), "total_outstanding": grand, "buckets": totals,
            "bucket_shares": {b: safe_divide(v, grand, 0.0) for b, v in totals.items()},
            "weighted_days_past_due": weighted_dpd, "counterparties": parties, "invoices": rows}


def days_sales_outstanding(receivables: ArrayLike, revenue: ArrayLike, *, days_in_period: int = 30,
                           method: str = "simple") -> np.ndarray:
    """DSO per period: simple (AR / revenue * days) or countback (exhaust revenue backwards)."""
    ar = as_array(receivables, "receivables")
    rev = as_array(revenue, "revenue")
    ensure_same_length(ar, rev, names=["receivables", "revenue"])
    if method == "simple":
        return np.where(rev > 0, ar / np.where(rev > 0, rev, 1.0) * days_in_period, np.nan)
    require(method == "countback", "method must be 'simple' or 'countback'")
    out = np.full(len(ar), np.nan)
    for t in range(len(ar)):
        remaining, days, k = ar[t], 0.0, t
        while remaining > 0 and k >= 0:
            if rev[k] <= 0:
                k -= 1
                days += days_in_period
                continue
            take = min(remaining, rev[k])
            days += take / rev[k] * days_in_period
            remaining -= take
            k -= 1
        out[t] = days if remaining <= 1e-9 else np.nan
    return out


def cash_conversion_cycle_from_balances(receivables: float, inventory: float, payables: float, revenue: float,
                                        cogs: float, *, days: int = 365) -> dict[str, float]:
    """DSO + DIO - DPO from period balances and annual flows."""
    dso = safe_divide(receivables, revenue) * days
    dio = safe_divide(inventory, cogs) * days
    dpo = safe_divide(payables, cogs) * days
    return {"dso": dso, "dio": dio, "dpo": dpo, "cash_conversion_cycle": dso + dio - dpo}


def aging_roll_rates(aging_history: Sequence[Mapping[str, float]]) -> pd.DataFrame:
    """Average month-on-month roll rates between consecutive buckets.

    ``aging_history`` is a chronological list of bucket balances.  The roll rate
    from bucket i to i+1 is next month's balance in i+1 over this month's in i.
    """
    require(len(aging_history) >= 2, "at least two months of aging balances are needed")
    names = [b[0] for b in AGING_BUCKETS]
    rates: dict[str, list[float]] = {f"{a}->{b}": [] for a, b in zip(names[:-1], names[1:])}
    for prev, cur in zip(aging_history[:-1], aging_history[1:]):
        for a, b in zip(names[:-1], names[1:]):
            if prev.get(a, 0.0) > 0:
                rates[f"{a}->{b}"].append(min(cur.get(b, 0.0) / prev[a], 1.0))
    return pd.DataFrame([{"transition": k, "average_roll_rate": float(np.mean(v)) if v else float("nan"),
                          "observations": len(v)} for k, v in rates.items()])


def loss_rates_from_roll_rates(roll_rates: Sequence[float]) -> list[float]:
    """Cumulative probability that a balance in each bucket reaches the final (write-off) bucket."""
    rr = [float(r) for r in roll_rates]
    out = []
    for i in range(len(rr) + 1):
        out.append(float(np.prod(rr[i:])) if i < len(rr) else 1.0)
    return out


def provision_matrix_ecl(bucket_balances: Mapping[str, float], historical_loss_rates: Mapping[str, float], *,
                         forward_looking_adjustment: float = 0.0) -> dict[str, Any]:
    """IFRS 9 simplified-approach expected credit loss using a provision matrix."""
    require(forward_looking_adjustment > -1, "forward_looking_adjustment must exceed -100%")
    rows = []
    total_ecl = total_bal = 0.0
    for bucket, balance in bucket_balances.items():
        base = float(historical_loss_rates.get(bucket, 0.0))
        rate = min(base * (1 + forward_looking_adjustment), 1.0)
        ecl = balance * rate
        rows.append({"bucket": bucket, "balance": float(balance), "historical_loss_rate": base, "applied_loss_rate": rate,
                     "expected_credit_loss": ecl})
        total_ecl += ecl
        total_bal += balance
    return {"lines": rows, "total_balance": total_bal, "total_ecl": total_ecl,
            "coverage_ratio": safe_divide(total_ecl, total_bal, 0.0)}


def collection_forecast(aging: Mapping[str, float], collection_curve: Mapping[str, Sequence[float]], horizon: int = 3
                        ) -> list[dict[str, float]]:
    """Expected cash collections per future month from each aging bucket's collection curve."""
    horizon = ensure_int(horizon, "horizon", minimum=1)
    out = [{"month": m + 1, "collections": 0.0} for m in range(horizon)]
    for bucket, balance in aging.items():
        curve = list(collection_curve.get(bucket, []))
        require(sum(curve) <= 1.0 + 1e-9, f"collection curve for {bucket} sums above 100%")
        for m in range(min(horizon, len(curve))):
            out[m]["collections"] += balance * float(curve[m])
    cumulative = 0.0
    for row in out:
        cumulative += row["collections"]
        row["cumulative"] = cumulative
    return out


def counterparty_credit_limit(annual_revenue_with_customer: float, payment_terms_days: int, *, risk_grade: str = "B",
                              max_share_of_equity: float = 0.1, equity: Optional[float] = None) -> dict[str, float]:
    """Trade credit limit: expected peak exposure from terms, scaled by grade, capped by equity."""
    grade_factor = {"A": 1.5, "B": 1.2, "C": 1.0, "D": 0.6, "E": 0.0}.get(risk_grade.upper(), 1.0)
    peak = annual_revenue_with_customer / 365 * (payment_terms_days + 15)
    limit = peak * grade_factor
    if equity is not None:
        limit = min(limit, equity * max_share_of_equity)
    return {"expected_peak_exposure": peak, "grade_factor": grade_factor, "credit_limit": limit}


def payables_schedule(bills: Sequence[Mapping[str, Any]], as_of: str, *, cash_available: float,
                      discount_rate: float = 0.08) -> dict[str, Any]:
    """Plan bill payments: take early-payment discounts that beat the hurdle, then pay by due date.

    Each bill: ``vendor``, ``amount``, ``due_date`` and optionally ``discount`` (e.g. 0.02) with
    ``discount_date`` (2/10 net 30 style).
    """
    asof = pd.Timestamp(as_of)
    plan, cash = [], float(cash_available)
    enriched = []
    for b in bills:
        amount = ensure_positive(b["amount"], "amount")
        due = pd.Timestamp(b["due_date"])
        disc = float(b.get("discount", 0.0))
        disc_date = pd.Timestamp(b["discount_date"]) if b.get("discount_date") else None
        annualised = 0.0
        if disc > 0 and disc_date is not None and disc_date >= asof:
            days = max((due - disc_date).days, 1)
            annualised = (1 + disc / (1 - disc)) ** (365 / days) - 1
        enriched.append((b, amount, due, disc, disc_date, annualised))
    # Highest-return discounts first, then earliest due date.
    enriched.sort(key=lambda e: (-(e[5] if e[5] > discount_rate else 0.0), e[2]))
    for b, amount, due, disc, disc_date, annualised in enriched:
        take_discount = annualised > discount_rate
        pay_amount = amount * (1 - disc) if take_discount else amount
        pay_date = disc_date if take_discount else due
        status = "scheduled" if cash >= pay_amount else "deferred"
        if status == "scheduled":
            cash -= pay_amount
        plan.append({"vendor": b.get("vendor", "unknown"), "amount": amount, "pay_amount": pay_amount,
                     "pay_date": pay_date.date().isoformat(), "take_discount": take_discount,
                     "discount_annualised_return": annualised, "status": status,
                     "overdue": due < asof})
    return {"plan": plan, "cash_remaining": cash, "discounts_captured": sum(p["amount"] - p["pay_amount"] for p in plan
                                                                              if p["status"] == "scheduled")}


# =============================================================================
# SECTION 187. INSURANCE NEEDS ANALYSIS
# =============================================================================


@dataclass
class HouseholdProfile(ResultBase):
    age: int
    annual_income: float
    spouse_income: float = 0.0
    dependants: int = 0
    youngest_child_age: Optional[int] = None
    retirement_age: int = 65
    mortgage_balance: float = 0.0
    other_debts: float = 0.0
    liquid_assets: float = 0.0
    retirement_assets: float = 0.0
    existing_life_cover: float = 0.0
    existing_disability_benefit: float = 0.0  # monthly
    annual_expenses: float = 0.0
    education_goal_per_child: float = 0.0
    final_expenses: float = 15_000.0


def human_life_value(profile: HouseholdProfile, *, income_growth: float = 0.03, discount_rate: float = 0.05,
                     personal_consumption: float = 0.25, tax_rate: float = 0.2) -> dict[str, float]:
    """Present value of the after-tax income the household would lose, net of the earner's own consumption."""
    years = max(profile.retirement_age - profile.age, 0)
    contribution = profile.annual_income * (1 - tax_rate) * (1 - personal_consumption)
    pv = pv_growing_annuity(contribution, discount_rate, income_growth, years) if years > 0 else 0.0
    return {"working_years": float(years), "annual_contribution": contribution, "human_life_value": pv}


def dime_life_insurance_need(profile: HouseholdProfile, *, income_years: Optional[int] = None) -> dict[str, float]:
    """DIME rule of thumb: Debt + Income replacement + Mortgage + Education, less existing resources."""
    if income_years is None:
        income_years = max(18 - profile.youngest_child_age, 10) if profile.youngest_child_age is not None else 10
    debt = profile.other_debts + profile.final_expenses
    income = profile.annual_income * income_years
    education = profile.education_goal_per_child * profile.dependants
    gross = debt + income + profile.mortgage_balance + education
    net = max(gross - profile.liquid_assets - profile.existing_life_cover, 0.0)
    return {"debt_and_final_expenses": debt, "income_replacement": income, "mortgage": profile.mortgage_balance,
            "education": education, "gross_need": gross, "existing_resources": profile.liquid_assets + profile.existing_life_cover,
            "additional_cover_needed": net, "income_years": float(income_years)}


def needs_based_life_insurance(profile: HouseholdProfile, *, survivor_expense_ratio: float = 0.75,
                               years_of_support: Optional[int] = None, investment_return: float = 0.045,
                               inflation: float = 0.025, include_retirement_assets: bool = False) -> dict[str, Any]:
    """Capital needs analysis: lump sums plus the PV of the survivors' income shortfall."""
    if years_of_support is None:
        years_of_support = max(profile.retirement_age - profile.age, 1)
        if profile.youngest_child_age is not None:
            years_of_support = max(years_of_support, 22 - profile.youngest_child_age)
    expenses = profile.annual_expenses or profile.annual_income * 0.7
    survivor_expenses = expenses * survivor_expense_ratio
    shortfall = max(survivor_expenses - profile.spouse_income, 0.0)
    real_rate = (1 + investment_return) / (1 + inflation) - 1
    pv_shortfall = pv_annuity(shortfall, real_rate, years_of_support, due=True) if shortfall > 0 else 0.0
    lump_sums = {"final_expenses": profile.final_expenses, "mortgage_payoff": profile.mortgage_balance,
                 "other_debts": profile.other_debts, "education": profile.education_goal_per_child * profile.dependants,
                 "emergency_fund": survivor_expenses * 0.5}
    resources = profile.liquid_assets + profile.existing_life_cover + (profile.retirement_assets if include_retirement_assets else 0.0)
    gross = sum(lump_sums.values()) + pv_shortfall
    return {"annual_survivor_expenses": survivor_expenses, "annual_shortfall": shortfall, "years_of_support": years_of_support,
            "real_discount_rate": real_rate, "pv_income_shortfall": pv_shortfall, "lump_sums": lump_sums,
            "gross_need": gross, "available_resources": resources, "additional_cover_needed": max(gross - resources, 0.0)}


def term_length_recommendation(profile: HouseholdProfile) -> dict[str, Any]:
    """Choose a term that outlasts the longest dependency: children, mortgage or working years."""
    candidates = {"working_years": max(profile.retirement_age - profile.age, 0)}
    if profile.youngest_child_age is not None:
        candidates["children_independent"] = max(22 - profile.youngest_child_age, 0)
    if profile.mortgage_balance > 0:
        candidates["mortgage"] = 30
    need = max(candidates.values()) if candidates else 10
    available = [10, 15, 20, 25, 30]
    term = next((t for t in available if t >= need), 30)
    return {"drivers": candidates, "required_years": need, "recommended_term": term}


def disability_income_need(profile: HouseholdProfile, *, replacement_target: float = 0.6, tax_rate_on_benefit: float = 0.0,
                           employer_benefit_monthly: float = 0.0, elimination_days: int = 90) -> dict[str, Any]:
    """Monthly disability benefit gap and the savings needed to cover the elimination period."""
    monthly_income = profile.annual_income / 12
    target = monthly_income * replacement_target
    existing = (profile.existing_disability_benefit + employer_benefit_monthly) * (1 - tax_rate_on_benefit)
    gap = max(target - existing, 0.0)
    monthly_expenses = (profile.annual_expenses or profile.annual_income * 0.7) / 12
    elimination_cash = monthly_expenses * elimination_days / 30
    return {"monthly_income": monthly_income, "target_benefit": target, "existing_benefit": existing,
            "monthly_gap": gap, "elimination_period_cash_needed": elimination_cash,
            "liquid_assets_cover_elimination": profile.liquid_assets >= elimination_cash}


def long_term_care_need(age: int, *, annual_care_cost: float = 100_000.0, care_cost_inflation: float = 0.04,
                        expected_care_years: float = 3.0, care_start_age: int = 82, investment_return: float = 0.05,
                        self_fund_share: float = 0.0) -> dict[str, float]:
    """Present value of expected long-term care costs and the share left to insure."""
    years_to_care = max(care_start_age - age, 0)
    cost_at_start = annual_care_cost * (1 + care_cost_inflation) ** years_to_care
    pv_at_start = pv_growing_annuity(cost_at_start, investment_return, care_cost_inflation, max(int(round(expected_care_years)), 1))
    pv_today = pv_at_start / (1 + investment_return) ** years_to_care
    insured_share = max(1 - self_fund_share, 0.0)
    return {"years_until_care": float(years_to_care), "annual_cost_at_care_start": cost_at_start,
            "total_cost_pv_at_start": pv_at_start, "total_cost_pv_today": pv_today,
            "amount_to_insure_pv_today": pv_today * insured_share,
            "daily_benefit_needed_at_start": cost_at_start * insured_share / 365}


def level_term_premium_estimate(age: int, face_amount: float, term_years: int, *, smoker: bool = False,
                                health_class: str = "standard", rate: float = 0.04, expense_loading: float = 0.25,
                                qx_func: Optional[Callable[[int], float]] = None) -> dict[str, float]:
    """Net level premium for term cover from a mortality basis with smoker / health-class loadings."""
    ensure_positive(face_amount, "face_amount")
    term_years = ensure_int(term_years, "term_years", minimum=1)
    multiplier = {"preferred_plus": 0.6, "preferred": 0.75, "standard": 1.0, "substandard": 1.75}.get(health_class)
    require(multiplier is not None, f"unknown health class '{health_class}'")
    if smoker:
        multiplier *= 2.2
    base = qx_func or gompertz_makeham_qx
    table = life_table(start_age=age, qx_func=lambda a: min(base(a) * multiplier, 1.0))
    benefit_pv = term_insurance_value(table, age, rate, term_years, face_amount)
    surv = survival_curve(table, age, term_years)
    annuity = float(np.sum(surv[:term_years] * (1 + rate) ** -np.arange(term_years)))
    net = benefit_pv / annuity
    gross = net * (1 + expense_loading)
    return {"net_annual_premium": net, "gross_annual_premium": gross, "monthly_premium": gross / 12,
            "pv_benefits": benefit_pv, "annuity_factor": annuity, "mortality_multiplier": multiplier,
            "probability_of_claim": float(1 - surv[-1])}


def insurance_review(profile: HouseholdProfile) -> dict[str, Any]:
    """One-page insurance review combining life, disability and term-length analyses."""
    dime = dime_life_insurance_need(profile)
    needs = needs_based_life_insurance(profile)
    hlv = human_life_value(profile)
    term = term_length_recommendation(profile)
    di = disability_income_need(profile)
    recommended = max(needs["additional_cover_needed"], 0.0)
    rounded = math.ceil(recommended / 50_000) * 50_000 if recommended > 0 else 0.0
    findings = []
    if rounded > 0:
        findings.append(f"Life cover appears short by about {rounded:,.0f}; a {term['recommended_term']}-year level term policy fits the dependency period.")
    else:
        findings.append("Existing life cover and liquid assets meet the estimated capital need.")
    if di["monthly_gap"] > 0:
        findings.append(f"Disability benefits fall {di['monthly_gap']:,.0f} a month short of a {0.6:.0%} income replacement target.")
    if not di["liquid_assets_cover_elimination"]:
        findings.append("Liquid savings would not cover a 90-day disability waiting period.")
    return {"life_cover_recommended": rounded, "methods": {"dime": dime["additional_cover_needed"],
                                                           "needs_based": needs["additional_cover_needed"],
                                                           "human_life_value": hlv["human_life_value"]},
            "term": term, "disability": di, "findings": findings}


# =============================================================================
# SECTION 188. EDUCATION FUNDING
# =============================================================================


@dataclass
class EducationGoal(ResultBase):
    child: str
    child_age: int
    annual_cost_today: float
    start_age: int = 18
    years_of_study: int = 4
    current_savings: float = 0.0
    share_to_fund: float = 1.0


def projected_education_costs(goal: EducationGoal, *, cost_inflation: float = 0.05) -> list[dict[str, float]]:
    """Nominal cost of each study year given tuition inflation."""
    years_until = max(goal.start_age - goal.child_age, 0)
    rows = []
    for k in range(goal.years_of_study):
        t = years_until + k
        cost = goal.annual_cost_today * (1 + cost_inflation) ** t * goal.share_to_fund
        rows.append({"study_year": k + 1, "years_from_now": t, "nominal_cost": cost})
    return rows


def education_funding_plan(goal: EducationGoal, *, cost_inflation: float = 0.05, expected_return: float = 0.06,
                           return_in_school: float = 0.03, contribution_growth: float = 0.0,
                           lump_sum_today: float = 0.0) -> dict[str, Any]:
    """Monthly saving needed to fund every study year, with a lower return once withdrawals begin."""
    costs = projected_education_costs(goal, cost_inflation=cost_inflation)
    years_until = max(goal.start_age - goal.child_age, 0)
    # Value of all study-year costs at the start of study, discounted at the in-school return.
    need_at_start = sum(c["nominal_cost"] / (1 + return_in_school) ** (c["years_from_now"] - years_until) for c in costs)
    existing_at_start = (goal.current_savings + lump_sum_today) * (1 + expected_return) ** years_until
    gap_at_start = max(need_at_start - existing_at_start, 0.0)
    months = years_until * 12
    r = (1 + expected_return) ** (1 / 12) - 1
    g = (1 + contribution_growth) ** (1 / 12) - 1
    if gap_at_start == 0:
        monthly = 0.0
    elif months == 0:
        monthly = float("nan")
    elif abs(r - g) < EPSILON:
        monthly = gap_at_start / (months * (1 + r) ** (months - 1))
    else:
        factor = ((1 + r) ** months - (1 + g) ** months) / (r - g)
        monthly = gap_at_start / factor
    total_cost = sum(c["nominal_cost"] for c in costs)
    return {"child": goal.child, "years_until_start": years_until, "costs": costs, "total_nominal_cost": total_cost,
            "funding_needed_at_start": need_at_start, "projected_savings_at_start": existing_at_start,
            "gap_at_start": gap_at_start, "monthly_contribution": monthly, "funded_ratio": safe_divide(existing_at_start, need_at_start, 1.0)}


def education_glide_path(years_until_start: int, *, start_equity: float = 0.9, end_equity: float = 0.2) -> list[dict[str, float]]:
    """Age-based 529-style allocation that de-risks linearly into the first year of study."""
    years = ensure_int(years_until_start, "years_until_start", minimum=0)
    path = []
    for y in range(years + 1):
        frac = 1.0 if years == 0 else y / years
        equity = start_equity + (end_equity - start_equity) * frac
        path.append({"years_from_now": y, "equity": equity, "bonds": (1 - equity) * 0.7, "cash": (1 - equity) * 0.3})
    return path


def multi_child_education_plan(goals: Sequence[EducationGoal], monthly_budget: float, **kwargs: Any) -> dict[str, Any]:
    """Fund several children: show each child's need and split a limited budget by urgency-weighted need."""
    require(len(goals) > 0, "at least one education goal is required")
    plans = [education_funding_plan(g, **kwargs) for g in goals]
    needs = np.array([0.0 if math.isnan(p["monthly_contribution"]) else p["monthly_contribution"] for p in plans])
    total_need = float(needs.sum())
    if total_need <= monthly_budget or total_need == 0:
        alloc = needs
    else:
        urgency = np.array([1.0 / max(p["years_until_start"], 1) for p in plans])
        weights = needs * urgency
        alloc = monthly_budget * weights / weights.sum()
        # Never allocate more than a child needs; redistribute the excess.
        for _ in range(len(plans)):
            excess = np.maximum(alloc - needs, 0)
            if excess.sum() < 1e-9:
                break
            alloc = np.minimum(alloc, needs)
            room = needs - alloc
            alloc += excess.sum() * room / room.sum() if room.sum() > 0 else 0
    rows = []
    for p, a, need in zip(plans, alloc, needs):
        rows.append({"child": p["child"], "monthly_need": float(need), "allocated": float(a),
                     "coverage": safe_divide(float(a), float(need), 1.0)})
    return {"plans": plans, "allocation": rows, "total_monthly_need": total_need, "budget": monthly_budget,
            "shortfall": max(total_need - monthly_budget, 0.0)}


def student_loan_affordability(total_borrowed: float, rate: float, *, years: int = 10, expected_salary: float,
                               max_payment_share: float = 0.1) -> dict[str, float]:
    """Compare the standard repayment with a share of expected gross salary."""
    payment = annuity_payment(total_borrowed, rate / 12, years * 12)
    affordable = expected_salary / 12 * max_payment_share
    return {"monthly_payment": payment, "affordable_payment": affordable, "payment_to_income": payment * 12 / expected_salary,
            "affordable": payment <= affordable, "max_affordable_debt": pv_annuity(affordable, rate / 12, years * 12)}


# =============================================================================
# SECTION 189. ESTATE PLANNING PROJECTIONS
# =============================================================================


@dataclass
class EstateAsset(ResultBase):
    name: str
    value: float
    growth: float = 0.05
    asset_type: str = "investment"  # investment, property, business, retirement, life_insurance, cash
    owner: str = "client"
    liquid: bool = True
    in_trust: bool = False


def project_estate(assets: Sequence[EstateAsset], years: int, *, annual_gifts: float = 0.0,
                   gift_growth: float = 0.0) -> pd.DataFrame:
    """Year-by-year value of the taxable estate, removing annual gifts from liquid assets pro rata."""
    years = ensure_int(years, "years", minimum=0)
    values = np.array([a.value for a in assets], dtype=float)
    growth = np.array([a.growth for a in assets], dtype=float)
    liquid = np.array([a.liquid and not a.in_trust for a in assets])
    taxable = np.array([not a.in_trust for a in assets])
    rows = [{"year": 0, "gross_estate": float(values.sum()), "taxable_estate": float(values[taxable].sum()), "gifts": 0.0}]
    gifts_total = 0.0
    for y in range(1, years + 1):
        values = values * (1 + growth)
        gift = annual_gifts * (1 + gift_growth) ** (y - 1)
        pool = values[liquid].sum()
        if gift > 0 and pool > 0:
            gift = min(gift, pool)
            values[liquid] -= gift * values[liquid] / pool
        else:
            gift = 0.0
        gifts_total += gift
        rows.append({"year": y, "gross_estate": float(values.sum()), "taxable_estate": float(values[taxable].sum()),
                     "gifts": gift})
    df = pd.DataFrame(rows)
    df["cumulative_gifts"] = df["gifts"].cumsum()
    return df


def estate_tax(taxable_estate: float, *, exemption: float = 13_610_000.0, rate: float = 0.40, debts: float = 0.0,
               expenses_share: float = 0.03, marital_deduction: float = 0.0, charitable_deduction: float = 0.0,
               prior_taxable_gifts: float = 0.0, portability: float = 0.0) -> dict[str, float]:
    """Flat-rate estate tax above an exemption, after debts, administration costs and deductions.

    ``portability`` is unused exemption transferred from a deceased spouse.  Prior taxable
    gifts consume exemption first, as under a unified transfer tax.
    """
    gross = ensure_positive(taxable_estate, "taxable_estate", allow_zero=True)
    expenses = gross * expenses_share
    adjusted = max(gross - debts - expenses - marital_deduction - charitable_deduction, 0.0)
    remaining_exemption = max(exemption + portability - prior_taxable_gifts, 0.0)
    taxable = max(adjusted - remaining_exemption, 0.0)
    tax = taxable * rate
    return {"gross_estate": gross, "administration_expenses": expenses, "adjusted_estate": adjusted,
            "exemption_available": remaining_exemption, "taxable_amount": taxable, "estate_tax": tax,
            "net_to_heirs": adjusted - tax + marital_deduction, "effective_rate": safe_divide(tax, gross, 0.0)}


def gifting_strategy_comparison(assets: Sequence[EstateAsset], years: int, annual_gift_options: Sequence[float],
                                **tax_kwargs: Any) -> list[dict[str, float]]:
    """Estate tax at the horizon for several annual gifting levels."""
    out = []
    for gift in annual_gift_options:
        proj = project_estate(assets, years, annual_gifts=gift)
        final = float(proj["taxable_estate"].iloc[-1])
        tax = estate_tax(final, **tax_kwargs)
        transferred = float(proj["cumulative_gifts"].iloc[-1])
        out.append({"annual_gift": float(gift), "taxable_estate": final, "estate_tax": tax["estate_tax"],
                    "gifted": transferred, "total_to_heirs": tax["net_to_heirs"] + transferred})
    base = out[0]["estate_tax"] if out else 0.0
    for row in out:
        row["tax_saved"] = base - row["estate_tax"]
    return out


def grat_remainder(principal: float, term_years: int, section_7520_rate: float, asset_return: float, *,
                   annuity_increase: float = 0.0, zeroed_out: bool = True, annuity_payout: Optional[float] = None
                   ) -> dict[str, Any]:
    """Grantor retained annuity trust: annuity schedule, taxable gift and remainder passed to beneficiaries."""
    ensure_positive(principal, "principal")
    term_years = ensure_int(term_years, "term_years", minimum=2)
    rate = section_7520_rate
    pv_factor = sum((1 + annuity_increase) ** k / (1 + rate) ** (k + 1) for k in range(term_years))
    first = principal / pv_factor if zeroed_out else float(annuity_payout or 0.0)
    require(first > 0, "annuity payout must be positive")
    pv_annuity_stream = first * pv_factor
    taxable_gift = max(principal - pv_annuity_stream, 0.0)
    value, schedule = principal, []
    for k in range(term_years):
        value *= 1 + asset_return
        payment = first * (1 + annuity_increase) ** k
        paid = min(payment, value)
        value -= paid
        schedule.append({"year": k + 1, "payment": paid, "trust_value": value})
    return {"first_annuity_payment": first, "pv_retained_annuity": pv_annuity_stream, "taxable_gift": taxable_gift,
            "remainder_to_beneficiaries": value, "schedule": schedule,
            "wealth_transferred_tax_free": max(value - taxable_gift, 0.0)}


def estate_liquidity_analysis(assets: Sequence[EstateAsset], *, estate_tax_due: float, debts: float = 0.0,
                              final_expenses: float = 25_000.0, life_insurance_proceeds: float = 0.0) -> dict[str, Any]:
    """Can the estate pay its obligations without a forced sale of illiquid assets?"""
    liquid = sum(a.value for a in assets if a.liquid and not a.in_trust)
    illiquid = sum(a.value for a in assets if not a.liquid and not a.in_trust)
    obligations = estate_tax_due + debts + final_expenses
    available = liquid + life_insurance_proceeds
    shortfall = max(obligations - available, 0.0)
    forced = [a.name for a in sorted((a for a in assets if not a.liquid and not a.in_trust), key=lambda a: a.value)] if shortfall > 0 else []
    return {"liquid_assets": liquid, "illiquid_assets": illiquid, "obligations": obligations,
            "available_liquidity": available, "shortfall": shortfall, "coverage": safe_divide(available, obligations, float("inf")),
            "assets_at_risk_of_forced_sale": forced}


def beneficiary_distribution(net_estate: float, shares: Mapping[str, float], *, specific_bequests: Optional[Mapping[str, float]] = None,
                             per_stirpes: Optional[Mapping[str, Sequence[str]]] = None,
                             predeceased: Sequence[str] = ()) -> dict[str, float]:
    """Split the residuary estate after specific bequests; a predeceased beneficiary's share passes to descendants."""
    require(abs(sum(shares.values()) - 1.0) < 1e-6, "residuary shares must sum to 1")
    out: dict[str, float] = defaultdict(float)
    remaining = net_estate
    for name, amount in (specific_bequests or {}).items():
        paid = min(amount, remaining)
        out[name] += paid
        remaining -= paid
    gone = set(predeceased)
    surviving_total = 0.0
    for name, share in shares.items():
        if name in gone:
            heirs = list((per_stirpes or {}).get(name, []))
            if heirs:
                for h in heirs:
                    out[h] += remaining * share / len(heirs)
                surviving_total += share
            continue
        out[name] += remaining * share
        surviving_total += share
    # Lapsed shares with no descendants are redistributed among the remaining residuary takers.
    lapsed = 1.0 - surviving_total
    if lapsed > 1e-12 and surviving_total > 0:
        for name, share in shares.items():
            if name not in gone:
                out[name] += remaining * lapsed * share / surviving_total
    return dict(out)


# =============================================================================
# SECTION 190. HOUSEHOLD LIFETIME CASH-FLOW SIMULATION
# =============================================================================


@dataclass
class HouseholdPlan(ResultBase):
    current_age: int
    retirement_age: int
    life_expectancy: int
    salary: float
    salary_growth: float = 0.03
    savings_rate: float = 0.15
    employer_match: float = 0.03
    living_expenses: float = 0.0  # pre-retirement annual spending, 0 = salary minus savings and tax
    retirement_spending: float = 0.0  # 0 = 75% of final salary
    pension_income: float = 0.0
    social_security_at_fra: float = 0.0
    full_retirement_age: int = 67
    claim_age: int = 67
    taxable_assets: float = 0.0
    tax_deferred_assets: float = 0.0
    tax_free_assets: float = 0.0
    effective_tax_rate: float = 0.2
    retirement_tax_rate: float = 0.15
    inflation: float = 0.025
    expected_return: float = 0.06
    volatility: float = 0.12
    one_off_expenses: dict = field(default_factory=dict)  # age -> amount (today's money)


def social_security_claiming_factor(claim_age: float, full_retirement_age: float = 67.0) -> float:
    """Benefit multiple of the full-retirement-age amount for early or delayed claiming (US rules)."""
    require(62 <= claim_age <= 70, "claim age must be between 62 and 70")
    months = round((claim_age - full_retirement_age) * 12)
    if months >= 0:
        return 1.0 + months * (2 / 3) / 100  # 8% per year delayed credits
    early = -months
    first = min(early, 36)
    rest = max(early - 36, 0)
    return 1.0 - first * (5 / 9) / 100 - rest * (5 / 12) / 100


def claiming_breakeven_curves(full_benefit: float, full_retirement_age: int = 67, *, discount_rate: float = 0.0,
                              ages: Sequence[int] = (62, 67, 70), horizon: int = 100) -> dict[str, Any]:
    """Cumulative (optionally discounted) benefits by claiming age and the crossover ages between them."""
    curves = {}
    for a in ages:
        monthly = full_benefit * social_security_claiming_factor(a, full_retirement_age)
        total, path = 0.0, []
        for age in range(62, horizon + 1):
            if age >= a:
                total += monthly * 12 / (1 + discount_rate) ** (age - 62)
            path.append(total)
        curves[a] = path
    crossovers = []
    ordered = sorted(ages)
    for early, late in zip(ordered[:-1], ordered[1:]):
        e, l = curves[early], curves[late]
        cross = next((62 + i for i in range(len(e)) if l[i] >= e[i] and i > late - 62), None)
        crossovers.append({"early": early, "late": late, "breakeven_age": cross})
    return {"cumulative": {str(k): v for k, v in curves.items()}, "ages": list(range(62, horizon + 1)), "crossovers": crossovers}


def _withdraw_tax_efficiently(need: float, buckets: dict[str, float], tax_rate: float) -> tuple[float, float]:
    """Draw taxable, then tax-deferred (grossed up for tax), then tax-free. Returns (unmet need, tax paid)."""
    tax_paid = 0.0
    take = min(need, buckets["taxable"])
    buckets["taxable"] -= take
    need -= take
    if need > 0 and buckets["tax_deferred"] > 0:
        gross = need / (1 - tax_rate)
        take = min(gross, buckets["tax_deferred"])
        buckets["tax_deferred"] -= take
        tax_paid += take * tax_rate
        need -= take * (1 - tax_rate)
    if need > 0:
        take = min(need, buckets["tax_free"])
        buckets["tax_free"] -= take
        need -= take
    return max(need, 0.0), tax_paid


def household_cash_flow_projection(plan: HouseholdPlan, *, returns: Optional[ArrayLike] = None) -> pd.DataFrame:
    """Deterministic (or supplied-return) year-by-year projection of income, spending and asset buckets."""
    require(plan.current_age < plan.retirement_age <= plan.life_expectancy, "ages must satisfy current < retirement <= life expectancy")
    years = plan.life_expectancy - plan.current_age
    rets = np.full(years, plan.expected_return) if returns is None else as_array(returns, "returns", min_length=years)
    buckets = {"taxable": plan.taxable_assets, "tax_deferred": plan.tax_deferred_assets, "tax_free": plan.tax_free_assets}
    salary = plan.salary
    final_salary = plan.salary * (1 + plan.salary_growth) ** max(plan.retirement_age - plan.current_age - 1, 0)
    retire_spend_today = plan.retirement_spending or final_salary * 0.75 / (1 + plan.inflation) ** (plan.retirement_age - plan.current_age)
    ss_annual_today = plan.social_security_at_fra * 12 * social_security_claiming_factor(plan.claim_age, plan.full_retirement_age)
    rows = []
    for t in range(years):
        age = plan.current_age + t
        price = (1 + plan.inflation) ** t
        start_total = sum(buckets.values())
        working = age < plan.retirement_age
        income = contributions = spending = tax = shortfall = 0.0
        if working:
            income = salary
            employee = salary * plan.savings_rate
            match = salary * min(plan.employer_match, plan.savings_rate)
            contributions = employee + match
            tax = (salary - employee) * plan.effective_tax_rate
            spending = plan.living_expenses * price if plan.living_expenses else salary - employee - tax
            surplus = salary - employee - tax - spending
            buckets["tax_deferred"] += contributions
            if surplus >= 0:
                buckets["taxable"] += surplus
            else:
                unmet, extra_tax = _withdraw_tax_efficiently(-surplus, buckets, plan.retirement_tax_rate)
                tax += extra_tax
                shortfall += unmet
            salary *= 1 + plan.salary_growth
        else:
            ss = ss_annual_today * price if age >= plan.claim_age else 0.0
            pension = plan.pension_income * price
            income = ss + pension
            spending = retire_spend_today * price
            guaranteed_tax = income * plan.retirement_tax_rate
            need = spending + guaranteed_tax - income
            tax = guaranteed_tax
            if need > 0:
                unmet, extra_tax = _withdraw_tax_efficiently(need, buckets, plan.retirement_tax_rate)
                tax += extra_tax
                shortfall += unmet
            else:
                buckets["taxable"] += -need
        one_off = float(plan.one_off_expenses.get(age, plan.one_off_expenses.get(str(age), 0.0))) * price
        if one_off:
            unmet, extra_tax = _withdraw_tax_efficiently(one_off, buckets, plan.retirement_tax_rate)
            tax += extra_tax
            shortfall += unmet
            spending += one_off
        for k in buckets:
            buckets[k] *= 1 + rets[t]
        rows.append({"age": age, "phase": "working" if working else "retired", "income": income, "contributions": contributions,
                     "spending": spending, "taxes": tax, "shortfall": shortfall, "start_assets": start_total,
                     "taxable": buckets["taxable"], "tax_deferred": buckets["tax_deferred"], "tax_free": buckets["tax_free"],
                     "end_assets": sum(buckets.values()), "real_end_assets": sum(buckets.values()) / ((1 + plan.inflation) ** (t + 1))})
    return pd.DataFrame(rows)


def household_monte_carlo(plan: HouseholdPlan, *, n_paths: int = 2000, seed: Optional[int] = 7,
                          fat_tails: bool = False) -> dict[str, Any]:
    """Probability the plan funds spending to life expectancy across random return paths."""
    n_paths = ensure_int(n_paths, "n_paths", minimum=100)
    years = plan.life_expectancy - plan.current_age
    rng = np.random.default_rng(seed)
    if fat_tails:
        nu = 5.0
        shocks = rng.standard_t(nu, size=(n_paths, years)) * math.sqrt((nu - 2) / nu)
    else:
        shocks = rng.standard_normal((n_paths, years))
    # Lognormal with arithmetic mean equal to expected_return.
    sigma = math.sqrt(math.log(1 + plan.volatility ** 2 / (1 + plan.expected_return) ** 2))
    mu = math.log(1 + plan.expected_return) - sigma ** 2 / 2
    paths = np.exp(mu + sigma * shocks) - 1
    finals, depletion_ages, real_paths = [], [], []
    for p in range(n_paths):
        df = household_cash_flow_projection(plan, returns=paths[p])
        finals.append(float(df["end_assets"].iloc[-1]))
        failed = df[df["shortfall"] > 1e-6]
        depletion_ages.append(int(failed["age"].iloc[0]) if len(failed) else None)
        real_paths.append(df["real_end_assets"].to_numpy())
    real = np.vstack(real_paths)
    success = float(np.mean([d is None for d in depletion_ages]))
    failed_ages = [d for d in depletion_ages if d is not None]
    ages = list(range(plan.current_age, plan.life_expectancy))
    return {"success_probability": success, "paths": n_paths,
            "median_final_assets": float(np.median(finals)),
            "final_assets_percentiles": {f"p{q}": float(np.percentile(finals, q)) for q in (5, 25, 50, 75, 95)},
            "median_depletion_age": float(np.median(failed_ages)) if failed_ages else None,
            "real_assets_fan": {"ages": ages, **{f"p{q}": np.percentile(real, q, axis=0).tolist() for q in (10, 50, 90)}},
            "verdict": "on track" if success >= 0.85 else "needs attention" if success >= 0.7 else "at risk"}


def retirement_age_sensitivity(plan: HouseholdPlan, ages: Sequence[int], *, n_paths: int = 500, seed: int = 11) -> list[dict[str, float]]:
    """Success probability for alternative retirement ages."""
    out = []
    for a in ages:
        alt = dataclasses.replace(plan, retirement_age=int(a))
        if not (alt.current_age < alt.retirement_age <= alt.life_expectancy):
            continue
        res = household_monte_carlo(alt, n_paths=n_paths, seed=seed)
        out.append({"retirement_age": int(a), "success_probability": res["success_probability"],
                    "median_final_assets": res["median_final_assets"]})
    return out


def max_sustainable_retirement_spending(plan: HouseholdPlan, *, target_success: float = 0.85, n_paths: int = 400,
                                        seed: int = 3, tolerance: float = 250.0) -> dict[str, float]:
    """Bisection on today's-money retirement spending to hit a target probability of success."""
    ensure_probability(target_success, "target_success")
    low, high = 0.0, max(plan.salary * 2.0, 1.0)
    best = 0.0
    for _ in range(40):
        mid = (low + high) / 2
        res = household_monte_carlo(dataclasses.replace(plan, retirement_spending=mid), n_paths=n_paths, seed=seed)
        if res["success_probability"] >= target_success:
            best, low = mid, mid
        else:
            high = mid
        if high - low < tolerance:
            break
    return {"target_success": target_success, "sustainable_annual_spending": best,
            "replacement_ratio": safe_divide(best, plan.salary)}
