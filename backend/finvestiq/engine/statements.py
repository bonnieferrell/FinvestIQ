"""Financial statement model, horizontal and vertical analysis, ratios, DuPont, cash flow and earnings quality.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import dataclasses
import enum
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .foundations import (
    EPSILON,
    InsufficientDataError,
    ResultBase,
    ValidationError,
    cagr,
    clamp,
    pct_change,
    require,
    safe_divide,
)

# =============================================================================
# SECTION 4. FINANCIAL STATEMENT DATA MODEL
# =============================================================================


def _coerce_amount(value: Any) -> float:
    """Convert a reported amount ("1,234", "(56)", 7.0, None) into a float."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        return out if math.isfinite(out) else 0.0
    text = str(value).strip().replace(",", "").replace("$", "")
    if not text or text in {"-", "--", "n/a", "N/A"}:
        return 0.0
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    multiplier = 1.0
    suffixes = {"k": 1e3, "m": 1e6, "mm": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12}
    lowered = text.lower()
    for suffix in sorted(suffixes, key=len, reverse=True):
        if lowered.endswith(suffix):
            multiplier = suffixes[suffix]
            text = text[: -len(suffix)]
            break
    try:
        amount = float(text) * multiplier
    except ValueError as exc:
        raise ValidationError(f"cannot interpret amount '{value}'") from exc
    return -amount if negative else amount


@dataclass
class IncomeStatement(ResultBase):
    """A single-period income statement."""

    period: str = ""
    revenue: float = 0.0
    cost_of_revenue: float = 0.0
    selling_general_admin: float = 0.0
    research_development: float = 0.0
    depreciation_amortization: float = 0.0
    other_operating_expense: float = 0.0
    interest_expense: float = 0.0
    interest_income: float = 0.0
    other_income: float = 0.0
    income_tax: float = 0.0
    minority_interest: float = 0.0
    preferred_dividends: float = 0.0
    shares_basic: float = 0.0
    shares_diluted: float = 0.0
    dividends_per_share: float = 0.0

    @property
    def gross_profit(self) -> float:
        return self.revenue - self.cost_of_revenue

    @property
    def operating_expenses(self) -> float:
        return (
            self.selling_general_admin
            + self.research_development
            + self.depreciation_amortization
            + self.other_operating_expense
        )

    @property
    def operating_income(self) -> float:
        """EBIT."""
        return self.gross_profit - self.operating_expenses

    @property
    def ebitda(self) -> float:
        return self.operating_income + self.depreciation_amortization

    @property
    def pretax_income(self) -> float:
        return self.operating_income - self.interest_expense + self.interest_income + self.other_income

    @property
    def net_income(self) -> float:
        return self.pretax_income - self.income_tax - self.minority_interest

    @property
    def net_income_to_common(self) -> float:
        return self.net_income - self.preferred_dividends

    @property
    def effective_tax_rate(self) -> float:
        return safe_divide(self.income_tax, self.pretax_income, 0.0)

    @property
    def eps_basic(self) -> float:
        return safe_divide(self.net_income_to_common, self.shares_basic)

    @property
    def eps_diluted(self) -> float:
        shares = self.shares_diluted or self.shares_basic
        return safe_divide(self.net_income_to_common, shares)

    def derived(self) -> dict[str, float]:
        """Computed subtotals of the statement."""
        return {
            "gross_profit": self.gross_profit,
            "operating_expenses": self.operating_expenses,
            "operating_income": self.operating_income,
            "ebitda": self.ebitda,
            "pretax_income": self.pretax_income,
            "net_income": self.net_income,
            "net_income_to_common": self.net_income_to_common,
            "effective_tax_rate": self.effective_tax_rate,
            "eps_basic": self.eps_basic,
            "eps_diluted": self.eps_diluted,
        }


@dataclass
class BalanceSheet(ResultBase):
    """A point-in-time balance sheet."""

    period: str = ""
    cash: float = 0.0
    short_term_investments: float = 0.0
    receivables: float = 0.0
    inventory: float = 0.0
    other_current_assets: float = 0.0
    ppe_net: float = 0.0
    goodwill: float = 0.0
    intangibles: float = 0.0
    long_term_investments: float = 0.0
    other_noncurrent_assets: float = 0.0
    accounts_payable: float = 0.0
    accrued_liabilities: float = 0.0
    short_term_debt: float = 0.0
    other_current_liabilities: float = 0.0
    long_term_debt: float = 0.0
    lease_liabilities: float = 0.0
    other_noncurrent_liabilities: float = 0.0
    preferred_equity: float = 0.0
    minority_interest: float = 0.0
    common_equity: float = 0.0

    @property
    def current_assets(self) -> float:
        return (
            self.cash
            + self.short_term_investments
            + self.receivables
            + self.inventory
            + self.other_current_assets
        )

    @property
    def noncurrent_assets(self) -> float:
        return (
            self.ppe_net
            + self.goodwill
            + self.intangibles
            + self.long_term_investments
            + self.other_noncurrent_assets
        )

    @property
    def total_assets(self) -> float:
        return self.current_assets + self.noncurrent_assets

    @property
    def current_liabilities(self) -> float:
        return (
            self.accounts_payable
            + self.accrued_liabilities
            + self.short_term_debt
            + self.other_current_liabilities
        )

    @property
    def noncurrent_liabilities(self) -> float:
        return self.long_term_debt + self.lease_liabilities + self.other_noncurrent_liabilities

    @property
    def total_liabilities(self) -> float:
        return self.current_liabilities + self.noncurrent_liabilities

    @property
    def total_equity(self) -> float:
        return self.common_equity + self.preferred_equity + self.minority_interest

    @property
    def total_debt(self) -> float:
        return self.short_term_debt + self.long_term_debt + self.lease_liabilities

    @property
    def net_debt(self) -> float:
        return self.total_debt - self.cash - self.short_term_investments

    @property
    def working_capital(self) -> float:
        return self.current_assets - self.current_liabilities

    @property
    def operating_working_capital(self) -> float:
        """Non-cash working capital excluding short-term debt."""
        return (
            self.receivables + self.inventory + self.other_current_assets
            - self.accounts_payable - self.accrued_liabilities - self.other_current_liabilities
        )

    @property
    def tangible_book_value(self) -> float:
        return self.common_equity - self.goodwill - self.intangibles

    @property
    def invested_capital(self) -> float:
        return self.total_debt + self.total_equity - self.cash - self.short_term_investments

    def balance_check(self, tolerance: float = 0.5) -> tuple[bool, float]:
        """Return whether assets equal liabilities plus equity and the gap."""
        gap = self.total_assets - (self.total_liabilities + self.total_equity)
        return abs(gap) <= tolerance * max(1.0, abs(self.total_assets)) / 100.0, gap

    def derived(self) -> dict[str, float]:
        return {
            "current_assets": self.current_assets,
            "noncurrent_assets": self.noncurrent_assets,
            "total_assets": self.total_assets,
            "current_liabilities": self.current_liabilities,
            "noncurrent_liabilities": self.noncurrent_liabilities,
            "total_liabilities": self.total_liabilities,
            "total_equity": self.total_equity,
            "total_debt": self.total_debt,
            "net_debt": self.net_debt,
            "working_capital": self.working_capital,
            "tangible_book_value": self.tangible_book_value,
            "invested_capital": self.invested_capital,
        }


@dataclass
class CashFlowStatement(ResultBase):
    """A single-period statement of cash flows."""

    period: str = ""
    net_income: float = 0.0
    depreciation_amortization: float = 0.0
    stock_based_compensation: float = 0.0
    deferred_taxes: float = 0.0
    change_in_working_capital: float = 0.0
    other_operating: float = 0.0
    capital_expenditure: float = 0.0
    acquisitions: float = 0.0
    investment_purchases: float = 0.0
    investment_sales: float = 0.0
    other_investing: float = 0.0
    debt_issued: float = 0.0
    debt_repaid: float = 0.0
    equity_issued: float = 0.0
    share_buybacks: float = 0.0
    dividends_paid: float = 0.0
    other_financing: float = 0.0

    @property
    def operating_cash_flow(self) -> float:
        return (
            self.net_income
            + self.depreciation_amortization
            + self.stock_based_compensation
            + self.deferred_taxes
            + self.change_in_working_capital
            + self.other_operating
        )

    @property
    def investing_cash_flow(self) -> float:
        # Outflows are stored as positive magnitudes and subtracted.
        return (
            -abs(self.capital_expenditure)
            - abs(self.acquisitions)
            - abs(self.investment_purchases)
            + self.investment_sales
            + self.other_investing
        )

    @property
    def financing_cash_flow(self) -> float:
        return (
            self.debt_issued
            - abs(self.debt_repaid)
            + self.equity_issued
            - abs(self.share_buybacks)
            - abs(self.dividends_paid)
            + self.other_financing
        )

    @property
    def net_change_in_cash(self) -> float:
        return self.operating_cash_flow + self.investing_cash_flow + self.financing_cash_flow

    @property
    def free_cash_flow(self) -> float:
        return self.operating_cash_flow - abs(self.capital_expenditure)

    def derived(self) -> dict[str, float]:
        return {
            "operating_cash_flow": self.operating_cash_flow,
            "investing_cash_flow": self.investing_cash_flow,
            "financing_cash_flow": self.financing_cash_flow,
            "net_change_in_cash": self.net_change_in_cash,
            "free_cash_flow": self.free_cash_flow,
        }


_STATEMENT_ALIASES: dict[str, str] = {
    "sales": "revenue",
    "total_revenue": "revenue",
    "net_sales": "revenue",
    "cogs": "cost_of_revenue",
    "cost_of_goods_sold": "cost_of_revenue",
    "cost_of_sales": "cost_of_revenue",
    "sga": "selling_general_admin",
    "sg&a": "selling_general_admin",
    "r&d": "research_development",
    "rd": "research_development",
    "d&a": "depreciation_amortization",
    "depreciation": "depreciation_amortization",
    "taxes": "income_tax",
    "tax": "income_tax",
    "accounts_receivable": "receivables",
    "inventories": "inventory",
    "ppe": "ppe_net",
    "property_plant_equipment": "ppe_net",
    "payables": "accounts_payable",
    "shareholders_equity": "common_equity",
    "stockholders_equity": "common_equity",
    "equity": "common_equity",
    "capex": "capital_expenditure",
    "buybacks": "share_buybacks",
    "dividends": "dividends_paid",
}


# Line items that are always expenses or outflows: reported as "(600)" or
# "600" they mean the same thing, so their magnitude is stored.
_MAGNITUDE_FIELDS: frozenset[str] = frozenset({
    "cost_of_revenue", "selling_general_admin", "research_development",
    "depreciation_amortization", "other_operating_expense", "interest_expense",
    "minority_interest", "preferred_dividends", "capital_expenditure",
    "acquisitions", "investment_purchases", "debt_repaid", "share_buybacks",
    "dividends_paid",
})


def _normalise_key(key: str) -> str:
    cleaned = re.sub(r"[^a-z0-9&]+", "_", key.strip().lower()).strip("_")
    return _STATEMENT_ALIASES.get(cleaned, cleaned)


def _build_statement(cls: type, data: Mapping[str, Any], *, strict: bool = False) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}
    unknown: list[str] = []
    for raw_key, raw_value in data.items():
        key = _normalise_key(str(raw_key))
        if key == "period":
            kwargs["period"] = str(raw_value)
        elif key in names:
            amount = _coerce_amount(raw_value)
            if key in _MAGNITUDE_FIELDS and not (cls is CashFlowStatement and key == "depreciation_amortization"):
                amount = abs(amount)
            kwargs[key] = amount
        else:
            unknown.append(str(raw_key))
    if strict and unknown:
        raise ValidationError("unknown statement line items", details={"fields": unknown})
    return cls(**kwargs)


def income_statement_from_dict(data: Mapping[str, Any], *, strict: bool = False) -> IncomeStatement:
    """Build an :class:`IncomeStatement` from a loosely labelled mapping."""
    return _build_statement(IncomeStatement, data, strict=strict)


def balance_sheet_from_dict(data: Mapping[str, Any], *, strict: bool = False) -> BalanceSheet:
    """Build a :class:`BalanceSheet` from a loosely labelled mapping."""
    return _build_statement(BalanceSheet, data, strict=strict)


def cash_flow_from_dict(data: Mapping[str, Any], *, strict: bool = False) -> CashFlowStatement:
    """Build a :class:`CashFlowStatement` from a loosely labelled mapping."""
    return _build_statement(CashFlowStatement, data, strict=strict)


@dataclass
class FinancialPeriod(ResultBase):
    """The three statements for one reporting period, plus market data."""

    period: str
    income: IncomeStatement
    balance: BalanceSheet
    cash_flow: CashFlowStatement
    share_price: float = 0.0

    @property
    def market_cap(self) -> float:
        shares = self.income.shares_diluted or self.income.shares_basic
        return self.share_price * shares


@dataclass
class CompanyFinancials(ResultBase):
    """Ordered collection of reporting periods for one company."""

    ticker: str
    name: str = ""
    sector: str = ""
    currency: str = "USD"
    periods: list[FinancialPeriod] = field(default_factory=list)

    def add_period(self, period: FinancialPeriod) -> None:
        self.periods.append(period)
        self.periods.sort(key=lambda p: p.period)

    @property
    def latest(self) -> FinancialPeriod:
        if not self.periods:
            raise InsufficientDataError(f"{self.ticker} has no reporting periods")
        return self.periods[-1]

    @property
    def previous(self) -> Optional[FinancialPeriod]:
        return self.periods[-2] if len(self.periods) >= 2 else None

    def series(self, statement: str, item: str) -> list[float]:
        """Extract a line item (raw or derived) across periods."""
        out = []
        for p in self.periods:
            stmt = {"income": p.income, "balance": p.balance, "cash_flow": p.cash_flow}.get(statement)
            if stmt is None:
                raise ValidationError(f"unknown statement '{statement}'")
            if not hasattr(stmt, item):
                raise ValidationError(f"unknown line item '{item}' on {statement}")
            out.append(float(getattr(stmt, item)))
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CompanyFinancials":
        """Create from ``{"ticker":..., "periods":[{"period":..,"income":{..},...}]}``."""
        require("ticker" in payload, "payload requires a ticker")
        company = cls(
            ticker=str(payload["ticker"]).upper(),
            name=str(payload.get("name", "")),
            sector=str(payload.get("sector", "")),
            currency=str(payload.get("currency", "USD")),
        )
        for raw in payload.get("periods", []):
            label = str(raw.get("period", ""))
            company.add_period(
                FinancialPeriod(
                    period=label,
                    income=income_statement_from_dict({"period": label, **raw.get("income", {})}),
                    balance=balance_sheet_from_dict({"period": label, **raw.get("balance", {})}),
                    cash_flow=cash_flow_from_dict({"period": label, **raw.get("cash_flow", {})}),
                    share_price=_coerce_amount(raw.get("share_price", 0.0)),
                )
            )
        return company


def validate_statements(period: FinancialPeriod) -> list[str]:
    """Return human readable warnings about inconsistent statements."""
    warnings: list[str] = []
    ok, gap = period.balance.balance_check()
    if not ok:
        warnings.append(f"balance sheet does not balance (gap {gap:,.2f})")
    if period.income.revenue < 0:
        warnings.append("revenue is negative")
    if period.income.cost_of_revenue > period.income.revenue * 1.5 and period.income.revenue > 0:
        warnings.append("cost of revenue exceeds 150% of revenue")
    if period.cash_flow.net_income and period.income.net_income:
        if not math.isclose(period.cash_flow.net_income, period.income.net_income, rel_tol=0.02):
            warnings.append("net income differs between income and cash flow statements")
    if period.balance.inventory < 0 or period.balance.receivables < 0:
        warnings.append("negative working capital asset balance")
    if period.income.effective_tax_rate > 0.6:
        warnings.append("effective tax rate above 60%")
    return warnings


# =============================================================================
# SECTION 5. HORIZONTAL AND VERTICAL ANALYSIS
# =============================================================================


def _statement_items(statement: Any) -> dict[str, float]:
    """Raw and derived line items of a statement as a flat dict."""
    items = {
        f.name: float(getattr(statement, f.name))
        for f in dataclasses.fields(statement)
        if f.name != "period"
    }
    if hasattr(statement, "derived"):
        items.update(statement.derived())
    return items


@dataclass
class HorizontalLine(ResultBase):
    item: str
    previous: float
    current: float
    change: float
    change_pct: float


def horizontal_analysis(previous: Any, current: Any, *, include_zero: bool = False) -> list[HorizontalLine]:
    """Period-over-period change of every line item of two statements."""
    require(type(previous) is type(current), "statements must be of the same type")
    prev_items = _statement_items(previous)
    curr_items = _statement_items(current)
    out: list[HorizontalLine] = []
    for key, curr in curr_items.items():
        prev = prev_items.get(key, 0.0)
        if not include_zero and prev == 0 and curr == 0:
            continue
        out.append(
            HorizontalLine(
                item=key,
                previous=prev,
                current=curr,
                change=curr - prev,
                change_pct=pct_change(curr, prev),
            )
        )
    return out


def trend_analysis(values: Sequence[float], base_index: int = 0) -> list[float]:
    """Index a series to 100 at ``base_index`` (trend percentages)."""
    require(len(values) > base_index, "base_index out of range")
    base = values[base_index]
    require(base != 0, "base value cannot be zero")
    return [100.0 * v / base for v in values]


def multi_period_growth(company: CompanyFinancials, statement: str, item: str) -> dict[str, Any]:
    """Growth profile of a line item across all periods of a company."""
    values = company.series(statement, item)
    labels = [p.period for p in company.periods]
    growth = [float("nan")] + [pct_change(values[i], values[i - 1]) for i in range(1, len(values))]
    years = len(values) - 1
    try:
        compound = cagr(values[0], values[-1], years) if years > 0 else float("nan")
    except ValidationError:
        compound = float("nan")
    finite = [g for g in growth if math.isfinite(g)]
    return {
        "item": item,
        "periods": labels,
        "values": values,
        "growth": growth,
        "cagr": compound,
        "average_growth": float(np.mean(finite)) if finite else float("nan"),
        "growth_volatility": float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan"),
    }


@dataclass
class VerticalLine(ResultBase):
    item: str
    amount: float
    percent_of_base: float


def vertical_analysis(statement: Any, base_item: Optional[str] = None) -> list[VerticalLine]:
    """Common-size analysis.

    Income statements default to revenue as base, balance sheets to total
    assets and cash flow statements to operating cash flow.
    """
    if base_item is None:
        if isinstance(statement, IncomeStatement):
            base_item = "revenue"
        elif isinstance(statement, BalanceSheet):
            base_item = "total_assets"
        elif isinstance(statement, CashFlowStatement):
            base_item = "operating_cash_flow"
        else:
            raise ValidationError("base_item is required for unknown statement types")
    items = _statement_items(statement)
    require(base_item in items, f"unknown base item '{base_item}'")
    base = items[base_item]
    require(abs(base) > EPSILON, f"base item '{base_item}' is zero")
    return [
        VerticalLine(item=k, amount=v, percent_of_base=v / base)
        for k, v in items.items()
        if v != 0
    ]


def common_size_table(company: CompanyFinancials, statement: str = "income") -> pd.DataFrame:
    """Common-size percentages for every period as a DataFrame."""
    columns: dict[str, dict[str, float]] = {}
    for period in company.periods:
        stmt = {"income": period.income, "balance": period.balance, "cash_flow": period.cash_flow}[statement]
        columns[period.period] = {line.item: line.percent_of_base for line in vertical_analysis(stmt)}
    return pd.DataFrame(columns).fillna(0.0)


def balance_sheet_structure(balance: BalanceSheet) -> dict[str, float]:
    """Key structural proportions of the balance sheet."""
    ta = balance.total_assets
    return {
        "current_assets_share": safe_divide(balance.current_assets, ta),
        "fixed_assets_share": safe_divide(balance.ppe_net, ta),
        "intangible_share": safe_divide(balance.goodwill + balance.intangibles, ta),
        "cash_share": safe_divide(balance.cash + balance.short_term_investments, ta),
        "liabilities_share": safe_divide(balance.total_liabilities, ta),
        "equity_share": safe_divide(balance.total_equity, ta),
        "debt_share": safe_divide(balance.total_debt, ta),
        "short_term_debt_share_of_debt": safe_divide(balance.short_term_debt, balance.total_debt),
    }


def income_statement_structure(income: IncomeStatement) -> dict[str, float]:
    """Margin cascade of an income statement."""
    rev = income.revenue
    return {
        "gross_margin": safe_divide(income.gross_profit, rev),
        "sga_ratio": safe_divide(income.selling_general_admin, rev),
        "rd_ratio": safe_divide(income.research_development, rev),
        "ebitda_margin": safe_divide(income.ebitda, rev),
        "operating_margin": safe_divide(income.operating_income, rev),
        "pretax_margin": safe_divide(income.pretax_income, rev),
        "net_margin": safe_divide(income.net_income, rev),
        "tax_burden": safe_divide(income.income_tax, income.pretax_income),
    }


def cash_flow_structure(cash_flow: CashFlowStatement) -> dict[str, float]:
    """Composition of the sources and uses of cash."""
    ocf = cash_flow.operating_cash_flow
    return {
        "net_income_share_of_ocf": safe_divide(cash_flow.net_income, ocf),
        "non_cash_addbacks_share": safe_divide(
            cash_flow.depreciation_amortization + cash_flow.stock_based_compensation + cash_flow.deferred_taxes,
            ocf,
        ),
        "working_capital_share": safe_divide(cash_flow.change_in_working_capital, ocf),
        "capex_to_ocf": safe_divide(abs(cash_flow.capital_expenditure), ocf),
        "shareholder_returns_to_ocf": safe_divide(
            abs(cash_flow.dividends_paid) + abs(cash_flow.share_buybacks), ocf
        ),
        "fcf_conversion": safe_divide(cash_flow.free_cash_flow, cash_flow.net_income),
    }


# =============================================================================
# SECTION 6. FINANCIAL RATIO LIBRARY
# =============================================================================


class RatioCategory(str, enum.Enum):
    LIQUIDITY = "liquidity"
    SOLVENCY = "solvency"
    EFFICIENCY = "efficiency"
    PROFITABILITY = "profitability"
    MARKET = "market"
    CASH_FLOW = "cash_flow"


@dataclass
class RatioValue(ResultBase):
    name: str
    category: RatioCategory
    value: float
    formula: str
    higher_is_better: Optional[bool] = True
    benchmark: Optional[float] = None

    @property
    def assessment(self) -> str:
        if self.benchmark is None or not math.isfinite(self.value) or self.higher_is_better is None:
            return "neutral"
        better = self.value >= self.benchmark if self.higher_is_better else self.value <= self.benchmark
        return "favourable" if better else "unfavourable"

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["assessment"] = self.assessment
        return data


def _avg(current: float, previous: Optional[float]) -> float:
    """Average of opening and closing balances when the opening is known."""
    if previous is None:
        return current
    return (current + previous) / 2.0


# Rule-of-thumb benchmarks used for qualitative assessments.  Sector specific
# benchmarks can be passed to :func:`compute_ratios` to override them.
DEFAULT_RATIO_BENCHMARKS: dict[str, float] = {
    "current_ratio": 1.5,
    "quick_ratio": 1.0,
    "cash_ratio": 0.2,
    "debt_to_equity": 1.0,
    "debt_to_assets": 0.5,
    "interest_coverage": 3.0,
    "net_debt_to_ebitda": 3.0,
    "gross_margin": 0.35,
    "operating_margin": 0.10,
    "net_margin": 0.07,
    "roe": 0.12,
    "roa": 0.05,
    "roic": 0.10,
    "asset_turnover": 0.8,
    "ocf_to_net_income": 1.0,
}


def liquidity_ratios(balance: BalanceSheet, income: Optional[IncomeStatement] = None) -> dict[str, float]:
    """Short-term solvency measures."""
    cl = balance.current_liabilities
    quick_assets = balance.cash + balance.short_term_investments + balance.receivables
    out = {
        "current_ratio": safe_divide(balance.current_assets, cl),
        "quick_ratio": safe_divide(quick_assets, cl),
        "cash_ratio": safe_divide(balance.cash + balance.short_term_investments, cl),
        "working_capital": balance.working_capital,
    }
    if income is not None:
        daily_opex = (income.cost_of_revenue + income.operating_expenses - income.depreciation_amortization) / 365.0
        out["defensive_interval_days"] = safe_divide(quick_assets, daily_opex)
    return out


def solvency_ratios(balance: BalanceSheet, income: IncomeStatement, cash_flow: Optional[CashFlowStatement] = None) -> dict[str, float]:
    """Leverage and coverage measures."""
    out = {
        "debt_to_equity": safe_divide(balance.total_debt, balance.total_equity),
        "debt_to_assets": safe_divide(balance.total_debt, balance.total_assets),
        "debt_to_capital": safe_divide(balance.total_debt, balance.total_debt + balance.total_equity),
        "liabilities_to_assets": safe_divide(balance.total_liabilities, balance.total_assets),
        "equity_multiplier": safe_divide(balance.total_assets, balance.total_equity),
        "interest_coverage": safe_divide(income.operating_income, income.interest_expense),
        "ebitda_coverage": safe_divide(income.ebitda, income.interest_expense),
        "net_debt_to_ebitda": safe_divide(balance.net_debt, income.ebitda),
        "long_term_debt_to_capital": safe_divide(
            balance.long_term_debt, balance.long_term_debt + balance.total_equity
        ),
    }
    if cash_flow is not None:
        out["cash_flow_to_debt"] = safe_divide(cash_flow.operating_cash_flow, balance.total_debt)
        out["debt_service_coverage"] = safe_divide(
            cash_flow.operating_cash_flow, income.interest_expense + abs(cash_flow.debt_repaid)
        )
    return out


def efficiency_ratios(
    balance: BalanceSheet,
    income: IncomeStatement,
    previous_balance: Optional[BalanceSheet] = None,
) -> dict[str, float]:
    """Asset utilisation and the cash conversion cycle."""
    prev = previous_balance
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_receivables = _avg(balance.receivables, prev.receivables if prev else None)
    avg_inventory = _avg(balance.inventory, prev.inventory if prev else None)
    avg_payables = _avg(balance.accounts_payable, prev.accounts_payable if prev else None)
    avg_ppe = _avg(balance.ppe_net, prev.ppe_net if prev else None)
    avg_wc = _avg(balance.working_capital, prev.working_capital if prev else None)
    receivable_turnover = safe_divide(income.revenue, avg_receivables)
    inventory_turnover = safe_divide(income.cost_of_revenue, avg_inventory)
    payable_turnover = safe_divide(income.cost_of_revenue, avg_payables)
    dso = safe_divide(365.0, receivable_turnover)
    dio = safe_divide(365.0, inventory_turnover)
    dpo = safe_divide(365.0, payable_turnover)
    ccc = (
        (0.0 if math.isnan(dso) else dso)
        + (0.0 if math.isnan(dio) else dio)
        - (0.0 if math.isnan(dpo) else dpo)
    )
    return {
        "asset_turnover": safe_divide(income.revenue, avg_assets),
        "fixed_asset_turnover": safe_divide(income.revenue, avg_ppe),
        "working_capital_turnover": safe_divide(income.revenue, avg_wc),
        "receivable_turnover": receivable_turnover,
        "inventory_turnover": inventory_turnover,
        "payable_turnover": payable_turnover,
        "days_sales_outstanding": dso,
        "days_inventory_outstanding": dio,
        "days_payables_outstanding": dpo,
        "cash_conversion_cycle": ccc,
    }


def profitability_ratios(
    balance: BalanceSheet,
    income: IncomeStatement,
    previous_balance: Optional[BalanceSheet] = None,
) -> dict[str, float]:
    """Margins and returns on capital."""
    prev = previous_balance
    avg_equity = _avg(balance.common_equity, prev.common_equity if prev else None)
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_ic = _avg(balance.invested_capital, prev.invested_capital if prev else None)
    tax_rate = clamp(income.effective_tax_rate, 0.0, 0.5)
    nopat = income.operating_income * (1.0 - tax_rate)
    return {
        "gross_margin": safe_divide(income.gross_profit, income.revenue),
        "ebitda_margin": safe_divide(income.ebitda, income.revenue),
        "operating_margin": safe_divide(income.operating_income, income.revenue),
        "pretax_margin": safe_divide(income.pretax_income, income.revenue),
        "net_margin": safe_divide(income.net_income, income.revenue),
        "roe": safe_divide(income.net_income_to_common, avg_equity),
        "roa": safe_divide(income.net_income, avg_assets),
        "roic": safe_divide(nopat, avg_ic),
        "nopat": nopat,
        "return_on_tangible_equity": safe_divide(income.net_income_to_common, balance.tangible_book_value),
    }


def market_ratios(
    period: FinancialPeriod,
) -> dict[str, float]:
    """Valuation ratios using the period's share price."""
    inc, bal, cf = period.income, period.balance, period.cash_flow
    shares = inc.shares_diluted or inc.shares_basic
    price = period.share_price
    mcap = price * shares
    ev = mcap + bal.total_debt + bal.preferred_equity + bal.minority_interest - bal.cash - bal.short_term_investments
    eps = inc.eps_diluted
    bvps = safe_divide(bal.common_equity, shares)
    return {
        "market_cap": mcap,
        "enterprise_value": ev,
        "pe_ratio": safe_divide(price, eps),
        "earnings_yield": safe_divide(eps, price),
        "pb_ratio": safe_divide(price, bvps),
        "ps_ratio": safe_divide(mcap, inc.revenue),
        "pcf_ratio": safe_divide(mcap, cf.operating_cash_flow),
        "fcf_yield": safe_divide(cf.free_cash_flow, mcap),
        "dividend_yield": safe_divide(inc.dividends_per_share, price),
        "payout_ratio": safe_divide(inc.dividends_per_share * shares, inc.net_income_to_common),
        "ev_to_ebitda": safe_divide(ev, inc.ebitda),
        "ev_to_ebit": safe_divide(ev, inc.operating_income),
        "ev_to_sales": safe_divide(ev, inc.revenue),
        "book_value_per_share": bvps,
    }


def cash_flow_ratios(cash_flow: CashFlowStatement, income: IncomeStatement, balance: BalanceSheet) -> dict[str, float]:
    """Cash-based performance ratios."""
    return {
        "ocf_to_net_income": safe_divide(cash_flow.operating_cash_flow, income.net_income),
        "ocf_margin": safe_divide(cash_flow.operating_cash_flow, income.revenue),
        "fcf_margin": safe_divide(cash_flow.free_cash_flow, income.revenue),
        "capex_to_revenue": safe_divide(abs(cash_flow.capital_expenditure), income.revenue),
        "capex_to_depreciation": safe_divide(abs(cash_flow.capital_expenditure), income.depreciation_amortization),
        "ocf_to_current_liabilities": safe_divide(cash_flow.operating_cash_flow, balance.current_liabilities),
        "cash_return_on_assets": safe_divide(cash_flow.operating_cash_flow, balance.total_assets),
    }


_RATIO_META: dict[str, tuple[RatioCategory, str, Optional[bool]]] = {
    "current_ratio": (RatioCategory.LIQUIDITY, "current assets / current liabilities", True),
    "quick_ratio": (RatioCategory.LIQUIDITY, "(cash + ST investments + receivables) / current liabilities", True),
    "cash_ratio": (RatioCategory.LIQUIDITY, "(cash + ST investments) / current liabilities", True),
    "defensive_interval_days": (RatioCategory.LIQUIDITY, "quick assets / daily cash opex", True),
    "debt_to_equity": (RatioCategory.SOLVENCY, "total debt / total equity", False),
    "debt_to_assets": (RatioCategory.SOLVENCY, "total debt / total assets", False),
    "debt_to_capital": (RatioCategory.SOLVENCY, "debt / (debt + equity)", False),
    "equity_multiplier": (RatioCategory.SOLVENCY, "total assets / total equity", None),
    "interest_coverage": (RatioCategory.SOLVENCY, "EBIT / interest expense", True),
    "net_debt_to_ebitda": (RatioCategory.SOLVENCY, "net debt / EBITDA", False),
    "asset_turnover": (RatioCategory.EFFICIENCY, "revenue / average total assets", True),
    "inventory_turnover": (RatioCategory.EFFICIENCY, "COGS / average inventory", True),
    "days_sales_outstanding": (RatioCategory.EFFICIENCY, "365 / receivable turnover", False),
    "cash_conversion_cycle": (RatioCategory.EFFICIENCY, "DSO + DIO - DPO", False),
    "gross_margin": (RatioCategory.PROFITABILITY, "gross profit / revenue", True),
    "operating_margin": (RatioCategory.PROFITABILITY, "EBIT / revenue", True),
    "net_margin": (RatioCategory.PROFITABILITY, "net income / revenue", True),
    "roe": (RatioCategory.PROFITABILITY, "net income to common / average common equity", True),
    "roa": (RatioCategory.PROFITABILITY, "net income / average total assets", True),
    "roic": (RatioCategory.PROFITABILITY, "NOPAT / average invested capital", True),
    "pe_ratio": (RatioCategory.MARKET, "price / diluted EPS", None),
    "pb_ratio": (RatioCategory.MARKET, "price / book value per share", None),
    "ev_to_ebitda": (RatioCategory.MARKET, "enterprise value / EBITDA", None),
    "dividend_yield": (RatioCategory.MARKET, "DPS / price", None),
    "fcf_yield": (RatioCategory.MARKET, "free cash flow / market cap", True),
    "ocf_to_net_income": (RatioCategory.CASH_FLOW, "operating cash flow / net income", True),
    "fcf_margin": (RatioCategory.CASH_FLOW, "free cash flow / revenue", True),
}


def compute_ratios(
    period: FinancialPeriod,
    previous: Optional[FinancialPeriod] = None,
    benchmarks: Optional[Mapping[str, float]] = None,
) -> list[RatioValue]:
    """Compute the full annotated ratio set for one period."""
    marks = dict(DEFAULT_RATIO_BENCHMARKS)
    if benchmarks:
        marks.update(benchmarks)
    prev_bal = previous.balance if previous else None
    raw: dict[str, float] = {}
    raw.update(liquidity_ratios(period.balance, period.income))
    raw.update(solvency_ratios(period.balance, period.income, period.cash_flow))
    raw.update(efficiency_ratios(period.balance, period.income, prev_bal))
    raw.update(profitability_ratios(period.balance, period.income, prev_bal))
    raw.update(cash_flow_ratios(period.cash_flow, period.income, period.balance))
    if period.share_price > 0:
        raw.update(market_ratios(period))
    out: list[RatioValue] = []
    for name, value in raw.items():
        category, formula, hib = _RATIO_META.get(name, (RatioCategory.PROFITABILITY, name, None))
        if name in {"working_capital", "nopat", "market_cap", "enterprise_value"}:
            hib = None
        out.append(
            RatioValue(
                name=name,
                category=category,
                value=value,
                formula=formula,
                higher_is_better=hib,
                benchmark=marks.get(name),
            )
        )
    return out


def ratios_by_category(ratios: Iterable[RatioValue]) -> dict[str, dict[str, float]]:
    """Group a ratio list into ``{category: {name: value}}``."""
    grouped: dict[str, dict[str, float]] = defaultdict(dict)
    for r in ratios:
        grouped[r.category.value][r.name] = r.value
    return dict(grouped)


def ratio_time_series(company: CompanyFinancials) -> pd.DataFrame:
    """Ratios for every period of a company (rows = ratios, columns = periods)."""
    table: dict[str, dict[str, float]] = {}
    for idx, period in enumerate(company.periods):
        prev = company.periods[idx - 1] if idx > 0 else None
        table[period.period] = {r.name: r.value for r in compute_ratios(period, prev)}
    return pd.DataFrame(table)


# =============================================================================
# SECTION 7. DUPONT ANALYSIS
# =============================================================================


@dataclass
class DuPontThreeStep(ResultBase):
    net_margin: float
    asset_turnover: float
    equity_multiplier: float
    roe: float


@dataclass
class DuPontFiveStep(ResultBase):
    tax_burden: float
    interest_burden: float
    operating_margin: float
    asset_turnover: float
    equity_multiplier: float
    roe: float


def dupont_three_step(
    income: IncomeStatement,
    balance: BalanceSheet,
    previous_balance: Optional[BalanceSheet] = None,
) -> DuPontThreeStep:
    """ROE = net margin x asset turnover x equity multiplier."""
    prev = previous_balance
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_equity = _avg(balance.common_equity, prev.common_equity if prev else None)
    margin = safe_divide(income.net_income, income.revenue)
    turnover = safe_divide(income.revenue, avg_assets)
    multiplier = safe_divide(avg_assets, avg_equity)
    return DuPontThreeStep(
        net_margin=margin,
        asset_turnover=turnover,
        equity_multiplier=multiplier,
        roe=margin * turnover * multiplier,
    )


def dupont_five_step(
    income: IncomeStatement,
    balance: BalanceSheet,
    previous_balance: Optional[BalanceSheet] = None,
) -> DuPontFiveStep:
    """Extended DuPont: tax burden x interest burden x EBIT margin x AT x EM."""
    prev = previous_balance
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_equity = _avg(balance.common_equity, prev.common_equity if prev else None)
    tax_burden = safe_divide(income.net_income, income.pretax_income)
    interest_burden = safe_divide(income.pretax_income, income.operating_income)
    op_margin = safe_divide(income.operating_income, income.revenue)
    turnover = safe_divide(income.revenue, avg_assets)
    multiplier = safe_divide(avg_assets, avg_equity)
    return DuPontFiveStep(
        tax_burden=tax_burden,
        interest_burden=interest_burden,
        operating_margin=op_margin,
        asset_turnover=turnover,
        equity_multiplier=multiplier,
        roe=tax_burden * interest_burden * op_margin * turnover * multiplier,
    )


def dupont_attribution(
    previous: DuPontFiveStep,
    current: DuPontFiveStep,
) -> dict[str, float]:
    """Attribute the change in ROE to each DuPont driver.

    Uses logarithmic decomposition so that the contributions sum exactly to
    the total change: each factor's share of ``ln(ROE1/ROE0)`` is scaled by
    the arithmetic change in ROE.  Falls back to sequential substitution when
    any factor is non-positive.
    """
    factors = ["tax_burden", "interest_burden", "operating_margin", "asset_turnover", "equity_multiplier"]
    total = current.roe - previous.roe
    values_prev = [getattr(previous, f) for f in factors]
    values_curr = [getattr(current, f) for f in factors]
    out: dict[str, float] = {}
    if all(v > 0 for v in values_prev + values_curr) and abs(math.log(current.roe / previous.roe)) > EPSILON:
        log_total = math.log(current.roe / previous.roe)
        for f, v0, v1 in zip(factors, values_prev, values_curr):
            out[f] = total * math.log(v1 / v0) / log_total
    else:
        running = list(values_prev)
        base = math.prod(running)
        for i, f in enumerate(factors):
            running[i] = values_curr[i]
            new = math.prod(running)
            out[f] = new - base
            base = new
    out["total_change"] = total
    return out


def roe_driver_diagnosis(result: DuPontFiveStep) -> list[str]:
    """Plain-English diagnosis of what drives a company's ROE."""
    notes: list[str] = []
    if result.equity_multiplier > 3:
        notes.append("ROE is heavily supported by financial leverage (equity multiplier above 3x).")
    if result.interest_burden < 0.7:
        notes.append("Interest costs absorb more than 30% of operating profit.")
    if result.tax_burden < 0.65:
        notes.append("The tax burden is high; less than 65% of pre-tax income is retained.")
    if result.operating_margin > 0.2:
        notes.append("Strong operating margins (above 20%) are a key ROE driver.")
    elif result.operating_margin < 0.05:
        notes.append("Thin operating margins (below 5%) constrain returns.")
    if result.asset_turnover > 1.5:
        notes.append("High asset turnover indicates an asset-light or high-volume model.")
    elif result.asset_turnover < 0.5:
        notes.append("Low asset turnover reflects a capital-intensive business.")
    if not notes:
        notes.append("ROE drivers are balanced with no single dominant factor.")
    return notes


# =============================================================================
# SECTION 8. CASH FLOW ANALYSIS
# =============================================================================


def fcff_from_ebit(ebit: float, tax_rate: float, depreciation: float, capex: float, delta_nwc: float) -> float:
    """Free cash flow to the firm = EBIT(1-t) + D&A - capex - increase in NWC."""
    return ebit * (1.0 - tax_rate) + depreciation - abs(capex) - delta_nwc


def fcff_from_cfo(cfo: float, interest_expense: float, tax_rate: float, capex: float) -> float:
    """FCFF = CFO + interest(1-t) - capex."""
    return cfo + interest_expense * (1.0 - tax_rate) - abs(capex)


def fcfe_from_fcff(fcff: float, interest_expense: float, tax_rate: float, net_borrowing: float) -> float:
    """FCFE = FCFF - interest(1-t) + net borrowing."""
    return fcff - interest_expense * (1.0 - tax_rate) + net_borrowing


def fcfe_from_net_income(
    net_income: float,
    depreciation: float,
    capex: float,
    delta_nwc: float,
    net_borrowing: float,
) -> float:
    """FCFE = NI + D&A - capex - increase in NWC + net borrowing."""
    return net_income + depreciation - abs(capex) - delta_nwc + net_borrowing


@dataclass
class CashFlowAnalysis(ResultBase):
    operating_cash_flow: float
    investing_cash_flow: float
    financing_cash_flow: float
    free_cash_flow: float
    fcff: float
    fcfe: float
    cash_conversion: float
    capex_intensity: float
    reinvestment_rate: float
    shareholder_yield_of_fcf: float
    self_funding_ratio: float
    pattern: str
    observations: list[str]


def classify_cash_flow_pattern(ocf: float, icf: float, fcf_: float) -> str:
    """Classify a company's life-cycle stage from the signs of its cash flows."""
    signs = ("+" if ocf >= 0 else "-", "+" if icf >= 0 else "-", "+" if fcf_ >= 0 else "-")
    patterns = {
        ("+", "-", "-"): "mature: funds investment and returns cash to capital providers",
        ("+", "-", "+"): "growth: operations plus external capital fund heavy investment",
        ("+", "+", "-"): "restructuring: divesting assets to repay capital providers",
        ("+", "+", "+"): "cash accumulation: every activity is generating cash",
        ("-", "-", "+"): "start-up: external financing funds losses and investment",
        ("-", "+", "+"): "decline: asset sales and financing cover operating shortfalls",
        ("-", "+", "-"): "distress: selling assets to cover operations and repay debt",
        ("-", "-", "-"): "cash burn: drawing down reserves across all activities",
    }
    return patterns[signs]


def analyze_cash_flows(period: FinancialPeriod, previous: Optional[FinancialPeriod] = None) -> CashFlowAnalysis:
    """Comprehensive cash flow analysis for one period."""
    inc, bal, cf = period.income, period.balance, period.cash_flow
    tax_rate = clamp(inc.effective_tax_rate, 0.0, 0.5)
    delta_nwc = (
        bal.operating_working_capital - previous.balance.operating_working_capital
        if previous
        else -cf.change_in_working_capital
    )
    net_borrowing = cf.debt_issued - abs(cf.debt_repaid)
    fcff = fcff_from_ebit(inc.operating_income, tax_rate, inc.depreciation_amortization,
                          cf.capital_expenditure, delta_nwc)
    fcfe = fcfe_from_fcff(fcff, inc.interest_expense, tax_rate, net_borrowing)
    capex = abs(cf.capital_expenditure)
    nopat = inc.operating_income * (1 - tax_rate)
    shareholder_returns = abs(cf.dividends_paid) + abs(cf.share_buybacks)
    obs: list[str] = []
    conversion = safe_divide(cf.operating_cash_flow, inc.net_income)
    if math.isfinite(conversion) and conversion < 0.8:
        obs.append("Operating cash flow trails net income; earnings may be accrual-heavy.")
    if math.isfinite(conversion) and conversion > 1.2:
        obs.append("Operating cash flow comfortably exceeds net income.")
    if cf.free_cash_flow < 0:
        obs.append("Free cash flow is negative this period.")
    if shareholder_returns > max(cf.free_cash_flow, 0) and shareholder_returns > 0:
        obs.append("Dividends and buybacks exceed free cash flow and are partly debt or cash funded.")
    if capex > 0 and inc.depreciation_amortization > 0 and capex / inc.depreciation_amortization < 0.8:
        obs.append("Capex is below depreciation, suggesting under-investment in the asset base.")
    return CashFlowAnalysis(
        operating_cash_flow=cf.operating_cash_flow,
        investing_cash_flow=cf.investing_cash_flow,
        financing_cash_flow=cf.financing_cash_flow,
        free_cash_flow=cf.free_cash_flow,
        fcff=fcff,
        fcfe=fcfe,
        cash_conversion=conversion,
        capex_intensity=safe_divide(capex, inc.revenue),
        reinvestment_rate=safe_divide(capex - inc.depreciation_amortization + delta_nwc, nopat),
        shareholder_yield_of_fcf=safe_divide(shareholder_returns, cf.free_cash_flow),
        self_funding_ratio=safe_divide(cf.operating_cash_flow, capex + abs(cf.acquisitions)),
        pattern=classify_cash_flow_pattern(cf.operating_cash_flow, cf.investing_cash_flow, cf.financing_cash_flow),
        observations=obs,
    )


def cash_burn_runway(cash: float, monthly_burn: float) -> float:
    """Months of runway for a cash-burning company (inf if not burning)."""
    if monthly_burn <= 0:
        return float("inf")
    return cash / monthly_burn


def indirect_cash_flow_bridge(
    net_income: float,
    non_cash_items: Mapping[str, float],
    working_capital_changes: Mapping[str, float],
) -> dict[str, Any]:
    """Reconstruct operating cash flow with the indirect method.

    ``working_capital_changes`` holds balance increases; increases in assets
    consume cash while increases in liabilities release it.  Keys ending in
    ``_liability`` or starting with ``payable``/``accrued`` are treated as
    liabilities.
    """
    steps = [("net_income", net_income)]
    total = net_income
    for name, amount in non_cash_items.items():
        steps.append((name, amount))
        total += amount
    for name, increase in working_capital_changes.items():
        is_liability = name.endswith("_liability") or name.startswith(("payable", "accrued", "deferred_revenue"))
        effect = increase if is_liability else -increase
        steps.append((f"change_in_{name}", effect))
        total += effect
    return {"steps": [{"item": k, "amount": v} for k, v in steps], "operating_cash_flow": total}


# =============================================================================
# SECTION 9. EARNINGS QUALITY AND DISTRESS MODELS
# =============================================================================


@dataclass
class AltmanZScore(ResultBase):
    score: float
    zone: str
    components: dict[str, float]
    model: str


def altman_z_score(
    period: FinancialPeriod,
    *,
    model: str = "public_manufacturing",
    market_value_equity: Optional[float] = None,
) -> AltmanZScore:
    """Altman Z-score bankruptcy predictor.

    Models: ``public_manufacturing`` (original 1968), ``private`` (Z') and
    ``non_manufacturing`` (Z'' for services / emerging markets).
    """
    inc, bal = period.income, period.balance
    ta = bal.total_assets
    require(ta > 0, "total assets must be positive for the Z-score")
    retained = bal.common_equity  # retained earnings proxy when not reported separately
    x1 = bal.working_capital / ta
    x2 = retained / ta
    x3 = inc.operating_income / ta
    mve = market_value_equity if market_value_equity is not None else period.market_cap
    tl = max(bal.total_liabilities, EPSILON)
    x5 = inc.revenue / ta
    if model == "public_manufacturing":
        x4 = mve / tl
        score = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
        zone = "safe" if score > 2.99 else "grey" if score >= 1.81 else "distress"
    elif model == "private":
        x4 = bal.total_equity / tl
        score = 0.717 * x1 + 0.847 * x2 + 3.107 * x3 + 0.420 * x4 + 0.998 * x5
        zone = "safe" if score > 2.9 else "grey" if score >= 1.23 else "distress"
    elif model == "non_manufacturing":
        x4 = bal.total_equity / tl
        score = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
        zone = "safe" if score > 2.6 else "grey" if score >= 1.1 else "distress"
    else:
        raise ValidationError(f"unknown Altman model '{model}'")
    return AltmanZScore(
        score=score,
        zone=zone,
        components={"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5},
        model=model,
    )


@dataclass
class PiotroskiFScore(ResultBase):
    score: int
    signals: dict[str, int]
    strength: str


def piotroski_f_score(current: FinancialPeriod, previous: FinancialPeriod) -> PiotroskiFScore:
    """Piotroski nine-point fundamental strength score."""
    ci, cb, cc = current.income, current.balance, current.cash_flow
    pi, pb = previous.income, previous.balance
    roa_c = safe_divide(ci.net_income, pb.total_assets or cb.total_assets, 0.0)
    roa_p = safe_divide(pi.net_income, pb.total_assets, 0.0)
    cfo_ta = safe_divide(cc.operating_cash_flow, pb.total_assets or cb.total_assets, 0.0)
    lev_c = safe_divide(cb.long_term_debt, cb.total_assets, 0.0)
    lev_p = safe_divide(pb.long_term_debt, pb.total_assets, 0.0)
    cr_c = safe_divide(cb.current_assets, cb.current_liabilities, 0.0)
    cr_p = safe_divide(pb.current_assets, pb.current_liabilities, 0.0)
    gm_c = safe_divide(ci.gross_profit, ci.revenue, 0.0)
    gm_p = safe_divide(pi.gross_profit, pi.revenue, 0.0)
    at_c = safe_divide(ci.revenue, pb.total_assets or cb.total_assets, 0.0)
    at_p = safe_divide(pi.revenue, pb.total_assets, 0.0)
    shares_c = ci.shares_diluted or ci.shares_basic
    shares_p = pi.shares_diluted or pi.shares_basic
    signals = {
        "positive_roa": int(roa_c > 0),
        "positive_cfo": int(cc.operating_cash_flow > 0),
        "improving_roa": int(roa_c > roa_p),
        "accruals": int(cfo_ta > roa_c),
        "lower_leverage": int(lev_c <= lev_p),
        "higher_current_ratio": int(cr_c > cr_p),
        "no_dilution": int(shares_c <= shares_p),
        "higher_gross_margin": int(gm_c > gm_p),
        "higher_asset_turnover": int(at_c > at_p),
    }
    score = sum(signals.values())
    strength = "strong" if score >= 7 else "average" if score >= 4 else "weak"
    return PiotroskiFScore(score=score, signals=signals, strength=strength)


@dataclass
class BeneishMScore(ResultBase):
    score: float
    likely_manipulator: bool
    indices: dict[str, float]


def beneish_m_score(current: FinancialPeriod, previous: FinancialPeriod) -> BeneishMScore:
    """Beneish eight-variable earnings manipulation model.

    A score above -1.78 flags a likely manipulator (the threshold used in
    the original paper).
    """
    ci, cb, cc = current.income, current.balance, current.cash_flow
    pi, pb = previous.income, previous.balance

    def ratio(a: float, b: float) -> float:
        val = safe_divide(a, b, 1.0)
        return val if math.isfinite(val) else 1.0

    dsri = ratio(safe_divide(cb.receivables, ci.revenue, 0.0), safe_divide(pb.receivables, pi.revenue, 0.0))
    gm_p = safe_divide(pi.gross_profit, pi.revenue, 0.0)
    gm_c = safe_divide(ci.gross_profit, ci.revenue, 0.0)
    gmi = ratio(gm_p, gm_c)
    aq_c = 1 - safe_divide(cb.current_assets + cb.ppe_net, cb.total_assets, 0.0)
    aq_p = 1 - safe_divide(pb.current_assets + pb.ppe_net, pb.total_assets, 0.0)
    aqi = ratio(aq_c, aq_p)
    sgi = ratio(ci.revenue, pi.revenue)
    dep_p = safe_divide(pi.depreciation_amortization, pi.depreciation_amortization + pb.ppe_net, 0.0)
    dep_c = safe_divide(ci.depreciation_amortization, ci.depreciation_amortization + cb.ppe_net, 0.0)
    depi = ratio(dep_p, dep_c)
    sgai = ratio(safe_divide(ci.selling_general_admin, ci.revenue, 0.0),
                 safe_divide(pi.selling_general_admin, pi.revenue, 0.0))
    lvgi = ratio(safe_divide(cb.total_liabilities, cb.total_assets, 0.0),
                 safe_divide(pb.total_liabilities, pb.total_assets, 0.0))
    tata = safe_divide(ci.operating_income - cc.operating_cash_flow, cb.total_assets, 0.0)
    score = (
        -4.84
        + 0.920 * dsri
        + 0.528 * gmi
        + 0.404 * aqi
        + 0.892 * sgi
        + 0.115 * depi
        - 0.172 * sgai
        + 4.679 * tata
        - 0.327 * lvgi
    )
    return BeneishMScore(
        score=score,
        likely_manipulator=score > -1.78,
        indices={"dsri": dsri, "gmi": gmi, "aqi": aqi, "sgi": sgi, "depi": depi,
                 "sgai": sgai, "lvgi": lvgi, "tata": tata},
    )


def sloan_accrual_ratio(period: FinancialPeriod, previous: Optional[FinancialPeriod] = None) -> float:
    """Balance-sheet-free accrual ratio: (NI - CFO - CFI) / average assets.

    Values beyond +/-10% are associated with low earnings persistence.
    """
    inc, cf = period.income, period.cash_flow
    avg_assets = _avg(period.balance.total_assets, previous.balance.total_assets if previous else None)
    return safe_divide(inc.net_income - cf.operating_cash_flow - cf.investing_cash_flow, avg_assets)


def cash_flow_accrual_ratio(period: FinancialPeriod, previous: FinancialPeriod) -> float:
    """Balance-sheet accrual ratio based on change in net operating assets."""
    def noa(b: BalanceSheet) -> float:
        operating_assets = b.total_assets - b.cash - b.short_term_investments
        operating_liabilities = b.total_liabilities - b.total_debt
        return operating_assets - operating_liabilities

    n1, n0 = noa(period.balance), noa(previous.balance)
    return safe_divide(n1 - n0, (n1 + n0) / 2.0)


@dataclass
class EarningsQualityReport(ResultBase):
    score: float
    grade: str
    sloan_accrual_ratio: float
    cash_conversion: float
    beneish: Optional[BeneishMScore]
    piotroski: Optional[PiotroskiFScore]
    altman: Optional[AltmanZScore]
    red_flags: list[str]
    strengths: list[str]


def earnings_quality(period: FinancialPeriod, previous: Optional[FinancialPeriod] = None) -> EarningsQualityReport:
    """Aggregate earnings-quality assessment on a 0-100 scale."""
    red: list[str] = []
    good: list[str] = []
    score = 50.0
    sloan = sloan_accrual_ratio(period, previous)
    conversion = safe_divide(period.cash_flow.operating_cash_flow, period.income.net_income)
    if math.isfinite(sloan):
        if abs(sloan) > 0.10:
            score -= 15
            red.append(f"Sloan accrual ratio of {sloan:.1%} is outside the +/-10% safe band.")
        else:
            score += 10
            good.append("Accruals are within a normal range.")
    if math.isfinite(conversion):
        if conversion >= 1.0:
            score += 15
            good.append("Earnings are fully backed by operating cash flow.")
        elif conversion < 0.7:
            score -= 15
            red.append("Less than 70% of net income converts into operating cash flow.")
    beneish = piotroski = None
    if previous is not None:
        beneish = beneish_m_score(period, previous)
        if beneish.likely_manipulator:
            score -= 20
            red.append(f"Beneish M-score of {beneish.score:.2f} exceeds the -1.78 threshold.")
        else:
            score += 10
            good.append("Beneish M-score does not indicate manipulation.")
        piotroski = piotroski_f_score(period, previous)
        score += (piotroski.score - 4.5) * 3
        dso_now = efficiency_ratios(period.balance, period.income)["days_sales_outstanding"]
        dso_prev = efficiency_ratios(previous.balance, previous.income)["days_sales_outstanding"]
        if math.isfinite(dso_now) and math.isfinite(dso_prev) and dso_now > dso_prev * 1.2:
            score -= 5
            red.append("Days sales outstanding rose by more than 20%, a possible revenue recognition concern.")
    altman: Optional[AltmanZScore] = None
    if period.balance.total_assets > 0:
        try:
            altman = altman_z_score(period, model="public_manufacturing" if period.share_price else "private")
            if altman.zone == "distress":
                score -= 10
                red.append("Altman Z-score places the company in the distress zone.")
        except ValidationError:
            altman = None
    if period.cash_flow.stock_based_compensation > 0.1 * max(period.cash_flow.operating_cash_flow, EPSILON):
        score -= 5
        red.append("Stock-based compensation exceeds 10% of operating cash flow.")
    score = clamp(score, 0.0, 100.0)
    grade = "A" if score >= 80 else "B" if score >= 65 else "C" if score >= 50 else "D" if score >= 35 else "F"
    return EarningsQualityReport(
        score=score,
        grade=grade,
        sloan_accrual_ratio=sloan,
        cash_conversion=conversion,
        beneish=beneish,
        piotroski=piotroski,
        altman=altman,
        red_flags=red,
        strengths=good,
    )
