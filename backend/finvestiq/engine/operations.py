"""Ledgers, suitability, fund NAV, microstructure, climate scenarios, advice workflows and custom metrics.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import datetime as _dt
import enum
import hashlib
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sstats

from .assistant import (
    ReportSection,
    ResearchReport,
    document_similarity,
    split_sentences,
    tfidf_vectors,
    tokenize,
)
from .foundations import (
    EPSILON,
    ArrayLike,
    ResultBase,
    ValidationError,
    as_array,
    as_matrix,
    clamp,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_same_length,
    parse_date,
    require,
    safe_divide,
)
from .portfolio import (
    Holding,
    Portfolio,
    risk_profile_score,
)
from .research_extensions import (
    MODEL_LIBRARY,
)
from .risk import (
    minimum_variance_hedge_ratio,
)
from .simulation import (
    ols,
)
from .statements import (
    BalanceSheet,
    CashFlowStatement,
    CompanyFinancials,
    FinancialPeriod,
    IncomeStatement,
    _statement_items,
    compute_ratios,
)
from .wealth_alternatives import (
    FinancialGoal,
    emergency_fund_status,
    goal_success_probability,
    prioritize_goals,
)

# =============================================================================
# SECTION 134. TRANSACTION LEDGER AND P&L
# =============================================================================


class TransactionType(str, enum.Enum):
    BUY = "buy"
    SELL = "sell"
    DIVIDEND = "dividend"
    DEPOSIT = "deposit"
    WITHDRAWAL = "withdrawal"
    FEE = "fee"
    INTEREST = "interest"
    SPLIT = "split"


@dataclass
class Transaction(ResultBase):
    date: str
    type: TransactionType
    symbol: Optional[str] = None
    quantity: float = 0.0
    price: float = 0.0
    amount: float = 0.0
    fees: float = 0.0
    note: str = ""


@dataclass
class LedgerPosition(ResultBase):
    symbol: str
    quantity: float
    cost_basis_total: float
    realized_pnl: float
    dividends: float

    @property
    def average_cost(self) -> float:
        return safe_divide(self.cost_basis_total, self.quantity, 0.0)


class PortfolioLedger:
    """Replays transactions to compute positions, cash, realised P&L (FIFO lots) and income."""

    def __init__(self, base_currency: str = "USD") -> None:
        self.base_currency = base_currency
        self.transactions: list[Transaction] = []

    def add(self, txn: Transaction) -> None:
        t = TransactionType(txn.type)
        parse_date(txn.date)
        if t in (TransactionType.BUY, TransactionType.SELL):
            require(bool(txn.symbol) and txn.quantity > 0 and txn.price > 0, "trades need a symbol, positive quantity and price")
        if t in (TransactionType.DEPOSIT, TransactionType.WITHDRAWAL, TransactionType.FEE, TransactionType.INTEREST):
            require(txn.amount >= 0, "cash transaction amounts must be non-negative")
        if t is TransactionType.SPLIT:
            require(bool(txn.symbol) and txn.quantity > 0, "splits need a symbol and ratio in quantity")
        self.transactions.append(txn)
        self.transactions.sort(key=lambda x: x.date)

    def replay(self, as_of: Optional[str] = None) -> dict[str, Any]:
        cash = 0.0
        lots: dict[str, deque] = defaultdict(deque)
        realized: dict[str, float] = defaultdict(float)
        dividends: dict[str, float] = defaultdict(float)
        fees_total = 0.0
        external_flows = 0.0
        realized_events = []
        for txn in self.transactions:
            if as_of and txn.date > as_of:
                break
            t = TransactionType(txn.type)
            if t is TransactionType.DEPOSIT:
                cash += txn.amount
                external_flows += txn.amount
            elif t is TransactionType.WITHDRAWAL:
                cash -= txn.amount
                external_flows -= txn.amount
            elif t is TransactionType.FEE:
                cash -= txn.amount
                fees_total += txn.amount
            elif t is TransactionType.INTEREST:
                cash += txn.amount
            elif t is TransactionType.DIVIDEND:
                cash += txn.amount
                dividends[txn.symbol or "CASH"] += txn.amount
            elif t is TransactionType.BUY:
                cost = txn.quantity * txn.price + txn.fees
                cash -= cost
                fees_total += txn.fees
                lots[txn.symbol].append([txn.quantity, cost / txn.quantity, txn.date])
            elif t is TransactionType.SELL:
                held = sum(l[0] for l in lots[txn.symbol])
                require(txn.quantity <= held + 1e-9, f"cannot sell {txn.quantity} {txn.symbol}; only {held} held")
                proceeds_per_share = (txn.quantity * txn.price - txn.fees) / txn.quantity
                cash += txn.quantity * txn.price - txn.fees
                fees_total += txn.fees
                remaining = txn.quantity
                while remaining > 1e-12:
                    lot = lots[txn.symbol][0]
                    take = min(lot[0], remaining)
                    gain = take * (proceeds_per_share - lot[1])
                    realized[txn.symbol] += gain
                    days = (parse_date(txn.date) - parse_date(lot[2])).days
                    realized_events.append({"symbol": txn.symbol, "date": txn.date, "quantity": take, "gain": gain,
                                            "term": "long" if days > 365 else "short"})
                    lot[0] -= take
                    remaining -= take
                    if lot[0] <= 1e-12:
                        lots[txn.symbol].popleft()
            elif t is TransactionType.SPLIT:
                for lot in lots[txn.symbol]:
                    lot[0] *= txn.quantity
                    lot[1] /= txn.quantity
        positions = {}
        for sym, ls in lots.items():
            qty = sum(l[0] for l in ls)
            if qty > 1e-12 or realized.get(sym):
                positions[sym] = LedgerPosition(sym, qty, sum(l[0] * l[1] for l in ls), realized.get(sym, 0.0),
                                                dividends.get(sym, 0.0))
        return {"cash": cash, "positions": positions, "realized_pnl": float(sum(realized.values())),
                "dividend_income": float(sum(dividends.values())), "fees": fees_total, "net_contributions": external_flows,
                "realized_events": realized_events}

    def valuation(self, prices: Mapping[str, float], as_of: Optional[str] = None) -> dict[str, Any]:
        state = self.replay(as_of)
        rows = []
        market_value = 0.0
        unrealized = 0.0
        for sym, pos in state["positions"].items():
            if pos.quantity <= 0:
                continue
            price = prices.get(sym)
            require(price is not None, f"no price for {sym}")
            mv = pos.quantity * price
            market_value += mv
            upl = mv - pos.cost_basis_total
            unrealized += upl
            rows.append({"symbol": sym, "quantity": pos.quantity, "average_cost": pos.average_cost, "price": price,
                         "market_value": mv, "unrealized_pnl": upl, "realized_pnl": pos.realized_pnl,
                         "dividends": pos.dividends})
        nav = market_value + state["cash"]
        total_pnl = nav - state["net_contributions"]
        return {"nav": nav, "cash": state["cash"], "market_value": market_value, "unrealized_pnl": unrealized,
                "realized_pnl": state["realized_pnl"], "dividend_income": state["dividend_income"], "fees": state["fees"],
                "total_pnl": total_pnl, "positions": rows,
                "pnl_check": total_pnl - (unrealized + state["realized_pnl"] + state["dividend_income"] - state["fees"]
                                          + sum(t.amount for t in self.transactions if TransactionType(t.type) is TransactionType.INTEREST
                                                and (as_of is None or t.date <= as_of))
                                          + sum(t.fees for t in self.transactions if TransactionType(t.type) in (TransactionType.BUY, TransactionType.SELL)
                                                and (as_of is None or t.date <= as_of)))}

    def to_portfolio(self, prices: Mapping[str, float], name: str = "Ledger portfolio") -> Portfolio:
        state = self.replay()
        holdings = [Holding(sym, p.quantity, prices[sym], cost_basis=p.average_cost)
                    for sym, p in state["positions"].items() if p.quantity > 0 and sym in prices]
        return Portfolio(name, holdings, state["cash"], self.base_currency)


# =============================================================================
# SECTION 135. SUITABILITY AND INVESTOR PROTECTION
# =============================================================================


PRODUCT_RISK_LEVELS: dict[str, int] = {"money_market": 1, "government_bond_fund": 2, "investment_grade_bond_fund": 2,
                                       "balanced_fund": 3, "equity_index_fund": 4, "single_stock": 5, "high_yield_bond_fund": 4,
                                       "emerging_market_fund": 5, "options": 6, "leveraged_etf": 6, "crypto": 7,
                                       "structured_note": 5, "private_equity": 6}

PROFILE_MAX_RISK: dict[str, int] = {"conservative": 2, "moderate": 3, "balanced": 4, "growth": 5, "aggressive": 7}


def suitability_check(profile: str, product_type: str, *, investment_amount: float, liquid_net_worth: float,
                      horizon_years: float, experience_years: float = 0.0) -> dict[str, Any]:
    """Rule-based suitability assessment of a product for a client profile."""
    require(profile in PROFILE_MAX_RISK, f"unknown profile '{profile}'")
    require(product_type in PRODUCT_RISK_LEVELS, f"unknown product type '{product_type}'")
    level = PRODUCT_RISK_LEVELS[product_type]
    issues, warnings = [], []
    if level > PROFILE_MAX_RISK[profile]:
        issues.append(f"product risk level {level} exceeds the {profile} profile maximum of {PROFILE_MAX_RISK[profile]}")
    concentration = safe_divide(investment_amount, liquid_net_worth, 1.0)
    if concentration > 0.25 and level >= 5:
        issues.append(f"investment is {concentration:.0%} of liquid net worth for a high-risk product")
    elif concentration > 0.5:
        warnings.append(f"investment is {concentration:.0%} of liquid net worth")
    if level >= 4 and horizon_years < 3:
        issues.append("horizon under 3 years is too short for this product's volatility")
    if level >= 6 and experience_years < 2:
        issues.append("complex product requires at least 2 years of investing experience")
    return {"suitable": not issues, "issues": issues, "warnings": warnings, "product_risk_level": level,
            "profile_max_risk_level": PROFILE_MAX_RISK[profile]}


def concentration_warning(portfolio: Portfolio, threshold: float = 0.2) -> list[str]:
    """Plain-language warnings when single holdings dominate a client portfolio."""
    out = []
    for sym, w in portfolio.weights(include_cash=True).items():
        if sym != "CASH" and w > threshold:
            out.append(f"{sym} is {w:.0%} of the portfolio; consider whether this concentration is intended.")
    return out


def cost_disclosure(amount: float, years: int, expected_return: float, ongoing_charge: float, entry_fee: float = 0.0,
                    exit_fee: float = 0.0) -> dict[str, float]:
    """MiFID/PRIIPs-style illustration of cumulative costs and reduction in yield."""
    invested = amount * (1 - entry_fee)
    gross = amount * (1 + expected_return) ** years
    net = invested * (1 + expected_return - ongoing_charge) ** years * (1 - exit_fee)
    riy = (gross / amount) ** (1 / years) - (net / amount) ** (1 / years) if years > 0 else 0.0
    return {"gross_value": gross, "net_value": net, "total_costs": gross - net, "reduction_in_yield": riy}


# =============================================================================
# SECTION 136. FUND NAV AND FEE CALCULATIONS
# =============================================================================


@dataclass
class FeeTerms(ResultBase):
    management_fee: float = 0.02
    performance_fee: float = 0.20
    hurdle_rate: float = 0.0
    high_water_mark: bool = True
    crystallization_per_year: int = 1
    periods_per_year: int = 12


def fund_nav_series(gross_returns: ArrayLike, terms: FeeTerms, initial_nav: float = 100.0) -> dict[str, Any]:
    """Net NAV per share with management fees accrued each period and performance fees crystallised.

    The performance fee is charged on gains above the high-water mark (and
    the hurdle) at each crystallisation date.
    """
    r = as_array(gross_returns, "gross_returns", min_length=1)
    k = terms.periods_per_year
    crystallize_every = max(1, k // terms.crystallization_per_year)
    nav = initial_nav
    hwm = initial_nav
    accrued_perf = 0.0
    period_start_nav = initial_nav
    navs, mgmt_total, perf_total = [], 0.0, 0.0
    for i, g in enumerate(r, start=1):
        nav *= 1 + g
        mgmt = nav * terms.management_fee / k
        nav -= mgmt
        mgmt_total += mgmt
        hurdle_nav = (hwm if terms.high_water_mark else period_start_nav) * (1 + terms.hurdle_rate) ** (crystallize_every / k)
        accrued_perf = max(0.0, nav - hurdle_nav) * terms.performance_fee
        if i % crystallize_every == 0:
            nav -= accrued_perf
            perf_total += accrued_perf
            accrued_perf = 0.0
            hwm = max(hwm, nav) if terms.high_water_mark else nav
            period_start_nav = nav
        navs.append(nav - accrued_perf)
    gross_growth = float(np.prod(1 + r))
    return {"nav": navs, "final_nav": navs[-1], "management_fees": mgmt_total, "performance_fees": perf_total,
            "gross_return": gross_growth - 1, "net_return": navs[-1] / initial_nav - 1,
            "fee_drag": gross_growth - navs[-1] / initial_nav, "high_water_mark": hwm}


def equalisation_adjustment(subscription_nav: float, high_water_mark: float, performance_fee: float) -> dict[str, float]:
    """Equalisation credit or depreciation deposit for an investor subscribing mid-period."""
    if subscription_nav > high_water_mark:
        credit = (subscription_nav - high_water_mark) * performance_fee
        return {"equalisation_credit": credit, "depreciation_deposit": 0.0}
    return {"equalisation_credit": 0.0, "depreciation_deposit": 0.0,
            "recovery_needed": high_water_mark / subscription_nav - 1}


def total_expense_ratio(expenses: Mapping[str, float], average_net_assets: float) -> dict[str, Any]:
    ensure_positive(average_net_assets, "average_net_assets")
    ratios = {k: v / average_net_assets for k, v in expenses.items()}
    return {"ter": float(sum(ratios.values())), "components": ratios}


# =============================================================================
# SECTION 137. MARKET MICROSTRUCTURE
# =============================================================================


def order_book_imbalance(bid_sizes: ArrayLike, ask_sizes: ArrayLike, levels: int = 5) -> float:
    """Depth imbalance in [-1, 1] over the top levels (positive = more bids)."""
    b = as_array(bid_sizes, "bid_sizes")[:levels]
    a = as_array(ask_sizes, "ask_sizes")[:levels]
    total = b.sum() + a.sum()
    return float((b.sum() - a.sum()) / total) if total > 0 else 0.0


def microprice(best_bid: float, best_ask: float, bid_size: float, ask_size: float) -> float:
    """Size-weighted mid price that leans towards the thinner side."""
    total = bid_size + ask_size
    require(total > 0, "sizes must be positive")
    return (best_bid * ask_size + best_ask * bid_size) / total


def effective_and_realized_spread(trade_prices: ArrayLike, mids_at_trade: ArrayLike, mids_after: ArrayLike,
                                  sides: ArrayLike) -> dict[str, float]:
    """Effective, realised spread and price impact in bps (side: +1 buy, -1 sell)."""
    p, m0, m1, d = (as_array(x, n) for x, n in ((trade_prices, "trade_prices"), (mids_at_trade, "mids_at_trade"),
                                                 (mids_after, "mids_after"), (sides, "sides")))
    ensure_same_length(p, m0, m1, d, names=["price", "mid", "mid_after", "side"])
    eff = 2 * d * (p - m0) / m0 * 1e4
    real = 2 * d * (p - m1) / m0 * 1e4
    impact = 2 * d * (m1 - m0) / m0 * 1e4
    return {"effective_spread_bps": float(eff.mean()), "realized_spread_bps": float(real.mean()),
            "price_impact_bps": float(impact.mean())}


def kyle_lambda(price_changes: ArrayLike, signed_volume: ArrayLike) -> dict[str, float]:
    """Kyle's lambda: price impact per unit of signed order flow (OLS slope)."""
    dp = as_array(price_changes, "price_changes", min_length=10)
    q = as_array(signed_volume, "signed_volume", min_length=10)
    reg = ols(dp, q.reshape(-1, 1), names=["flow"], keep_residuals=False)
    return {"lambda": reg.coefficients["flow"], "t_stat": reg.t_stats["flow"], "r_squared": reg.r_squared}


def tick_rule_classification(prices: ArrayLike) -> np.ndarray:
    """Lee-Ready style tick test: +1 uptick buy, -1 downtick sell, zero ticks inherit the last sign."""
    p = as_array(prices, "prices", min_length=2)
    signs = np.zeros(len(p))
    last = 0.0
    for i in range(1, len(p)):
        if p[i] > p[i - 1]:
            last = 1.0
        elif p[i] < p[i - 1]:
            last = -1.0
        signs[i] = last
    return signs


def vpin(volumes: ArrayLike, prices: ArrayLike, bucket_volume: float, window: int = 50) -> dict[str, Any]:
    """Volume-synchronised probability of informed trading using bulk volume classification."""
    v = as_array(volumes, "volumes", min_length=10)
    p = as_array(prices, "prices", min_length=10)
    ensure_same_length(v, p, names=["volumes", "prices"])
    dp = np.diff(np.log(p), prepend=np.log(p[0]))
    sd = float(dp[1:].std(ddof=1)) or 1e-9
    buy_frac = sstats.norm.cdf(dp / sd)
    imbalances = []
    acc_v = acc_buy = 0.0
    for vol, bf in zip(v, buy_frac):
        remaining = vol
        while remaining > 0:
            take = min(remaining, bucket_volume - acc_v)
            acc_v += take
            acc_buy += take * bf
            remaining -= take
            if acc_v >= bucket_volume - 1e-9:
                imbalances.append(abs(2 * acc_buy - bucket_volume) / bucket_volume)
                acc_v = acc_buy = 0.0
    require(len(imbalances) >= 2, "not enough volume buckets; lower the bucket size")
    series = pd.Series(imbalances).rolling(min(window, len(imbalances)), min_periods=1).mean()
    return {"vpin": float(series.iloc[-1]), "buckets": len(imbalances), "series": series.tolist()}


def intraday_volume_profile(timestamps: Sequence[Any], volumes: ArrayLike, bins: int = 13) -> dict[str, list[float]]:
    """Average share of daily volume by intraday time bucket (U-shape detection)."""
    ts = pd.to_datetime(list(timestamps))
    v = as_array(volumes, "volumes")
    frame = pd.DataFrame({"t": ts, "v": v})
    frame["minute"] = frame["t"].dt.hour * 60 + frame["t"].dt.minute
    frame["day"] = frame["t"].dt.date
    frame["bucket"] = pd.cut(frame["minute"], bins, labels=False)
    share = frame.groupby(["day", "bucket"])["v"].sum() / frame.groupby("day")["v"].sum()
    prof = share.groupby("bucket").mean()
    return {"bucket": [int(b) for b in prof.index], "share": prof.tolist()}


# =============================================================================
# SECTION 138. COMMODITY HEDGING PROGRAMS
# =============================================================================


def hedge_program_evaluation(exposure_volume: float, spot_prices: ArrayLike, futures_entry_price: float,
                             hedge_ratio: float, *, budget_price: Optional[float] = None) -> dict[str, Any]:
    """Distribution of effective procurement cost with and without a futures hedge."""
    s = as_array(spot_prices, "spot_prices", min_length=10)
    hedged_cost = exposure_volume * ((1 - hedge_ratio) * s + hedge_ratio * futures_entry_price)
    unhedged_cost = exposure_volume * s
    out = {"unhedged_mean": float(unhedged_cost.mean()), "hedged_mean": float(hedged_cost.mean()),
           "unhedged_p95": float(np.quantile(unhedged_cost, 0.95)), "hedged_p95": float(np.quantile(hedged_cost, 0.95)),
           "cost_at_risk_reduction": float(np.quantile(unhedged_cost, 0.95) - np.quantile(hedged_cost, 0.95)),
           "volatility_reduction": float(1 - hedged_cost.std() / max(unhedged_cost.std(), EPSILON))}
    if budget_price is not None:
        budget = exposure_volume * budget_price
        out["probability_over_budget_unhedged"] = float((unhedged_cost > budget).mean())
        out["probability_over_budget_hedged"] = float((hedged_cost > budget).mean())
    return out


def layered_hedge_schedule(total_volume: float, months: int, target_ratios: Sequence[float]) -> list[dict[str, float]]:
    """Rolling layered hedge: increase coverage as delivery approaches (ratios by months ahead)."""
    require(len(target_ratios) >= 1, "need at least one target ratio")
    rows = []
    for m in range(1, months + 1):
        ratio = target_ratios[min(m - 1, len(target_ratios) - 1)]
        rows.append({"months_ahead": m, "target_hedge_ratio": ratio, "hedged_volume": total_volume / months * ratio})
    return rows


def optimal_commodity_hedge_ratio(spot_changes: ArrayLike, futures_changes: ArrayLike) -> dict[str, float]:
    """Minimum variance hedge ratio with the number of contracts helper."""
    return minimum_variance_hedge_ratio(spot_changes, futures_changes)


# =============================================================================
# SECTION 139. CLIMATE SCENARIO ANALYSIS
# =============================================================================


CLIMATE_SCENARIOS: dict[str, dict[str, float]] = {
    # Illustrative sector equity value shocks under stylised transition / physical risk pathways.
    "orderly_transition": {"Energy": -0.15, "Utilities": -0.05, "Materials": -0.08, "Industrials": -0.03,
                           "Technology": 0.02, "Real Estate": -0.02, "Financials": -0.02, "default": 0.0},
    "disorderly_transition": {"Energy": -0.40, "Utilities": -0.15, "Materials": -0.20, "Industrials": -0.10,
                              "Consumer Discretionary": -0.06, "Technology": -0.02, "Financials": -0.08, "default": -0.03},
    "hot_house_world": {"Real Estate": -0.20, "Utilities": -0.10, "Consumer Staples": -0.08, "Financials": -0.07,
                        "Materials": -0.06, "Energy": 0.05, "default": -0.05},
}


def climate_scenario_impact(portfolio: Portfolio, scenario: str, carbon_intensity: Optional[Mapping[str, float]] = None,
                            carbon_price_shock: float = 0.0) -> dict[str, Any]:
    """Portfolio loss under a climate pathway with an optional carbon-intensity based add-on.

    ``carbon_intensity`` (tCO2e per $m value) times the carbon price shock gives an extra
    value haircut for each holding.
    """
    require(scenario in CLIMATE_SCENARIOS, f"unknown scenario '{scenario}'", available=sorted(CLIMATE_SCENARIOS))
    shocks = CLIMATE_SCENARIOS[scenario]
    rows = []
    total = 0.0
    for h in portfolio.holdings:
        base = shocks.get(h.sector, shocks["default"])
        extra = 0.0
        if carbon_intensity and h.symbol in carbon_intensity:
            extra = -carbon_intensity[h.symbol] * carbon_price_shock / 1e6
        shock = max(base + extra, -1.0)
        pnl = h.market_value * shock
        total += pnl
        rows.append({"symbol": h.symbol, "sector": h.sector, "shock": shock, "pnl": pnl})
    return {"scenario": scenario, "pnl": total, "return": total / portfolio.total_value,
            "positions": sorted(rows, key=lambda r: r["pnl"])}


def implied_temperature_rise(portfolio_intensity: float, aligned_intensity: float, *, base_temperature: float = 1.5,
                             sensitivity: float = 0.5) -> float:
    """Simplified implied temperature rise from intensity overshoot versus a 1.5C-aligned benchmark."""
    ensure_positive(aligned_intensity, "aligned_intensity")
    overshoot = portfolio_intensity / aligned_intensity - 1
    return base_temperature + sensitivity * max(overshoot, -0.5) * 2


# =============================================================================
# SECTION 140. REGULATORY FILING TEXT ANALYSIS
# =============================================================================


RISK_TAXONOMY: dict[str, tuple[str, ...]] = {
    "macroeconomic": ("recession", "inflation", "interest rate", "economic conditions", "unemployment", "gdp"),
    "competition": ("competition", "competitors", "competitive", "market share", "pricing pressure"),
    "regulatory": ("regulation", "regulatory", "compliance", "government", "legislation", "antitrust", "sanction"),
    "cybersecurity": ("cyber", "data breach", "security breach", "hacking", "ransomware", "privacy"),
    "supply_chain": ("supply chain", "supplier", "suppliers", "shortage", "logistics", "manufacturing disruption"),
    "liquidity": ("liquidity", "indebtedness", "covenant", "refinance", "credit facility", "borrowing"),
    "litigation": ("litigation", "lawsuit", "legal proceedings", "claims", "settlement"),
    "climate": ("climate", "emissions", "greenhouse", "weather events", "carbon"),
    "talent": ("key personnel", "employees", "talent", "labor", "retain"),
    "technology": ("technology", "obsolete", "innovation", "artificial intelligence", "platform"),
    "geopolitical": ("geopolitical", "war", "conflict", "tariff", "trade policy", "political instability"),
    "currency": ("foreign currency", "exchange rate", "currency fluctuations"),
}


def split_filing_sections(text: str) -> dict[str, str]:
    """Split a 10-K style filing on 'Item N.' headings."""
    pattern = re.compile(r"^\s*item\s+(\d+[a-z]?)\.?\s*(.*)$", re.I | re.M)
    matches = list(pattern.finditer(text))
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        key = f"item_{m.group(1).lower()}"
        sections[key] = (m.group(2) + "\n" + text[m.end():end]).strip()
    if not sections:
        sections["full_text"] = text
    return sections


def classify_risk_factors(text: str) -> dict[str, Any]:
    """Count risk-taxonomy mentions and rank risk categories by emphasis."""
    lowered = text.lower()
    words = max(len(tokenize(text)), 1)
    counts = {cat: sum(lowered.count(term) for term in terms) for cat, terms in RISK_TAXONOMY.items()}
    total = sum(counts.values()) or 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    return {"counts": counts, "share": {k: v / total for k, v in counts.items()},
            "per_10k_words": {k: v / words * 10_000 for k, v in counts.items()},
            "top_risks": [k for k, v in ranked[:3] if v > 0]}


def risk_factor_changes(previous_text: str, current_text: str) -> dict[str, Any]:
    """New, removed and intensified risk categories between two filings."""
    prev = classify_risk_factors(previous_text)["per_10k_words"]
    curr = classify_risk_factors(current_text)["per_10k_words"]
    changes = {k: curr[k] - prev[k] for k in curr}
    prev_sents = set(split_sentences(previous_text))
    new_sentences = [s for s in split_sentences(current_text) if s not in prev_sents and len(s) > 40]
    return {"emphasis_change": dict(sorted(changes.items(), key=lambda kv: -abs(kv[1]))),
            "new_categories": [k for k in curr if curr[k] > 0 and prev[k] == 0],
            "dropped_categories": [k for k in prev if prev[k] > 0 and curr[k] == 0],
            "new_sentences": new_sentences[:20], "similarity": document_similarity(previous_text, current_text)}


def boilerplate_score(text: str, reference_texts: Sequence[str]) -> float:
    """Average similarity to other companies' filings (higher = more boilerplate)."""
    require(bool(reference_texts), "reference texts are required")
    _, mat = tfidf_vectors([text, *reference_texts])
    return float(np.mean(mat[1:] @ mat[0]))


# =============================================================================
# SECTION 141. NETWORK ANALYTICS
# =============================================================================


def minimum_spanning_tree(corr: Any, labels: Sequence[str]) -> list[dict[str, Any]]:
    """Mantegna minimum spanning tree on correlation distances (Kruskal)."""
    c = as_matrix(corr, "correlation", square=True)
    require(len(labels) == c.shape[0], "labels must match the matrix")
    dist = np.sqrt(2 * (1 - np.clip(c, -1, 1)))
    edges = sorted((dist[i, j], i, j) for i in range(len(labels)) for j in range(i + 1, len(labels)))
    parent = list(range(len(labels)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = []
    for d, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree.append({"source": labels[i], "target": labels[j], "distance": float(d), "correlation": float(c[i, j])})
        if len(tree) == len(labels) - 1:
            break
    return tree


def degree_centrality(edges: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Normalised degree centrality of nodes in an edge list."""
    deg: Counter = Counter()
    for e in edges:
        deg[e["source"]] += 1
        deg[e["target"]] += 1
    n = len(deg)
    return {k: v / max(n - 1, 1) for k, v in deg.most_common()}


def eigenvector_centrality(adjacency: Any, labels: Sequence[str], iterations: int = 200) -> dict[str, float]:
    """Power-iteration eigenvector centrality of a weighted adjacency matrix."""
    a = np.abs(as_matrix(adjacency, "adjacency", square=True))
    np.fill_diagonal(a, 0.0)
    x = np.ones(len(labels))
    for _ in range(iterations):
        nxt = a @ x
        norm = np.linalg.norm(nxt)
        if norm == 0:
            break
        nxt /= norm
        if np.allclose(nxt, x, atol=1e-10):
            x = nxt
            break
        x = nxt
    return dict(sorted(zip(labels, (x / x.sum()).tolist()), key=lambda kv: -kv[1]))


def contagion_simulation(exposures: Any, capital: ArrayLike, initial_defaults: Sequence[int], lgd: float = 0.6,
                         labels: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Eisenberg-Noe style default cascade on an interbank exposure matrix (row i lends to column j)."""
    e = as_matrix(exposures, "exposures", square=True)
    cap = as_array(capital, "capital").copy()
    n = len(cap)
    names = list(labels) if labels else [f"bank_{i}" for i in range(n)]
    defaulted = np.zeros(n, dtype=bool)
    defaulted[list(initial_defaults)] = True
    rounds = [[names[i] for i in initial_defaults]]
    losses = np.zeros(n)
    newly = defaulted.copy()
    while newly.any():
        loss = e[:, newly].sum(axis=1) * lgd
        losses += loss
        cap -= loss
        nxt = (cap <= 0) & ~defaulted
        defaulted |= nxt
        newly = nxt
        if nxt.any():
            rounds.append([names[i] for i in np.where(nxt)[0]])
    return {"defaulted": [names[i] for i in np.where(defaulted)[0]], "rounds": rounds, "losses": dict(zip(names, losses.tolist())),
            "systemic_share_defaulted": float(defaulted.mean())}


# =============================================================================
# SECTION 142. DIGITAL ADVICE WORKFLOW
# =============================================================================


@dataclass
class ClientProfile(ResultBase):
    client_id: str
    age: int
    annual_income: float
    liquid_net_worth: float
    investable_assets: float
    monthly_expenses: float
    questionnaire: dict[str, int]
    goals: list[FinancialGoal] = field(default_factory=list)
    tax_bracket: float = 0.24
    esg_preference: bool = False


@dataclass
class AdvicePlan(ResultBase):
    client_id: str
    risk_profile: str
    model_id: str
    allocation: dict[str, float]
    emergency_fund: dict[str, float]
    goal_plan: list[dict[str, Any]]
    projected_success: Optional[float]
    actions: list[str]
    disclosures: list[str]


def _profile_to_model(profile: str) -> str:
    return {"conservative": "income_conservative", "moderate": "balanced_60_40", "balanced": "balanced_60_40",
            "growth": "growth", "aggressive": "growth"}[profile]


def build_advice_plan(client: ClientProfile, *, expected_returns: Optional[Mapping[str, float]] = None) -> AdvicePlan:
    """End-to-end digital advice: risk profiling, model selection, cash buffer and goal funding."""
    ensure_int(client.age, "age", minimum=18)
    risk = risk_profile_score(client.questionnaire)
    profile = risk["profile"]
    # Capacity overrides willingness: shorter horizons and thin buffers cap the profile.
    order = ["conservative", "moderate", "balanced", "growth", "aggressive"]
    cap_idx = len(order) - 1
    if client.age >= 65:
        cap_idx = min(cap_idx, 2)
    ef = emergency_fund_status(client.liquid_net_worth - client.investable_assets, client.monthly_expenses)
    if ef["months_covered"] < 3:
        cap_idx = min(cap_idx, 1)
    profile = order[min(order.index(profile), cap_idx)]
    model = MODEL_LIBRARY[_profile_to_model(profile)]
    er = expected_returns or {"conservative": 0.045, "moderate": 0.055, "balanced": 0.06, "growth": 0.07, "aggressive": 0.075}
    exp_ret = float(er.get(profile, 0.06)) if isinstance(er, Mapping) else 0.06
    monthly_budget = max(client.annual_income / 12 - client.monthly_expenses, 0.0) * 0.8
    goal_plan = prioritize_goals(client.goals, monthly_budget, exp_ret) if client.goals else []
    success = None
    if client.goals:
        g = sorted(client.goals, key=lambda x: x.priority)[0]
        alloc = next(p["allocated"] for p in goal_plan if p["goal"] == g.name)
        success = goal_success_probability(g, alloc, exp_ret, 0.08 + 0.03 * order.index(profile), seed=0)["success_probability"]
    actions = []
    if ef["shortfall"] > 0:
        actions.append(f"Build the emergency fund by {ef['shortfall']:,.0f} before investing additional savings.")
    actions.append(f"Invest {client.investable_assets:,.0f} in the {model.name} model portfolio.")
    for gp in goal_plan:
        if gp["funded_share"] < 1:
            actions.append(f"Goal '{gp['goal']}' is {gp['funded_share']:.0%} funded; consider extending the timeline or raising savings.")
    if client.tax_bracket >= 0.32:
        actions.append("Prioritise tax-advantaged accounts and place bonds in tax-deferred accounts.")
    disclosures = ["Projections are hypothetical, based on assumed returns, and not guaranteed.",
                   "Model portfolios are rebalanced when holdings drift outside tolerance bands."]
    return AdvicePlan(client.client_id, profile, model.model_id, dict(model.targets), ef, goal_plan, success, actions, disclosures)


# =============================================================================
# SECTION 143. NOWCASTING
# =============================================================================


def dynamic_factor_nowcast(indicators: pd.DataFrame, target: pd.Series, n_factors: int = 2) -> dict[str, Any]:
    """Extract principal-component factors from standardised indicators and regress the target on them.

    Indicators are monthly with the latest row possibly ahead of the target
    (ragged edge); the nowcast uses the latest available factor values.
    """
    x = indicators.ffill().dropna()
    z = (x - x.mean()) / x.std(ddof=0).replace(0, 1)
    vals, vecs = np.linalg.eigh(np.cov(z.to_numpy(), rowvar=False))
    order = np.argsort(vals)[::-1][:n_factors]
    factors = pd.DataFrame(z.to_numpy() @ vecs[:, order], index=z.index, columns=[f"f{i + 1}" for i in range(n_factors)])
    joined = factors.join(target.rename("y"), how="inner").dropna()
    require(len(joined) >= n_factors + 5, "not enough overlapping observations for the nowcast")
    reg = ols(joined["y"].to_numpy(), joined[factors.columns].to_numpy(), names=list(factors.columns))
    latest = factors.iloc[-1]
    nowcast = reg.predict(latest.to_dict())
    return {"nowcast": nowcast, "as_of": str(factors.index[-1]), "r_squared": reg.r_squared,
            "explained_variance": (vals[order] / vals.sum()).tolist(), "coefficients": reg.coefficients,
            "residual_std": reg.residual_std}


def diffusion_index(indicators: pd.DataFrame, window: int = 3) -> pd.Series:
    """Share of indicators rising versus ``window`` periods ago (0-100)."""
    change = indicators.diff(window)
    return (change.gt(0).sum(axis=1) / change.notna().sum(axis=1).replace(0, np.nan) * 100).dropna()


# =============================================================================
# SECTION 144. FUND LIQUIDITY STRESS TESTING
# =============================================================================


def redemption_stress(fund_nav: float, holdings_liquidity: Mapping[str, tuple[float, float]], redemption_pct: float,
                      *, method: str = "pro_rata", horizon_days: int = 5) -> dict[str, Any]:
    """Meet a redemption shock by selling assets; ``holdings_liquidity`` maps asset -> (value, days to liquidate all).

    ``waterfall`` sells the most liquid assets first; ``pro_rata`` slices
    every holding.  Reports any shortfall and the residual liquidity mix.
    """
    require(method in {"pro_rata", "waterfall"}, "method must be pro_rata or waterfall")
    ensure_in_range(redemption_pct, 0.0, 1.0, "redemption_pct")
    need = fund_nav * redemption_pct
    capacity = {k: v * min(1.0, horizon_days / d) for k, (v, d) in holdings_liquidity.items()}
    sold: dict[str, float] = {}
    if method == "waterfall":
        remaining = need
        for k in sorted(holdings_liquidity, key=lambda x: holdings_liquidity[x][1]):
            take = min(capacity[k], remaining)
            sold[k] = take
            remaining -= take
            if remaining <= 0:
                break
        shortfall = max(remaining, 0.0)
    else:
        total = sum(v for v, _ in holdings_liquidity.values())
        shortfall = 0.0
        for k, (v, _) in holdings_liquidity.items():
            target = need * v / total
            sold[k] = min(target, capacity[k])
            shortfall += target - sold[k]
    residual = {k: holdings_liquidity[k][0] - sold.get(k, 0.0) for k in holdings_liquidity}
    res_total = sum(residual.values())
    liquid_share_after = sum(v for k, v in residual.items() if holdings_liquidity[k][1] <= horizon_days) / res_total if res_total else 0.0
    return {"redemption": need, "sold": sold, "shortfall": shortfall, "met": shortfall <= 1e-6,
            "liquid_share_after": liquid_share_after, "method": method}


def liquidity_bucketing(holdings_liquidity: Mapping[str, tuple[float, float]],
                        buckets: Sequence[int] = (1, 7, 30, 90, 365)) -> dict[str, float]:
    """Share of NAV liquidatable within each horizon (SEC 22e-4 style bucketing)."""
    total = sum(v for v, _ in holdings_liquidity.values())
    require(total > 0, "fund has no assets")
    return {f"{b}d": sum(v * min(1.0, b / d) for v, d in holdings_liquidity.values()) / total for b in buckets}


def swing_pricing_factor(net_flow_pct: float, threshold: float = 0.02, transaction_cost: float = 0.003) -> float:
    """Partial swing pricing: adjust NAV by trading costs when net flows exceed a threshold."""
    if abs(net_flow_pct) <= threshold:
        return 0.0
    return math.copysign(transaction_cost, net_flow_pct)


# =============================================================================
# SECTION 145. BEHAVIOURAL DIAGNOSTICS
# =============================================================================


def disposition_effect(realized_events: Sequence[Mapping[str, Any]], paper_positions: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Odean's proportion of gains realised (PGR) versus losses realised (PLR)."""
    rg = sum(1 for e in realized_events if e["gain"] > 0)
    rl = sum(1 for e in realized_events if e["gain"] < 0)
    pg = sum(1 for p in paper_positions if p["unrealized_pnl"] > 0)
    pl = sum(1 for p in paper_positions if p["unrealized_pnl"] < 0)
    pgr = safe_divide(rg, rg + pg, 0.0)
    plr = safe_divide(rl, rl + pl, 0.0)
    return {"pgr": pgr, "plr": plr, "disposition_spread": pgr - plr,
            "assessment": "tends to sell winners and hold losers" if pgr - plr > 0.05 else "no strong disposition bias"}


def overtrading_diagnostic(turnover_annual: float, net_return: float, buy_and_hold_return: float) -> dict[str, Any]:
    """Compare active trading outcomes with a passive alternative."""
    gap = net_return - buy_and_hold_return
    flag = turnover_annual > 2.0 and gap < 0
    return {"turnover": turnover_annual, "return_gap": gap,
            "flag": flag, "message": "High turnover has cost performance versus buy and hold." if flag else "Trading activity is not obviously costly."}


def home_bias(weights_by_country: Mapping[str, float], home: str, world_weights: Mapping[str, float]) -> dict[str, float]:
    """Home bias = 1 - (foreign share held / foreign share in world portfolio)."""
    held_foreign = 1 - weights_by_country.get(home, 0.0)
    world_foreign = 1 - world_weights.get(home, 0.0)
    return {"home_weight": weights_by_country.get(home, 0.0), "world_home_weight": world_weights.get(home, 0.0),
            "home_bias": 1 - safe_divide(held_foreign, world_foreign, 1.0)}


def recency_bias_check(allocation_changes: ArrayLike, trailing_returns: ArrayLike) -> dict[str, float]:
    """Correlation between allocation changes and the prior period's returns (performance chasing)."""
    a = as_array(allocation_changes, "allocation_changes", min_length=5)
    r = as_array(trailing_returns, "trailing_returns", min_length=5)
    ensure_same_length(a, r, names=["changes", "returns"])
    rho = float(np.corrcoef(a, r)[0, 1])
    return {"correlation": rho, "performance_chasing": rho > 0.3}


# =============================================================================
# SECTION 146. REPORT PACKS
# =============================================================================


def assemble_report_pack(title: str, reports: Sequence[ResearchReport], *, cover_note: str = "") -> ResearchReport:
    """Combine several reports into one document with a table of contents section."""
    require(bool(reports), "no reports to assemble")
    toc = "\n".join(f"{i + 1}. {r.title}" for i, r in enumerate(reports))
    sections = [ReportSection("Contents", toc)]
    if cover_note:
        sections.insert(0, ReportSection("Introduction", cover_note))
    for r in reports:
        sections.append(ReportSection(r.title, r.summary + (f" Rating: {r.rating}." if r.rating else "")))
        for s in r.sections:
            sections.append(ReportSection(f"{r.subject}: {s.title}", s.body, s.data))
    return ResearchReport(title=title, subject=", ".join(r.subject for r in reports),
                          generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), rating=None,
                          summary=f"Pack of {len(reports)} reports.", sections=sections)


# =============================================================================
# SECTION 147. PLATFORM USAGE ANALYTICS
# =============================================================================


def usage_analytics(events: Sequence[Mapping[str, Any]], now: Optional[_dt.datetime] = None) -> dict[str, Any]:
    """Active users, feature adoption and engagement from audit-like events (actor_id, action, timestamp)."""
    ts_now = now or _dt.datetime.now(_dt.timezone.utc)
    parsed = []
    for e in events:
        t = _dt.datetime.fromisoformat(str(e["timestamp"]))
        if t.tzinfo is None:
            t = t.replace(tzinfo=_dt.timezone.utc)
        parsed.append((t, e.get("actor_id"), str(e.get("action", ""))))
    def active(days: int) -> int:
        return len({a for t, a, _ in parsed if a and ts_now - t <= _dt.timedelta(days=days)})
    features = Counter(act.split(".")[0] for _, _, act in parsed)
    dau, mau = active(1), active(30)
    return {"dau": dau, "wau": active(7), "mau": mau, "stickiness": safe_divide(dau, mau, 0.0),
            "feature_usage": dict(features.most_common(15)), "events": len(parsed)}


# =============================================================================
# SECTION 148. COHORT AND RETENTION ANALYTICS
# =============================================================================


def kaplan_meier(durations: ArrayLike, observed: ArrayLike) -> dict[str, list[float]]:
    """Kaplan-Meier survival curve (observed=1 for churn events, 0 for censored)."""
    d = as_array(durations, "durations", min_length=2)
    o = as_array(observed, "observed")
    ensure_same_length(d, o, names=["durations", "observed"])
    times = np.unique(d[o == 1])
    surv = 1.0
    out_t, out_s = [0.0], [1.0]
    for t in times:
        at_risk = np.sum(d >= t)
        events = np.sum((d == t) & (o == 1))
        surv *= 1 - events / at_risk
        out_t.append(float(t))
        out_s.append(float(surv))
    median = next((t for t, s in zip(out_t, out_s) if s <= 0.5), None)
    return {"time": out_t, "survival": out_s, "median_survival": median}


def cohort_retention_table(signups: Mapping[str, str], activity: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Monthly cohort retention: rows = signup month, columns = months since signup."""
    signup_month = {u: str(parse_date(d))[:7] for u, d in signups.items()}
    rows = defaultdict(set)
    for user, date in activity:
        if user not in signup_month:
            continue
        start = parse_date(signup_month[user] + "-01")
        act = parse_date(date)
        offset = (act.year - start.year) * 12 + act.month - start.month
        if offset >= 0:
            rows[(signup_month[user], offset)].add(user)
    sizes = Counter(signup_month.values())
    data = defaultdict(dict)
    for (cohort, offset), users in rows.items():
        data[cohort][offset] = len(users) / sizes[cohort]
    return pd.DataFrame(data).T.sort_index().reindex(sorted(data)).sort_index(axis=1)


def net_revenue_retention(starting_mrr: float, expansion: float, contraction: float, churned: float) -> dict[str, float]:
    """NRR and GRR for a subscription cohort."""
    ensure_positive(starting_mrr, "starting_mrr")
    return {"net_revenue_retention": (starting_mrr + expansion - contraction - churned) / starting_mrr,
            "gross_revenue_retention": (starting_mrr - contraction - churned) / starting_mrr}


# =============================================================================
# SECTION 149. SYNTHETIC FINANCIAL STATEMENTS
# =============================================================================


SECTOR_PROFILES: dict[str, dict[str, float]] = {
    "Technology": {
        "growth": 0.12,
        "gross_margin": 0.60,
        "sga": 0.18,
        "rd": 0.14,
        "da": 0.04,
        "capex": 0.05,
        "dso": 55.0,
        "dio": 25.0,
        "dpo": 45.0,
        "leverage": 0.4,
        "payout": 0.15,
    },
    "Consumer Staples": {
        "growth": 0.04,
        "gross_margin": 0.38,
        "sga": 0.20,
        "rd": 0.01,
        "da": 0.03,
        "capex": 0.04,
        "dso": 30.0,
        "dio": 55.0,
        "dpo": 60.0,
        "leverage": 1.0,
        "payout": 0.6,
    },
    "Industrials": {
        "growth": 0.05,
        "gross_margin": 0.30,
        "sga": 0.13,
        "rd": 0.03,
        "da": 0.04,
        "capex": 0.05,
        "dso": 65.0,
        "dio": 80.0,
        "dpo": 55.0,
        "leverage": 0.9,
        "payout": 0.35,
    },
    "Energy": {
        "growth": 0.03,
        "gross_margin": 0.32,
        "sga": 0.05,
        "rd": 0.0,
        "da": 0.09,
        "capex": 0.12,
        "dso": 40.0,
        "dio": 20.0,
        "dpo": 50.0,
        "leverage": 0.5,
        "payout": 0.45,
    },
    "Health Care": {
        "growth": 0.07,
        "gross_margin": 0.65,
        "sga": 0.28,
        "rd": 0.15,
        "da": 0.04,
        "capex": 0.04,
        "dso": 60.0,
        "dio": 90.0,
        "dpo": 50.0,
        "leverage": 0.7,
        "payout": 0.40,
    },
}


def generate_company_financials(
    ticker: str,
    sector: str = "Technology",
    *,
    years: int = 5,
    base_revenue: float = 1_000.0,
    seed: Optional[int] = None,
    share_price: Optional[float] = None,
    shares: float = 100.0,
) -> CompanyFinancials:
    """Generate an internally consistent multi-year company for demos and tests.

    Balance sheets balance exactly (cash is the plug), and the cash flow
    statement reconciles to the change in cash each year.
    """
    require(sector in SECTOR_PROFILES, f"unknown sector '{sector}'", available=sorted(SECTOR_PROFILES))
    ensure_int(years, "years", minimum=2)
    prof = SECTOR_PROFILES[sector]
    rng = np.random.default_rng(seed if seed is not None else int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16))
    company = CompanyFinancials(ticker=ticker.upper(), name=f"{ticker.upper()} Holdings", sector=sector)
    revenue = base_revenue
    ppe = base_revenue * prof["capex"] / prof["da"] * 0.9 if prof["da"] else base_revenue * 0.5
    equity = base_revenue * 0.6
    debt = equity * prof["leverage"]
    goodwill = base_revenue * 0.1
    receivables = revenue * prof["dso"] / 365
    cogs = revenue * (1 - prof["gross_margin"])
    inventory = cogs * prof["dio"] / 365
    payables = cogs * prof["dpo"] / 365
    cash = equity + debt + payables - receivables - inventory - ppe - goodwill
    if cash < base_revenue * 0.05:
        equity += base_revenue * 0.05 - cash
        cash = base_revenue * 0.05
    price = share_price if share_price is not None else 0.0
    for y in range(years):
        growth = prof["growth"] + rng.normal(0, 0.03)
        margin_noise = rng.normal(0, 0.015)
        revenue = revenue * (1 + growth) if y > 0 else revenue
        gm = clamp(prof["gross_margin"] + margin_noise, 0.05, 0.95)
        cogs = revenue * (1 - gm)
        sga = revenue * prof["sga"]
        rd = revenue * prof["rd"]
        dep = ppe * (prof["da"] / max(prof["capex"], 1e-6)) * 0.12 if prof["capex"] else revenue * prof["da"]
        interest = debt * 0.05
        pretax = revenue - cogs - sga - rd - dep - interest
        tax = max(pretax, 0.0) * 0.23
        ni = pretax - tax
        new_rec = revenue * prof["dso"] / 365
        new_inv = cogs * prof["dio"] / 365
        new_pay = cogs * prof["dpo"] / 365
        delta_wc = (new_rec - receivables) + (new_inv - inventory) - (new_pay - payables)
        capex = revenue * prof["capex"]
        dividends = max(ni, 0.0) * prof["payout"]
        cfo = ni + dep - delta_wc
        cash = cash + cfo - capex - dividends
        receivables, inventory, payables = new_rec, new_inv, new_pay
        ppe = ppe + capex - dep
        equity = equity + ni - dividends
        if y > 0 and share_price is None:
            price = max(ni / shares, 0.1) * (14 + 10 * prof["growth"] / 0.1)
        elif y == 0 and share_price is None:
            price = max(ni / shares, 0.1) * 15
        period = f"{2020 + y}"
        company.add_period(FinancialPeriod(
            period=period,
            income=IncomeStatement(period=period, revenue=revenue, cost_of_revenue=cogs, selling_general_admin=sga,
                                   research_development=rd, depreciation_amortization=dep, interest_expense=interest,
                                   income_tax=tax, shares_basic=shares, shares_diluted=shares,
                                   dividends_per_share=dividends / shares),
            balance=BalanceSheet(period=period, cash=cash, receivables=receivables, inventory=inventory, ppe_net=ppe,
                                 goodwill=goodwill, accounts_payable=payables, long_term_debt=debt, common_equity=equity),
            cash_flow=CashFlowStatement(period=period, net_income=ni, depreciation_amortization=dep,
                                        change_in_working_capital=-delta_wc, capital_expenditure=capex,
                                        dividends_paid=dividends),
            share_price=price,
        ))
    return company


def generate_peer_universe(sector: str, count: int = 8, seed: int = 7) -> list[CompanyFinancials]:
    """A set of synthetic peers in one sector with varied size."""
    rng = np.random.default_rng(seed)
    return [generate_company_financials(f"{sector[:3].upper()}{i}", sector, base_revenue=float(rng.uniform(300, 5000)),
                                        seed=seed + i) for i in range(count)]


# =============================================================================
# SECTION 150. CUSTOM METRIC EXPRESSIONS
# =============================================================================


_TOKEN_SPEC = [
    ("NUMBER", r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"),
    ("NAME", r"[A-Za-z_][A-Za-z0-9_\.]*"),
    ("OP", r"\*\*|[+\-*/^(),<>]=?|=="),
    ("SKIP", r"\s+"),
]
_TOKEN_RE_EXPR = re.compile("|".join(f"(?P<{n}>{p})" for n, p in _TOKEN_SPEC))

EXPRESSION_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "round": round,
    "safe_div": lambda a, b: safe_divide(a, b, float("nan")),
    "avg": lambda *xs: float(np.mean(xs)),
    "clamp": clamp,
    "if_else": lambda cond, a, b: a if cond else b,
}


class ExpressionError(ValidationError):
    code = "expression_error"


def tokenize_expression(text: str) -> list[tuple[str, str]]:
    """Lexical analysis of a custom metric expression."""
    require(len(text) <= 500, "expression is too long (max 500 characters)")
    pos = 0
    out: list[tuple[str, str]] = []
    while pos < len(text):
        m = _TOKEN_RE_EXPR.match(text, pos)
        if not m:
            raise ExpressionError(f"unexpected character '{text[pos]}' at position {pos}")
        kind = m.lastgroup
        if kind != "SKIP":
            out.append((kind, m.group()))
        pos = m.end()
    return out


class _ExpressionParser:
    """Recursive-descent parser producing a small AST (no eval, so it is safe for user input).

    Grammar::

        comparison := sum (("<" | ">" | "<=" | ">=" | "==") sum)?
        sum        := product (("+" | "-") product)*
        product    := unary (("*" | "/") unary)*
        unary      := "-" unary | power
        power      := atom (("^" | "**") unary)?
        atom       := NUMBER | NAME | NAME "(" args ")" | "(" comparison ")"
    """

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> Optional[tuple[str, str]]:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, value: Optional[str] = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None or (value is not None and tok[1] != value):
            raise ExpressionError(f"expected '{value}'" if value else "unexpected end of expression")
        self.i += 1
        return tok

    def parse(self) -> tuple:
        node = self.comparison()
        if self.peek() is not None:
            raise ExpressionError(f"unexpected token '{self.peek()[1]}'")
        return node

    def comparison(self) -> tuple:
        left = self.sum()
        tok = self.peek()
        if tok and tok[1] in {"<", ">", "<=", ">=", "=="}:
            self.take()
            return ("cmp", tok[1], left, self.sum())
        return left

    def sum(self) -> tuple:
        node = self.product()
        while self.peek() and self.peek()[1] in {"+", "-"}:
            op = self.take()[1]
            node = ("bin", op, node, self.product())
        return node

    def product(self) -> tuple:
        node = self.unary()
        while self.peek() and self.peek()[1] in {"*", "/"}:
            op = self.take()[1]
            node = ("bin", op, node, self.unary())
        return node

    def unary(self) -> tuple:
        # Unary minus binds looser than exponentiation: -2^2 == -(2^2).
        if self.peek() and self.peek()[1] == "-":
            self.take()
            return ("neg", self.unary())
        return self.power()

    def power(self) -> tuple:
        node = self.atom()
        if self.peek() and self.peek()[1] in {"^", "**"}:
            self.take()
            node = ("bin", "^", node, self.unary())
        return node

    def atom(self) -> tuple:
        tok = self.peek()
        if tok is None:
            raise ExpressionError("unexpected end of expression")
        if tok[0] == "NUMBER":
            self.take()
            return ("num", float(tok[1]))
        if tok[0] == "NAME":
            self.take()
            if self.peek() and self.peek()[1] == "(":
                self.take("(")
                args = []
                if self.peek() and self.peek()[1] != ")":
                    args.append(self.comparison())
                    while self.peek() and self.peek()[1] == ",":
                        self.take(",")
                        args.append(self.comparison())
                self.take(")")
                if tok[1] not in EXPRESSION_FUNCTIONS:
                    raise ExpressionError(f"unknown function '{tok[1]}'")
                return ("call", tok[1], args)
            return ("var", tok[1])
        if tok[1] == "(":
            self.take("(")
            node = self.comparison()
            self.take(")")
            return node
        raise ExpressionError(f"unexpected token '{tok[1]}'")


def parse_expression(text: str) -> tuple:
    """Parse a custom metric expression into an AST."""
    return _ExpressionParser(tokenize_expression(text)).parse()


def expression_variables(ast: tuple) -> set[str]:
    """Variable names referenced by an expression AST."""
    kind = ast[0]
    if kind == "var":
        return {ast[1]}
    if kind == "num":
        return set()
    if kind == "neg":
        return expression_variables(ast[1])
    if kind in ("bin", "cmp"):
        return expression_variables(ast[2]) | expression_variables(ast[3])
    if kind == "call":
        out: set[str] = set()
        for a in ast[2]:
            out |= expression_variables(a)
        return out
    raise ExpressionError(f"unknown node '{kind}'")


def evaluate_expression(ast: tuple, variables: Mapping[str, float]) -> float:
    """Evaluate an AST against a variable mapping (dotted names supported)."""
    kind = ast[0]
    if kind == "num":
        return ast[1]
    if kind == "var":
        if ast[1] not in variables:
            raise ExpressionError(f"unknown variable '{ast[1]}'")
        return float(variables[ast[1]])
    if kind == "neg":
        return -evaluate_expression(ast[1], variables)
    if kind == "call":
        args = [evaluate_expression(a, variables) for a in ast[2]]
        try:
            return float(EXPRESSION_FUNCTIONS[ast[1]](*args))
        except (TypeError, ValueError) as exc:
            raise ExpressionError(f"error in {ast[1]}(): {exc}") from exc
    left = evaluate_expression(ast[2], variables)
    right = evaluate_expression(ast[3], variables)
    if kind == "cmp":
        return float({"<": left < right, ">": left > right, "<=": left <= right, ">=": left >= right,
                      "==": math.isclose(left, right)}[ast[1]])
    op = ast[1]
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "/":
        return safe_divide(left, right)
    if op == "^":
        if abs(right) > 100:
            raise ExpressionError("exponent too large")
        return left**right
    raise ExpressionError(f"unknown operator '{op}'")


def statement_variables(period: FinancialPeriod) -> dict[str, float]:
    """Flatten statements and ratios into ``income.revenue``, ``ratio.roe`` style variables."""
    out: dict[str, float] = {}
    for prefix, stmt in (("income", period.income), ("balance", period.balance), ("cash_flow", period.cash_flow)):
        for k, v in _statement_items(stmt).items():
            out[f"{prefix}.{k}"] = v
    for r in compute_ratios(period):
        out[f"ratio.{r.name}"] = r.value
    out["market.price"] = period.share_price
    out["market.market_cap"] = period.market_cap
    return out


def evaluate_custom_metric(expression: str, period: FinancialPeriod) -> dict[str, Any]:
    """Evaluate a user-defined metric (e.g. ``safe_div(cash_flow.free_cash_flow, income.revenue)``) on a period."""
    ast = parse_expression(expression)
    vars_ = statement_variables(period)
    used = expression_variables(ast)
    missing = sorted(used - set(vars_))
    if missing:
        raise ExpressionError("unknown variables in expression", details={"unknown": missing,
                                                                          "examples": sorted(vars_)[:15]})
    return {"expression": expression, "value": evaluate_expression(ast, vars_), "variables": sorted(used)}
