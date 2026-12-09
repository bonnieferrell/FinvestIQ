"""Operation registry: every engine capability exposed as a validated, permissioned operation.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .assistant import (
    CompanyProfile,
    FinancialQueryEngine,
    benford_analysis,
    company_research_report,
    compare_companies,
    comparison_narrative,
    define_term,
    detect_forward_looking,
    explain_dcf,
    explain_garch,
    explain_optimization,
    explain_performance,
    explain_test,
    explain_var,
    extract_metrics,
    extract_tables,
    guidance_extraction,
    iqr_anomalies,
    keyword_frequencies,
    lexicon_sentiment,
    market_research_report,
    named_entities,
    price_anomalies,
    readability,
    sentence_sentiments,
    statement_anomalies,
    summarize_earnings_report,
    zscore_anomalies,
)
from .backtesting import (
    TransactionCostModel,
    run_strategy_backtest,
    walk_forward,
)
from .corporate_finance import (
    ConvertibleNote,
    SafeNote,
    ShareClass,
    build_scorecard,
    croston_forecast,
    customer_lifetime_values,
    cvp_analysis,
    debt_consolidation_analysis,
    discrimination_metrics,
    duplicate_entries,
    estimate_price_elasticity,
    fit_retention_curve,
    information_value_strength,
    journal_entry_risk_scores,
    liquidation_waterfall,
    mrr_bridge,
    optimal_price_constant_elasticity,
    order_quantity_plan,
    population_stability_index,
    priced_round_with_conversions,
    project_subscription_revenue,
    refinance_analysis,
    required_growth_to_breakeven,
    revenue_cohort_matrix,
    safety_stock,
    score_applicants,
    startup_runway_model,
    threshold_avoidance,
    timing_anomalies,
    unbalanced_entries,
)
from .corporate_operations import (
    EquityGrant,
    aggregate_loss_summary,
    bank_reconciliation,
    covenant_compliance_forecast,
    credit_card_minimum_payment_trap,
    discretise_severity,
    earned_value_metrics,
    equity_compensation_value,
    factoring_cost,
    fee_drag_projection,
    lump_sum_vs_annuity,
    panjer_recursion,
    project_schedule_monte_carlo,
    reconciliation_statement,
    store_unit_economics,
)
from .credit_rates import (
    merton_distance_to_default,
    ml_forecast,
)
from .enterprise import (
    Permission,
)
from .foundations import (
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS_PER_YEAR,
    NotFoundError,
    ValidationError,
    amortization_schedule,
    annuity_payment,
    as_array,
    ensure_finite,
    ensure_int,
    evaluate_project,
    future_value,
    pv_perpetuity,
    require,
)
from .instruments import (
    portfolio_health_check,
)
from .market import (
    FuturesContract,
    VolatilityMonitor,
    analyze_commodity,
    analyze_crypto,
    analyze_equity,
    compute_indicators,
    cross_asset_volatility_dashboard,
    detect_trend,
    forward_rate_irp,
    fx_volatility_analysis,
    get_market_data_provider,
    market_regime,
    support_resistance_levels,
)
from .niche_analytics import (
    agent_commission_income,
    agent_float_requirements,
    compare_survival_groups,
    gig_trip_profitability,
    median_subscriber_lifetime,
    restricted_mean_lifetime,
    run_all_reference_checks,
    solar_system_appraisal,
    subscriber_survival_curve,
)
from .operations import (
    ClientProfile,
    build_advice_plan,
    evaluate_custom_metric,
)
from .personal_finance import (
    EducationGoal,
    EstateAsset,
    HouseholdPlan,
    HouseholdProfile,
    aging_report,
    budget_tracking,
    build_budget,
    categorise_transactions,
    claiming_breakeven_curves,
    detect_recurring_transactions,
    education_funding_plan,
    estate_liquidity_analysis,
    estate_tax,
    gifting_strategy_comparison,
    household_cash_flow_projection,
    household_monte_carlo,
    insurance_review,
    level_term_premium_estimate,
    multi_child_education_plan,
    needs_wants_savings_split,
    payables_schedule,
    project_estate,
    provision_matrix_ecl,
    retirement_age_sensitivity,
    social_security_claiming_factor,
    spending_summary,
)
from .portfolio import (
    InvestorView,
    OptimizationConstraints,
    Portfolio,
    black_litterman_optimize,
    brinson_attribution,
    capture_ratios,
    compare_construction_methods,
    construct_portfolio,
    efficient_frontier,
    estimate_inputs,
    jensens_alpha,
    performance_report,
    rebalance_orders,
)
from .quant_extensions import (
    ProposedTrade,
    ScreenCriterion,
    analyze_option_strategy,
    market_overview,
    market_screen_universe,
    portfolio_dashboard,
    run_preset_screen,
    run_screen,
    strategy_legs,
    what_if_analysis,
)
from .research_extensions import (
    ForecastPolicy,
    analyze_earnings_call,
    data_quality_report,
    forecast_summary,
    forecast_three_statements,
    statement_quality_checks,
)
from .risk import (
    StressScenario,
    backtest_var_model,
    build_risk_report,
    drawdown_episodes,
    drawdown_statistics,
    risk_dashboard_payload,
    stress_test_suite,
    var_comparison,
)
from .simulation import (
    Scenario,
    adf_test,
    auto_arima,
    fit_arima,
    fit_garch,
    kpss_test,
    monte_carlo_portfolio,
    ols,
    retirement_simulation,
    run_scenarios,
    simulate_gbm,
    summarize_simulation,
)
from .specialised import (
    market_commentary,
)
from .statements import (
    CompanyFinancials,
    analyze_cash_flows,
    common_size_table,
    compute_ratios,
    dupont_attribution,
    dupont_five_step,
    dupont_three_step,
    earnings_quality,
    horizontal_analysis,
    ratios_by_category,
    roe_driver_diagnosis,
)
from .statistics import (
    arch_lm_test,
    average_correlation,
    best_fit_distribution,
    close_to_close_volatility,
    correlation_clusters,
    describe,
    ewma_volatility,
    garman_klass_volatility,
    jarque_bera_test,
    ljung_box_test,
    log_returns,
    mann_whitney_test,
    paired_t_test,
    parkinson_volatility,
    principal_components,
    sample_covariance,
    shapiro_wilk_test,
    sharpe_ratio_test,
    simple_returns,
    t_test_mean,
    t_test_two_sample,
    variance_ratio_test,
    volatility_cone,
    volatility_regime,
    yang_zhang_volatility,
)
from .tax_inclusive_finance import (
    TaxSchedule,
    activity_based_costing,
    customer_profitability_whale_curve,
    financial_independence_number,
    gross_up_for_net,
    ijara_rentals,
    income_tax_calculation,
    murabaha_schedule,
    personal_balance_sheet,
    portfolio_at_risk,
    rosca_schedule,
    sukuk_ijara_pricing,
)
from .valuation import (
    DCFAssumptions,
    PeerMetrics,
    analyze_bond,
    binomial_tree_price,
    black_scholes_greeks,
    capm_cost_of_equity,
    comparable_valuation,
    dcf_sensitivity_grid,
    dcf_valuation,
    gordon_growth_value,
    h_model_value,
    implied_volatility,
    two_stage_ddm,
    wacc,
)
from .wealth_alternatives import (
    FinancialGoal,
    LBOAssumptions,
    goal_success_probability,
    lbo_model,
    mortgage_affordability,
    required_monthly_saving,
)

# =============================================================================
# SECTION 223. OPERATION REGISTRY
# =============================================================================


@dataclass
class OperationSpec:
    """Metadata of an engine operation exposed through the generic analytics API."""

    name: str
    category: str
    permission: Permission
    description: str
    handler: Callable[[Mapping[str, Any]], Any]
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    cacheable: bool = True
    heavy: bool = False
    feature: Optional[str] = None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "category": self.category, "permission": self.permission.value,
                "description": self.description, "required": list(self.required), "optional": list(self.optional),
                "heavy": self.heavy, "feature": self.feature}


OPERATIONS: dict[str, OperationSpec] = {}
OPERATION_CATEGORIES = frozenset({"financial", "valuation", "quant", "portfolio", "risk", "market", "ai", "planning",
                                  "corporate", "system"})


def operation(name: str, category: str, *, permission: Permission = Permission.RUN_ANALYTICS, description: str = "",
              required: Sequence[str] = (), optional: Sequence[str] = (), cacheable: bool = True, heavy: bool = False,
              feature: Optional[str] = None) -> Callable:
    """Register a payload-driven operation (handler receives a validated dict)."""
    def decorator(func: Callable[[Mapping[str, Any]], Any]) -> Callable[[Mapping[str, Any]], Any]:
        require(name not in OPERATIONS, f"operation '{name}' registered twice")
        require(category in OPERATION_CATEGORIES, f"unknown operation category '{category}'")
        OPERATIONS[name] = OperationSpec(name, category, permission, description or (func.__doc__ or "").strip().split("\n")[0],
                                         func, tuple(required), tuple(optional), cacheable, heavy, feature)
        return func
    return decorator


def validate_payload(spec: OperationSpec, payload: Mapping[str, Any]) -> None:
    """Check required keys and reject unknown ones (prevents silent typos)."""
    require(isinstance(payload, Mapping), "payload must be an object")
    missing = [k for k in spec.required if k not in payload]
    require(not missing, f"missing required parameters for '{spec.name}'", missing=missing)
    allowed = set(spec.required) | set(spec.optional)
    unknown = sorted(set(payload) - allowed)
    require(not unknown, f"unknown parameters for '{spec.name}'", unknown=unknown, allowed=sorted(allowed))


def list_operations(category: Optional[str] = None) -> list[dict[str, Any]]:
    """Catalogue of registered operations for API discovery and the UI."""
    return [s.describe() for s in sorted(OPERATIONS.values(), key=lambda s: (s.category, s.name))
            if category is None or s.category == category]


# ---------------------------------------------------------------------------
# Payload helpers
# ---------------------------------------------------------------------------


def _p_float(payload: Mapping[str, Any], key: str, default: Optional[float] = None) -> float:
    if key not in payload or payload[key] is None:
        require(default is not None, f"'{key}' is required")
        return float(default)  # type: ignore[arg-type]
    return ensure_finite(payload[key], key)


def _p_int(payload: Mapping[str, Any], key: str, default: int, minimum: int = 0, maximum: Optional[int] = None) -> int:
    value = ensure_int(payload.get(key, default), key, minimum=minimum)
    if maximum is not None:
        require(value <= maximum, f"'{key}' must be at most {maximum}")
    return value


def _p_returns_frame(payload: Mapping[str, Any], key: str = "returns") -> pd.DataFrame:
    """Accept {"returns": {"AAPL": [...], ...}} or {"symbols": [...]} (market data lookup)."""
    if key in payload and payload[key] is not None:
        frame = pd.DataFrame({k: as_array(v, k) for k, v in dict(payload[key]).items()})
        require(len(frame) >= 3, "return series are too short")
        return frame
    symbols = payload.get("symbols")
    require(bool(symbols), f"provide '{key}' or 'symbols'")
    closes = get_market_data_provider().get_closes([str(s) for s in symbols][:50])
    return closes.pct_change().dropna()


def _p_series(payload: Mapping[str, Any], key: str = "values", symbol_key: str = "symbol", field_name: str = "close") -> np.ndarray:
    if key in payload and payload[key] is not None:
        return as_array(payload[key], key)
    sym = payload.get(symbol_key)
    require(bool(sym), f"provide '{key}' or '{symbol_key}'")
    return get_market_data_provider().get_history(str(sym))[field_name].to_numpy(float)


def _p_company(payload: Mapping[str, Any]) -> CompanyFinancials:
    data = payload.get("company")
    require(isinstance(data, Mapping), "'company' must be an object with ticker and periods")
    company = CompanyFinancials.from_dict(data)
    require(len(company.periods) >= 1, "company needs at least one period")
    return company


def _p_portfolio(payload: Mapping[str, Any]) -> Portfolio:
    data = payload.get("portfolio")
    require(isinstance(data, Mapping), "'portfolio' must be an object with holdings")
    port = Portfolio.from_dict(data)
    require(bool(port.holdings), "portfolio has no holdings")
    return port


# ---------------------------------------------------------------------------
# Financial intelligence operations
# ---------------------------------------------------------------------------


@operation("financial.ratios", "financial", required=("company",), optional=("benchmarks",),
           description="Liquidity, solvency, efficiency, profitability and market ratios for the latest period")
def _op_ratios(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    ratios = compute_ratios(c.latest, c.previous, p.get("benchmarks"))
    return {"ticker": c.ticker, "period": c.latest.period, "ratios": [r.to_dict() for r in ratios],
            "by_category": ratios_by_category(ratios)}


@operation("financial.horizontal", "financial", required=("company",), optional=("statement",),
           description="Period-over-period change of every line item")
def _op_horizontal(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    require(c.previous is not None, "horizontal analysis needs two periods")
    stmt = p.get("statement", "income")
    pick = lambda per: {"income": per.income, "balance": per.balance, "cash_flow": per.cash_flow}[stmt]  # noqa: E731
    return horizontal_analysis(pick(c.previous), pick(c.latest))


@operation("financial.vertical", "financial", required=("company",), optional=("statement",),
           description="Common-size analysis of a statement")
def _op_vertical(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    return common_size_table(c, p.get("statement", "income"))


@operation("financial.dupont", "financial", required=("company",), description="Three- and five-step DuPont analysis")
def _op_dupont(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    prev_bal = c.previous.balance if c.previous else None
    five = dupont_five_step(c.latest.income, c.latest.balance, prev_bal)
    out = {"three_step": dupont_three_step(c.latest.income, c.latest.balance, prev_bal), "five_step": five,
           "diagnosis": roe_driver_diagnosis(five)}
    if c.previous is not None and len(c.periods) >= 3:
        before = dupont_five_step(c.previous.income, c.previous.balance, c.periods[-3].balance)
        out["attribution"] = dupont_attribution(before, five)
    return out


@operation("financial.cash_flow", "financial", required=("company",), description="Free cash flow and cash flow pattern analysis")
def _op_cash_flow(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    return analyze_cash_flows(c.latest, c.previous)


@operation("financial.earnings_quality", "financial", required=("company",),
           description="Sloan accruals, Beneish M-score, Piotroski F-score and Altman Z-score")
def _op_quality(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    return earnings_quality(c.latest, c.previous)


@operation("financial.statement_anomalies", "financial", required=("company",), description="Red flags across periods")
def _op_statement_anomalies(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    return {"flags": statement_anomalies(c), "data_quality": data_quality_report(statement_quality_checks(c))}


@operation("financial.custom_metric", "financial", required=("company", "expression"),
           description="Evaluate a user-defined metric expression on the latest period")
def _op_custom_metric(p: Mapping[str, Any]) -> Any:
    return evaluate_custom_metric(str(p["expression"]), _p_company(p).latest)


@operation("financial.forecast", "financial", required=("company", "revenue_growth"), optional=("payout_ratio", "tax_rate"),
           description="Three-statement forecast with cash as the balancing item")
def _op_forecast(p: Mapping[str, Any]) -> Any:
    c = _p_company(p)
    growth = [float(g) for g in p["revenue_growth"]]
    require(1 <= len(growth) <= 15, "provide 1-15 growth rates")
    fc = forecast_three_statements(c, ForecastPolicy(growth, payout_ratio=p.get("payout_ratio"), tax_rate=p.get("tax_rate")))
    return forecast_summary(c, fc)


# ---------------------------------------------------------------------------
# Valuation operations
# ---------------------------------------------------------------------------


@operation("valuation.dcf", "valuation",
           required=("base_revenue", "revenue_growth", "ebit_margin", "tax_rate", "wacc"),
           optional=("da_pct_revenue", "capex_pct_revenue", "nwc_pct_revenue", "terminal_growth", "terminal_method",
                     "exit_multiple", "mid_year", "net_debt", "shares_outstanding", "sensitivity"),
           description="Driver-based FCFF discounted cash flow valuation")
def _op_dcf(p: Mapping[str, Any]) -> Any:
    a = DCFAssumptions(
        base_revenue=_p_float(p, "base_revenue"), revenue_growth=[float(x) for x in p["revenue_growth"]],
        ebit_margin=[float(x) for x in (p["ebit_margin"] if isinstance(p["ebit_margin"], (list, tuple)) else [p["ebit_margin"]])],
        tax_rate=_p_float(p, "tax_rate"), da_pct_revenue=_p_float(p, "da_pct_revenue", 0.03),
        capex_pct_revenue=_p_float(p, "capex_pct_revenue", 0.04), nwc_pct_revenue=_p_float(p, "nwc_pct_revenue", 0.10),
        wacc=_p_float(p, "wacc"), terminal_growth=_p_float(p, "terminal_growth", 0.025),
        terminal_method=str(p.get("terminal_method", "gordon")), exit_multiple=_p_float(p, "exit_multiple", 10.0),
        mid_year=bool(p.get("mid_year", True)), net_debt=_p_float(p, "net_debt", 0.0),
        shares_outstanding=_p_float(p, "shares_outstanding", 1.0))
    result = dcf_valuation(a)
    out: dict[str, Any] = {"result": result, "explanation": explain_dcf(result)}
    if p.get("sensitivity"):
        w, g = a.wacc, a.terminal_growth
        out["sensitivity"] = dcf_sensitivity_grid(a, [w - 0.02, w - 0.01, w, w + 0.01, w + 0.02],
                                                  [g - 0.01, g - 0.005, g, g + 0.005, g + 0.01])
    return out


@operation("valuation.ddm", "valuation", required=("dividend", "required_return"),
           optional=("growth", "high_growth", "high_growth_years", "stable_growth", "model"),
           description="Gordon, two-stage or H-model dividend discount valuation")
def _op_ddm(p: Mapping[str, Any]) -> Any:
    model = p.get("model", "gordon")
    d0, r = _p_float(p, "dividend"), _p_float(p, "required_return")
    if model == "gordon":
        return {"model": model, "value": gordon_growth_value(d0, r, _p_float(p, "growth", 0.03))}
    if model == "two_stage":
        return {"model": model, **two_stage_ddm(d0, r, _p_float(p, "high_growth", 0.1), _p_int(p, "high_growth_years", 5, 1, 50),
                                                _p_float(p, "stable_growth", 0.03))}
    if model == "h_model":
        return {"model": model, "value": h_model_value(d0, r, _p_float(p, "high_growth", 0.1), _p_float(p, "stable_growth", 0.03),
                                                       _p_float(p, "high_growth_years", 10) / 2)}
    raise ValidationError(f"unknown DDM model '{model}'")


@operation("valuation.comparables", "valuation", required=("target", "peers", "net_debt", "shares_outstanding"),
           optional=("statistic",), description="Peer multiple valuation with football field")
def _op_comps(p: Mapping[str, Any]) -> Any:
    target = PeerMetrics(**p["target"])
    peers = [PeerMetrics(**x) for x in p["peers"]]
    return comparable_valuation(target, peers, net_debt=_p_float(p, "net_debt"),
                                shares_outstanding=_p_float(p, "shares_outstanding"), statistic=p.get("statistic", "median"))


@operation("valuation.wacc", "valuation", required=("equity_value", "debt_value", "risk_free", "beta", "market_risk_premium",
                                                     "cost_of_debt", "tax_rate"),
           description="CAPM cost of equity and weighted average cost of capital")
def _op_wacc(p: Mapping[str, Any]) -> Any:
    ke = capm_cost_of_equity(_p_float(p, "risk_free"), _p_float(p, "beta"), _p_float(p, "market_risk_premium"))
    return wacc(_p_float(p, "equity_value"), _p_float(p, "debt_value"), ke, _p_float(p, "cost_of_debt"), _p_float(p, "tax_rate"))


@operation("valuation.capital_budgeting", "valuation", required=("cash_flows", "discount_rate"),
           description="NPV, IRR, MIRR, payback and profitability index")
def _op_capbudget(p: Mapping[str, Any]) -> Any:
    return evaluate_project(p["cash_flows"], _p_float(p, "discount_rate"))


@operation("valuation.lbo", "valuation", required=("entry_ebitda", "entry_multiple", "exit_multiple", "holding_years", "ebitda_growth"),
           optional=("senior_debt_multiple", "subordinated_debt_multiple", "senior_rate", "subordinated_rate", "tax_rate"),
           description="Leveraged buyout returns and value creation bridge")
def _op_lbo(p: Mapping[str, Any]) -> Any:
    return lbo_model(LBOAssumptions(**{k: p[k] for k in p}))


@operation("valuation.bond", "valuation", required=("face", "coupon_rate", "years"), optional=("price", "ytm", "frequency"),
           description="Bond price or yield with duration, convexity and DV01")
def _op_bond(p: Mapping[str, Any]) -> Any:
    return analyze_bond(_p_float(p, "face"), _p_float(p, "coupon_rate"), _p_float(p, "years"),
                        price=p.get("price"), ytm=p.get("ytm"), frequency=_p_int(p, "frequency", 2, 1, 12))


@operation("valuation.option", "valuation", required=("spot", "strike", "t", "rate", "vol"),
           optional=("option_type", "dividend", "american", "steps"), description="Option price and Greeks")
def _op_option(p: Mapping[str, Any]) -> Any:
    kind = p.get("option_type", "call")
    greeks = black_scholes_greeks(_p_float(p, "spot"), _p_float(p, "strike"), _p_float(p, "t"), _p_float(p, "rate"),
                                  _p_float(p, "vol"), kind, _p_float(p, "dividend", 0.0))
    out: dict[str, Any] = {"black_scholes": greeks}
    if p.get("american"):
        out["american_binomial"] = binomial_tree_price(_p_float(p, "spot"), _p_float(p, "strike"), _p_float(p, "t"),
                                                       _p_float(p, "rate"), _p_float(p, "vol"), _p_int(p, "steps", 300, 10, 5000),
                                                       kind, american=True, dividend=_p_float(p, "dividend", 0.0))
    return out


@operation("valuation.implied_volatility", "valuation", required=("price", "spot", "strike", "t", "rate"),
           optional=("option_type", "dividend"), description="Implied volatility from an option price")
def _op_iv(p: Mapping[str, Any]) -> Any:
    return {"implied_volatility": implied_volatility(_p_float(p, "price"), _p_float(p, "spot"), _p_float(p, "strike"),
                                                     _p_float(p, "t"), _p_float(p, "rate"), p.get("option_type", "call"),
                                                     _p_float(p, "dividend", 0.0))}


@operation("valuation.option_strategy", "valuation", required=("strategy", "spot", "expiry", "vol"), optional=("rate", "width"),
           description="Payoff, Greeks and probability of profit of an option strategy")
def _op_option_strategy(p: Mapping[str, Any]) -> Any:
    legs = strategy_legs(str(p["strategy"]), _p_float(p, "spot"), _p_float(p, "expiry"), _p_float(p, "vol"), _p_float(p, "width", 0.05))
    return analyze_option_strategy(legs, _p_float(p, "spot"), _p_float(p, "rate", 0.04))


# ---------------------------------------------------------------------------
# Quantitative research operations
# ---------------------------------------------------------------------------


@operation("quant.describe", "quant", optional=("values", "symbol"), description="Descriptive statistics of returns")
def _op_describe(p: Mapping[str, Any]) -> Any:
    x = p.get("values")
    r = as_array(x, "values") if x is not None else simple_returns(_p_series(p))
    return {"statistics": describe(r), "normality": jarque_bera_test(r), "autocorrelation": ljung_box_test(r),
            "arch_effects": arch_lm_test(r)}


@operation("quant.distribution_fit", "quant", optional=("values", "symbol", "candidates"),
           description="Fit candidate distributions to returns ranked by AIC")
def _op_distfit(p: Mapping[str, Any]) -> Any:
    x = p.get("values")
    r = as_array(x, "values") if x is not None else simple_returns(_p_series(p))
    return best_fit_distribution(r, p.get("candidates"))


@operation("quant.monte_carlo", "quant", required=("s0", "mu", "sigma", "horizon_years"),
           optional=("steps", "paths", "seed", "antithetic"), heavy=True, description="Geometric Brownian motion simulation")
def _op_mc(p: Mapping[str, Any]) -> Any:
    paths = _p_int(p, "paths", 10_000, 100, 200_000)
    steps = _p_int(p, "steps", 252, 1, 2_000)
    sims = simulate_gbm(_p_float(p, "s0"), _p_float(p, "mu"), _p_float(p, "sigma"), _p_float(p, "horizon_years"), steps,
                        paths, seed=p.get("seed"), antithetic=bool(p.get("antithetic", True)))
    stride = max(1, steps // 60)
    return {"summary": summarize_simulation(sims, _p_float(p, "horizon_years")),
            "fan_chart": {f"p{q}": np.percentile(sims, q, axis=0)[::stride].tolist() for q in (5, 25, 50, 75, 95)},
            "sample_paths": sims[:20, ::stride].tolist()}


@operation("quant.portfolio_monte_carlo", "quant", required=("weights", "expected_returns", "cov"),
           optional=("initial_value", "horizon_years", "paths", "seed"), heavy=True,
           description="Correlated multi-asset portfolio simulation")
def _op_pmc(p: Mapping[str, Any]) -> Any:
    return monte_carlo_portfolio(p["weights"], p["expected_returns"], np.asarray(p["cov"], dtype=float),
                                 initial_value=_p_float(p, "initial_value", 1_000_000.0),
                                 horizon_years=_p_float(p, "horizon_years", 1.0), paths=_p_int(p, "paths", 5_000, 100, 50_000),
                                 seed=p.get("seed"))


@operation("quant.regression", "quant", required=("y", "x"), optional=("names", "cov_type"), description="OLS regression")
def _op_regression(p: Mapping[str, Any]) -> Any:
    x = np.asarray(p["x"], dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    res = ols(p["y"], x, names=p.get("names"), cov_type=p.get("cov_type", "HC1"), keep_residuals=False)
    return res


@operation("quant.capm", "quant", required=("symbol",), optional=("benchmark",), description="CAPM beta and alpha versus a benchmark")
def _op_capm(p: Mapping[str, Any]) -> Any:
    closes = get_market_data_provider().get_closes([p["symbol"], p.get("benchmark", "SPY")])
    rets = closes.pct_change().dropna().to_numpy()
    return jensens_alpha(rets[:, 0], rets[:, 1])


@operation("quant.arima", "quant", optional=("values", "symbol", "order", "steps", "auto"), heavy=True,
           description="ARIMA fit and forecast of prices or returns")
def _op_arima(p: Mapping[str, Any]) -> Any:
    x = _p_series(p)
    steps = _p_int(p, "steps", 10, 1, 120)
    if p.get("auto"):
        return auto_arima(x[-500:], steps=steps)
    order = tuple(int(v) for v in p.get("order", (1, 1, 1)))
    require(len(order) == 3, "order must have three integers")
    return fit_arima(x[-1000:], order, steps=steps)  # type: ignore[arg-type]


@operation("quant.garch", "quant", optional=("values", "symbol", "model", "distribution", "horizon"), heavy=True,
           description="GARCH-family volatility model and forecast")
def _op_garch(p: Mapping[str, Any]) -> Any:
    x = p.get("values")
    r = as_array(x, "values") if x is not None else log_returns(_p_series(p))
    res = fit_garch(r, model=p.get("model", "garch"), distribution=p.get("distribution", "normal"),
                    forecast_horizon=_p_int(p, "horizon", 10, 1, 250))
    return {"result": res, "explanation": explain_garch(res)}


@operation("quant.volatility", "quant", required=("symbol",), description="Volatility estimators, cone and regime")
def _op_vol(p: Mapping[str, Any]) -> Any:
    h = get_market_data_provider().get_history(str(p["symbol"]))
    o, hi, lo, c = (h[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    r = log_returns(c)
    return {"close_to_close": close_to_close_volatility(c), "parkinson": parkinson_volatility(hi, lo),
            "garman_klass": garman_klass_volatility(o, hi, lo, c), "yang_zhang": yang_zhang_volatility(o, hi, lo, c),
            "ewma_current": float(ewma_volatility(r)[-1]), "cone": volatility_cone(r), "regime": volatility_regime(r)}


@operation("quant.correlation", "quant", optional=("returns", "symbols", "method"), description="Correlation matrix and clusters")
def _op_corr(p: Mapping[str, Any]) -> Any:
    frame = _p_returns_frame(p)
    method = p.get("method", "pearson")
    corr = frame.corr(method=method)
    return {"matrix": corr, "average_correlation": average_correlation(corr.to_numpy()),
            "clusters": correlation_clusters(corr.to_numpy(), list(corr.columns)),
            "pca": principal_components(frame.to_numpy(), min(5, frame.shape[1]))}


@operation("quant.hypothesis_test", "quant", required=("test", "a"), optional=("b", "mu0", "alpha"),
           description="Statistical hypothesis tests on return samples")
def _op_test(p: Mapping[str, Any]) -> Any:
    test = p["test"]
    alpha = _p_float(p, "alpha", 0.05)
    tests = {
        "t_test": lambda: t_test_mean(p["a"], _p_float(p, "mu0", 0.0), alpha),
        "two_sample": lambda: t_test_two_sample(p["a"], p["b"], alpha),
        "paired": lambda: paired_t_test(p["a"], p["b"], alpha),
        "mann_whitney": lambda: mann_whitney_test(p["a"], p["b"], alpha),
        "jarque_bera": lambda: jarque_bera_test(p["a"], alpha),
        "shapiro": lambda: shapiro_wilk_test(p["a"], alpha),
        "ljung_box": lambda: ljung_box_test(p["a"], alpha=alpha),
        "adf": lambda: adf_test(p["a"], alpha=alpha),
        "kpss": lambda: kpss_test(p["a"], alpha=alpha),
        "sharpe": lambda: sharpe_ratio_test(p["a"], alpha=alpha),
        "variance_ratio": lambda: variance_ratio_test(p["a"], alpha=alpha),
    }
    require(test in tests, f"unknown test '{test}'", available=sorted(tests))
    res = tests[test]()
    return {"result": res, "explanation": explain_test(res)}


@operation("quant.scenario", "quant", required=("model", "base_inputs", "scenarios"),
           description="Scenario analysis of a built-in valuation model")
def _op_scenario(p: Mapping[str, Any]) -> Any:
    models = {"gordon": gordon_growth_value, "pv_perpetuity": pv_perpetuity, "future_value": future_value,
              "annuity_payment": annuity_payment}
    require(p["model"] in models, "unknown model", available=sorted(models))
    model = models[p["model"]]
    params = inspect.signature(model).parameters
    accepted = set(params)
    needed = {n for n, prm in params.items() if prm.default is inspect.Parameter.empty and prm.kind is prm.POSITIONAL_OR_KEYWORD}
    base = dict(p["base_inputs"])
    require(not set(base) - accepted, f"unknown inputs for model '{p['model']}'", unknown=sorted(set(base) - accepted),
            accepted=sorted(accepted))
    require(needed <= set(base), f"missing inputs for model '{p['model']}'", missing=sorted(needed - set(base)))
    scs = []
    for s in p["scenarios"]:
        overrides = dict(s.get("overrides", {}))
        require(not set(overrides) - accepted, f"scenario '{s.get('name')}' overrides unknown inputs",
                unknown=sorted(set(overrides) - accepted))
        scs.append(Scenario(s["name"], overrides, s.get("probability")))
    return run_scenarios(model, base, scs)


@operation("quant.backtest", "quant", required=("strategy",), optional=("symbols", "parameters", "benchmark", "cost_bps"),
           heavy=True, description="Backtest a registered strategy on market data")
def _op_backtest(p: Mapping[str, Any]) -> Any:
    symbols = p.get("symbols") or ["SPY"]
    prices = get_market_data_provider().get_closes(symbols)
    bench = get_market_data_provider().get_history(p.get("benchmark", "SPY"))["close"] if p.get("benchmark", "SPY") else None
    cost = TransactionCostModel(commission_bps=_p_float(p, "cost_bps", 1.0))
    out = run_strategy_backtest(str(p["strategy"]), prices, parameters=p.get("parameters"), cost_model=cost, benchmark=bench)
    res = out["result"]
    stride = max(1, len(res.equity_curve) // 300)
    return {"strategy": out["strategy"], "metrics": res.metrics, "total_costs": res.total_costs, "turnover": res.turnover,
            "equity_curve": {"dates": res.dates[::stride], "values": res.equity_curve[::stride]},
            "benchmark_metrics": out.get("benchmark_metrics"), "trades": len(res.trades)}


@operation("quant.walk_forward", "quant", required=("strategy", "space"), optional=("symbols", "train_size", "test_size"),
           heavy=True, cacheable=True, description="Walk-forward optimisation of a strategy")
def _op_wf(p: Mapping[str, Any]) -> Any:
    prices = get_market_data_provider().get_closes(p.get("symbols") or ["SPY"])
    res = walk_forward(str(p["strategy"]), prices, p["space"], train_size=_p_int(p, "train_size", 252, 60),
                       test_size=_p_int(p, "test_size", 63, 20))
    res.pop("out_of_sample_returns", None)
    return res


# ---------------------------------------------------------------------------
# Portfolio operations
# ---------------------------------------------------------------------------


@operation("portfolio.optimize", "portfolio", permission=Permission.OPTIMIZE_PORTFOLIOS,
           optional=("returns", "symbols", "method", "max_weight", "risk_free", "cov_method", "risk_aversion"),
           description="Construct an optimal portfolio (max Sharpe, min variance, risk parity, HRP, ...)")
def _op_optimize(p: Mapping[str, Any]) -> Any:
    frame = _p_returns_frame(p)
    mu, cov = estimate_inputs(frame, cov_method=p.get("cov_method", "ledoit_wolf"))
    method = p.get("method", "maximum_sharpe")
    kwargs: dict[str, Any] = {}
    if method in {"maximum_sharpe", "minimum_variance", "mean_variance", "maximum_diversification"}:
        kwargs["constraints"] = OptimizationConstraints(max_weight=_p_float(p, "max_weight", 1.0))
    if method == "mean_variance":
        kwargs["risk_aversion"] = _p_float(p, "risk_aversion", 3.0)
    res = construct_portfolio(method, mu, cov, names=list(frame.columns), risk_free=_p_float(p, "risk_free", DEFAULT_RISK_FREE_RATE), **kwargs)
    return {"result": res, "explanation": explain_optimization(res)}


@operation("portfolio.frontier", "portfolio", permission=Permission.OPTIMIZE_PORTFOLIOS,
           optional=("returns", "symbols", "points", "max_weight", "risk_free"), heavy=True,
           description="Efficient frontier with capital market line")
def _op_frontier(p: Mapping[str, Any]) -> Any:
    frame = _p_returns_frame(p)
    mu, cov = estimate_inputs(frame, cov_method="ledoit_wolf")
    return efficient_frontier(mu, cov, names=list(frame.columns), n_points=_p_int(p, "points", 30, 5, 100),
                              constraints=OptimizationConstraints(max_weight=_p_float(p, "max_weight", 1.0)),
                              risk_free=_p_float(p, "risk_free", DEFAULT_RISK_FREE_RATE))


@operation("portfolio.compare_methods", "portfolio", permission=Permission.OPTIMIZE_PORTFOLIOS, optional=("returns", "symbols"),
           description="Compare portfolio construction methods side by side")
def _op_compare_methods(p: Mapping[str, Any]) -> Any:
    frame = _p_returns_frame(p)
    mu, cov = estimate_inputs(frame, cov_method="ledoit_wolf")
    return compare_construction_methods(mu, cov, names=list(frame.columns))


@operation("portfolio.black_litterman", "portfolio", permission=Permission.OPTIMIZE_PORTFOLIOS,
           required=("market_weights", "views"), optional=("returns", "symbols", "risk_aversion", "tau"),
           description="Black-Litterman posterior returns and weights")
def _op_bl(p: Mapping[str, Any]) -> Any:
    frame = _p_returns_frame(p)
    cov = sample_covariance(frame.to_numpy()) * TRADING_DAYS_PER_YEAR
    names = list(frame.columns)
    views = [InvestorView(v["assets"], float(v["expected_return"]), float(v.get("confidence", 0.5)), v.get("label", ""))
             for v in p["views"]]
    w = [float(p["market_weights"][n]) for n in names]
    return black_litterman_optimize(cov, w, views, names=names, risk_aversion=_p_float(p, "risk_aversion", 2.5),
                                    tau=_p_float(p, "tau", 0.05))


@operation("portfolio.performance", "portfolio", optional=("returns", "symbol", "benchmark", "risk_free"),
           description="Risk-adjusted performance report versus a benchmark")
def _op_perf(p: Mapping[str, Any]) -> Any:
    prov = get_market_data_provider()
    r = as_array(p["returns"], "returns") if p.get("returns") is not None else simple_returns(_p_series(p))
    b = simple_returns(prov.get_history(p.get("benchmark", "SPY"))["close"].to_numpy(float))
    n = min(len(r), len(b))
    rep = performance_report(r[-n:], benchmark_returns=b[-n:], risk_free=_p_float(p, "risk_free", 0.0))
    return {"report": rep, "explanation": explain_performance(rep), "capture": capture_ratios(r[-n:], b[-n:])}


@operation("portfolio.attribution", "portfolio", required=("portfolio_weights", "benchmark_weights", "portfolio_returns",
                                                           "benchmark_returns"), optional=("method",),
           description="Brinson performance attribution")
def _op_attr(p: Mapping[str, Any]) -> Any:
    return brinson_attribution(p["portfolio_weights"], p["benchmark_weights"], p["portfolio_returns"], p["benchmark_returns"],
                               method=p.get("method", "brinson_fachler"))


@operation("portfolio.rebalance", "portfolio", permission=Permission.EDIT_PORTFOLIOS, required=("portfolio", "targets"),
           optional=("threshold",), cacheable=False, description="Orders to move a portfolio to target weights")
def _op_rebalance(p: Mapping[str, Any]) -> Any:
    port = _p_portfolio(p)
    return rebalance_orders(port, p["targets"], threshold=_p_float(p, "threshold", 0.0))


@operation("portfolio.dashboard", "portfolio", permission=Permission.VIEW_PORTFOLIOS, required=("portfolio",),
           optional=("benchmark",), heavy=True, description="Portfolio dashboard payload")
def _op_pdash(p: Mapping[str, Any]) -> Any:
    return portfolio_dashboard(_p_portfolio(p), benchmark=p.get("benchmark", "SPY"))


@operation("portfolio.health_check", "portfolio", permission=Permission.VIEW_PORTFOLIOS, required=("portfolio",),
           optional=("risk_profile",), description="Portfolio health score and tips")
def _op_health(p: Mapping[str, Any]) -> Any:
    port = _p_portfolio(p)
    rets = get_market_data_provider().get_closes(port.symbols).pct_change().dropna()
    return portfolio_health_check(port, rets, risk_profile=p.get("risk_profile", "balanced"))


# ---------------------------------------------------------------------------
# Risk operations
# ---------------------------------------------------------------------------


@operation("risk.var", "risk", permission=Permission.VIEW_RISK, optional=("returns", "symbol", "confidence", "portfolio_value"),
           description="VaR and expected shortfall under every method")
def _op_var(p: Mapping[str, Any]) -> Any:
    r = as_array(p["returns"], "returns") if p.get("returns") is not None else simple_returns(_p_series(p))
    results = var_comparison(r, _p_float(p, "confidence", 0.99), p.get("portfolio_value"))
    return {"results": results, "explanations": [explain_var(v) for v in results]}


@operation("risk.portfolio_report", "risk", permission=Permission.VIEW_RISK, required=("portfolio",), heavy=True,
           description="Aggregated portfolio risk report")
def _op_risk_report(p: Mapping[str, Any]) -> Any:
    port = _p_portfolio(p)
    rets = get_market_data_provider().get_closes(port.symbols).pct_change().dropna()
    rep = build_risk_report(port, rets)
    return {"report": rep, "dashboard": risk_dashboard_payload(rep)}


@operation("risk.stress_test", "risk", permission=Permission.VIEW_RISK, required=("portfolio",), optional=("scenarios",),
           description="Historical and hypothetical stress scenarios")
def _op_stress(p: Mapping[str, Any]) -> Any:
    port = _p_portfolio(p)
    custom = [StressScenario(s["name"], s["shocks"], s.get("description", "")) for s in p.get("scenarios", [])]
    results = stress_test_suite(port, custom or None)
    return [{k: v for k, v in r.items() if k != "positions"} for r in results]


@operation("risk.var_backtest", "risk", permission=Permission.VIEW_RISK, optional=("returns", "symbol", "confidence", "window"),
           heavy=True, description="Kupiec / Christoffersen VaR model backtest")
def _op_var_bt(p: Mapping[str, Any]) -> Any:
    r = as_array(p["returns"], "returns") if p.get("returns") is not None else simple_returns(_p_series(p))
    out = backtest_var_model(r, window=_p_int(p, "window", 250, 50), confidence=_p_float(p, "confidence", 0.99))
    out.pop("exception_dates_index", None)
    return out


@operation("risk.drawdowns", "risk", permission=Permission.VIEW_RISK, optional=("returns", "symbol"),
           description="Drawdown statistics and episodes")
def _op_dd(p: Mapping[str, Any]) -> Any:
    r = as_array(p["returns"], "returns") if p.get("returns") is not None else simple_returns(_p_series(p))
    return {"statistics": drawdown_statistics(r), "episodes": drawdown_episodes(r, 0.05)[:10]}


@operation("risk.credit", "risk", permission=Permission.VIEW_RISK, required=("equity_value", "equity_vol", "debt_face", "risk_free"),
           optional=("horizon",), description="Merton structural default probability")
def _op_credit(p: Mapping[str, Any]) -> Any:
    return merton_distance_to_default(_p_float(p, "equity_value"), _p_float(p, "equity_vol"), _p_float(p, "debt_face"),
                                      _p_float(p, "risk_free"), _p_float(p, "horizon", 1.0))


@operation("risk.what_if", "risk", permission=Permission.VIEW_RISK, required=("portfolio", "trades"), heavy=True,
           description="Pre-trade risk and compliance impact of proposed trades")
def _op_what_if(p: Mapping[str, Any]) -> Any:
    port = _p_portfolio(p)
    trades = [ProposedTrade(**t) for t in p["trades"]]
    symbols = sorted(set(port.symbols) | {t.symbol for t in trades})
    rets = get_market_data_provider().get_closes(symbols).pct_change().dropna()
    return what_if_analysis(port, trades, rets)


# ---------------------------------------------------------------------------
# Market intelligence operations
# ---------------------------------------------------------------------------


@operation("market.quote", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbol",), description="Latest quote")
def _op_quote(p: Mapping[str, Any]) -> Any:
    return get_market_data_provider().get_quote(str(p["symbol"]))


@operation("market.history", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbol",),
           optional=("start", "end", "interval"), description="OHLCV price history")
def _op_history(p: Mapping[str, Any]) -> Any:
    h = get_market_data_provider().get_history(str(p["symbol"]), p.get("start"), p.get("end"), p.get("interval", "1d"))
    return {"symbol": str(p["symbol"]).upper(), "dates": [str(d.date()) for d in h.index],
            **{c: h[c].round(6).tolist() for c in ("open", "high", "low", "close", "volume")}}


@operation("market.indicators", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbol",),
           optional=("indicators", "params", "last"), description="Technical indicators for a symbol")
def _op_indicators(p: Mapping[str, Any]) -> Any:
    h = get_market_data_provider().get_history(str(p["symbol"]))
    ind = compute_indicators(h, p.get("indicators"), p.get("params"))
    last = _p_int(p, "last", 250, 10, 5000)
    ind = ind.iloc[-last:]
    return {"dates": [str(d.date()) for d in ind.index], "close": h["close"].iloc[-last:].round(6).tolist(),
            "indicators": {c: [None if not math.isfinite(v) else round(float(v), 6) for v in ind[c]] for c in ind.columns}}


@operation("market.equity_analysis", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbol",),
           optional=("benchmark",), description="Equity snapshot with trend, momentum and signals")
def _op_equity(p: Mapping[str, Any]) -> Any:
    prov = get_market_data_provider()
    h = prov.get_history(str(p["symbol"]))
    bench = prov.get_history(p.get("benchmark", "SPY"))["close"].to_numpy(float)
    snap = analyze_equity(str(p["symbol"]), h, market_close=bench, dates=list(h.index))
    sr = support_resistance_levels(h["high"], h["low"], h["close"])
    return {"snapshot": snap, "support_resistance": sr, "regime": market_regime(h["close"].to_numpy(float))}


@operation("market.fx", "market", permission=Permission.VIEW_MARKET_DATA, required=("pair",),
           optional=("domestic_rate", "foreign_rate", "years"), description="FX volatility and interest parity forward")
def _op_fx(p: Mapping[str, Any]) -> Any:
    h = get_market_data_provider().get_history(str(p["pair"]))
    spot = float(h["close"].iloc[-1])
    years = _p_float(p, "years", 1.0)
    return {"pair": str(p["pair"]).upper(), "spot": spot, "volatility": fx_volatility_analysis(h["close"].to_numpy(float)),
            "forward": forward_rate_irp(spot, _p_float(p, "domestic_rate", 0.04), _p_float(p, "foreign_rate", 0.03), years),
            "trend": detect_trend(h["close"].to_numpy(float)).direction.value}


@operation("market.crypto", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbol",), feature="crypto_analytics",
           description="Crypto asset analytics")
def _op_crypto(p: Mapping[str, Any]) -> Any:
    prov = get_market_data_provider()
    return analyze_crypto(str(p["symbol"]), prov.get_history(str(p["symbol"]))["close"].to_numpy(float),
                          equity_prices=prov.get_history("SPY")["close"].to_numpy(float))


@operation("market.commodity", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbol",), optional=("curve",),
           description="Commodity trend, volatility and term structure")
def _op_commodity(p: Mapping[str, Any]) -> Any:
    h = get_market_data_provider().get_history(str(p["symbol"]))
    curve = [FuturesContract(**c) for c in p.get("curve", [])] or None
    return analyze_commodity(str(p["symbol"]), h["close"], curve)


@operation("market.overview", "market", permission=Permission.VIEW_MARKET_DATA, optional=("symbols",),
           description="Cross-asset market overview")
def _op_overview(p: Mapping[str, Any]) -> Any:
    syms = p.get("symbols") or ("SPY", "QQQ", "TLT", "GLD", "USO", "BTC-USD", "EURUSD")
    ov = market_overview(symbols=syms)
    ov["commentary"] = market_commentary(ov["tiles"])
    return ov


@operation("market.screen", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbols",), optional=("preset", "criteria"),
           description="Screen symbols with presets or custom criteria")
def _op_screen(p: Mapping[str, Any]) -> Any:
    universe = market_screen_universe([str(s) for s in p["symbols"]][:200])
    require(not universe.empty, "no data for the requested symbols")
    if p.get("criteria"):
        crit = [ScreenCriterion(**c) for c in p["criteria"]]
        res = run_screen(universe, crit)
    else:
        res = run_preset_screen(p.get("preset", "momentum"), universe)
    return res.reset_index().to_dict(orient="records")


@operation("market.volatility_monitor", "market", permission=Permission.VIEW_MARKET_DATA, required=("symbols",),
           description="Volatility alerts across a universe")
def _op_volmon(p: Mapping[str, Any]) -> Any:
    prov = get_market_data_provider()
    universe = {s: prov.get_history(s)["close"].to_numpy(float) for s in [str(x) for x in p["symbols"]][:100]}
    return {"alerts": VolatilityMonitor().scan(universe), "dashboard": cross_asset_volatility_dashboard(universe)}


# ---------------------------------------------------------------------------
# AI research operations
# ---------------------------------------------------------------------------


@operation("ai.query", "ai", permission=Permission.USE_AI_ASSISTANT, required=("question",), feature="ai_assistant",
           description="Answer a natural language financial question")
def _op_query(p: Mapping[str, Any]) -> Any:
    return FinancialQueryEngine().answer(str(p["question"]))


@operation("ai.summarize_report", "ai", permission=Permission.USE_AI_ASSISTANT, required=("text",),
           optional=("company", "consensus", "max_points"), feature="ai_assistant",
           description="Summarise an earnings report and extract metrics")
def _op_summarize(p: Mapping[str, Any]) -> Any:
    return summarize_earnings_report(str(p["text"]), company=p.get("company"), consensus=p.get("consensus"),
                                     max_points=_p_int(p, "max_points", 5, 1, 20))


@operation("ai.extract_metrics", "ai", permission=Permission.USE_AI_ASSISTANT, required=("text",), feature="ai_assistant",
           description="Extract financial metrics and guidance from text")
def _op_extract(p: Mapping[str, Any]) -> Any:
    text = str(p["text"])
    return {"metrics": extract_metrics(text), "guidance": guidance_extraction(text), "entities": named_entities(text),
            "tables": [t.to_dict(orient="records") for t in extract_tables(text)]}


@operation("ai.sentiment", "ai", permission=Permission.USE_AI_ASSISTANT, required=("text",), feature="ai_assistant",
           description="Finance-lexicon sentiment and readability")
def _op_sentiment(p: Mapping[str, Any]) -> Any:
    text = str(p["text"])
    return {"sentiment": lexicon_sentiment(text), "sentences": sentence_sentiments(text)[:50], "readability": readability(text),
            "keywords": keyword_frequencies(text, 15), "forward_looking": detect_forward_looking(text)[:10]}


@operation("ai.earnings_call", "ai", permission=Permission.USE_AI_ASSISTANT, required=("transcript",), optional=("executives",),
           feature="ai_assistant", description="Earnings call tone, hedging and Q&A analysis")
def _op_call(p: Mapping[str, Any]) -> Any:
    return analyze_earnings_call(str(p["transcript"]), p.get("executives"))


@operation("ai.compare_companies", "ai", permission=Permission.USE_AI_ASSISTANT, required=("companies",), optional=("weights",),
           description="Score and rank companies across fundamental dimensions")
def _op_compare(p: Mapping[str, Any]) -> Any:
    profiles = [CompanyProfile.from_financials(CompanyFinancials.from_dict(c)) for c in p["companies"]]
    res = compare_companies(profiles, weights=p.get("weights"))
    res["narrative"] = comparison_narrative(res)
    return res


@operation("ai.anomalies", "ai", permission=Permission.USE_AI_ASSISTANT, optional=("values", "symbol", "method"),
           description="Detect anomalies in a numeric series or price history")
def _op_anomalies(p: Mapping[str, Any]) -> Any:
    method = p.get("method", "robust_zscore")
    if method == "benford":
        return benford_analysis(p["values"])
    if method == "price":
        h = get_market_data_provider().get_history(str(p["symbol"]))
        return price_anomalies(h["close"].to_numpy(float), h["volume"].to_numpy(float))
    x = _p_series(p)
    return zscore_anomalies(x) if method == "robust_zscore" else iqr_anomalies(x)


@operation("ai.research_report", "ai", permission=Permission.GENERATE_REPORTS, optional=("symbol", "company", "wacc", "format"),
           heavy=True, description="Automated market or company research report")
def _op_report(p: Mapping[str, Any]) -> Any:
    if p.get("company"):
        rep = company_research_report(_p_company(p), wacc_rate=p.get("wacc"))
    else:
        require(bool(p.get("symbol")), "provide a symbol or company")
        rep = market_research_report(str(p["symbol"]))
    fmt = p.get("format", "json")
    if fmt == "markdown":
        return {"markdown": rep.to_markdown(), "title": rep.title}
    if fmt == "html":
        return {"html": rep.to_html(), "title": rep.title}
    return rep


@operation("ai.ml_forecast", "ai", permission=Permission.RUN_SIMULATIONS, required=("symbol",),
           optional=("horizon", "model", "task"), heavy=True, feature="ml_forecasting",
           description="Walk-forward machine learning forecast")
def _op_ml(p: Mapping[str, Any]) -> Any:
    h = get_market_data_provider().get_history(str(p["symbol"]))
    return ml_forecast(h, horizon=_p_int(p, "horizon", 5, 1, 63), model=p.get("model", "random_forest"),
                       task=p.get("task", "classification"))


@operation("ai.explain", "ai", permission=Permission.USE_AI_ASSISTANT, required=("term",), description="Glossary definition")
def _op_explain(p: Mapping[str, Any]) -> Any:
    definition = define_term(str(p["term"]))
    if definition is None:
        raise NotFoundError(f"no definition for '{p['term']}'")
    return {"term": p["term"], "definition": definition}


# ---------------------------------------------------------------------------
# Planning and utility operations
# ---------------------------------------------------------------------------


@operation("planning.goal", "planning", required=("name", "target_amount", "years"),
           optional=("current_savings", "expected_return", "volatility", "monthly_saving"),
           description="Savings needed for a goal and its success probability")
def _op_goal(p: Mapping[str, Any]) -> Any:
    goal = FinancialGoal(str(p["name"]), _p_float(p, "target_amount"), _p_float(p, "years"), _p_float(p, "current_savings", 0.0))
    er = _p_float(p, "expected_return", 0.06)
    req = required_monthly_saving(goal, er)
    monthly = _p_float(p, "monthly_saving", req["monthly_saving"])
    return {"requirement": req, "simulation": goal_success_probability(goal, monthly, er, _p_float(p, "volatility", 0.12), seed=0)}


@operation("planning.retirement", "planning", required=("initial_balance", "annual_contribution", "annual_withdrawal",
                                                         "years_accumulation", "years_decumulation"),
           optional=("expected_return", "volatility", "inflation"), heavy=True, description="Retirement Monte Carlo")
def _op_retire(p: Mapping[str, Any]) -> Any:
    return retirement_simulation(_p_float(p, "initial_balance"), _p_float(p, "annual_contribution"), _p_float(p, "annual_withdrawal"),
                                 _p_int(p, "years_accumulation", 30, 0, 60), _p_int(p, "years_decumulation", 30, 1, 60),
                                 _p_float(p, "expected_return", 0.06), _p_float(p, "volatility", 0.12),
                                 inflation=_p_float(p, "inflation", 0.025), seed=0)


@operation("planning.loan", "planning", required=("principal", "annual_rate", "years"), optional=("extra_payment",),
           description="Loan amortisation schedule")
def _op_loan(p: Mapping[str, Any]) -> Any:
    rows = amortization_schedule(_p_float(p, "principal"), _p_float(p, "annual_rate"), _p_float(p, "years"),
                                 extra_payment=_p_float(p, "extra_payment", 0.0))
    return {"monthly_payment": rows[0].payment if rows else 0.0, "months": len(rows),
            "total_interest": sum(r.interest for r in rows), "schedule": rows}


@operation("planning.mortgage_affordability", "planning", required=("annual_income", "monthly_debts", "rate"),
           optional=("down_payment", "years"), description="Maximum affordable home price")
def _op_afford(p: Mapping[str, Any]) -> Any:
    return mortgage_affordability(_p_float(p, "annual_income"), _p_float(p, "monthly_debts"), _p_float(p, "rate"),
                                  _p_int(p, "years", 30, 5, 40), down_payment=_p_float(p, "down_payment", 0.0))


@operation("planning.advice", "planning", required=("client",), description="Digital advice plan from a client profile")
def _op_advice(p: Mapping[str, Any]) -> Any:
    c = dict(p["client"])
    goals = [FinancialGoal(**g) for g in c.pop("goals", [])]
    return build_advice_plan(ClientProfile(goals=goals, **c))


def _p_list(payload: Mapping[str, Any], key: str) -> list:
    value = payload.get(key)
    require(isinstance(value, (list, tuple)) and len(value) > 0, f"'{key}' must be a non-empty list")
    return list(value)


def _p_mapping(payload: Mapping[str, Any], key: str) -> dict:
    value = payload.get(key)
    require(isinstance(value, Mapping), f"'{key}' must be an object")
    return dict(value)


def _p_schedule(payload: Mapping[str, Any]) -> TaxSchedule:
    spec = _p_mapping(payload, "schedule")
    brackets = spec.get("brackets")
    require(isinstance(brackets, (list, tuple)) and brackets, "schedule.brackets must list [lower, rate] pairs")
    return TaxSchedule.from_pairs(str(spec.get("name", "custom")), [(float(b[0]), float(b[1])) for b in brackets],
                                  standard_deduction=float(spec.get("standard_deduction", 0.0)),
                                  personal_relief=float(spec.get("personal_relief", 0.0)),
                                  social_contribution_rate=float(spec.get("social_contribution_rate", 0.0)),
                                  social_contribution_cap=spec.get("social_contribution_cap"))


@operation("planning.transactions", "planning", required=("transactions",), optional=("overrides", "budget", "month"),
           description="Categorise bank transactions, find recurring bills and summarise spending")
def _op_transactions(p: Mapping[str, Any]) -> Any:
    overrides = {k: tuple(v) for k, v in dict(p.get("overrides") or {}).items()}
    items = categorise_transactions(_p_list(p, "transactions"), overrides=overrides or None)
    out: dict[str, Any] = {"transactions": items, "summary": spending_summary(items),
                           "recurring": detect_recurring_transactions(items), "proposed_budget": build_budget(items)}
    if any(i.category == "income" for i in items):
        out["needs_wants_savings"] = needs_wants_savings_split(items)
    if p.get("budget") and p.get("month"):
        out["tracking"] = budget_tracking(dict(p["budget"]), items, month=str(p["month"]))
    return out


@operation("planning.insurance_needs", "planning", required=("profile",),
           description="Life, disability and term-length insurance needs for a household")
def _op_insurance(p: Mapping[str, Any]) -> Any:
    return insurance_review(HouseholdProfile(**_p_mapping(p, "profile")))


@operation("planning.term_premium", "planning", required=("age", "face_amount", "term_years"),
           optional=("smoker", "health_class", "rate"), description="Estimated level term life premium")
def _op_term_premium(p: Mapping[str, Any]) -> Any:
    return level_term_premium_estimate(_p_int(p, "age", 0, 18, 85), _p_float(p, "face_amount"), _p_int(p, "term_years", 20, 1, 40),
                                       smoker=bool(p.get("smoker", False)), health_class=str(p.get("health_class", "standard")),
                                       rate=_p_float(p, "rate", 0.04))


@operation("planning.education", "planning", required=("goals",), optional=("monthly_budget", "cost_inflation", "expected_return"),
           description="Education savings plan for one or more children")
def _op_education(p: Mapping[str, Any]) -> Any:
    goals = [EducationGoal(**g) for g in _p_list(p, "goals")]
    kwargs = {"cost_inflation": _p_float(p, "cost_inflation", 0.05), "expected_return": _p_float(p, "expected_return", 0.06)}
    if p.get("monthly_budget") is not None:
        return multi_child_education_plan(goals, _p_float(p, "monthly_budget"), **kwargs)
    return [education_funding_plan(g, **kwargs) for g in goals]


@operation("planning.estate", "planning", required=("assets", "years"),
           optional=("gift_options", "exemption", "rate", "debts", "life_insurance_proceeds"),
           description="Estate projection, estate tax, gifting comparison and liquidity check")
def _op_estate(p: Mapping[str, Any]) -> Any:
    assets = [EstateAsset(**a) for a in _p_list(p, "assets")]
    years = _p_int(p, "years", 10, 0, 60)
    tax_kwargs = {"exemption": _p_float(p, "exemption", 13_610_000.0), "rate": _p_float(p, "rate", 0.40),
                  "debts": _p_float(p, "debts", 0.0)}
    projection = project_estate(assets, years)
    final = float(projection["taxable_estate"].iloc[-1])
    tax = estate_tax(final, **tax_kwargs)
    return {"projection": projection.to_dict(orient="records"), "estate_tax": tax,
            "gifting": gifting_strategy_comparison(assets, years, [float(x) for x in p.get("gift_options", [0, 19_000, 38_000])], **tax_kwargs),
            "liquidity": estate_liquidity_analysis(assets, estate_tax_due=tax["estate_tax"], debts=tax_kwargs["debts"],
                                                   life_insurance_proceeds=_p_float(p, "life_insurance_proceeds", 0.0))}


@operation("planning.household_simulation", "planning", permission=Permission.RUN_SIMULATIONS, required=("plan",),
           optional=("paths", "seed", "retirement_ages"), heavy=True,
           description="Lifetime household cash-flow Monte Carlo with retirement-age sensitivity")
def _op_household(p: Mapping[str, Any]) -> Any:
    plan = HouseholdPlan(**_p_mapping(p, "plan"))
    paths = _p_int(p, "paths", 1000, 100, 10_000)
    out = {"deterministic": household_cash_flow_projection(plan).to_dict(orient="records"),
           "monte_carlo": household_monte_carlo(plan, n_paths=paths, seed=p.get("seed", 7))}
    if p.get("retirement_ages"):
        out["retirement_age_sensitivity"] = retirement_age_sensitivity(plan, [int(a) for a in p["retirement_ages"]],
                                                                       n_paths=min(paths, 500))
    return out


@operation("planning.social_security", "planning", required=("full_benefit",), optional=("full_retirement_age", "discount_rate"),
           description="Social Security claiming factors and break-even ages")
def _op_social_security(p: Mapping[str, Any]) -> Any:
    fra = _p_int(p, "full_retirement_age", 67, 65, 67)
    return {"factors": {str(a): social_security_claiming_factor(a, fra) for a in range(62, 71)},
            **claiming_breakeven_curves(_p_float(p, "full_benefit"), fra, discount_rate=_p_float(p, "discount_rate", 0.0))}


@operation("planning.refinance", "planning", required=("balance", "current_rate", "remaining_months", "new_rate"),
           optional=("new_term_months", "closing_costs", "points", "finance_costs", "investment_rate", "months_staying"),
           description="Mortgage or loan refinancing break-even and NPV")
def _op_refinance(p: Mapping[str, Any]) -> Any:
    return refinance_analysis(_p_float(p, "balance"), _p_float(p, "current_rate"), _p_int(p, "remaining_months", 360, 1),
                              _p_float(p, "new_rate"), new_term_months=p.get("new_term_months"),
                              closing_costs=_p_float(p, "closing_costs", 0.0), points=_p_float(p, "points", 0.0),
                              finance_costs=bool(p.get("finance_costs", False)), investment_rate=_p_float(p, "investment_rate", 0.0),
                              months_staying=p.get("months_staying"))


@operation("planning.debt_consolidation", "planning", required=("debts", "rate", "term_months"), optional=("origination_fee",),
           description="Compare separate debts with a consolidation loan")
def _op_consolidation(p: Mapping[str, Any]) -> Any:
    return debt_consolidation_analysis(_p_list(p, "debts"), _p_float(p, "rate"), _p_int(p, "term_months", 60, 1),
                                       origination_fee=_p_float(p, "origination_fee", 0.0))


@operation("planning.credit_card", "planning", required=("balance", "apr"), optional=("min_pct", "min_floor", "fixed_payment"),
           description="Cost of paying only the minimum on a credit card")
def _op_credit_card(p: Mapping[str, Any]) -> Any:
    return credit_card_minimum_payment_trap(_p_float(p, "balance"), _p_float(p, "apr"), min_pct=_p_float(p, "min_pct", 0.02),
                                            min_floor=_p_float(p, "min_floor", 25.0), fixed_payment=p.get("fixed_payment"))


@operation("planning.income_tax", "planning", required=("gross_income", "schedule"),
           optional=("pre_tax_contributions", "itemised_deductions", "credits", "target_net"),
           description="Progressive income tax, take-home pay and gross-up")
def _op_income_tax(p: Mapping[str, Any]) -> Any:
    schedule = _p_schedule(p)
    out = income_tax_calculation(_p_float(p, "gross_income"), schedule,
                                 pre_tax_contributions=_p_float(p, "pre_tax_contributions", 0.0),
                                 itemised_deductions=_p_float(p, "itemised_deductions", 0.0), credits=_p_float(p, "credits", 0.0))
    if p.get("target_net") is not None:
        out["gross_up"] = gross_up_for_net(_p_float(p, "target_net"), schedule)
    return out


@operation("planning.net_worth", "planning", required=("assets", "liabilities"), optional=("annual_income", "annual_expenses", "age"),
           description="Personal balance sheet and household ratios")
def _op_net_worth(p: Mapping[str, Any]) -> Any:
    return personal_balance_sheet(list(p["assets"]), list(p["liabilities"]), annual_income=p.get("annual_income"),
                                  annual_expenses=p.get("annual_expenses"), age=p.get("age"))


@operation("planning.financial_independence", "planning", required=("annual_expenses",),
           optional=("withdrawal_rate", "current_assets", "annual_savings", "real_return"),
           description="Financial independence target and years to reach it")
def _op_fi(p: Mapping[str, Any]) -> Any:
    return financial_independence_number(_p_float(p, "annual_expenses"), withdrawal_rate=_p_float(p, "withdrawal_rate", 0.04),
                                         current_assets=_p_float(p, "current_assets", 0.0),
                                         annual_savings=_p_float(p, "annual_savings", 0.0), real_return=_p_float(p, "real_return", 0.04))


@operation("planning.savings_group", "planning", required=("members", "contribution"), optional=("order", "member_rate", "frequency_per_year"),
           description="Rotating savings group (chama / ROSCA) payout rota and member economics")
def _op_rosca(p: Mapping[str, Any]) -> Any:
    return rosca_schedule([str(m) for m in _p_list(p, "members")], _p_float(p, "contribution"), order=p.get("order"),
                          frequency_per_year=_p_int(p, "frequency_per_year", 12, 1, 52), member_rate=p.get("member_rate"))


@operation("planning.equity_compensation", "planning", required=("grants", "share_price"), optional=("as_of", "volatility"),
           description="Vesting and value of RSUs, options and ESPP holdings")
def _op_equity_comp(p: Mapping[str, Any]) -> Any:
    grants = [EquityGrant(**g) for g in _p_list(p, "grants")]
    return equity_compensation_value(grants, _p_float(p, "share_price"), as_of=p.get("as_of"),
                                     volatility=_p_float(p, "volatility", 0.4))


@operation("planning.pension_lump_sum", "planning", required=("lump_sum", "annual_annuity", "age"), optional=("cola", "discount_rate"),
           description="Compare a pension lump-sum offer with the lifetime annuity")
def _op_lump_sum(p: Mapping[str, Any]) -> Any:
    return lump_sum_vs_annuity(_p_float(p, "lump_sum"), _p_float(p, "annual_annuity"), age=_p_int(p, "age", 65, 40, 90),
                               cola=_p_float(p, "cola", 0.0), discount_rate=_p_float(p, "discount_rate", 0.05))


@operation("planning.fee_impact", "planning", required=("amount", "years", "gross_return", "ongoing_charge"),
           optional=("entry_load", "exit_load", "platform_fee", "annual_contribution"),
           description="Long-run cost of fund fees")
def _op_fee_impact(p: Mapping[str, Any]) -> Any:
    return fee_drag_projection(_p_float(p, "amount"), _p_int(p, "years", 20, 1, 60), _p_float(p, "gross_return"),
                               ongoing_charge=_p_float(p, "ongoing_charge"), entry_load=_p_float(p, "entry_load", 0.0),
                               exit_load=_p_float(p, "exit_load", 0.0), platform_fee=_p_float(p, "platform_fee", 0.0),
                               annual_contribution=_p_float(p, "annual_contribution", 0.0))


@operation("corporate.receivables_aging", "corporate", required=("invoices", "as_of"), optional=("loss_rates", "forward_looking_adjustment"),
           description="Receivables aging, counterparty exposure and expected credit loss")
def _op_aging(p: Mapping[str, Any]) -> Any:
    report = aging_report(_p_list(p, "invoices"), str(p["as_of"]))
    if p.get("loss_rates"):
        report["expected_credit_loss"] = provision_matrix_ecl(report["buckets"], dict(p["loss_rates"]),
                                                              forward_looking_adjustment=_p_float(p, "forward_looking_adjustment", 0.0))
    return report


@operation("corporate.payables_plan", "corporate", required=("bills", "as_of", "cash_available"), optional=("hurdle_rate",),
           description="Bill payment plan that captures worthwhile early-payment discounts")
def _op_payables(p: Mapping[str, Any]) -> Any:
    return payables_schedule(_p_list(p, "bills"), str(p["as_of"]), cash_available=_p_float(p, "cash_available"),
                             discount_rate=_p_float(p, "hurdle_rate", 0.08))


@operation("corporate.bank_reconciliation", "corporate", required=("bank_lines", "ledger_lines"),
           optional=("bank_balance", "book_balance", "date_window_days"),
           description="Match bank statement lines to the ledger and prepare a reconciliation")
def _op_bank_rec(p: Mapping[str, Any]) -> Any:
    rec = bank_reconciliation(_p_list(p, "bank_lines"), _p_list(p, "ledger_lines"),
                              date_window_days=_p_int(p, "date_window_days", 5, 0, 60))
    if p.get("bank_balance") is not None and p.get("book_balance") is not None:
        rec["statement"] = reconciliation_statement(_p_float(p, "bank_balance"), _p_float(p, "book_balance"), rec)
    return rec


@operation("corporate.subscription_metrics", "corporate", required=("events",), optional=("retention_model", "forecast_new_mrr"),
           description="MRR bridge, cohort retention curve and layer-cake revenue forecast")
def _op_subscription(p: Mapping[str, Any]) -> Any:
    events = _p_list(p, "events")
    bridge = mrr_bridge(events)
    cohorts = revenue_cohort_matrix(events)
    out: dict[str, Any] = {"bridge": bridge.replace({np.nan: None}).to_dict(orient="records"),
                           "cohorts": cohorts.reset_index().replace({np.nan: None}).to_dict(orient="records")}
    if cohorts.shape[1] >= 4:
        fit = fit_retention_curve(cohorts, model=str(p.get("retention_model", "power")))
        curve = fit.pop("curve")
        out["retention_fit"] = fit
        if p.get("forecast_new_mrr"):
            out["forecast"] = project_subscription_revenue(p["forecast_new_mrr"], curve).to_dict(orient="records")
    return out


@operation("corporate.runway", "corporate", required=("cash", "starting_mrr", "mrr_growth", "gross_margin", "fixed_costs"),
           optional=("cost_growth", "months"), description="Startup cash runway and break-even month")
def _op_runway(p: Mapping[str, Any]) -> Any:
    model = startup_runway_model(_p_float(p, "cash"), starting_mrr=_p_float(p, "starting_mrr"), mrr_growth=_p_float(p, "mrr_growth"),
                                 gross_margin=_p_float(p, "gross_margin"), fixed_costs=_p_float(p, "fixed_costs"),
                                 cost_growth=_p_float(p, "cost_growth", 0.0), months=_p_int(p, "months", 36, 1, 120))
    if not model["default_alive"]:
        model["required_growth"] = required_growth_to_breakeven(_p_float(p, "cash"), starting_mrr=_p_float(p, "starting_mrr"),
                                                                gross_margin=_p_float(p, "gross_margin"), fixed_costs=_p_float(p, "fixed_costs"),
                                                                months=_p_int(p, "months", 36, 1, 120))
    return model


@operation("corporate.financing_round", "corporate", required=("common_shares", "pre_money", "new_money"),
           optional=("safes", "notes", "target_pool", "existing_pool", "investor"),
           description="Priced round with SAFE and convertible note conversion and option pool top-up")
def _op_round(p: Mapping[str, Any]) -> Any:
    return priced_round_with_conversions({k: float(v) for k, v in _p_mapping(p, "common_shares").items()},
                                         pre_money=_p_float(p, "pre_money"), new_money=_p_float(p, "new_money"),
                                         safes=[SafeNote(**s) for s in p.get("safes", [])],
                                         notes=[ConvertibleNote(**n) for n in p.get("notes", [])],
                                         target_pool=_p_float(p, "target_pool", 0.0), existing_pool=_p_float(p, "existing_pool", 0.0),
                                         investor=str(p.get("investor", "new_investor")))


@operation("corporate.exit_waterfall", "corporate", required=("exit_value", "classes"),
           optional=("transaction_costs", "debt", "management_carve_out"),
           description="Liquidation preference waterfall across share classes")
def _op_waterfall(p: Mapping[str, Any]) -> Any:
    return liquidation_waterfall(_p_float(p, "exit_value"), [ShareClass(**c) for c in _p_list(p, "classes")],
                                 transaction_costs=_p_float(p, "transaction_costs", 0.0), debt=_p_float(p, "debt", 0.0),
                                 management_carve_out=_p_float(p, "management_carve_out", 0.0))


@operation("corporate.cvp", "corporate", required=("price", "variable_cost", "fixed_costs"), optional=("volume", "target_profit", "tax_rate"),
           description="Break-even, target volume, margin of safety and operating leverage")
def _op_cvp(p: Mapping[str, Any]) -> Any:
    return cvp_analysis(_p_float(p, "price"), _p_float(p, "variable_cost"), _p_float(p, "fixed_costs"),
                        volume=p.get("volume"), target_profit=_p_float(p, "target_profit", 0.0), tax_rate=_p_float(p, "tax_rate", 0.0))


@operation("corporate.price_elasticity", "corporate", required=("prices", "quantities"), optional=("marginal_cost",),
           description="Estimate price elasticity and the profit-maximising price")
def _op_elasticity(p: Mapping[str, Any]) -> Any:
    est = estimate_price_elasticity(p["prices"], p["quantities"])
    if p.get("marginal_cost") is not None and est["elasticity"] < -1:
        est["optimal"] = optimal_price_constant_elasticity(est["elasticity"], _p_float(p, "marginal_cost"))
    return est


@operation("corporate.inventory_policy", "corporate", required=("annual_demand", "order_cost", "holding_cost_per_unit"),
           optional=("service_level", "demand_std_per_period", "lead_time_periods", "mean_demand_per_period", "price_breaks", "holding_rate"),
           description="Economic order quantity, safety stock and reorder point")
def _op_inventory(p: Mapping[str, Any]) -> Any:
    out: dict[str, Any] = {"eoq": order_quantity_plan(_p_float(p, "annual_demand"), _p_float(p, "order_cost"),
                                                           _p_float(p, "holding_cost_per_unit"),
                                                           price_breaks=p.get("price_breaks"), holding_rate=p.get("holding_rate"))}
    if p.get("demand_std_per_period") is not None:
        out["safety_stock"] = safety_stock(service_level=_p_float(p, "service_level", 0.95),
                                           demand_std_per_period=_p_float(p, "demand_std_per_period"),
                                           lead_time_periods=_p_float(p, "lead_time_periods", 1.0),
                                           mean_demand_per_period=_p_float(p, "mean_demand_per_period", 0.0))
    return out


@operation("corporate.intermittent_demand", "corporate", required=("demand",), optional=("alpha", "variant"),
           description="Croston forecast and demand pattern classification")
def _op_croston(p: Mapping[str, Any]) -> Any:
    return croston_forecast(p["demand"], alpha=_p_float(p, "alpha", 0.1), variant=str(p.get("variant", "sba")))


@operation("corporate.customer_lifetime_value", "corporate", required=("transactions",),
           optional=("horizon_periods", "margin", "observation_end"), heavy=True,
           description="BG/NBD and gamma-gamma customer lifetime value")
def _op_clv(p: Mapping[str, Any]) -> Any:
    return customer_lifetime_values(_p_list(p, "transactions"), horizon_periods=_p_float(p, "horizon_periods", 52.0),
                                    margin=_p_float(p, "margin", 0.3), observation_end=p.get("observation_end"))


@operation("corporate.activity_costing", "corporate", required=("activity_costs", "driver_volumes", "direct_costs", "revenue"),
           description="Activity-based costing and profitability by product or customer")
def _op_abc(p: Mapping[str, Any]) -> Any:
    res = activity_based_costing(_p_mapping(p, "activity_costs"), _p_mapping(p, "driver_volumes"), _p_mapping(p, "direct_costs"),
                                 _p_mapping(p, "revenue"))
    res["whale_curve"] = customer_profitability_whale_curve({o["object"]: o["profit"] for o in res["objects"]})
    return res


@operation("corporate.store_economics", "corporate",
           required=("build_out_cost", "opening_costs", "annual_sales", "gross_margin", "occupancy_cost", "labour_cost",
                     "other_operating_costs"),
           optional=("royalty_rate", "marketing_fund_rate", "discount_rate"),
           description="Four-wall economics, payback and NPV of a new store or franchise unit")
def _op_store(p: Mapping[str, Any]) -> Any:
    keys = ("build_out_cost", "opening_costs", "annual_sales", "gross_margin", "occupancy_cost", "labour_cost", "other_operating_costs")
    kwargs = {k: _p_float(p, k) for k in keys}
    return store_unit_economics(**kwargs, royalty_rate=_p_float(p, "royalty_rate", 0.0),
                                marketing_fund_rate=_p_float(p, "marketing_fund_rate", 0.0), discount_rate=_p_float(p, "discount_rate", 0.12))


@operation("corporate.project_risk", "corporate", permission=Permission.RUN_SIMULATIONS, required=("tasks",),
           optional=("deadline", "simulations", "correlation"), heavy=True,
           description="Monte Carlo schedule and cost risk for a task network")
def _op_project(p: Mapping[str, Any]) -> Any:
    return project_schedule_monte_carlo(_p_list(p, "tasks"), n=_p_int(p, "simulations", 10_000, 500, 100_000),
                                        deadline=p.get("deadline"), correlation=_p_float(p, "correlation", 0.0))


@operation("corporate.earned_value", "corporate", required=("budget_at_completion", "planned_value", "earned_value", "actual_cost"),
           optional=("elapsed_periods", "planned_duration"), description="Earned value management indices and forecasts")
def _op_evm(p: Mapping[str, Any]) -> Any:
    return earned_value_metrics(budget_at_completion=_p_float(p, "budget_at_completion"), planned_value=_p_float(p, "planned_value"),
                                earned_value=_p_float(p, "earned_value"), actual_cost=_p_float(p, "actual_cost"),
                                elapsed_periods=p.get("elapsed_periods"), planned_duration=p.get("planned_duration"))


@operation("corporate.covenant_forecast", "corporate", required=("projections", "covenants"), optional=("ebitda_volatility",),
           description="Probability of breaching leverage and coverage covenants")
def _op_covenants(p: Mapping[str, Any]) -> Any:
    covenants = {k: (str(v[0]), float(v[1])) for k, v in _p_mapping(p, "covenants").items()}
    return covenant_compliance_forecast(_p_list(p, "projections"), covenants, ebitda_volatility=_p_float(p, "ebitda_volatility", 0.15))


@operation("corporate.factoring", "corporate", required=("invoice_amount", "advance_rate", "discount_fee_rate", "days_outstanding"),
           optional=("service_fee_rate", "recourse"), description="Cash advanced and effective cost of factoring an invoice")
def _op_factoring(p: Mapping[str, Any]) -> Any:
    return factoring_cost(_p_float(p, "invoice_amount"), advance_rate=_p_float(p, "advance_rate"),
                          discount_fee_rate=_p_float(p, "discount_fee_rate"), days_outstanding=_p_int(p, "days_outstanding", 30, 1),
                          service_fee_rate=_p_float(p, "service_fee_rate", 0.0), recourse=bool(p.get("recourse", True)))


@operation("financial.journal_entry_testing", "financial", required=("entries",), optional=("approval_threshold", "top"),
           description="Forensic journal entry tests and risk-ranked audit sample")
def _op_je(p: Mapping[str, Any]) -> Any:
    entries = _p_list(p, "entries")
    scores = journal_entry_risk_scores(entries, approval_threshold=p.get("approval_threshold"))
    out = {"unbalanced": unbalanced_entries(entries), "timing": timing_anomalies(entries),
           "duplicates": duplicate_entries(entries), "top_risk": scores.head(_p_int(p, "top", 25, 1, 500)).to_dict(orient="records")}
    if p.get("approval_threshold"):
        out["threshold_avoidance"] = threshold_avoidance(entries, _p_float(p, "approval_threshold"))
    return out


@operation("risk.credit_scorecard", "risk", permission=Permission.VIEW_RISK, required=("rows", "target", "features"),
           optional=("categorical", "bins", "base_score", "base_odds", "pdo"), heavy=True,
           description="Build a WoE logistic credit scorecard and report its discrimination")
def _op_scorecard(p: Mapping[str, Any]) -> Any:
    data = pd.DataFrame(_p_list(p, "rows"))
    categorical = list(p.get("categorical", []))
    card = build_scorecard(data, str(p["target"]), list(p["features"]), bins=_p_int(p, "bins", 8, 2, 30),
                           base_score=_p_float(p, "base_score", 600.0), base_odds=_p_float(p, "base_odds", 50.0),
                           pdo=_p_float(p, "pdo", 20.0), categorical=categorical)
    scored = score_applicants(card, data, categorical=categorical)
    return {"scorecard": card, "discrimination": discrimination_metrics(scored["score"], data[str(p["target"])]),
            "iv_strength": {f: information_value_strength(v) for f, v in card.information_values.items()}}


@operation("risk.population_stability", "risk", permission=Permission.VIEW_RISK, required=("expected", "actual"), optional=("bins",),
           description="Population stability index between two samples")
def _op_psi(p: Mapping[str, Any]) -> Any:
    return population_stability_index(p["expected"], p["actual"], bins=_p_int(p, "bins", 10, 2, 50))


@operation("risk.aggregate_loss", "risk", permission=Permission.VIEW_RISK, required=("frequency", "frequency_params", "severity", "severity_params"),
           optional=("unit", "max_units", "retention", "limit"), description="Compound frequency-severity loss distribution (Panjer)")
def _op_aggregate_loss(p: Mapping[str, Any]) -> Any:
    unit = _p_float(p, "unit", 100.0)
    max_units = _p_int(p, "max_units", 2000, 10, 20_000)
    sev = discretise_severity(str(p["severity"]), _p_mapping(p, "severity_params"), unit=unit, max_units=max_units)
    pmf = panjer_recursion(str(p["frequency"]), _p_mapping(p, "frequency_params"), sev, max_loss=max_units)
    return aggregate_loss_summary(pmf, unit, retention=p.get("retention"), limit=p.get("limit"))


@operation("risk.microfinance_portfolio", "risk", permission=Permission.VIEW_RISK, required=("loans",),
           description="Portfolio at risk for a microfinance loan book")
def _op_par(p: Mapping[str, Any]) -> Any:
    return portfolio_at_risk(_p_list(p, "loans"))


@operation("valuation.islamic_finance", "valuation", required=("instrument",),
           optional=("cost_price", "profit_rate", "months", "asset_cost", "benchmark_rate", "residual_value", "face", "rental_rate",
                     "years", "market_yield"),
           description="Murabaha, ijara and sukuk pricing")
def _op_islamic(p: Mapping[str, Any]) -> Any:
    kind = str(p["instrument"])
    if kind == "murabaha":
        return murabaha_schedule(_p_float(p, "cost_price"), _p_float(p, "profit_rate"), _p_int(p, "months", 12, 1))
    if kind == "ijara":
        return ijara_rentals(_p_float(p, "asset_cost"), _p_int(p, "months", 36, 1), _p_float(p, "benchmark_rate"),
                             residual_value=_p_float(p, "residual_value", 0.0))
    if kind == "sukuk":
        return sukuk_ijara_pricing(_p_float(p, "face", 100.0), _p_float(p, "rental_rate"), _p_int(p, "years", 5, 1),
                                   _p_float(p, "market_yield"))
    raise ValidationError("instrument must be 'murabaha', 'ijara' or 'sukuk'")


@operation("planning.gig_earnings", "planning", required=("trips", "cost_per_km"), optional=("platform_commission", "hourly_floor"),
           description="Net hourly earnings of ride-hailing or delivery work after commission and vehicle costs")
def _op_gig(p: Mapping[str, Any]) -> Any:
    return gig_trip_profitability(_p_list(p, "trips"), cost_per_km=_p_float(p, "cost_per_km"),
                                  platform_commission=_p_float(p, "platform_commission", 0.25), hourly_floor=p.get("hourly_floor"))


@operation("corporate.agent_float", "corporate", required=("transactions",), optional=("service_level", "tariff"),
           description="Mobile money agent float and cash requirements, with commission income")
def _op_agent_float(p: Mapping[str, Any]) -> Any:
    txns = _p_list(p, "transactions")
    out = agent_float_requirements(txns, service_level=_p_float(p, "service_level", 0.95))
    if p.get("tariff"):
        out["commission"] = agent_commission_income(txns, list(p["tariff"]))
    return out


@operation("valuation.solar_appraisal", "valuation", required=("system_kw", "cost_per_kw", "yield_kwh_per_kw", "tariff"),
           optional=("self_consumption", "export_tariff", "tariff_escalation", "years", "discount_rate", "annual_maintenance",
                     "battery_cost", "generator_fuel_saving"),
           description="Payback, NPV, IRR and LCOE of a solar installation")
def _op_solar(p: Mapping[str, Any]) -> Any:
    return solar_system_appraisal(system_kw=_p_float(p, "system_kw"), cost_per_kw=_p_float(p, "cost_per_kw"),
                                  yield_kwh_per_kw=_p_float(p, "yield_kwh_per_kw"), tariff=_p_float(p, "tariff"),
                                  self_consumption=_p_float(p, "self_consumption", 0.7), export_tariff=_p_float(p, "export_tariff", 0.0),
                                  tariff_escalation=_p_float(p, "tariff_escalation", 0.03), years=_p_int(p, "years", 25, 1, 50),
                                  discount_rate=_p_float(p, "discount_rate", 0.08), annual_maintenance=_p_float(p, "annual_maintenance", 0.0),
                                  battery_cost=_p_float(p, "battery_cost", 0.0), generator_fuel_saving=_p_float(p, "generator_fuel_saving", 0.0))


@operation("corporate.subscriber_survival", "corporate", required=("durations", "churned"), optional=("groups", "horizon"),
           description="Kaplan-Meier subscriber survival, median lifetime and log-rank comparison")
def _op_survival(p: Mapping[str, Any]) -> Any:
    curve = subscriber_survival_curve(p["durations"], p["churned"])
    horizon = _p_float(p, "horizon", float(max(p["durations"])))
    out: dict[str, Any] = {"curve": curve.to_dict(orient="records"), "median_lifetime": median_subscriber_lifetime(curve),
                           "restricted_mean_lifetime": restricted_mean_lifetime(curve, horizon)}
    if p.get("groups"):
        out["group_comparison"] = compare_survival_groups(p["durations"], p["churned"], list(p["groups"]))
    return out


@operation("system.reference_checks", "system", permission=Permission.VIEW_MARKET_DATA, cacheable=True,
           description="Validate core algorithms against textbook reference values")
def _op_refcheck(p: Mapping[str, Any]) -> Any:
    return run_all_reference_checks()


@operation("system.operations", "system", permission=Permission.VIEW_MARKET_DATA, optional=("category",),
           description="List available analytics operations")
def _op_list(p: Mapping[str, Any]) -> Any:
    return list_operations(p.get("category"))
