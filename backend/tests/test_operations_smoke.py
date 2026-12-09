"""Every registered operation runs end to end through the platform with a minimal valid payload.

This guards the registry: a handler that no longer matches its engine function, a payload key
renamed in one place but not the other, or a result that cannot be serialised to JSON all fail
here. Adding an operation without adding a payload below also fails, so coverage stays complete.
"""

import json

import numpy as np
import pytest

import finvestiq.core as c

RNG = np.random.default_rng(42)
RETURNS = {s: RNG.normal(0.0004, 0.01, 300).round(6).tolist() for s in ("AAA", "BBB", "CCC")}
SERIES = (100 * np.cumprod(1 + RNG.normal(0.0003, 0.01, 300))).round(4).tolist()
COMPANY = c.to_jsonable(c.generate_company_financials("ACME", "Technology", seed=1))
PEER = c.to_jsonable(c.generate_company_financials("PEER", "Technology", seed=2))
PORTFOLIO = {"name": "core", "cash": 10_000, "holdings": [
    {"symbol": "AAPL", "quantity": 100, "price": 190.0, "sector": "Technology"},
    {"symbol": "JPM", "quantity": 80, "price": 200.0, "sector": "Financials"},
    {"symbol": "XOM", "quantity": 120, "price": 110.0, "sector": "Energy"},
]}
TRANSACTIONS = [{"date": f"2026-{m:02d}-{d:02d}", "description": desc, "amount": amt}
                for m in range(1, 5) for d, desc, amt in ((1, "ACME PAYROLL", 5000), (2, "LANDLORD RENT", -1500),
                                                          (9, "WHOLE FOODS", -300))]
CLV_TRANSACTIONS = [{"customer_id": f"c{i}", "date": f"2025-{1 + (i + k * 3) % 12:02d}-{1 + i % 27:02d}", "amount": 20 + i + k}
                    for i in range(30) for k in range(1 + i % 4)]
EARNINGS_TEXT = ("Revenue grew 12% to $4.2 billion while operating margin expanded to 21%. Net income rose 15% to $610 million. "
                 "Management raised full-year guidance and expects strong demand, although supply chain costs remain a risk.")
SCORECARD_ROWS = [{"util": float(u), "bad": int(b)} for u, b in
                  zip(RNG.uniform(0, 1, 400), (RNG.uniform(0, 1, 400) < 0.2).astype(int))]

PAYLOADS: dict[str, dict] = {
    # financial
    "financial.ratios": {"company": COMPANY},
    "financial.horizontal": {"company": COMPANY},
    "financial.vertical": {"company": COMPANY, "statement": "balance"},
    "financial.dupont": {"company": COMPANY},
    "financial.cash_flow": {"company": COMPANY},
    "financial.earnings_quality": {"company": COMPANY},
    "financial.statement_anomalies": {"company": COMPANY},
    "financial.custom_metric": {"company": COMPANY, "expression": "income.net_income / income.revenue"},
    "financial.forecast": {"company": COMPANY, "revenue_growth": [0.05, 0.05, 0.04]},
    "financial.journal_entry_testing": {"entries": [
        {"entry_id": "J1", "date": "2026-03-07", "account": "4000", "amount": 1000},
        {"entry_id": "J1", "date": "2026-03-07", "account": "1000", "amount": -1000},
        {"entry_id": "J2", "date": "2026-03-08", "account": "6000", "amount": 9900},
        {"entry_id": "J2", "date": "2026-03-08", "account": "1000", "amount": -9900}], "approval_threshold": 10_000},
    # valuation
    "valuation.dcf": {"base_revenue": 1000, "revenue_growth": [0.08, 0.06, 0.04], "ebit_margin": 0.2, "tax_rate": 0.21, "wacc": 0.09},
    "valuation.ddm": {"dividend": 2.0, "required_return": 0.09, "growth": 0.04},
    "valuation.comparables": {"target": {"ticker": "T", "market_cap": 0, "enterprise_value": 0, "revenue": 500, "ebitda": 100, "ebit": 80,
                                         "net_income": 50, "book_value": 300},
                              "peers": [{"ticker": f"P{i}", "market_cap": 1000 + 100 * i, "enterprise_value": 1200 + 100 * i,
                                         "revenue": 600, "ebitda": 120, "ebit": 90, "net_income": 60, "book_value": 400} for i in range(4)],
                              "net_debt": 100, "shares_outstanding": 50},
    "valuation.wacc": {"equity_value": 600, "debt_value": 400, "risk_free": 0.04, "beta": 1.1, "market_risk_premium": 0.055,
                       "cost_of_debt": 0.06, "tax_rate": 0.25},
    "valuation.bond": {"face": 1000, "coupon_rate": 0.05, "years": 10, "ytm": 0.06},
    "valuation.option": {"spot": 100, "strike": 100, "t": 1, "rate": 0.04, "vol": 0.2},
    "valuation.implied_volatility": {"price": 9.93, "spot": 100, "strike": 100, "t": 1, "rate": 0.04},
    "valuation.option_strategy": {"strategy": "long_straddle", "spot": 100, "expiry": 0.5, "vol": 0.25},
    "valuation.capital_budgeting": {"cash_flows": [-100, 40, 40, 40], "discount_rate": 0.1},
    "valuation.lbo": {"entry_ebitda": 100, "entry_multiple": 10, "exit_multiple": 10, "holding_years": 5, "ebitda_growth": 0.06},
    "valuation.islamic_finance": {"instrument": "murabaha", "cost_price": 10_000, "profit_rate": 0.1, "months": 12},
    "valuation.solar_appraisal": {"system_kw": 5, "cost_per_kw": 900, "yield_kwh_per_kw": 1500, "tariff": 0.25},
    # quant
    "quant.describe": {"values": RETURNS["AAA"]},
    "quant.distribution_fit": {"values": RETURNS["AAA"]},
    "quant.hypothesis_test": {"test": "t_test", "a": RETURNS["AAA"]},
    "quant.correlation": {"returns": RETURNS},
    "quant.volatility": {"symbol": "SPY"},
    "quant.regression": {"y": RETURNS["AAA"], "x": RETURNS["BBB"]},
    "quant.capm": {"symbol": "AAPL"},
    "quant.arima": {"values": SERIES, "order": [1, 1, 0], "steps": 5},
    "quant.garch": {"values": RETURNS["AAA"]},
    "quant.monte_carlo": {"s0": 100, "mu": 0.07, "sigma": 0.2, "horizon_years": 1, "paths": 2000, "seed": 1},
    "quant.portfolio_monte_carlo": {"weights": [0.6, 0.4], "expected_returns": [0.07, 0.03], "cov": [[0.04, 0.002], [0.002, 0.01]],
                                    "paths": 2000, "seed": 1},
    "quant.scenario": {"model": "gordon", "base_inputs": {"current_dividend": 2.0, "required_return": 0.09, "growth": 0.03},
                       "scenarios": [{"name": "bear", "overrides": {"growth": 0.01}}, {"name": "bull", "overrides": {"growth": 0.05}}]},
    "quant.backtest": {"strategy": "ma_crossover", "symbols": ["SPY"]},
    "quant.walk_forward": {"strategy": "ma_crossover", "space": {"fast": [10, 20], "slow": [50, 100]}, "symbols": ["SPY"],
                           "train_size": 252, "test_size": 63},
    # portfolio
    "portfolio.optimize": {"returns": RETURNS, "method": "minimum_variance"},
    "portfolio.frontier": {"returns": RETURNS, "points": 10},
    "portfolio.compare_methods": {"returns": RETURNS},
    "portfolio.black_litterman": {"returns": RETURNS, "market_weights": {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2},
                                  "views": [{"assets": {"AAA": 1, "BBB": -1}, "expected_return": 0.02}]},
    "portfolio.performance": {"returns": RETURNS["AAA"]},
    "portfolio.attribution": {"portfolio_weights": {"tech": 0.6, "energy": 0.4}, "benchmark_weights": {"tech": 0.5, "energy": 0.5},
                              "portfolio_returns": {"tech": 0.1, "energy": 0.02}, "benchmark_returns": {"tech": 0.08, "energy": 0.03}},
    "portfolio.rebalance": {"portfolio": PORTFOLIO, "targets": {"AAPL": 0.4, "JPM": 0.3, "XOM": 0.3}},
    "portfolio.dashboard": {"portfolio": PORTFOLIO},
    "portfolio.health_check": {"portfolio": PORTFOLIO},
    # risk
    "risk.var": {"returns": RETURNS["AAA"], "portfolio_value": 1_000_000},
    "risk.var_backtest": {"returns": RNG.normal(0, 0.01, 400).tolist(), "window": 100},
    "risk.drawdowns": {"returns": RETURNS["AAA"]},
    "risk.stress_test": {"portfolio": PORTFOLIO},
    "risk.portfolio_report": {"portfolio": PORTFOLIO},
    "risk.what_if": {"portfolio": PORTFOLIO, "trades": [{"symbol": "MSFT", "quantity": 20, "price": 400}]},
    "risk.credit": {"equity_value": 3e6, "equity_vol": 0.8, "debt_face": 1e7, "risk_free": 0.05},
    "risk.credit_scorecard": {"rows": SCORECARD_ROWS, "target": "bad", "features": ["util"], "bins": 4},
    "risk.population_stability": {"expected": RETURNS["AAA"], "actual": RETURNS["BBB"]},
    "risk.aggregate_loss": {"frequency": "poisson", "frequency_params": {"lam": 2}, "severity": "exponential",
                            "severity_params": {"scale": 1000}, "unit": 100, "max_units": 500},
    "risk.microfinance_portfolio": {"loans": [{"outstanding": 100, "days_overdue": 0}, {"outstanding": 50, "days_overdue": 40}]},
    # market
    "market.quote": {"symbol": "AAPL"},
    "market.history": {"symbol": "AAPL"},
    "market.indicators": {"symbol": "AAPL", "last": 30},
    "market.overview": {},
    "market.screen": {"symbols": ["AAPL", "MSFT", "JPM"]},
    "market.volatility_monitor": {"symbols": ["AAPL", "SPY"]},
    "market.equity_analysis": {"symbol": "AAPL"},
    "market.fx": {"pair": "EURUSD"},
    "market.crypto": {"symbol": "BTC-USD"},
    "market.commodity": {"symbol": "GLD"},
    # assistant
    "ai.query": {"question": "What is the RSI of AAPL?"},
    "ai.explain": {"term": "sharpe ratio"},
    "ai.sentiment": {"text": EARNINGS_TEXT},
    "ai.extract_metrics": {"text": EARNINGS_TEXT},
    "ai.summarize_report": {"text": EARNINGS_TEXT},
    "ai.earnings_call": {"transcript": "CEO: We delivered record revenue and expect continued growth. "
                                       "Analyst: What about margins? CFO: Margins were pressured by costs but should recover."},
    "ai.compare_companies": {"companies": [COMPANY, PEER]},
    "ai.anomalies": {"values": RETURNS["AAA"]},
    "ai.research_report": {"symbol": "AAPL"},
    "ai.ml_forecast": {"symbol": "SPY", "horizon": 5},
    # planning
    "planning.goal": {"name": "house", "target_amount": 50_000, "years": 5},
    "planning.retirement": {"initial_balance": 100_000, "annual_contribution": 10_000, "annual_withdrawal": 40_000,
                            "years_accumulation": 20, "years_decumulation": 25},
    "planning.loan": {"principal": 20_000, "annual_rate": 0.07, "years": 5},
    "planning.mortgage_affordability": {"annual_income": 120_000, "monthly_debts": 500, "rate": 0.065},
    "planning.advice": {"client": {"client_id": "c1", "age": 40, "annual_income": 100_000, "liquid_net_worth": 50_000,
                                   "investable_assets": 150_000, "monthly_expenses": 4000,
                                   "questionnaire": {"horizon": 4, "loss_tolerance": 3, "income_stability": 4, "experience": 3,
                                                     "liquidity_needs": 3},
                                   "goals": [{"name": "retire", "target_amount": 1_000_000, "years": 25}]}},
    "planning.transactions": {"transactions": TRANSACTIONS},
    "planning.insurance_needs": {"profile": {"age": 35, "annual_income": 80_000, "dependants": 2, "youngest_child_age": 4}},
    "planning.term_premium": {"age": 35, "face_amount": 500_000, "term_years": 20},
    "planning.education": {"goals": [{"child": "Ann", "child_age": 6, "annual_cost_today": 20_000}]},
    "planning.estate": {"assets": [{"name": "portfolio", "value": 15e6}, {"name": "home", "value": 3e6, "liquid": False}], "years": 5},
    "planning.household_simulation": {"plan": {"current_age": 50, "retirement_age": 65, "life_expectancy": 85, "salary": 90_000,
                                               "tax_deferred_assets": 400_000}, "paths": 100},
    "planning.social_security": {"full_benefit": 2000},
    "planning.refinance": {"balance": 300_000, "current_rate": 0.07, "remaining_months": 300, "new_rate": 0.055, "closing_costs": 4000},
    "planning.debt_consolidation": {"debts": [{"balance": 8000, "rate": 0.22, "payment": 250}, {"balance": 5000, "rate": 0.18, "payment": 200}],
                                    "rate": 0.11, "term_months": 48},
    "planning.credit_card": {"balance": 5000, "apr": 0.22, "fixed_payment": 200},
    "planning.income_tax": {"gross_income": 80_000, "schedule": {"brackets": [[0, 0.1], [20_000, 0.2]]}},
    "planning.net_worth": {"assets": [{"type": "cash", "value": 10_000}], "liabilities": [{"type": "credit_card", "balance": 2000}]},
    "planning.financial_independence": {"annual_expenses": 40_000, "current_assets": 200_000, "annual_savings": 30_000},
    "planning.savings_group": {"members": ["a", "b", "c"], "contribution": 100},
    "planning.equity_compensation": {"grants": [{"grant_type": "rsu", "shares": 1000, "grant_date": "2025-01-01"}], "share_price": 50,
                                     "as_of": "2026-06-01"},
    "planning.pension_lump_sum": {"lump_sum": 300_000, "annual_annuity": 20_000, "age": 65},
    "planning.fee_impact": {"amount": 100_000, "years": 20, "gross_return": 0.07, "ongoing_charge": 0.01},
    "planning.gig_earnings": {"trips": [{"fare": 12, "km": 9, "minutes": 25, "hour": 8}], "cost_per_km": 0.3},
    # corporate
    "corporate.receivables_aging": {"invoices": [{"invoice_id": "1", "counterparty": "A", "issue_date": "2026-01-01",
                                                  "due_date": "2026-01-31", "amount": 1000}], "as_of": "2026-03-01"},
    "corporate.payables_plan": {"bills": [{"vendor": "X", "amount": 1000, "due_date": "2026-05-30"}], "as_of": "2026-05-01",
                                "cash_available": 5000},
    "corporate.bank_reconciliation": {"bank_lines": [{"date": "2026-03-02", "amount": -500}], "ledger_lines": [{"date": "2026-03-01", "amount": -500}]},
    "corporate.subscription_metrics": {"events": [{"customer_id": f"c{i}", "month": f"2026-{m:02d}", "mrr": 100.0}
                                                  for i in range(10) for m in range(1, 7) if m <= 2 + i % 5]},
    "corporate.runway": {"cash": 1e6, "starting_mrr": 20_000, "mrr_growth": 0.05, "gross_margin": 0.8, "fixed_costs": 60_000},
    "corporate.financing_round": {"common_shares": {"founders": 8e6}, "pre_money": 20e6, "new_money": 5e6, "target_pool": 0.1},
    "corporate.exit_waterfall": {"exit_value": 5e7, "classes": [{"name": "common", "shares": 8e6, "is_preferred": False},
                                                                {"name": "A", "shares": 2e6, "invested": 5e6}]},
    "corporate.cvp": {"price": 50, "variable_cost": 30, "fixed_costs": 100_000},
    "corporate.price_elasticity": {"prices": [5, 6, 7, 8, 9, 10], "quantities": [500, 380, 300, 245, 205, 175], "marginal_cost": 3},
    "corporate.inventory_policy": {"annual_demand": 1200, "order_cost": 100, "holding_cost_per_unit": 6},
    "corporate.intermittent_demand": {"demand": [0, 0, 5, 0, 3, 0, 0, 0, 7, 0, 2, 0]},
    "corporate.customer_lifetime_value": {"transactions": CLV_TRANSACTIONS, "observation_end": "2026-01-31"},
    "corporate.activity_costing": {"activity_costs": {"setups": 1000}, "driver_volumes": {"setups": {"A": 1, "B": 3}},
                                   "direct_costs": {"A": 500, "B": 800}, "revenue": {"A": 2000, "B": 2500}},
    "corporate.store_economics": {"build_out_cost": 500_000, "opening_costs": 50_000, "annual_sales": 1.2e6, "gross_margin": 0.65,
                                  "occupancy_cost": 150_000, "labour_cost": 350_000, "other_operating_costs": 100_000},
    "corporate.project_risk": {"tasks": [{"name": "a", "optimistic": 1, "most_likely": 2, "pessimistic": 4},
                                         {"name": "b", "optimistic": 2, "most_likely": 3, "pessimistic": 6, "depends_on": ["a"]}],
                               "simulations": 500, "deadline": 6},
    "corporate.earned_value": {"budget_at_completion": 100_000, "planned_value": 50_000, "earned_value": 40_000, "actual_cost": 45_000},
    "corporate.covenant_forecast": {"projections": [{"ebitda": 100, "net_debt": 350, "interest": 25}],
                                    "covenants": {"max_leverage": ["max", 4.0]}},
    "corporate.factoring": {"invoice_amount": 100_000, "advance_rate": 0.85, "discount_fee_rate": 0.12, "days_outstanding": 45},
    "corporate.agent_float": {"transactions": [{"day": 1, "type": "deposit", "amount": 500}, {"day": 1, "type": "withdrawal", "amount": 800}]},
    "corporate.subscriber_survival": {"durations": [1, 2, 2, 3, 4, 5, 6, 6], "churned": [1, 1, 0, 1, 0, 1, 0, 1],
                                      "groups": ["a", "b", "a", "b", "a", "b", "a", "b"]},
    # system
    "system.operations": {},
    "system.reference_checks": {},
}


@pytest.fixture(scope="module")
def platform():
    c.reset_platform()
    return c.get_platform()


@pytest.fixture(scope="module")
def admin():
    return c.Principal("smoke-user", "smoke-org", [c.Role.ORG_ADMIN])


def test_every_operation_has_a_smoke_payload():
    registered = set(c.OPERATIONS)
    assert registered - set(PAYLOADS) == set(), "add payloads for new operations"
    assert set(PAYLOADS) - registered == set(), "remove payloads for deleted operations"


@pytest.mark.parametrize("name", sorted(PAYLOADS))
def test_operation_runs_and_serialises(name, platform, admin):
    out = platform.run(name, PAYLOADS[name], admin)
    assert out.result is not None
    encoded = json.dumps(c.to_jsonable(out.result), allow_nan=True, default=str)
    assert len(encoded) > 2


def test_scenario_rejects_unknown_model_inputs(platform, admin):
    with pytest.raises(c.ValidationError) as err:
        platform.run("quant.scenario", {"model": "gordon", "base_inputs": {"dividend": 2.0, "required_return": 0.09, "growth": 0.03},
                                        "scenarios": [{"name": "bear", "overrides": {"growth": 0.01}}]}, admin)
    assert err.value.details["unknown"] == ["dividend"]
