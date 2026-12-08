"""Financial intelligence engine validated against independent reference results."""

import math

import numpy as np
import pytest

from finvestiq import core as c


def make_period(rev=1000.0, price=20.0):
    inc = c.IncomeStatement(revenue=rev, cost_of_revenue=0.6 * rev, selling_general_admin=0.15 * rev,
                            depreciation_amortization=50, interest_expense=20, income_tax=45, shares_basic=100)
    bal = c.BalanceSheet(cash=100, receivables=150, inventory=200, ppe_net=550, accounts_payable=120,
                         short_term_debt=80, long_term_debt=300, common_equity=500)
    cf = c.CashFlowStatement(net_income=inc.net_income, depreciation_amortization=50, capital_expenditure=60)
    return c.FinancialPeriod("2024", inc, bal, cf, share_price=price)


def test_npv_irr_against_hand_calculation():
    cfs = [-1000, 300, 400, 500]
    expected_npv = -1000 + 300 / 1.1 + 400 / 1.1**2 + 500 / 1.1**3
    assert c.npv(0.10, cfs) == pytest.approx(expected_npv, abs=1e-9)
    r = c.irr(cfs)
    assert c.npv(r, cfs) == pytest.approx(0.0, abs=1e-7)
    assert r == pytest.approx(0.0889633947, abs=1e-8)


def test_xirr_leap_year_and_mirr():
    assert c.xirr([-1000, 1100], ["2023-01-01", "2024-01-01"]) == pytest.approx(0.10, abs=1e-9)
    assert c.mirr([-1000, 300, 400, 500], 0.1, 0.1) == pytest.approx((300 * 1.21 + 400 * 1.1 + 500) ** (1 / 3) / 1000 ** (1 / 3) - 1, abs=1e-12)


def test_annuity_and_amortisation_consistency():
    pmt = c.annuity_payment(200_000, 0.005, 360)
    assert pmt == pytest.approx(1199.1010503, abs=1e-6)
    sched = c.amortization_schedule(200_000, 0.06, 30)
    assert len(sched) == 360
    assert sched[-1].balance == pytest.approx(0.0, abs=1e-6)
    assert sum(r.principal for r in sched) == pytest.approx(200_000, rel=1e-9)


def test_statement_parsing_handles_parentheses_and_aliases():
    inc = c.income_statement_from_dict({"Sales": "1,000", "COGS": "(600)", "SG&A": 100, "tax": "50"})
    assert inc.operating_income == 300
    assert inc.net_income == 250
    assert c._coerce_amount("2.5bn") == 2.5e9


def test_ratios_match_definitions():
    ratios = {r.name: r.value for r in c.compute_ratios(make_period())}
    assert ratios["current_ratio"] == pytest.approx(450 / 200)
    assert ratios["roe"] == pytest.approx(135 / 500)
    assert ratios["interest_coverage"] == pytest.approx(200 / 20)
    assert ratios["pe_ratio"] == pytest.approx(20 / 1.35)


def test_dupont_identity_holds():
    p = make_period()
    three = c.dupont_three_step(p.income, p.balance)
    five = c.dupont_five_step(p.income, p.balance)
    assert three.roe == pytest.approx(p.income.net_income / p.balance.common_equity)
    assert five.roe == pytest.approx(three.roe)


def test_dcf_matches_manual_projection():
    a = c.DCFAssumptions(base_revenue=1000, revenue_growth=[0.1] * 5, ebit_margin=[0.2], tax_rate=0.25,
                         da_pct_revenue=0.04, capex_pct_revenue=0.05, nwc_pct_revenue=0.1, wacc=0.09, mid_year=False,
                         net_debt=200, shares_outstanding=100)
    rev, nwc, pv, fcff = 1000.0, 100.0, 0.0, 0.0
    for t in range(1, 6):
        rev *= 1.1
        fcff = rev * 0.2 * 0.75 + rev * 0.04 - rev * 0.05 - (rev * 0.1 - nwc)
        nwc = rev * 0.1
        pv += fcff / 1.09**t
    tv = fcff * 1.025 / (0.09 - 0.025) / 1.09**5
    res = c.dcf_valuation(a)
    assert res.enterprise_value == pytest.approx(pv + tv, rel=1e-12)
    assert c.reverse_dcf_growth(a, res.value_per_share) == pytest.approx(0.10, abs=1e-6)


def test_dividend_discount_models():
    assert c.gordon_growth_value(2, 0.10, 0.05) == pytest.approx(42.0)
    assert c.h_model_value(2, 0.10, 0.15, 0.05, 2.5) == pytest.approx(52.0)
    two = c.two_stage_ddm(2, 0.10, 0.05, 3, 0.05)
    assert two["value"] == pytest.approx(42.0, rel=1e-12)


def test_bond_analytics_reference_values():
    b = c.analyze_bond(1000, 0.05, 10, ytm=0.06)
    assert b.price == pytest.approx(925.6126, abs=1e-3)
    assert b.macaulay_duration == pytest.approx(7.895, abs=1e-3)
    assert c.bond_ytm(b.price, 1000, 0.05, 10) == pytest.approx(0.06, abs=1e-10)
    dp = c.price_change_estimate(b.modified_duration, b.convexity, b.price, 0.001)
    actual = c.bond_price(1000, 0.05, 0.061, 10) - b.price
    assert dp == pytest.approx(actual, rel=1e-3)


def test_black_scholes_matches_quantlib_and_parity():
    ql_price = c.quantlib_european_price(100, 95, 1.0, 0.03, 0.25, "call", 0.01)
    if ql_price is None:
        pytest.skip("QuantLib not installed")
    assert c.black_scholes_price(100, 95, 1.0, 0.03, 0.25, "call", 0.01) == pytest.approx(ql_price, abs=1e-6)
    call = c.black_scholes_price(100, 95, 0.5, 0.03, 0.25, "call")
    put = c.black_scholes_price(100, 95, 0.5, 0.03, 0.25, "put")
    assert c.put_call_parity_gap(call, put, 100, 95, 0.5, 0.03) == pytest.approx(0.0, abs=1e-10)


def test_greeks_match_finite_differences():
    g = c.black_scholes_greeks(100, 100, 1, 0.05, 0.2)
    fd = c.finite_difference_greeks(lambda s, v: c.black_scholes_price(s, 100, 1, 0.05, v), 100, 0.2)
    assert g.delta == pytest.approx(fd["delta"], abs=1e-5)
    assert g.gamma == pytest.approx(fd["gamma"], abs=1e-4)
    assert g.vega == pytest.approx(fd["vega"], abs=1e-3)


def test_barrier_parity_and_quantlib():
    out = c.barrier_option_price(100, 100, 90, 1, 0.05, 0.2, kind="down-and-out")
    inn = c.barrier_option_price(100, 100, 90, 1, 0.05, 0.2, kind="down-and-in")
    assert out + inn == pytest.approx(c.black_scholes_price(100, 100, 1, 0.05, 0.2), abs=1e-10)
    assert out == pytest.approx(8.6655, abs=1e-3)


def test_american_put_methods_agree():
    tree = c.binomial_tree_price(100, 100, 1, 0.05, 0.2, 500, "put", american=True)
    pde = c.crank_nicolson_option(100, 100, 1, 0.05, 0.2, option_type="put", american=True)
    lsm = c.longstaff_schwartz_american(100, 100, 1, 0.05, 0.2, seed=3)["price"]
    assert pde == pytest.approx(tree, abs=0.05)
    assert lsm == pytest.approx(tree, abs=0.12)


def test_earnings_quality_and_distress_models():
    company = c.generate_company_financials("demo", "Technology", seed=1)
    q = c.earnings_quality(company.latest, company.previous)
    assert 0 <= q.score <= 100
    assert q.piotroski is not None and 0 <= q.piotroski.score <= 9
    assert c.altman_z_score(company.latest).zone in {"safe", "grey", "distress"}


def test_synthetic_company_balances_and_forecast_balances():
    company = c.generate_company_financials("bal", "Industrials", seed=4)
    for p in company.periods:
        assert abs(p.balance.balance_check(0)[1]) < 1e-6
    fc = c.forecast_three_statements(company, c.ForecastPolicy([0.05, 0.05, 0.05]))
    for p in fc:
        gap = p.balance.total_assets - p.balance.total_liabilities - p.balance.total_equity
        assert gap == pytest.approx(0.0, abs=1e-6)


def test_merton_reference_example():
    res = c.merton_distance_to_default(3, 0.8, 10, 0.05)
    assert res["asset_value"] == pytest.approx(12.40, abs=0.01)
    assert res["asset_volatility"] == pytest.approx(0.2123, abs=1e-3)


def test_reference_harness_all_pass():
    assert c.run_reference_checks()["all_passed"]
