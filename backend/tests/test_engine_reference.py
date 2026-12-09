"""Reference values for instruments, accounting, DeFi, rates and credit models.

Every expectation is computed independently of the engine: closed forms written out here,
statutory tables, or SciPy distributions.
"""

import datetime as dt
import math

import numpy as np
import pytest
from scipy import stats

import finvestiq.core as c

# --- lending and mortgages -----------------------------------------------------------------------


def test_balloon_loan_matches_remaining_balance_formula():
    r = 0.06 / 12
    pmt = 100_000 * r / (1 - (1 + r) ** -360)
    balance_60 = 100_000 * (1 + r) ** 60 - pmt * ((1 + r) ** 60 - 1) / r
    out = c.balloon_loan(100_000, 0.06, 360, 60)
    assert out["monthly_payment"] == pytest.approx(pmt)
    assert out["balloon_payment"] == pytest.approx(balance_60, rel=1e-9)


def test_apr_with_no_fees_equals_note_rate():
    pmt = c.annuity_payment(10_000, 0.01, 12)
    assert c.apr_with_fees(10_000, pmt, 12, 0) == pytest.approx(0.12, abs=1e-9)
    assert c.apr_with_fees(10_000, pmt, 12, 300) > 0.12


def test_prepayment_shortens_term_consistently_with_nper():
    out = c.prepayment_savings(200_000, 0.06, 360, 200)
    pmt = c.annuity_payment(200_000, 0.005, 360)
    assert out["new_term_months"] == math.ceil(c.number_of_payments(200_000, 0.005, pmt + 200))
    assert out["months_saved"] == 360 - out["new_term_months"]
    assert out["interest_saved"] > 0


def test_psa_benchmark_and_single_monthly_mortality():
    assert c.psa_cpr(15) == pytest.approx(0.03)
    assert c.psa_cpr(30) == pytest.approx(0.06)
    assert c.psa_cpr(200) == pytest.approx(0.06)
    assert c.psa_cpr(10, 200) == pytest.approx(0.04)
    assert c.smm_from_cpr(0.06) == pytest.approx(1 - 0.94 ** (1 / 12))


def test_mbs_cash_flows_return_all_principal():
    out = c.mbs_cash_flows(1_000_000, 0.065, 0.06, 360, psa_speed=150)
    flows = out["cash_flows"]
    principal = sum(f["scheduled_principal"] + f["prepayment"] for f in flows)
    assert principal == pytest.approx(1_000_000, rel=1e-6)
    # Discounting a pass-through at its own pass-through rate returns par.
    assert c.mbs_price(flows, 0.06) == pytest.approx(1_000_000, rel=1e-6)
    assert 0 < out["weighted_average_life"] < 30


# --- insurance -------------------------------------------------------------------------------------


def test_chain_ladder_hand_example():
    out = c.chain_ladder([[100, 150, 175], [110, 165, np.nan], [120, np.nan, np.nan]])
    assert out["development_factors"] == pytest.approx([315 / 210, 175 / 150])
    assert out["ultimate"] == pytest.approx([175, 165 * 175 / 150, 120 * 1.5 * 175 / 150])
    assert out["total_reserve"] == pytest.approx(117.5)


def test_combined_ratio_definitions():
    out = c.combined_ratio(60, 10, 25, 100)
    assert (out["loss_ratio"], out["expense_ratio"], out["combined_ratio"]) == pytest.approx((0.70, 0.25, 0.95))
    assert out["underwriting_margin"] == pytest.approx(0.05)


# --- calendars -------------------------------------------------------------------------------------


@pytest.mark.parametrize("year,easter", [(2024, dt.date(2024, 3, 31)), (2025, dt.date(2025, 4, 20)), (2026, dt.date(2026, 4, 5)),
                                         (2038, dt.date(2038, 4, 25))])
def test_easter_dates(year, easter):
    assert c.easter_sunday(year) == easter


def test_nyse_holidays_2025():
    expected = {dt.date(2025, 1, 1), dt.date(2025, 1, 20), dt.date(2025, 2, 17), dt.date(2025, 4, 18), dt.date(2025, 5, 26),
                dt.date(2025, 6, 19), dt.date(2025, 7, 4), dt.date(2025, 9, 1), dt.date(2025, 11, 27), dt.date(2025, 12, 25)}
    assert set(c.nyse_holidays(2025)) == expected


# --- position sizing --------------------------------------------------------------------------------


def test_kelly_and_fixed_fractional_sizing():
    assert c.kelly_fraction(0.6, 1.0) == pytest.approx(0.2)
    assert c.kelly_fraction(0.55, 2.0, fraction=0.5) == pytest.approx(0.5 * (0.55 - 0.45 / 2))
    out = c.fixed_fractional_size(100_000, 0.01, 50, 45)
    assert out["shares"] == 200 and out["risk_amount"] == pytest.approx(1000)


# --- exotic options -----------------------------------------------------------------------------------


def test_digital_call_closed_form():
    s, k, t, r, v = 100, 100, 1, 0.05, 0.2
    d2 = (math.log(s / k) + (r - v * v / 2) * t) / (v * math.sqrt(t))
    assert c.digital_option_price(s, k, t, r, v) == pytest.approx(math.exp(-r * t) * stats.norm.cdf(d2))
    call = c.digital_option_price(s, k, t, r, v, "call")
    put = c.digital_option_price(s, k, t, r, v, "put")
    assert call + put == pytest.approx(math.exp(-r * t))


def test_barrier_in_out_parity():
    args = dict(spot=100, strike=100, barrier=90, t=1, rate=0.05, vol=0.25)
    out = c.barrier_option_price(**args, kind="down-and-out")
    knock_in = c.barrier_option_price(**args, kind="down-and-in")
    vanilla = c.black_scholes_price(100, 100, 1, 0.05, 0.25, "call")
    assert out + knock_in == pytest.approx(vanilla, rel=1e-9)


# --- accounting ---------------------------------------------------------------------------------------


def test_depreciation_methods_reach_salvage():
    for method in ("straight_line", "double_declining", "sum_of_years"):
        rows = c.depreciation_schedule(10_000, 1_000, 5, method)
        assert rows[-1]["book_value"] == pytest.approx(1_000)
        assert sum(r["depreciation"] for r in rows) == pytest.approx(9_000)
    syd = c.depreciation_schedule(10_000, 1_000, 5, "sum_of_years")
    assert syd[0]["depreciation"] == pytest.approx(9_000 * 5 / 15)
    assert c.depreciation_schedule(10_000, 1_000, 5)[0]["depreciation"] == pytest.approx(1_800)


def test_inventory_costing_methods():
    purchases = [(10, 5.0), (10, 6.0)]
    assert c.inventory_costing(purchases, 15, "fifo")["cogs"] == pytest.approx(10 * 5 + 5 * 6)
    assert c.inventory_costing(purchases, 15, "lifo")["cogs"] == pytest.approx(10 * 6 + 5 * 5)
    assert c.inventory_costing(purchases, 15, "weighted_average")["cogs"] == pytest.approx(15 * 5.5)


def test_lease_liability_is_present_value_of_payments():
    out = c.lease_liability_schedule(1000, 0.05, 5)
    assert out["initial_liability"] == pytest.approx(1000 * (1 - 1.05 ** -5) / 0.05)
    assert out["schedule"][-1]["closing_liability"] == pytest.approx(0.0, abs=1e-6)


def test_effective_interest_amortises_premium_to_par():
    rows = c.effective_interest_amortization(1000, 0.05, 1043.29, 5)
    assert rows[-1]["carrying_value"] == pytest.approx(1000, abs=0.01)
    assert all(r["interest_income"] < r["coupon"] for r in rows)


def test_revenue_recognition_is_ratable():
    rows = c.revenue_recognition_schedule(12_000, "2026-01-01", 12)
    assert [r["revenue"] for r in rows] == pytest.approx([1000.0] * 12)
    assert rows[-1]["deferred_revenue"] == pytest.approx(0.0)


# --- decentralised finance ------------------------------------------------------------------------------


def test_constant_product_amm_and_impermanent_loss():
    swap = c.constant_product_swap(1000, 1000, 100, fee=0.0)
    assert swap["amount_out"] == pytest.approx(1000 * 100 / 1100)
    assert c.impermanent_loss(4.0) == pytest.approx(2 * math.sqrt(4) / 5 - 1)
    assert c.impermanent_loss(1.0) == pytest.approx(0.0)


def test_lending_health_and_liquidation_price():
    assert c.health_factor(150, 100, 0.8)["health_factor"] == pytest.approx(1.2)
    assert c.liquidation_price(10, 8000, 0.8) == pytest.approx(8000 / (10 * 0.8))
    assert c.staking_yield(0.05, 365)["apy"] == pytest.approx((1 + 0.05 / 365) ** 365 - 1)


# --- treasury ---------------------------------------------------------------------------------------------


def test_multilateral_netting_reduces_flows():
    out = c.multilateral_netting([("A", "B", 100), ("B", "C", 100), ("C", "A", 50)])
    assert out["net_positions"] == pytest.approx({"A": -50, "B": 0, "C": 50})
    assert out["gross_flows"] == 250 and out["net_flows"] == 50
    assert out["reduction"] == pytest.approx(0.8)


# --- short-rate models and utility --------------------------------------------------------------------------


def test_vasicek_and_cir_closed_forms():
    r0, k, th, s, t = 0.03, 0.5, 0.05, 0.01, 5.0
    b = (1 - math.exp(-k * t)) / k
    ln_a = (th - s * s / (2 * k * k)) * (b - t) - s * s * b * b / (4 * k)
    assert c.vasicek_yield(r0, k, th, s, t) == pytest.approx((-ln_a + b * r0) / t)
    sig = 0.05
    h = math.sqrt(k * k + 2 * sig * sig)
    denom = 2 * h + (k + h) * (math.exp(h * t) - 1)
    a = (2 * h * math.exp((k + h) * t / 2) / denom) ** (2 * k * th / sig ** 2)
    bb = 2 * (math.exp(h * t) - 1) / denom
    assert c.cir_zero_coupon_price(r0, k, th, sig, t) == pytest.approx(a * math.exp(-bb * r0))


def test_utility_and_merton_share():
    assert c.certainty_equivalent([50, 150], 1) == pytest.approx(math.sqrt(50 * 150))
    assert c.certainty_equivalent([50, 150], 2) == pytest.approx(1 / np.mean([1 / 50, 1 / 150]))
    assert c.merton_optimal_share(0.05, 0.2, 2) == pytest.approx(0.05 / (2 * 0.04))


def test_numerical_integration():
    assert c.simpson_integrate(math.sin, 0, math.pi) == pytest.approx(2.0, abs=1e-8)
    assert c.gauss_legendre_integrate(np.exp, 0, 1) == pytest.approx(math.e - 1, abs=1e-12)


# --- retirement rules and deals ------------------------------------------------------------------------------


def test_required_minimum_distribution_uses_uniform_lifetime_table():
    assert c.required_minimum_distribution(100_000, 75)["rmd"] == pytest.approx(100_000 / 24.6)
    assert c.required_minimum_distribution(100_000, 80)["distribution_period"] == pytest.approx(20.2)


def test_exchange_ratio_and_social_security_breakeven():
    deal = c.exchange_ratio_analysis(50, 20, 0.3, 100, 50)
    assert deal["exchange_ratio"] == pytest.approx(26 / 50)
    assert deal["target_ownership"] == pytest.approx(26 / 126)
    assert c.social_security_breakeven(1400, 2480, 62, 70) == pytest.approx(70 + 1400 * 96 / (1080 * 12))


# --- credit -----------------------------------------------------------------------------------------------------


def test_hazard_survival_and_cds_spread():
    assert c.hazard_rate_from_spread(0.012, 0.4) == pytest.approx(0.02)
    assert c.survival_probability(0.02, 5) == pytest.approx(math.exp(-0.1))
    assert c.cumulative_default_probability(0.02, 5) == pytest.approx(1 - math.exp(-0.1))
    assert c.cds_par_spread(0.02, 0.4, 0.03, 5)["par_spread"] == pytest.approx(0.02 * 0.6, rel=1e-4)


def test_basel_irb_correlation_and_capital():
    pd_ = 0.01
    w = (1 - math.exp(-50 * pd_)) / (1 - math.exp(-50))
    rho = 0.12 * w + 0.24 * (1 - w)
    assert c.basel_corporate_correlation(pd_) == pytest.approx(rho)
    out = c.vasicek_portfolio_loss(pd_, rho, 0.999, 0.45)
    wcdr = stats.norm.cdf((stats.norm.ppf(pd_) + math.sqrt(rho) * stats.norm.ppf(0.999)) / math.sqrt(1 - rho))
    assert out["worst_case_default_rate"] == pytest.approx(wcdr)
    assert out["unexpected_loss_capital"] == pytest.approx(0.45 * (wcdr - pd_))


def test_merton_model_satisfies_its_own_equations():
    e, se, d, r, t = 3e6, 0.8, 1e7, 0.05, 1.0
    out = c.merton_distance_to_default(e, se, d, r, t)
    v, sv = out["asset_value"], out["asset_volatility"]
    d1 = (math.log(v / d) + (r + sv * sv / 2) * t) / (sv * math.sqrt(t))
    d2 = d1 - sv * math.sqrt(t)
    assert v * stats.norm.cdf(d1) - d * math.exp(-r * t) * stats.norm.cdf(d2) == pytest.approx(e, rel=1e-6)
    assert stats.norm.cdf(d1) * sv * v == pytest.approx(se * e, rel=1e-6)


def test_expected_loss_and_rates_identities():
    out = c.portfolio_expected_loss([100, 200], [0.01, 0.02], [0.5, 0.4])
    assert out["expected_loss"] == pytest.approx(100 * 0.01 * 0.5 + 200 * 0.02 * 0.4)
    assert c.futures_fair_value(100, 0.05, 0.02, 1) == pytest.approx(100 * math.exp(0.03))
    assert c.convexity_adjustment(0.05, 0.01, 1, 1.25) == pytest.approx(0.05 - 0.5 * 0.0001 * 1.25)
    w = c.immunization_weights(5, 2, 10)
    assert 2 * w["short_weight"] + 10 * w["long_weight"] == pytest.approx(5)


def test_bond_ladder_maturity_values():
    rungs = c.bond_ladder(100_000, 1, 5, {1: 0.03, 2: 0.035, 3: 0.04, 4: 0.042, 5: 0.045})
    assert [r["investment"] for r in rungs] == pytest.approx([20_000] * 5)
    assert rungs[1]["maturity_value"] == pytest.approx(20_000 * 1.035 ** 2)


def test_composite_and_fund_overlap():
    assert c.composite_return({"x": 0.1, "y": 0.0}, {"x": 100, "y": 300}) == pytest.approx(0.025)
    assert c.fund_overlap({"a": 0.5, "b": 0.5}, {"a": 0.3, "c": 0.7})["overlap"] == pytest.approx(0.3)
    out = c.beta_binomial_hit_rate(6, 10)
    assert out["posterior_mean"] == pytest.approx(7 / 12)
    assert out["probability_above_half"] == pytest.approx(1 - stats.beta(7, 5).cdf(0.5))
