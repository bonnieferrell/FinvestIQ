"""Statistics, macro, corporate finance and banking formulas checked against SciPy, statsmodels and closed forms."""

import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

import finvestiq.core as c

RNG = np.random.default_rng(0)
A = RNG.normal(0.1, 1.0, 50)
B = RNG.normal(0.4, 1.5, 60)


# --- probability and hypothesis tests -------------------------------------------------------------


def test_probability_of_loss_normal_and_lognormal():
    assert c.probability_of_loss(0.08, 0.2, 1.0, lognormal=False) == pytest.approx(stats.norm.cdf(-0.08 / 0.2))
    mu_log = math.log(1.08) - 0.5 * math.log(1 + (0.2 / 1.08) ** 2)
    sigma_log = math.sqrt(math.log(1 + (0.2 / 1.08) ** 2))
    assert c.probability_of_loss(0.08, 0.2, 1.0) == pytest.approx(stats.norm.cdf(-mu_log / sigma_log), abs=0.02)
    assert c.normal_probability(0, 1, below=-1.96) == pytest.approx(stats.norm.cdf(-1.96))


def test_quantile_adjustments_reduce_to_their_base_cases():
    assert c.cornish_fisher_quantile(0.01, 0, 0) == pytest.approx(stats.norm.ppf(0.01))
    dof = 5
    assert c.student_t_scaled_quantile(0.01, dof) == pytest.approx(stats.t.ppf(0.01, dof) * math.sqrt((dof - 2) / dof))
    assert c.cornish_fisher_quantile(0.01, -1.0, 3.0) < stats.norm.ppf(0.01)


def test_t_tests_match_scipy():
    one = c.t_test_mean(A)
    ref = stats.ttest_1samp(A, 0.0)
    assert (one.statistic, one.p_value) == pytest.approx((ref.statistic, ref.pvalue))
    welch = c.t_test_two_sample(A, B)
    ref = stats.ttest_ind(A, B, equal_var=False)
    assert (welch.statistic, welch.p_value) == pytest.approx((ref.statistic, ref.pvalue))


def test_nonparametric_and_variance_tests_match_scipy():
    mw = c.mann_whitney_test(A, B)
    assert mw.p_value == pytest.approx(stats.mannwhitneyu(A, B, alternative="two-sided").pvalue)
    f = c.f_test_variances(A, B)
    ratio = np.var(A, ddof=1) / np.var(B, ddof=1)
    p = 2 * min(stats.f.cdf(ratio, 49, 59), stats.f.sf(ratio, 49, 59))
    assert (f.statistic, f.p_value) == pytest.approx((ratio, p))
    anova = c.anova_oneway(A, B, A + 0.5)
    ref = stats.f_oneway(A, B, A + 0.5)
    assert (anova.statistic, anova.p_value) == pytest.approx((ref.statistic, ref.pvalue))


def test_chi_square_independence_matches_scipy():
    table = [[10, 20], [30, 25]]
    out = c.chi_square_independence(table)
    chi2, p, dof, _ = stats.chi2_contingency(table)
    assert (out.statistic, out.p_value, out.extra["dof"]) == pytest.approx((chi2, p, dof))


@pytest.mark.parametrize("method", ["holm", "bonferroni"])
def test_multiple_testing_adjustments_match_statsmodels(method):
    pvals = [0.01, 0.04, 0.03, 0.2]
    assert c.multiple_testing_adjust(pvals, method) == pytest.approx(list(multipletests(pvals, method=method)[1]))


# --- covariance and volatility --------------------------------------------------------------------


def test_covariance_correlation_round_trip():
    returns = RNG.normal(0, 0.01, (200, 3)) @ np.array([[1, 0.3, 0.1], [0, 1, 0.4], [0, 0, 1]])
    cov = c.sample_covariance(returns)
    corr = c.correlation_from_covariance(cov)
    assert corr == pytest.approx(np.corrcoef(returns, rowvar=False))
    assert c.covariance_from_correlation(corr, np.sqrt(np.diag(cov))) == pytest.approx(cov)


def test_parkinson_range_volatility():
    high = np.array([101.0, 102.0, 103.0])
    low = np.array([99.0, 100.0, 101.0])
    expected = math.sqrt(np.mean(np.log(high / low) ** 2) / (4 * math.log(2)) * 252)
    assert c.parkinson_volatility(high, low, "daily") == pytest.approx(expected)


def test_t_copula_tail_dependence_formula():
    rho, nu = 0.5, 4
    expected = 2 * stats.t.cdf(-math.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)
    assert c.t_copula_tail_dependence(rho, nu) == pytest.approx(expected)


# --- macro --------------------------------------------------------------------------------------------


def test_macro_identities():
    assert c.breakeven_inflation(0.045, 0.02) == pytest.approx(1.045 / 1.02 - 1)
    assert c.real_interest_rate(0.05, 0.03) == pytest.approx(1.05 / 1.03 - 1)
    assert c.taylor_rule_rate(0.005, 0.04, 0.02, -0.01) == pytest.approx(0.005 + 0.04 + 0.5 * 0.02 - 0.5 * 0.01)
    assert c.okun_output_gap(5.0, 4.0) == pytest.approx(-2.0)
    assert c.recession_probability_from_spread(-0.005) == pytest.approx(stats.norm.cdf(-0.5333 - 0.633 * -0.5))


# --- corporate finance -----------------------------------------------------------------------------------


def test_trade_credit_cost_two_ten_net_thirty():
    out = c.trade_credit_cost(0.02, 10, 30)
    assert out["nominal_annual_cost"] == pytest.approx(0.02 / 0.98 * 365 / 20)
    assert out["effective_annual_cost"] == pytest.approx((1 + 0.02 / 0.98) ** (365 / 20) - 1)


def test_modigliani_miller_with_taxes():
    out = c.modigliani_miller(1000, 400, 0.25)
    assert out["tax_shield_value"] == pytest.approx(100)
    assert out["levered_value"] == pytest.approx(1100)
    assert c.levered_cost_of_equity_mm(0.10, 0.05, 0.5, 0.25) == pytest.approx(0.10 + (0.10 - 0.05) * 0.75 * 0.5)


def test_venture_capital_method_with_dilution():
    out = c.venture_capital_method(100e6, 10, 2e6, [0.2, 0.2])
    assert out["ownership_at_exit"] == pytest.approx(2e6 * 10 / 100e6)
    assert out["ownership_at_close"] == pytest.approx(0.2 / 0.64)
    assert out["post_money"] == pytest.approx(2e6 / (0.2 / 0.64))


def test_price_volume_mix_and_breakeven():
    mix = c.price_volume_mix(10, 100, 11, 90)
    assert (mix["price_effect"], mix["volume_effect"], mix["total_variance"]) == (90, -100, -10)
    assert c.breakeven_analysis(1000, 10, 6)["breakeven_units"] == pytest.approx(250)


def test_debt_avalanche_never_costs_more_than_snowball():
    debts = [{"name": "card", "balance": 5000, "rate": 0.2, "min_payment": 100},
             {"name": "car", "balance": 2000, "rate": 0.05, "min_payment": 50}]
    avalanche = c.debt_payoff_plan(debts, 500, "avalanche")
    snowball = c.debt_payoff_plan(debts, 500, "snowball")
    assert avalanche["completed"] and snowball["completed"]
    assert avalanche["total_interest"] < snowball["total_interest"]


def test_progressive_tax_functions_agree():
    legacy = c.progressive_tax(85_000, [(11_925, 0.10), (48_475, 0.12), (103_350, 0.22)])
    schedule = c.TaxSchedule.from_pairs("t", [(0, 0.10), (11_925, 0.12), (48_475, 0.22)])
    assert legacy["tax"] == pytest.approx(c.schedule_tax(85_000, schedule)["tax"]) == pytest.approx(13_614.0)


# --- real estate and banking ------------------------------------------------------------------------------


def test_real_estate_income_and_valuation():
    noi = c.net_operating_income(1e6, 0.05, 0.35, 20_000)
    assert noi["effective_gross_income"] == pytest.approx(1e6 * 0.95 + 20_000)
    assert noi["noi"] == pytest.approx(noi["effective_gross_income"] * 0.65)
    assert c.cap_rate_valuation(500_000, 0.05) == pytest.approx(10e6)
    assert c.debt_yield(500_000, 5e6) == pytest.approx(0.10)


def test_bank_ratios_follow_basel_haircuts():
    assert c.net_interest_margin(500, 200, 10_000) == pytest.approx(0.03)
    lcr = c.liquidity_coverage_ratio(100, 50, 40, 150)
    assert lcr["hqla"] == pytest.approx(100 + 50 * 0.85 + 40 * 0.5)
    assert lcr["lcr"] == pytest.approx(162.5 / 150) and lcr["compliant"]


def test_index_turnover_and_execution_schedules():
    assert c.index_turnover({"a": 0.5, "b": 0.5}, {"a": 0.3, "b": 0.4, "c": 0.3}) == pytest.approx(0.3)
    assert c.twap_schedule(1000, 4) == pytest.approx([250.0] * 4)
    assert sum(c.vwap_schedule(1000, [1, 2, 3, 4])) == pytest.approx(1000)
