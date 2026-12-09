"""Hedging, overlays, changepoints, dividend screens and localisation helpers."""

import numpy as np
import pytest

import finvestiq.core as c


def test_hampel_flags_spikes_in_flat_and_noisy_series():
    flat = np.ones(21)
    flat[10] = 50.0
    out = c.hampel_filter(flat)
    assert out["outlier_indices"] == [10]
    assert out["cleaned"][10] == pytest.approx(1.0)

    rng = np.random.default_rng(3)
    noisy = rng.normal(0, 1, 200)
    noisy[[40, 120]] = [12.0, -15.0]
    out = c.hampel_filter(noisy, window=7, n_sigmas=4.0)
    assert {40, 120} <= set(out["outlier_indices"])
    assert len(out["outlier_indices"]) <= 6


def test_beta_and_duration_overlays():
    bh = c.beta_hedge(10e6, 1.2, 5000, 1.0, 0.0, 50)
    assert bh["hedge_notional"] == pytest.approx(-12e6)
    assert bh["units"] == pytest.approx(-12e6 / (5000 * 50))
    dur = c.duration_overlay(100e6, 5, 7, 80)
    assert dur["dv01_change"] == pytest.approx(100e6 * 2 * 1e-4)
    assert dur["contracts"] == pytest.approx(20_000 / 80)


def test_zero_cost_collar_premiums_offset():
    collar = c.zero_cost_collar(4000, 0.9, 0.5, 0.2)
    put = c.black_scholes_price(4000, collar["put_strike"], 0.5, 0.04, 0.2, "put", dividend=0.015)
    call = c.black_scholes_price(4000, collar["call_strike"], 0.5, 0.04, 0.2, "call", dividend=0.015)
    assert call == pytest.approx(put, rel=1e-6)
    assert collar["downside_floor"] == pytest.approx(-0.10)


def test_protective_put_cost_matches_black_scholes():
    out = c.protective_put_cost(1e6, 4000, 0.95, 1.0, 0.2)
    put = c.black_scholes_price(4000, 3800, 1.0, 0.04, 0.2, "put", dividend=0.015)
    assert float(out["put_price"]) == pytest.approx(put)
    assert float(out["total_cost"]) == pytest.approx(put * 1e6 / 4000)


def test_short_interest_and_currency_overlay_carry():
    si = c.short_interest_metrics(5e6, 50e6, 1e6)
    assert (si["short_pct_float"], si["days_to_cover"]) == pytest.approx((0.10, 5.0))
    ovl = c.currency_overlay({"EUR": 1e6, "JPY": 5e5}, {"EUR": 0.5, "JPY": 1.0}, {"EUR": -20, "JPY": -100})
    assert ovl["total_annual_carry"] == pytest.approx(0.5e6 * -0.002 + 0.5e6 * -0.01)


def test_binary_segmentation_finds_a_mean_shift():
    rng = np.random.default_rng(0)
    series = np.r_[np.zeros(60), np.full(60, 5.0)] + rng.normal(0, 1, 120)
    assert c.binary_segmentation(series) == [60]


def test_dividend_screens():
    profile = c.dividend_growth_profile([1.0, 1.05, 1.1025, 1.157625])
    assert profile["cagr"] == pytest.approx(0.05) and profile["growth_streak"] == 3 and profile["cuts"] == 0
    assert c.chowder_number(0.03, 0.07)["chowder"] == pytest.approx(10.0)
    assert c.yield_trap_screen(0.09, 1.2, 1.4, 4.0, -0.1, -0.3)["risk"] == "high"


def test_peer_statistics_and_signal_tilts():
    stats_ = c.peer_statistics({"a": 1, "b": 2, "c": 3, "d": 10})
    assert (stats_["median"], stats_["mean"], stats_["mad"]) == pytest.approx((2.5, 4.0, 1.0))
    tilts = c.portfolio_tilts_from_signals({"a": 0.5, "b": 0.5}, {"a": 2, "b": -2})
    assert tilts == pytest.approx({"a": 0.54, "b": 0.46})
    assert sum(tilts.values()) == pytest.approx(1.0)


def test_risk_budgets_are_met():
    res = c.risk_budget_allocation(np.diag([0.04, 0.01]), {"a": 0.5, "b": 0.5}, ["a", "b"])
    assert res.weights == pytest.approx({"a": 1 / 3, "b": 2 / 3}, abs=1e-6)
    assert res.risk_contributions == pytest.approx({"a": 0.5, "b": 0.5}, abs=1e-6)


@pytest.mark.parametrize("value,locale,expected", [(1234567.891, "de", "1.234.567,89"), (1234567.891, "en", "1,234,567.89")])
def test_localised_number_formatting_round_trips(value, locale, expected):
    text = c.format_number(value, 2, locale)
    assert text == expected
    assert c.parse_localized_number(text, locale) == pytest.approx(round(value, 2))


def test_formatting_helpers():
    assert c.format_percent(0.1234, 1, "en", signed=True) == "+12.3%"
    assert c.format_basis_points(0.0125) == "+125.0 bp"
    assert c.humanize_duration(3725) == "1h 2m"
