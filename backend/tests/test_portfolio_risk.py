"""Portfolio optimisation and risk engine tests."""

import numpy as np
import pandas as pd
import pytest

from finvestiq import core as c

MU = np.array([0.08, 0.10, 0.12, 0.07])
VOL = np.array([0.15, 0.20, 0.25, 0.10])
CORR = np.array([[1, 0.3, 0.2, 0.1], [0.3, 1, 0.4, 0.2], [0.2, 0.4, 1, 0.1], [0.1, 0.2, 0.1, 1]])
COV = CORR * np.outer(VOL, VOL)
FREE = c.OptimizationConstraints(long_only=False, min_weight=-5, max_weight=5)


def test_minimum_variance_matches_closed_form():
    res = c.minimum_variance_portfolio(COV, constraints=FREE)
    assert np.allclose(list(res.weights.values()), c.global_minimum_variance_closed_form(COV), atol=1e-5)


def test_max_sharpe_matches_tangency():
    res = c.maximum_sharpe_portfolio(MU, COV, constraints=FREE, risk_free=0.03)
    assert np.allclose(list(res.weights.values()), c.tangency_portfolio_closed_form(MU, COV, 0.03), atol=1e-4)


def test_long_only_constraints_respected():
    res = c.maximum_sharpe_portfolio(MU, COV, constraints=c.OptimizationConstraints(max_weight=0.4))
    w = np.array(list(res.weights.values()))
    assert w.min() >= -1e-9 and w.max() <= 0.4 + 1e-6 and w.sum() == pytest.approx(1.0)


def test_risk_parity_equalises_contributions():
    res = c.risk_parity_portfolio(COV)
    assert np.allclose(list(res.risk_contributions.values()), 0.25, atol=1e-6)


def test_frontier_is_monotone():
    f = c.efficient_frontier(MU, COV, n_points=12)
    vols = [p.volatility for p in f.points]
    rets = [p.expected_return for p in f.points]
    assert all(b >= a - 1e-6 for a, b in zip(rets, rets[1:]))
    assert all(b >= a - 1e-6 for a, b in zip(vols, vols[1:]))
    assert f.maximum_sharpe.sharpe_ratio >= max(p.sharpe_ratio for p in f.points) - 1e-4


def test_black_litterman_without_views_returns_market():
    names = ["A", "B", "C", "D"]
    w = np.array([0.4, 0.3, 0.2, 0.1])
    bl = c.black_litterman(COV, w, [], names=names)
    assert np.allclose(list(bl.weights.values()), w)
    bl_view = c.black_litterman(COV, w, [c.InvestorView({"A": 1}, 0.15, 1.0)], names=names)
    assert bl_view.posterior_returns["A"] == pytest.approx(0.15, abs=1e-8)


def test_hrp_weights_sum_to_one_and_positive():
    res = c.hierarchical_risk_parity(COV)
    w = np.array(list(res.weights.values()))
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()


def test_parametric_var_exact():
    v = c.parametric_var(mean=0, std=0.01, confidence=0.99)
    assert v.var == pytest.approx(0.0232634787, abs=1e-9)
    assert v.expected_shortfall == pytest.approx(0.0266521422, abs=1e-9)


def test_historical_var_and_component_var(rng):
    r = rng.normal(0, 0.01, 20_000)
    assert c.historical_var(r, 0.99).var == pytest.approx(0.0233, abs=0.0015)
    comp = c.portfolio_var_components([0.6, 0.4], np.array([[4e-4, 1e-4], [1e-4, 9e-4]]), 0.99, 1e6)
    assert sum(comp["component_var"].values()) == pytest.approx(comp["portfolio_var"])


def test_kupiec_accepts_correct_model(rng):
    r = rng.normal(0, 0.01, 2500)
    bt = c.backtest_var_model(r, window=500, confidence=0.99, method="parametric")
    assert not bt["kupiec"].reject_null
    assert c.basel_traffic_light(11)["zone"] == "red"


def test_drawdown_reference():
    dd = c.max_drawdown([0.1, -0.2, 0.05, 0.2, -0.05])
    assert dd["max_drawdown"] == pytest.approx(-0.2)
    assert (dd["peak_index"], dd["trough_index"], dd["recovery_index"]) == (1, 2, 4)


def test_stress_test_and_reverse_stress():
    pf = c.Portfolio("p", [c.Holding("AAPL", 100, 200, "equity", "Technology", beta=1.2),
                           c.Holding("TLT", 100, 100, "fixed_income", "Government")], cash=5000)
    results = c.stress_test_suite(pf)
    assert results[0]["return"] <= results[-1]["return"]
    rev = c.reverse_stress_test(pf, 0.1)
    assert rev["found"]
    shocked = c.run_stress_test(pf, c.StressScenario("x", {"equity": rev["required_shock"]}))
    assert shocked["return"] == pytest.approx(-0.1, abs=1e-6)


def test_performance_metrics_definitions(rng):
    r = rng.normal(0.0005, 0.01, 500)
    assert c.sharpe_ratio(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    b = 0.8 * r + rng.normal(0, 0.003, 500)
    rep = c.performance_report(r, benchmark_returns=b)
    assert rep.beta == pytest.approx(np.cov(r, b)[0, 1] / np.var(b, ddof=1), rel=1e-9)


def test_brinson_effects_sum_to_active_return():
    a = c.brinson_attribution({"Tech": 0.6, "Fin": 0.4}, {"Tech": 0.5, "Fin": 0.5}, {"Tech": 0.10, "Fin": 0.03},
                              {"Tech": 0.08, "Fin": 0.04})
    assert a.total_allocation + a.total_selection + a.total_interaction == pytest.approx(a.active_return)


def test_risk_report_end_to_end():
    prov = c.get_market_data_provider()
    rets = prov.get_closes(["AAPL", "MSFT", "TLT"]).pct_change().dropna()
    pf = c.Portfolio("Core", [c.Holding("AAPL", 100, 150, "equity", "Technology"),
                              c.Holding("MSFT", 50, 300, "equity", "Technology"),
                              c.Holding("TLT", 200, 95, "fixed_income", "Government")], cash=10_000)
    rep = c.build_risk_report(pf, rets)
    assert rep.risk_rating in {"very low", "low", "moderate", "high", "very high"}
    assert rep.var["historical_99"].var > rep.var["historical_95"].var


def test_rebalance_orders_reach_targets():
    pf = c.Portfolio("x", [c.Holding("A", 10, 100), c.Holding("B", 10, 50)], cash=500)
    orders = c.rebalance_orders(pf, {"A": 0.5, "B": 0.5})
    c.apply_orders(pf, orders)
    w = pf.weights(include_cash=True)
    assert w["A"] == pytest.approx(0.5) and w["B"] == pytest.approx(0.5)


def test_credit_portfolio_expected_loss():
    sim = c.simulate_credit_portfolio_losses([1e6] * 100, [0.02] * 100, [0.45] * 100, seed=1)
    assert sim["expected_loss"] == pytest.approx(900_000, rel=0.05)
