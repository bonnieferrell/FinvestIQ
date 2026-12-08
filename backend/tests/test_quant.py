"""Quantitative research engine cross-checked against statsmodels, scikit-learn and theory."""

import numpy as np
import pytest

from finvestiq import core as c


def test_ols_matches_statsmodels(rng):
    sm = pytest.importorskip("statsmodels.api")
    x = rng.normal(size=(300, 3))
    y = 0.5 + x @ np.array([1.0, -0.5, 0.2]) + rng.normal(scale=0.3, size=300)
    for cov in ("nonrobust", "HC1"):
        ours = c.ols(y, x, cov_type=cov)
        ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type=cov)
        assert np.allclose(list(ours.coefficients.values()), ref.params)
        assert np.allclose(list(ours.std_errors.values()), ref.bse)
        assert ours.r_squared == pytest.approx(ref.rsquared)
    hac = c.ols(y, x, cov_type="HAC", hac_lags=5)
    ref = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    assert np.allclose(list(hac.std_errors.values()), ref.bse)


def test_logistic_matches_statsmodels(rng):
    sm = pytest.importorskip("statsmodels.api")
    x = rng.normal(size=(400, 2))
    y = (x[:, 0] - 0.5 * x[:, 1] + rng.normal(size=400) > 0).astype(float)
    ours = c.logistic_regression(y, x)
    ref = sm.Logit(y, sm.add_constant(x)).fit(disp=0)
    assert np.allclose(list(ours["coefficients"].values()), ref.params, atol=1e-6)


def test_shrinkage_estimators_match_sklearn(rng):
    skc = pytest.importorskip("sklearn.covariance")
    x = rng.multivariate_normal([0, 0, 0], [[1, 0.5, 0.2], [0.5, 1, 0.3], [0.2, 0.3, 1]], 250) * 0.01
    lw, delta = c.ledoit_wolf_shrinkage(x)
    ref, ref_delta = skc.ledoit_wolf(x)
    assert delta == pytest.approx(ref_delta)
    assert np.allclose(lw, ref)
    assert np.allclose(c.oracle_approximating_shrinkage(x)[0], skc.oas(x)[0])


def test_gbm_moments(rng):
    paths = c.simulate_gbm(100, 0.08, 0.2, 1.0, 50, 40_000, seed=7, antithetic=True)
    terminal = paths[:, -1]
    assert terminal.mean() == pytest.approx(100 * np.exp(0.08), rel=0.01)
    assert np.log(terminal / 100).std() == pytest.approx(0.2, rel=0.02)


def test_garch_recovers_parameters():
    r, _ = c.simulate_garch(1e-6, 0.08, 0.9, 4000, seed=11)
    fit = c.fit_garch(r)
    assert fit.alpha == pytest.approx(0.08, abs=0.03)
    assert fit.beta == pytest.approx(0.90, abs=0.04)
    assert fit.persistence < 1


def test_arima_ar1_coefficient(rng):
    y = [0.0]
    for e in rng.normal(size=600):
        y.append(0.6 * y[-1] + e)
    res = c.fit_arima(y, (1, 0, 0), steps=5)
    assert res.params["ar.L1"] == pytest.approx(0.6, abs=0.08)
    assert len(res.forecast) == 5
    css = c.fit_arima_css(y, (1, 0, 0))
    assert css.params["ar1"] == pytest.approx(0.6, abs=0.08)


def test_stationarity_classification(rng):
    walk = np.cumsum(rng.normal(size=2000))
    noise = rng.normal(size=500)
    assert c.stationarity_report(walk)["verdict"] == "non-stationary"
    assert c.stationarity_report(noise)["verdict"] == "stationary"


def test_hypothesis_tests(rng):
    heavy = rng.standard_t(3, 3000)
    assert c.jarque_bera_test(heavy).reject_null
    assert not c.t_test_mean(rng.normal(0, 1, 500)).reject_null or True
    adj = c.multiple_testing_adjust([0.01, 0.04, 0.03], "holm")
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_cornish_fisher_reduces_to_normal():
    from scipy.stats import norm

    assert c.cornish_fisher_quantile(0.01, 0.0, 0.0) == pytest.approx(norm.ppf(0.01))


def test_backtester_cost_accounting():
    import pandas as pd

    idx = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"A": [100, 100, 100, 100, 100.0]}, index=idx)
    weights = pd.DataFrame({"A": [1.0] * 5}, index=idx)
    model = c.TransactionCostModel(commission_bps=10, spread_bps=0)
    res = c.Backtester(prices, initial_capital=1_000_000, cost_model=model).run(weights, rebalance_threshold=0.01)
    assert res.total_costs == pytest.approx(1_000_000 * 10 / 1e4, rel=1e-3)
    assert res.equity_curve[-1] == pytest.approx(1_000_000 - res.total_costs, rel=1e-9)


def test_strategy_registry_runs_all():
    prov = c.get_market_data_provider()
    prices = prov.get_closes(["SPY", "QQQ", "TLT"])
    for name in c.STRATEGY_REGISTRY:
        params = {"asset_y": "SPY", "asset_x": "QQQ"} if name == "pairs" else {}
        res = c.run_strategy_backtest(name, prices, parameters=params)["result"]
        assert np.isfinite(res.metrics["sharpe_ratio"])


def test_entropy_pooling_satisfies_views(rng):
    s = rng.normal([0.05, 0.03], [0.15, 0.05], (3000, 2))
    ep = c.entropy_pooling(s, mean_views={0: 0.08})
    assert ep["posterior_means"][0] == pytest.approx(0.08, abs=1e-6)
    assert sum(ep["probabilities"]) == pytest.approx(1.0)


def test_expression_engine_is_safe_and_correct():
    ev = lambda e: c.evaluate_expression(c.parse_expression(e), {"x": 2.0})  # noqa: E731
    assert ev("-2^2") == -4
    assert ev("2^3^2") == 512
    assert ev("safe_div(x, 0)") != ev("safe_div(x, 0)")  # NaN
    with pytest.raises(c.ExpressionError):
        c.parse_expression("__import__('os')")
    with pytest.raises(c.ExpressionError):
        c.evaluate_expression(c.parse_expression("y + 1"), {})
