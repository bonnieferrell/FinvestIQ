"""Market intelligence and AI research assistant tests."""

import numpy as np
import pandas as pd
import pytest

from finvestiq import core as c


@pytest.fixture()
def ohlc(rng):
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    return close, close * 1.01, close * 0.99, rng.integers(1000, 5000, 400).astype(float)


def test_moving_averages_match_pandas(ohlc):
    close = ohlc[0]
    assert np.allclose(c.sma(close, 20)[19:], pd.Series(close).rolling(20).mean().to_numpy()[19:])
    macd = c.macd(close)
    ref = pd.Series(close).ewm(span=12, adjust=False).mean() - pd.Series(close).ewm(span=26, adjust=False).mean()
    assert macd["macd"][-1] == pytest.approx(ref.iloc[-1], abs=1e-3)


def test_rsi_bounds_and_extremes(ohlc):
    r = c.rsi(ohlc[0])
    finite = r[np.isfinite(r)]
    assert finite.min() >= 0 and finite.max() <= 100
    assert c.rsi(np.arange(1, 50, dtype=float))[-1] == pytest.approx(100.0)


def test_bollinger_definition(ohlc):
    b = c.bollinger_bands(ohlc[0])
    s = pd.Series(ohlc[0])
    assert b["upper"][-1] == pytest.approx((s.rolling(20).mean() + 2 * s.rolling(20).std(ddof=0)).iloc[-1])


def test_indicator_pipeline_covers_catalog(ohlc):
    close, high, low, vol = ohlc
    df = c.compute_indicators({"close": close, "high": high, "low": low, "volume": vol}, list(c.INDICATOR_CATALOG))
    assert len(df) == len(close)
    assert df.iloc[-1].isna().sum() <= 1


def test_trend_and_regimes(rng):
    up = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.008, 300)))
    assert c.detect_trend(up).direction in (c.TrendDirection.UP, c.TrendDirection.STRONG_UP)
    x = np.r_[rng.normal(0, 0.005, 300), rng.normal(0, 0.03, 200)]
    hmm = c.hidden_markov_regimes(x)
    assert hmm["states"][450] == 1 and hmm["states"][100] == 0


def test_synthetic_provider_is_deterministic_and_validated():
    p = c.SyntheticMarketDataProvider()
    a, b = p.get_history("AAPL"), p.get_history("AAPL")
    assert a.equals(b)
    assert c.validate_price_data(a)["valid"]
    with pytest.raises(c.ValidationError):
        p.get_history("bad symbol!")


def test_fx_parity_and_cross_rates():
    assert c.cross_rate(1.1, "EURUSD", 150, "USDJPY", "EURJPY") == pytest.approx(165.0)
    assert c.forward_rate_irp(1.1, 0.05, 0.03, 1) == pytest.approx(1.1 * 1.05 / 1.03)
    arb = c.triangular_arbitrage({"EURUSD": 1.1, "USDJPY": 150, "EURJPY": 166})
    assert arb and arb[0]["gross_return"] == pytest.approx(166 / 165 - 1)


def test_metric_extraction_and_summary():
    text = ("Acme Inc. reported third quarter 2025 results. Revenue was $4.2 billion, up 12% year over year. "
            "Net income of $610 million increased 8%. Diluted EPS of $1.45 beat expectations. Gross margin was 41.5%. "
            "Operating cash flow reached $900 million. The company expects full-year revenue of $16.5 to $16.9 billion.")
    m = c.metrics_to_dict(c.extract_metrics(text))
    assert m["revenue"] == pytest.approx(4.2e9)
    assert m["net_income"] == pytest.approx(6.1e8)
    assert m["gross_margin"] == pytest.approx(0.415)
    assert m["operating_cash_flow"] == pytest.approx(9e8)
    s = c.summarize_earnings_report(text, consensus={"eps": 1.40})
    assert s.guidance[0]["midpoint"] == pytest.approx(16.7e9)
    assert s.beat_miss["eps"].startswith("beat")


def test_sentiment_handles_negation():
    assert c.lexicon_sentiment("Results were strong and growth accelerated.").label == "positive"
    assert c.lexicon_sentiment("Results were not strong; losses and weakness persisted.").label == "negative"


def test_query_engine_intents():
    eng = c.FinancialQueryEngine()
    cases = {"What is the price of Apple?": c.QueryIntent.PRICE, "What is the 99% VaR of SPY?": c.QueryIntent.RISK,
             "Compare AAPL vs MSFT": c.QueryIntent.COMPARE, "What is the Sharpe ratio?": c.QueryIntent.DEFINITION,
             "Optimize a portfolio of SPY, TLT and GLD": c.QueryIntent.OPTIMIZE}
    for q, intent in cases.items():
        ans = eng.answer(q)
        assert ans.query.intent is intent, q
        assert ans.answer


def test_anomaly_detection(rng):
    x = np.r_[rng.normal(size=(100, 2)), [[8, 8]]]
    found = c.isolation_forest_anomalies(x, contamination=0.02)["anomalies"]
    assert any(a["index"] == 100 for a in found)
    assert c.benford_analysis(np.exp(rng.uniform(0, 10, 3000)))["conformity"] != "nonconformity"


def test_research_report_rendering():
    company = c.generate_company_financials("acme", "Technology", seed=2)
    rep = c.company_research_report(company, wacc_rate=0.09)
    md, html = rep.to_markdown(), rep.to_html()
    assert md.startswith("# ") and "<article" in html and "<script" not in html


def test_extract_metrics_prefers_level_over_growth_rate():
    from finvestiq.core import extract_metrics
    items = {m.metric: m for m in extract_metrics("Revenue grew 12% to $4.2 billion while operating margin expanded to 21%.")}
    assert items["revenue"].value == pytest.approx(4.2e9)
    assert items["revenue"].change == pytest.approx(0.12)
    assert items["operating_margin"].value == pytest.approx(0.21)
