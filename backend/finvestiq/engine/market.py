"""Technical indicators, trend and regime detection, cross-asset analysis and market data providers.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import calendar
import datetime as _dt
import enum
import hashlib
import itertools
import math
import re
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats as sstats

from .foundations import (
    CRYPTO_DAYS_PER_YEAR,
    EPSILON,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    InsufficientDataError,
    NotFoundError,
    ResultBase,
    ValidationError,
    as_array,
    clamp,
    ensure_int,
    ensure_positive,
    ensure_same_length,
    logger,
    parse_date,
    periods_per_year,
    require,
    safe_divide,
    zscore,
)
from .portfolio import (
    sharpe_ratio,
)
from .risk import (
    max_drawdown,
)
from .statistics import (
    annualized_return,
    close_to_close_volatility,
    log_returns,
    rolling_correlation,
    simple_returns,
    volatility_cone,
    volatility_regime,
)
from .valuation import (
    OptionType,
    black_scholes_price,
    estimate_beta,
)

# =============================================================================
# SECTION 52. TECHNICAL INDICATORS: TREND AND MOMENTUM
# =============================================================================


def sma(values: ArrayLike, window: int) -> np.ndarray:
    """Simple moving average (NaN during warm-up)."""
    ensure_int(window, "window", minimum=1)
    x = as_array(values, "values")
    out = np.full(len(x), np.nan)
    if len(x) < window:
        return out
    csum = np.cumsum(np.insert(x, 0, 0.0))
    out[window - 1 :] = (csum[window:] - csum[:-window]) / window
    return out


def ema(values: ArrayLike, window: int, *, seed_with_sma: bool = True) -> np.ndarray:
    """Exponential moving average with alpha = 2 / (window + 1).

    By default the EMA is seeded with the SMA of the first ``window`` values
    (the convention used by most charting platforms).
    """
    ensure_int(window, "window", minimum=1)
    x = as_array(values, "values")
    alpha = 2.0 / (window + 1)
    out = np.full(len(x), np.nan)
    if len(x) < window:
        return out
    if seed_with_sma:
        out[window - 1] = x[:window].mean()
        start = window
    else:
        out[0] = x[0]
        start = 1
    for i in range(start, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def wilder_smoothing(values: ArrayLike, window: int) -> np.ndarray:
    """Wilder's RMA (alpha = 1 / window) seeded with the SMA."""
    x = as_array(values, "values", allow_nan=True)
    out = np.full(len(x), np.nan)
    finite = np.where(np.isfinite(x))[0]
    if len(finite) < window:
        return out
    start = finite[0]
    if start + window > len(x):
        return out
    out[start + window - 1] = np.mean(x[start : start + window])
    for i in range(start + window, len(x)):
        out[i] = (out[i - 1] * (window - 1) + x[i]) / window
    return out


def wma(values: ArrayLike, window: int) -> np.ndarray:
    """Linearly weighted moving average."""
    x = as_array(values, "values")
    weights = np.arange(1, window + 1, dtype=float)
    out = np.full(len(x), np.nan)
    for i in range(window - 1, len(x)):
        out[i] = x[i - window + 1 : i + 1] @ weights / weights.sum()
    return out


def hull_moving_average(values: ArrayLike, window: int) -> np.ndarray:
    """Hull MA = WMA(2 * WMA(n/2) - WMA(n), sqrt(n))."""
    x = as_array(values, "values")
    half = max(window // 2, 1)
    raw = 2 * wma(x, half) - wma(x, window)
    out = np.full(len(x), np.nan)
    valid = np.where(np.isfinite(raw))[0]
    if len(valid):
        seg = wma(raw[valid[0]:], max(int(math.sqrt(window)), 1))
        out[valid[0]:] = seg
    return out


def kama(values: ArrayLike, window: int = 10, fast: int = 2, slow: int = 30) -> np.ndarray:
    """Kaufman adaptive moving average."""
    x = as_array(values, "values")
    out = np.full(len(x), np.nan)
    if len(x) <= window:
        return out
    fast_sc, slow_sc = 2 / (fast + 1), 2 / (slow + 1)
    out[window - 1] = x[window - 1]
    for i in range(window, len(x)):
        change = abs(x[i] - x[i - window])
        volatility = np.sum(np.abs(np.diff(x[i - window : i + 1])))
        er = change / volatility if volatility > 0 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[i] = out[i - 1] + sc * (x[i] - out[i - 1])
    return out


def rsi(close: ArrayLike, window: int = 14) -> np.ndarray:
    """Relative Strength Index with Wilder smoothing (0-100)."""
    c = as_array(close, "close", min_length=2)
    delta = np.diff(c)
    gains = np.concatenate([[np.nan], np.maximum(delta, 0)])
    losses = np.concatenate([[np.nan], np.maximum(-delta, 0)])
    avg_gain = wilder_smoothing(gains, window)
    avg_loss = wilder_smoothing(losses, window)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        out = 100 - 100 / (1 + rs)
    out = np.where((avg_loss == 0) & np.isfinite(avg_gain), 100.0, out)
    return out


def macd(close: ArrayLike, fast: int = 12, slow: int = 26, signal: int = 9) -> dict[str, np.ndarray]:
    """MACD line, signal line and histogram."""
    require(fast < slow, "fast period must be shorter than slow period")
    c = as_array(close, "close")
    line = ema(c, fast) - ema(c, slow)
    sig = np.full(len(c), np.nan)
    valid = np.where(np.isfinite(line))[0]
    if len(valid) >= signal:
        sig[valid[0]:] = ema(line[valid[0]:], signal)
    return {"macd": line, "signal": sig, "histogram": line - sig}


def rate_of_change(close: ArrayLike, window: int = 12) -> np.ndarray:
    """Percentage rate of change over ``window`` periods."""
    c = as_array(close, "close")
    out = np.full(len(c), np.nan)
    out[window:] = c[window:] / c[:-window] - 1
    return out


def momentum(close: ArrayLike, window: int = 10) -> np.ndarray:
    """Price difference over ``window`` periods."""
    c = as_array(close, "close")
    out = np.full(len(c), np.nan)
    out[window:] = c[window:] - c[:-window]
    return out


def stochastic_oscillator(high: ArrayLike, low: ArrayLike, close: ArrayLike, k_window: int = 14,
                          d_window: int = 3, smooth_k: int = 1) -> dict[str, np.ndarray]:
    """Stochastic %K and %D (slow when ``smooth_k`` > 1)."""
    h, lo, c = as_array(high, "high"), as_array(low, "low"), as_array(close, "close")
    ensure_same_length(h, lo, c, names=["high", "low", "close"])
    hh = pd.Series(h).rolling(k_window).max().to_numpy()
    ll = pd.Series(lo).rolling(k_window).min().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_k = 100 * (c - ll) / (hh - ll)
    raw_k = np.where(hh == ll, 50.0, raw_k)
    k = pd.Series(raw_k).rolling(smooth_k).mean().to_numpy() if smooth_k > 1 else raw_k
    d = pd.Series(k).rolling(d_window).mean().to_numpy()
    return {"k": k, "d": d}


def williams_r(high: ArrayLike, low: ArrayLike, close: ArrayLike, window: int = 14) -> np.ndarray:
    """Williams %R (-100 to 0)."""
    st = stochastic_oscillator(high, low, close, window, 1)
    return st["k"] - 100


def commodity_channel_index(high: ArrayLike, low: ArrayLike, close: ArrayLike, window: int = 20) -> np.ndarray:
    """CCI using mean absolute deviation."""
    tp = (as_array(high, "high") + as_array(low, "low") + as_array(close, "close")) / 3
    s = pd.Series(tp)
    ma = s.rolling(window).mean()
    mad = s.rolling(window).apply(lambda v: np.mean(np.abs(v - v.mean())), raw=True)
    return ((s - ma) / (0.015 * mad)).to_numpy()


def adx(high: ArrayLike, low: ArrayLike, close: ArrayLike, window: int = 14) -> dict[str, np.ndarray]:
    """Average Directional Index with +DI and -DI (Wilder)."""
    h, lo, c = as_array(high, "high"), as_array(low, "low"), as_array(close, "close")
    n = len(c)
    up = np.concatenate([[np.nan], h[1:] - h[:-1]])
    down = np.concatenate([[np.nan], lo[:-1] - lo[1:]])
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm[0] = minus_dm[0] = np.nan
    tr = true_range(h, lo, c)
    atr_ = wilder_smoothing(tr, window)
    plus_di = 100 * wilder_smoothing(plus_dm, window) / atr_
    minus_di = 100 * wilder_smoothing(minus_dm, window) / atr_
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    return {"adx": wilder_smoothing(dx, window) if n > 2 * window else np.full(n, np.nan),
            "plus_di": plus_di, "minus_di": minus_di}


def aroon(high: ArrayLike, low: ArrayLike, window: int = 25) -> dict[str, np.ndarray]:
    """Aroon up/down and oscillator."""
    h, lo = as_array(high, "high"), as_array(low, "low")
    up = np.full(len(h), np.nan)
    down = np.full(len(h), np.nan)
    for i in range(window, len(h)):
        seg_h = h[i - window : i + 1]
        seg_l = lo[i - window : i + 1]
        up[i] = 100 * int(np.argmax(seg_h)) / window
        down[i] = 100 * int(np.argmin(seg_l)) / window
    return {"up": up, "down": down, "oscillator": up - down}


def parabolic_sar(high: ArrayLike, low: ArrayLike, step: float = 0.02, maximum: float = 0.2) -> np.ndarray:
    """Wilder's Parabolic SAR."""
    h, lo = as_array(high, "high", min_length=2), as_array(low, "low", min_length=2)
    n = len(h)
    sar = np.empty(n)
    uptrend = h[1] >= h[0]
    ep = h[0] if uptrend else lo[0]
    sar[0] = lo[0] if uptrend else h[0]
    af = step
    for i in range(1, n):
        sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
        if uptrend:
            sar[i] = min(sar[i], lo[i - 1], lo[i - 2] if i > 1 else lo[i - 1])
            if lo[i] < sar[i]:
                uptrend, sar[i], ep, af = False, ep, lo[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, maximum)
        else:
            sar[i] = max(sar[i], h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar[i]:
                uptrend, sar[i], ep, af = True, ep, h[i], step
            elif lo[i] < ep:
                ep, af = lo[i], min(af + step, maximum)
    return sar


def ichimoku(high: ArrayLike, low: ArrayLike, close: ArrayLike, tenkan: int = 9, kijun: int = 26,
             senkou: int = 52) -> dict[str, np.ndarray]:
    """Ichimoku cloud lines (spans are shifted forward by ``kijun`` periods)."""
    h, lo, c = pd.Series(as_array(high, "high")), pd.Series(as_array(low, "low")), as_array(close, "close")
    conv = (h.rolling(tenkan).max() + lo.rolling(tenkan).min()) / 2
    base = (h.rolling(kijun).max() + lo.rolling(kijun).min()) / 2
    span_a = ((conv + base) / 2).shift(kijun)
    span_b = ((h.rolling(senkou).max() + lo.rolling(senkou).min()) / 2).shift(kijun)
    lagging = pd.Series(c).shift(-kijun)
    return {"conversion": conv.to_numpy(), "base": base.to_numpy(), "span_a": span_a.to_numpy(),
            "span_b": span_b.to_numpy(), "lagging": lagging.to_numpy()}


def trix(close: ArrayLike, window: int = 15) -> np.ndarray:
    """Rate of change of a triple-smoothed EMA."""
    c = as_array(close, "close")
    e1 = ema(c, window)
    v1 = np.where(np.isfinite(e1))[0]
    e2 = np.full(len(c), np.nan)
    e2[v1[0]:] = ema(e1[v1[0]:], window) if len(v1) >= window else np.nan
    v2 = np.where(np.isfinite(e2))[0]
    e3 = np.full(len(c), np.nan)
    if len(v2) >= window:
        e3[v2[0]:] = ema(e2[v2[0]:], window)
    out = np.full(len(c), np.nan)
    out[1:] = e3[1:] / e3[:-1] - 1
    return out * 100


# =============================================================================
# SECTION 53. TECHNICAL INDICATORS: VOLATILITY AND VOLUME
# =============================================================================


def true_range(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> np.ndarray:
    """True range (first value is high - low)."""
    h, lo, c = as_array(high, "high"), as_array(low, "low"), as_array(close, "close")
    ensure_same_length(h, lo, c, names=["high", "low", "close"])
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum.reduce([h - lo, np.abs(h - prev), np.abs(lo - prev)])
    tr[0] = h[0] - lo[0]
    return tr


def atr(high: ArrayLike, low: ArrayLike, close: ArrayLike, window: int = 14) -> np.ndarray:
    """Average True Range (Wilder smoothing)."""
    return wilder_smoothing(true_range(high, low, close), window)


def normalized_atr(high: ArrayLike, low: ArrayLike, close: ArrayLike, window: int = 14) -> np.ndarray:
    """ATR as a percentage of the closing price."""
    return 100 * atr(high, low, close, window) / as_array(close, "close")


def bollinger_bands(close: ArrayLike, window: int = 20, num_std: float = 2.0) -> dict[str, np.ndarray]:
    """Bollinger Bands with %B and bandwidth (population standard deviation)."""
    c = as_array(close, "close")
    mid = sma(c, window)
    sd = pd.Series(c).rolling(window).std(ddof=0).to_numpy()
    upper = mid + num_std * sd
    lower = mid - num_std * sd
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_b = (c - lower) / (upper - lower)
        bandwidth = (upper - lower) / mid
    return {"middle": mid, "upper": upper, "lower": lower, "percent_b": pct_b, "bandwidth": bandwidth}


def keltner_channels(high: ArrayLike, low: ArrayLike, close: ArrayLike, window: int = 20,
                     atr_window: int = 10, multiplier: float = 2.0) -> dict[str, np.ndarray]:
    """Keltner channels around an EMA using ATR."""
    mid = ema(as_array(close, "close"), window)
    a = atr(high, low, close, atr_window)
    return {"middle": mid, "upper": mid + multiplier * a, "lower": mid - multiplier * a}


def donchian_channels(high: ArrayLike, low: ArrayLike, window: int = 20) -> dict[str, np.ndarray]:
    """Highest high / lowest low channel."""
    upper = pd.Series(as_array(high, "high")).rolling(window).max().to_numpy()
    lower = pd.Series(as_array(low, "low")).rolling(window).min().to_numpy()
    return {"upper": upper, "lower": lower, "middle": (upper + lower) / 2}


def squeeze_indicator(high: ArrayLike, low: ArrayLike, close: ArrayLike, window: int = 20) -> np.ndarray:
    """True when Bollinger Bands sit inside Keltner channels (volatility squeeze)."""
    bb = bollinger_bands(close, window)
    kc = keltner_channels(high, low, close, window, window, 1.5)
    return (bb["upper"] < kc["upper"]) & (bb["lower"] > kc["lower"])


def on_balance_volume(close: ArrayLike, volume: ArrayLike) -> np.ndarray:
    """Cumulative OBV."""
    c, v = as_array(close, "close"), as_array(volume, "volume")
    ensure_same_length(c, v, names=["close", "volume"])
    direction = np.sign(np.diff(c))
    return np.concatenate([[0.0], np.cumsum(direction * v[1:])])


def vwap(high: ArrayLike, low: ArrayLike, close: ArrayLike, volume: ArrayLike,
         session_ids: Optional[ArrayLike] = None) -> np.ndarray:
    """Volume weighted average price, reset at each session when ids are given."""
    tp = (as_array(high, "high") + as_array(low, "low") + as_array(close, "close")) / 3
    v = as_array(volume, "volume")
    if session_ids is None:
        return np.cumsum(tp * v) / np.maximum(np.cumsum(v), EPSILON)
    frame = pd.DataFrame({"pv": tp * v, "v": v, "s": np.asarray(session_ids)})
    return (frame.groupby("s")["pv"].cumsum() / frame.groupby("s")["v"].cumsum()).to_numpy()


def money_flow_index(high: ArrayLike, low: ArrayLike, close: ArrayLike, volume: ArrayLike, window: int = 14) -> np.ndarray:
    """Volume-weighted RSI analogue (0-100)."""
    tp = (as_array(high, "high") + as_array(low, "low") + as_array(close, "close")) / 3
    mf = tp * as_array(volume, "volume")
    up = np.concatenate([[0.0], np.where(np.diff(tp) > 0, mf[1:], 0.0)])
    down = np.concatenate([[0.0], np.where(np.diff(tp) < 0, mf[1:], 0.0)])
    pos = pd.Series(up).rolling(window).sum()
    neg = pd.Series(down).rolling(window).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 - 100 / (1 + pos / neg)
    return out.where(neg != 0, 100.0).to_numpy()


def accumulation_distribution(high: ArrayLike, low: ArrayLike, close: ArrayLike, volume: ArrayLike) -> np.ndarray:
    """Chaikin accumulation/distribution line."""
    h, lo, c, v = (as_array(x, n) for x, n in ((high, "high"), (low, "low"), (close, "close"), (volume, "volume")))
    rng = h - lo
    clv = np.where(rng > 0, ((c - lo) - (h - c)) / np.where(rng > 0, rng, 1.0), 0.0)
    return np.cumsum(clv * v)


def chaikin_money_flow(high: ArrayLike, low: ArrayLike, close: ArrayLike, volume: ArrayLike, window: int = 20) -> np.ndarray:
    """Chaikin money flow over a rolling window."""
    h, lo, c, v = (as_array(x, n) for x, n in ((high, "high"), (low, "low"), (close, "close"), (volume, "volume")))
    rng = h - lo
    mfv = np.where(rng > 0, ((c - lo) - (h - c)) / np.where(rng > 0, rng, 1.0), 0.0) * v
    return (pd.Series(mfv).rolling(window).sum() / pd.Series(v).rolling(window).sum()).to_numpy()


def volume_profile(close: ArrayLike, volume: ArrayLike, bins: int = 24) -> dict[str, Any]:
    """Volume traded at each price bucket with the point of control."""
    c, v = as_array(close, "close"), as_array(volume, "volume")
    hist, edges = np.histogram(c, bins=bins, weights=v)
    poc_idx = int(np.argmax(hist))
    order = np.argsort(hist)[::-1]
    cum = 0.0
    value_area = []
    for idx in order:
        cum += hist[idx]
        value_area.append(int(idx))
        if cum >= 0.7 * hist.sum():
            break
    return {"edges": edges.tolist(), "volume": hist.tolist(),
            "point_of_control": float((edges[poc_idx] + edges[poc_idx + 1]) / 2),
            "value_area_low": float(edges[min(value_area)]), "value_area_high": float(edges[max(value_area) + 1])}


def relative_volume(volume: ArrayLike, window: int = 20) -> np.ndarray:
    """Volume relative to its trailing average (excluding today)."""
    v = pd.Series(as_array(volume, "volume"))
    return (v / v.rolling(window).mean().shift(1)).to_numpy()


def ohlc_frame(data: Union[pd.DataFrame, Mapping[str, ArrayLike]]) -> pd.DataFrame:
    """Normalise column names of an OHLCV dataset to open/high/low/close/volume."""
    frame = pd.DataFrame(data).copy()
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    rename = {"adj close": "close", "adj_close": "close", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    frame = frame.rename(columns={k: v for k, v in rename.items() if k in frame.columns})
    require("close" in frame.columns, "dataset requires a close column")
    for col in ("open", "high", "low"):
        if col not in frame.columns:
            frame[col] = frame["close"]
    if "volume" not in frame.columns:
        frame["volume"] = 0.0
    frame[["high", "low"]] = np.column_stack([frame[["open", "high", "close"]].max(axis=1),
                                              frame[["open", "low", "close"]].min(axis=1)])
    return frame


INDICATOR_CATALOG: dict[str, str] = {
    "sma": "Simple moving average", "ema": "Exponential moving average", "wma": "Weighted moving average",
    "hma": "Hull moving average", "kama": "Kaufman adaptive moving average", "rsi": "Relative Strength Index",
    "macd": "Moving average convergence divergence", "stochastic": "Stochastic oscillator",
    "williams_r": "Williams %R", "cci": "Commodity Channel Index", "adx": "Average Directional Index",
    "aroon": "Aroon", "psar": "Parabolic SAR", "ichimoku": "Ichimoku cloud", "trix": "TRIX",
    "roc": "Rate of change", "atr": "Average True Range", "bollinger": "Bollinger Bands",
    "keltner": "Keltner channels", "donchian": "Donchian channels", "obv": "On-balance volume",
    "vwap": "Volume weighted average price", "mfi": "Money Flow Index", "cmf": "Chaikin money flow",
    "ad": "Accumulation/distribution",
}


def compute_indicators(data: Union[pd.DataFrame, Mapping[str, ArrayLike]], indicators: Optional[Sequence[str]] = None,
                       params: Optional[Mapping[str, Mapping[str, Any]]] = None) -> pd.DataFrame:
    """Compute a set of indicators on OHLCV data and return them as columns."""
    f = ohlc_frame(data)
    names = list(indicators) if indicators else ["sma", "ema", "rsi", "macd", "bollinger", "atr", "stochastic", "obv"]
    p = {k: dict(v) for k, v in (params or {}).items()}
    h, lo, c, v = f["high"].to_numpy(float), f["low"].to_numpy(float), f["close"].to_numpy(float), f["volume"].to_numpy(float)
    out = pd.DataFrame(index=f.index)
    for name in names:
        kw = p.get(name, {})
        if name == "sma":
            out[f"sma_{kw.get('window', 20)}"] = sma(c, kw.get("window", 20))
        elif name == "ema":
            out[f"ema_{kw.get('window', 20)}"] = ema(c, kw.get("window", 20))
        elif name == "wma":
            out["wma"] = wma(c, kw.get("window", 20))
        elif name == "hma":
            out["hma"] = hull_moving_average(c, kw.get("window", 20))
        elif name == "kama":
            out["kama"] = kama(c, kw.get("window", 10))
        elif name == "rsi":
            out["rsi"] = rsi(c, kw.get("window", 14))
        elif name == "macd":
            m = macd(c, kw.get("fast", 12), kw.get("slow", 26), kw.get("signal", 9))
            out["macd"], out["macd_signal"], out["macd_hist"] = m["macd"], m["signal"], m["histogram"]
        elif name == "stochastic":
            s = stochastic_oscillator(h, lo, c, kw.get("k_window", 14), kw.get("d_window", 3))
            out["stoch_k"], out["stoch_d"] = s["k"], s["d"]
        elif name == "williams_r":
            out["williams_r"] = williams_r(h, lo, c, kw.get("window", 14))
        elif name == "cci":
            out["cci"] = commodity_channel_index(h, lo, c, kw.get("window", 20))
        elif name == "adx":
            a = adx(h, lo, c, kw.get("window", 14))
            out["adx"], out["plus_di"], out["minus_di"] = a["adx"], a["plus_di"], a["minus_di"]
        elif name == "aroon":
            a = aroon(h, lo, kw.get("window", 25))
            out["aroon_up"], out["aroon_down"] = a["up"], a["down"]
        elif name == "psar":
            out["psar"] = parabolic_sar(h, lo)
        elif name == "ichimoku":
            for key, val in ichimoku(h, lo, c).items():
                out[f"ichimoku_{key}"] = val
        elif name == "trix":
            out["trix"] = trix(c, kw.get("window", 15))
        elif name == "roc":
            out["roc"] = rate_of_change(c, kw.get("window", 12))
        elif name == "atr":
            out["atr"] = atr(h, lo, c, kw.get("window", 14))
        elif name == "bollinger":
            b = bollinger_bands(c, kw.get("window", 20), kw.get("num_std", 2.0))
            out["bb_upper"], out["bb_middle"], out["bb_lower"], out["bb_pct_b"] = b["upper"], b["middle"], b["lower"], b["percent_b"]
        elif name == "keltner":
            k = keltner_channels(h, lo, c)
            out["kc_upper"], out["kc_lower"] = k["upper"], k["lower"]
        elif name == "donchian":
            d = donchian_channels(h, lo, kw.get("window", 20))
            out["dc_upper"], out["dc_lower"] = d["upper"], d["lower"]
        elif name == "obv":
            out["obv"] = on_balance_volume(c, v)
        elif name == "vwap":
            out["vwap"] = vwap(h, lo, c, v)
        elif name == "mfi":
            out["mfi"] = money_flow_index(h, lo, c, v, kw.get("window", 14))
        elif name == "cmf":
            out["cmf"] = chaikin_money_flow(h, lo, c, v, kw.get("window", 20))
        elif name == "ad":
            out["ad"] = accumulation_distribution(h, lo, c, v)
        else:
            raise ValidationError(f"unknown indicator '{name}'", details={"available": sorted(INDICATOR_CATALOG)})
    return out


# =============================================================================
# SECTION 54. TREND AND REGIME DETECTION
# =============================================================================


class TrendDirection(str, enum.Enum):
    STRONG_UP = "strong uptrend"
    UP = "uptrend"
    SIDEWAYS = "sideways"
    DOWN = "downtrend"
    STRONG_DOWN = "strong downtrend"


@dataclass
class TrendAssessment(ResultBase):
    direction: TrendDirection
    score: float
    slope_annualized: float
    r_squared: float
    above_sma_50: Optional[bool]
    above_sma_200: Optional[bool]
    golden_cross: Optional[bool]
    adx: Optional[float]
    signals: list[str]


def linear_trend_strength(close: ArrayLike, window: int = 63) -> dict[str, float]:
    """Regression slope of log prices over a window with R-squared."""
    c = as_array(close, "close", min_length=window)
    y = np.log(c[-window:])
    t = np.arange(window, dtype=float)
    slope, intercept, r, p, se = sstats.linregress(t, y)
    return {"slope_per_period": float(slope), "slope_annualized": float(math.expm1(slope * TRADING_DAYS_PER_YEAR)),
            "r_squared": float(r**2), "p_value": float(p),
            "t_stat": float(slope / se) if se > 0 else float("nan")}


def detect_trend(close: ArrayLike, high: Optional[ArrayLike] = None, low: Optional[ArrayLike] = None) -> TrendAssessment:
    """Multi-signal trend classification combining regression, MAs and ADX."""
    c = as_array(close, "close", min_length=30)
    signals: list[str] = []
    window = min(63, len(c))
    lt = linear_trend_strength(c, window)
    score = clamp(lt["slope_annualized"] / 0.3, -1, 1) * lt["r_squared"] * 50
    s50 = sma(c, 50)[-1] if len(c) >= 50 else float("nan")
    s200 = sma(c, 200)[-1] if len(c) >= 200 else float("nan")
    above50 = bool(c[-1] > s50) if math.isfinite(s50) else None
    above200 = bool(c[-1] > s200) if math.isfinite(s200) else None
    golden = bool(s50 > s200) if math.isfinite(s50) and math.isfinite(s200) else None
    if above50 is not None:
        score += 12.5 if above50 else -12.5
        signals.append("price above 50-day average" if above50 else "price below 50-day average")
    if above200 is not None:
        score += 12.5 if above200 else -12.5
        signals.append("price above 200-day average" if above200 else "price below 200-day average")
    if golden is not None:
        score += 10 if golden else -10
        signals.append("golden cross in place" if golden else "death cross in place")
    adx_val: Optional[float] = None
    if high is not None and low is not None and len(c) > 30:
        a = adx(high, low, c)
        adx_val = float(a["adx"][-1]) if math.isfinite(a["adx"][-1]) else None
        if adx_val is not None:
            if adx_val > 25:
                signals.append(f"ADX {adx_val:.0f} confirms a trending market")
                score *= 1.2
            elif adx_val < 20:
                signals.append(f"ADX {adx_val:.0f} indicates a range-bound market")
                score *= 0.7
    score = clamp(score, -100, 100)
    if score > 50:
        direction = TrendDirection.STRONG_UP
    elif score > 15:
        direction = TrendDirection.UP
    elif score < -50:
        direction = TrendDirection.STRONG_DOWN
    elif score < -15:
        direction = TrendDirection.DOWN
    else:
        direction = TrendDirection.SIDEWAYS
    return TrendAssessment(direction, float(score), lt["slope_annualized"], lt["r_squared"], above50, above200,
                           golden, adx_val, signals)


def crossover_events(fast: ArrayLike, slow: ArrayLike) -> list[dict[str, Any]]:
    """Indices where ``fast`` crosses above (bullish) or below (bearish) ``slow``."""
    f = np.asarray(fast, dtype=float)
    s = np.asarray(slow, dtype=float)
    require(len(f) == len(s), "series must align")
    events = []
    for i in range(1, len(f)):
        if not all(math.isfinite(v) for v in (f[i], s[i], f[i - 1], s[i - 1])):
            continue
        if f[i - 1] <= s[i - 1] and f[i] > s[i]:
            events.append({"index": i, "type": "bullish"})
        elif f[i - 1] >= s[i - 1] and f[i] < s[i]:
            events.append({"index": i, "type": "bearish"})
    return events


def find_pivots(values: ArrayLike, order: int = 5) -> dict[str, list[int]]:
    """Local maxima and minima that dominate ``order`` points on each side."""
    x = as_array(values, "values")
    highs, lows = [], []
    for i in range(order, len(x) - order):
        window = x[i - order : i + order + 1]
        if x[i] == window.max() and np.argmax(window) == order:
            highs.append(i)
        if x[i] == window.min() and np.argmin(window) == order:
            lows.append(i)
    return {"highs": highs, "lows": lows}


def support_resistance_levels(high: ArrayLike, low: ArrayLike, close: ArrayLike, *, order: int = 5,
                              tolerance: float = 0.015, max_levels: int = 6) -> dict[str, list[dict[str, float]]]:
    """Cluster pivot points into horizontal support and resistance levels."""
    h, lo, c = as_array(high, "high"), as_array(low, "low"), as_array(close, "close")
    piv_h = find_pivots(h, order)["highs"]
    piv_l = find_pivots(lo, order)["lows"]
    points = [(h[i], i) for i in piv_h] + [(lo[i], i) for i in piv_l]
    points.sort()
    clusters: list[list[tuple[float, int]]] = []
    for price, idx in points:
        if clusters and abs(price / np.mean([p for p, _ in clusters[-1]]) - 1) <= tolerance:
            clusters[-1].append((price, idx))
        else:
            clusters.append([(price, idx)])
    last = float(c[-1])
    levels = []
    for cl in clusters:
        level = float(np.mean([p for p, _ in cl]))
        levels.append({"level": level, "touches": len(cl), "last_touch": max(i for _, i in cl),
                       "distance_pct": level / last - 1})
    levels.sort(key=lambda lv: (-lv["touches"], abs(lv["distance_pct"])))
    support = sorted([lv for lv in levels if lv["level"] < last], key=lambda lv: -lv["level"])[:max_levels]
    resistance = sorted([lv for lv in levels if lv["level"] >= last], key=lambda lv: lv["level"])[:max_levels]
    return {"support": support, "resistance": resistance}


def pivot_points(high: float, low: float, close: float, method: str = "classic") -> dict[str, float]:
    """Floor-trader pivot points for the next session."""
    p = (high + low + close) / 3
    rng = high - low
    if method == "classic":
        return {"pivot": p, "r1": 2 * p - low, "s1": 2 * p - high, "r2": p + rng, "s2": p - rng,
                "r3": high + 2 * (p - low), "s3": low - 2 * (high - p)}
    if method == "fibonacci":
        return {"pivot": p, "r1": p + 0.382 * rng, "s1": p - 0.382 * rng, "r2": p + 0.618 * rng,
                "s2": p - 0.618 * rng, "r3": p + rng, "s3": p - rng}
    if method == "camarilla":
        return {"pivot": p, "r1": close + rng * 1.1 / 12, "s1": close - rng * 1.1 / 12,
                "r2": close + rng * 1.1 / 6, "s2": close - rng * 1.1 / 6,
                "r3": close + rng * 1.1 / 4, "s3": close - rng * 1.1 / 4}
    raise ValidationError(f"unknown pivot method '{method}'")


def fibonacci_retracements(swing_high: float, swing_low: float, uptrend: bool = True) -> dict[str, float]:
    """Standard Fibonacci retracement levels for a swing."""
    rng = swing_high - swing_low
    require(rng > 0, "swing high must exceed swing low")
    ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    if uptrend:
        return {f"{r:.3f}": swing_high - r * rng for r in ratios}
    return {f"{r:.3f}": swing_low + r * rng for r in ratios}


def detect_divergence(close: ArrayLike, oscillator: ArrayLike, order: int = 5, lookback: int = 60) -> list[dict[str, Any]]:
    """Regular bullish/bearish divergences between price and an oscillator."""
    c = as_array(close, "close")
    o = np.asarray(oscillator, dtype=float)
    start = max(0, len(c) - lookback)
    piv = find_pivots(c[start:], order)
    out = []
    for kind, idxs in (("bearish", piv["highs"]), ("bullish", piv["lows"])):
        for a, b in zip(idxs, idxs[1:]):
            ia, ib = a + start, b + start
            if not (math.isfinite(o[ia]) and math.isfinite(o[ib])):
                continue
            if kind == "bearish" and c[ib] > c[ia] and o[ib] < o[ia]:
                out.append({"type": kind, "from": ia, "to": ib})
            if kind == "bullish" and c[ib] < c[ia] and o[ib] > o[ia]:
                out.append({"type": kind, "from": ia, "to": ib})
    return out


def hidden_markov_regimes(returns: ArrayLike, n_states: int = 2, max_iter: int = 200, tol: float = 1e-6,
                          seed: int = 0) -> dict[str, Any]:
    """Gaussian hidden Markov model fitted with Baum-Welch (EM).

    States are re-ordered by volatility so that state 0 is the calmest.
    """
    x = as_array(returns, "returns", min_length=50)
    n, k = len(x), n_states
    rng = np.random.default_rng(seed)
    qs = np.quantile(x, np.linspace(0.2, 0.8, k))
    mu = qs + rng.normal(0, 1e-6, k)
    sd = np.full(k, x.std()) * np.linspace(0.6, 1.6, k)
    trans = np.full((k, k), 0.05 / max(k - 1, 1))
    np.fill_diagonal(trans, 0.95)
    pi = np.full(k, 1.0 / k)
    prev_ll = -np.inf
    for _ in range(max_iter):
        b = sstats.norm.pdf(x[:, None], mu, sd) + 1e-300
        alpha = np.empty((n, k))
        scale = np.empty(n)
        alpha[0] = pi * b[0]
        scale[0] = alpha[0].sum()
        alpha[0] /= scale[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ trans) * b[t]
            scale[t] = alpha[t].sum()
            alpha[t] /= scale[t]
        beta = np.empty((n, k))
        beta[-1] = 1.0
        for t in range(n - 2, -1, -1):
            beta[t] = trans @ (b[t + 1] * beta[t + 1]) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi_sum = np.zeros((k, k))
        for t in range(n - 1):
            xi = alpha[t][:, None] * trans * (b[t + 1] * beta[t + 1])[None, :] / scale[t + 1]
            xi_sum += xi
        pi = gamma[0]
        trans = xi_sum / xi_sum.sum(axis=1, keepdims=True)
        weights = gamma.sum(axis=0)
        mu = (gamma * x[:, None]).sum(axis=0) / weights
        sd = np.sqrt((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / weights) + 1e-12
        ll = float(np.sum(np.log(scale)))
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll
    order = np.argsort(sd)
    mu, sd = mu[order], sd[order]
    trans = trans[np.ix_(order, order)]
    gamma = gamma[:, order]
    states = gamma.argmax(axis=1)
    expected_duration = 1 / np.maximum(1 - np.diag(trans), 1e-12)
    return {"means": mu.tolist(), "volatilities": sd.tolist(), "transition_matrix": trans.tolist(),
            "state_probabilities": gamma.tolist(), "states": states.tolist(), "current_state": int(states[-1]),
            "current_probabilities": gamma[-1].tolist(), "expected_durations": expected_duration.tolist(),
            "log_likelihood": prev_ll}


def market_regime(close: ArrayLike, returns: Optional[ArrayLike] = None) -> dict[str, Any]:
    """Label the market regime as bull/bear and calm/volatile."""
    c = as_array(close, "close", min_length=60)
    r = log_returns(c) if returns is None else as_array(returns, "returns")
    trend = detect_trend(c)
    vol = volatility_regime(r, 21, min(252, len(r)))
    bull = trend.direction in (TrendDirection.UP, TrendDirection.STRONG_UP)
    bear = trend.direction in (TrendDirection.DOWN, TrendDirection.STRONG_DOWN)
    label = ("bull" if bull else "bear" if bear else "range") + "-" + ("volatile" if vol["regime"] in ("elevated", "stressed") else "calm")
    return {"regime": label, "trend": trend.direction.value, "volatility_regime": vol["regime"],
            "trend_score": trend.score, "short_vol": vol["short_vol"], "long_vol": vol["long_vol"]}


def candlestick_patterns(open_: ArrayLike, high: ArrayLike, low: ArrayLike, close: ArrayLike) -> list[dict[str, Any]]:
    """Detect common single and two-bar candlestick patterns."""
    o, h, lo, c = (as_array(v, n) for v, n in ((open_, "open"), (high, "high"), (low, "low"), (close, "close")))
    out = []
    for i in range(len(c)):
        body = abs(c[i] - o[i])
        rng = h[i] - lo[i]
        if rng <= 0:
            continue
        upper = h[i] - max(c[i], o[i])
        lower = min(c[i], o[i]) - lo[i]
        if body <= 0.1 * rng:
            out.append({"index": i, "pattern": "doji", "bias": "neutral"})
        elif lower >= 2 * body and upper <= 0.3 * body:
            out.append({"index": i, "pattern": "hammer", "bias": "bullish"})
        elif upper >= 2 * body and lower <= 0.3 * body:
            out.append({"index": i, "pattern": "shooting star", "bias": "bearish"})
        if i > 0:
            prev_body = abs(c[i - 1] - o[i - 1])
            if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1] and body > prev_body:
                out.append({"index": i, "pattern": "bullish engulfing", "bias": "bullish"})
            if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1] and body > prev_body:
                out.append({"index": i, "pattern": "bearish engulfing", "bias": "bearish"})
    return out


# =============================================================================
# SECTION 55. EQUITY MARKET ANALYSIS
# =============================================================================


@dataclass
class EquitySnapshot(ResultBase):
    symbol: str
    last_price: float
    change_1d: float
    change_1w: float
    change_1m: float
    change_3m: float
    change_ytd: Optional[float]
    change_1y: Optional[float]
    high_52w: float
    low_52w: float
    distance_from_high: float
    volatility_30d: float
    volatility_1y: float
    beta: Optional[float]
    rsi_14: float
    trend: str
    regime: str
    average_volume: Optional[float]
    signals: list[str]


def _period_change(c: np.ndarray, periods: int) -> float:
    return float(c[-1] / c[-periods - 1] - 1) if len(c) > periods else float("nan")


def analyze_equity(symbol: str, ohlcv: Union[pd.DataFrame, Mapping[str, ArrayLike]], *,
                   market_close: Optional[ArrayLike] = None, dates: Optional[Sequence[Any]] = None) -> EquitySnapshot:
    """Price action, momentum, volatility and trend profile for a stock."""
    f = ohlc_frame(ohlcv)
    c = f["close"].to_numpy(float)
    require(len(c) >= 30, "at least 30 observations are required")
    r = log_returns(c)
    window = min(252, len(c))
    hi = float(f["high"].to_numpy(float)[-window:].max())
    lo = float(f["low"].to_numpy(float)[-window:].min())
    beta = None
    if market_close is not None:
        m = as_array(market_close, "market_close")
        n = min(len(m), len(c), 253)
        beta = estimate_beta(simple_returns(c[-n:]), simple_returns(m[-n:]))["beta"]
    ytd = None
    if dates is not None:
        idx = pd.DatetimeIndex(pd.to_datetime(list(dates)))
        this_year = idx.year == idx[-1].year
        first = int(np.argmax(this_year))
        base = first - 1 if first > 0 else first
        ytd = float(c[-1] / c[base] - 1)
    trend = detect_trend(c, f["high"].to_numpy(float), f["low"].to_numpy(float))
    rsi_val = float(rsi(c)[-1])
    signals = list(trend.signals)
    if rsi_val > 70:
        signals.append(f"RSI {rsi_val:.0f}: overbought")
    elif rsi_val < 30:
        signals.append(f"RSI {rsi_val:.0f}: oversold")
    m = macd(c)
    if len(c) > 35 and math.isfinite(m["histogram"][-1]) and math.isfinite(m["histogram"][-2]):
        if m["histogram"][-2] < 0 < m["histogram"][-1]:
            signals.append("MACD bullish crossover")
        elif m["histogram"][-2] > 0 > m["histogram"][-1]:
            signals.append("MACD bearish crossover")
    bb = bollinger_bands(c)
    if math.isfinite(bb["percent_b"][-1]):
        if bb["percent_b"][-1] > 1:
            signals.append("close above the upper Bollinger Band")
        elif bb["percent_b"][-1] < 0:
            signals.append("close below the lower Bollinger Band")
    vol_series = f["volume"].to_numpy(float)
    avg_vol = float(vol_series[-20:].mean()) if vol_series.any() else None
    return EquitySnapshot(
        symbol=symbol.upper(),
        last_price=float(c[-1]),
        change_1d=_period_change(c, 1),
        change_1w=_period_change(c, 5),
        change_1m=_period_change(c, 21),
        change_3m=_period_change(c, 63),
        change_ytd=ytd,
        change_1y=_period_change(c, 252) if len(c) > 252 else None,
        high_52w=hi,
        low_52w=lo,
        distance_from_high=float(c[-1] / hi - 1),
        volatility_30d=float(r[-21:].std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)),
        volatility_1y=float(r[-252:].std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)),
        beta=beta,
        rsi_14=rsi_val,
        trend=trend.direction.value,
        regime=market_regime(c)["regime"] if len(c) >= 60 else "insufficient history",
        average_volume=avg_vol,
        signals=signals,
    )


def relative_strength(asset_close: ArrayLike, benchmark_close: ArrayLike, window: int = 63) -> dict[str, Any]:
    """Relative strength line and its recent momentum versus a benchmark."""
    a, b = as_array(asset_close, "asset_close"), as_array(benchmark_close, "benchmark_close")
    n = min(len(a), len(b))
    rs = a[-n:] / b[-n:]
    rs = rs / rs[0]
    change = float(rs[-1] / rs[-min(window, n - 1) - 1] - 1) if n > 1 else 0.0
    return {"relative_strength": rs.tolist(), "rs_change": change,
            "outperforming": change > 0, "rs_new_high": bool(rs[-1] >= rs[-min(252, n):].max())}


def market_breadth(closes: pd.DataFrame, window: int = 50) -> dict[str, Any]:
    """Breadth statistics for a universe: advancers, decliners, % above MA, highs/lows."""
    require(len(closes) > window, "not enough history for breadth")
    last, prev = closes.iloc[-1], closes.iloc[-2]
    adv = int((last > prev).sum())
    dec = int((last < prev).sum())
    above = float((last > closes.rolling(window).mean().iloc[-1]).mean())
    hi = float((last >= closes.iloc[-min(252, len(closes)):].max()).mean())
    lo = float((last <= closes.iloc[-min(252, len(closes)):].min()).mean())
    daily = np.sign(closes.diff().iloc[1:])
    ad_line = (daily.clip(lower=0).sum(axis=1) - (-daily.clip(upper=0)).sum(axis=1)).cumsum()
    return {"advancers": adv, "decliners": dec, "advance_decline_ratio": safe_divide(adv, dec, float("inf")),
            "pct_above_ma": above, "pct_new_highs": hi, "pct_new_lows": lo,
            "advance_decline_line": ad_line.tolist()}


def sector_rotation(sector_closes: pd.DataFrame, short: int = 21, long: int = 126) -> list[dict[str, Any]]:
    """Relative rotation style quadrant classification of sectors versus their average."""
    require(len(sector_closes) > long, "not enough history for sector rotation")
    bench = sector_closes.mean(axis=1)
    rows = []
    for col in sector_closes.columns:
        rs = sector_closes[col] / bench
        ratio = float(rs.iloc[-1] / rs.iloc[-long - 1])
        mom = float(rs.iloc[-1] / rs.iloc[-short - 1])
        quadrant = ("leading" if ratio >= 1 and mom >= 1 else "weakening" if ratio >= 1 else
                    "improving" if mom >= 1 else "lagging")
        rows.append({"sector": col, "relative_strength": ratio, "momentum": mom, "quadrant": quadrant})
    return sorted(rows, key=lambda r: -r["relative_strength"])


def screen_equities(snapshots: Sequence[EquitySnapshot], criteria: Mapping[str, tuple[Optional[float], Optional[float]]]) -> list[EquitySnapshot]:
    """Filter snapshots by numeric ranges, e.g. ``{"rsi_14": (None, 30)}``."""
    out = []
    for snap in snapshots:
        ok = True
        for attr, (lo_, hi_) in criteria.items():
            val = getattr(snap, attr, None)
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
                ok = False
                break
            if (lo_ is not None and val < lo_) or (hi_ is not None and val > hi_):
                ok = False
                break
        if ok:
            out.append(snap)
    return out


def earnings_reaction(close: ArrayLike, event_index: int, window: int = 5,
                      market_close: Optional[ArrayLike] = None) -> dict[str, float]:
    """Raw and market-adjusted price reaction around an earnings date."""
    c = as_array(close, "close")
    require(window <= event_index < len(c) - window, "event window falls outside the data")
    pre = float(c[event_index - 1])
    raw_1d = float(c[event_index] / pre - 1)
    raw_window = float(c[event_index + window] / c[event_index - window] - 1)
    out = {"day_return": raw_1d, "window_return": raw_window}
    if market_close is not None:
        m = as_array(market_close, "market_close")
        mkt_1d = float(m[event_index] / m[event_index - 1] - 1)
        mkt_w = float(m[event_index + window] / m[event_index - window] - 1)
        out.update({"abnormal_day_return": raw_1d - mkt_1d, "abnormal_window_return": raw_window - mkt_w})
    return out


def event_study(asset_returns: ArrayLike, market_returns: ArrayLike, event_indices: Sequence[int],
                estimation_window: int = 120, event_window: tuple[int, int] = (-5, 5)) -> dict[str, Any]:
    """Market model event study: average and cumulative abnormal returns with t-stats."""
    r = as_array(asset_returns, "asset_returns")
    m = as_array(market_returns, "market_returns")
    ensure_same_length(r, m, names=["asset", "market"])
    lo_, hi_ = event_window
    ars = []
    for ev in event_indices:
        est_start = ev + lo_ - estimation_window
        if est_start < 0 or ev + hi_ >= len(r):
            continue
        est = slice(est_start, ev + lo_)
        beta_info = estimate_beta(r[est], m[est])
        win = slice(ev + lo_, ev + hi_ + 1)
        expected = beta_info["alpha"] + beta_info["beta"] * m[win]
        ars.append(r[win] - expected)
    require(bool(ars), "no events had enough surrounding data")
    ar = np.array(ars)
    aar = ar.mean(axis=0)
    car = np.cumsum(aar)
    sd = ar.std(axis=0, ddof=1) if len(ars) > 1 else np.full(ar.shape[1], np.nan)
    t = aar / (sd / math.sqrt(len(ars)))
    total_car = ar.sum(axis=1)
    car_t = float(total_car.mean() / (total_car.std(ddof=1) / math.sqrt(len(ars)))) if len(ars) > 1 else float("nan")
    return {"events": len(ars), "offsets": list(range(lo_, hi_ + 1)), "average_abnormal_returns": aar.tolist(),
            "cumulative_abnormal_returns": car.tolist(), "t_statistics": t.tolist(),
            "total_car": float(total_car.mean()), "car_t_statistic": car_t}


# =============================================================================
# SECTION 56. FOREIGN EXCHANGE ANALYSIS
# =============================================================================


def parse_currency_pair(pair: str) -> tuple[str, str]:
    """Split 'EURUSD', 'EUR/USD' or 'eur-usd' into (base, quote)."""
    cleaned = re.sub(r"[^A-Za-z]", "", pair).upper()
    require(len(cleaned) == 6, f"invalid currency pair '{pair}'")
    return cleaned[:3], cleaned[3:]


def cross_rate(rate_a: float, pair_a: str, rate_b: float, pair_b: str, target: str) -> float:
    """Derive a cross rate from two quotes sharing a common currency.

    Example: EURUSD 1.10 and USDJPY 150 give EURJPY 165.
    """
    graph: dict[str, dict[str, float]] = defaultdict(dict)
    for rate, pair in ((rate_a, pair_a), (rate_b, pair_b)):
        ensure_positive(rate, "rate")
        b, q = parse_currency_pair(pair)
        graph[b][q] = rate
        graph[q][b] = 1.0 / rate
    base, quote = parse_currency_pair(target)
    if quote in graph[base]:
        return graph[base][quote]
    for mid in graph[base]:
        if quote in graph[mid]:
            return graph[base][mid] * graph[mid][quote]
    raise ValidationError(f"cannot derive {target} from {pair_a} and {pair_b}")


def triangular_arbitrage(rates: Mapping[str, float], fee: float = 0.0) -> list[dict[str, Any]]:
    """Search all currency triangles for arbitrage after a proportional fee per leg."""
    graph: dict[str, dict[str, float]] = defaultdict(dict)
    for pair, rate in rates.items():
        b, q = parse_currency_pair(pair)
        graph[b][q] = rate * (1 - fee)
        graph[q][b] = (1.0 / rate) * (1 - fee)
    found = []
    currencies = sorted(graph)
    for a, b, c in itertools.permutations(currencies, 3):
        if b in graph[a] and c in graph[b] and a in graph[c]:
            gross = graph[a][b] * graph[b][c] * graph[c][a]
            if gross > 1 + 1e-12 and a == min(a, b, c):
                found.append({"path": [a, b, c, a], "gross_return": gross - 1})
    return sorted(found, key=lambda r: -r["gross_return"])


def forward_rate_irp(spot: float, domestic_rate: float, foreign_rate: float, years: float,
                     *, continuous: bool = False) -> float:
    """Covered interest parity forward (spot quoted as domestic per unit of foreign)."""
    ensure_positive(spot, "spot")
    if continuous:
        return spot * math.exp((domestic_rate - foreign_rate) * years)
    return spot * ((1 + domestic_rate) / (1 + foreign_rate)) ** years


def forward_points(spot: float, forward: float, pip_factor: float = 1e4) -> float:
    """Forward premium or discount expressed in pips."""
    return (forward - spot) * pip_factor


def covered_interest_deviation(spot: float, forward: float, domestic_rate: float, foreign_rate: float,
                               years: float) -> dict[str, float]:
    """Cross-currency basis: deviation of the market forward from CIP."""
    theoretical = forward_rate_irp(spot, domestic_rate, foreign_rate, years)
    implied_domestic = (forward / spot) ** (1 / years) * (1 + foreign_rate) - 1
    return {"theoretical_forward": theoretical, "market_forward": forward,
            "mispricing_pct": forward / theoretical - 1, "basis_bp": (implied_domestic - domestic_rate) * 1e4}


def uncovered_interest_parity_expectation(spot: float, domestic_rate: float, foreign_rate: float, years: float = 1.0) -> float:
    """Expected future spot implied by uncovered interest parity."""
    return forward_rate_irp(spot, domestic_rate, foreign_rate, years)


def purchasing_power_parity(spot: float, domestic_inflation: float, foreign_inflation: float, years: float = 1.0) -> dict[str, float]:
    """Relative PPP expected spot and the implied over/undervaluation."""
    expected = spot * ((1 + domestic_inflation) / (1 + foreign_inflation)) ** years
    return {"ppp_expected_spot": expected, "expected_change": expected / spot - 1}


def real_exchange_rate(spot: float, domestic_price_index: float, foreign_price_index: float) -> float:
    """Real exchange rate = S * P_foreign / P_domestic."""
    return spot * foreign_price_index / domestic_price_index


def carry_trade_return(spot_start: float, spot_end: float, funding_rate: float, investment_rate: float,
                       years: float = 1.0, *, invest_in_base: bool = True) -> dict[str, float]:
    """Return of borrowing the funding currency to invest in the high-yield currency.

    With ``invest_in_base`` the investment currency is the pair's base
    currency (a rise in the quote rate is a gain).
    """
    fx = spot_end / spot_start - 1 if invest_in_base else spot_start / spot_end - 1
    carry = (investment_rate - funding_rate) * years
    total = (1 + investment_rate * years) * (1 + fx) - (1 + funding_rate * years)
    return {"carry": carry, "fx_return": fx, "total_return": total}


def fx_volatility_analysis(rates: ArrayLike, periods: Union[int, str] = "daily") -> dict[str, float]:
    """Volatility profile of an exchange rate series."""
    r = log_returns(rates)
    n = periods_per_year(periods)
    return {"realized_vol": float(r.std(ddof=1) * math.sqrt(n)),
            "vol_1m": float(r[-21:].std(ddof=1) * math.sqrt(n)) if len(r) >= 21 else float("nan"),
            "vol_3m": float(r[-63:].std(ddof=1) * math.sqrt(n)) if len(r) >= 63 else float("nan"),
            "skewness": float(sstats.skew(r)), "kurtosis": float(sstats.kurtosis(r)),
            "max_daily_move": float(np.abs(r).max())}


def currency_strength_index(pair_closes: Mapping[str, ArrayLike], window: int = 21) -> dict[str, float]:
    """Average performance of each currency against all others over a window."""
    scores: dict[str, list[float]] = defaultdict(list)
    for pair, closes in pair_closes.items():
        c = as_array(closes, pair, min_length=window + 1)
        change = float(c[-1] / c[-window - 1] - 1)
        base, quote = parse_currency_pair(pair)
        scores[base].append(change)
        scores[quote].append(-change)
    return dict(sorted(((ccy, float(np.mean(v))) for ccy, v in scores.items()), key=lambda kv: -kv[1]))


def fx_hedge_analysis(foreign_asset_returns: ArrayLike, fx_returns: ArrayLike, hedge_cost_annual: float = 0.0,
                      periods: Union[int, str] = "monthly") -> dict[str, Any]:
    """Compare unhedged, fully hedged and optimally hedged foreign returns."""
    a = as_array(foreign_asset_returns, "foreign_asset_returns", min_length=12)
    f = as_array(fx_returns, "fx_returns", min_length=12)
    ensure_same_length(a, f, names=["asset", "fx"])
    n = periods_per_year(periods)
    cost = hedge_cost_annual / n
    unhedged = (1 + a) * (1 + f) - 1
    hedged = a - cost
    combined = unhedged
    h_opt = float(np.cov(combined, f, ddof=1)[0, 1] / np.var(f, ddof=1))
    h_opt = clamp(h_opt, 0.0, 1.0)
    optimal = unhedged - h_opt * f - h_opt * cost
    vol = lambda x: float(np.std(x, ddof=1) * math.sqrt(n))  # noqa: E731
    return {"unhedged_vol": vol(unhedged), "hedged_vol": vol(hedged), "optimal_hedge_ratio": h_opt,
            "optimal_vol": vol(optimal), "unhedged_return": annualized_return(unhedged, n),
            "hedged_return": annualized_return(hedged, n), "optimal_return": annualized_return(optimal, n)}


def garman_kohlhagen_price(spot: float, strike: float, t: float, domestic_rate: float, foreign_rate: float,
                           vol: float, option_type: Union[OptionType, str] = OptionType.CALL) -> float:
    """FX option price (Black-Scholes with the foreign rate as dividend yield)."""
    return black_scholes_price(spot, strike, t, domestic_rate, vol, option_type, dividend=foreign_rate)


# =============================================================================
# SECTION 57. CRYPTOCURRENCY ANALYSIS
# =============================================================================


def crypto_volatility(prices: ArrayLike) -> dict[str, float]:
    """Volatility metrics annualised on 365 trading days."""
    r = log_returns(prices)
    n = CRYPTO_DAYS_PER_YEAR
    return {"annualized_vol": float(r.std(ddof=1) * math.sqrt(n)),
            "vol_7d": float(r[-7:].std(ddof=1) * math.sqrt(n)) if len(r) >= 7 else float("nan"),
            "vol_30d": float(r[-30:].std(ddof=1) * math.sqrt(n)) if len(r) >= 30 else float("nan"),
            "downside_vol": float(np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * math.sqrt(n)),
            "largest_daily_drop": float(r.min()), "largest_daily_gain": float(r.max())}


def nvt_ratio(market_cap: float, daily_onchain_volume: ArrayLike, window: int = 28) -> float:
    """Network Value to Transactions ratio using a smoothed transaction volume."""
    v = as_array(daily_onchain_volume, "daily_onchain_volume", min_length=window)
    return safe_divide(market_cap, float(v[-window:].mean()))


def mvrv_ratio(market_cap: float, realized_cap: float) -> dict[str, Any]:
    """Market value to realised value with a valuation zone."""
    ratio = safe_divide(market_cap, realized_cap)
    zone = "overheated" if ratio > 3.5 else "elevated" if ratio > 2.0 else "undervalued" if ratio < 1.0 else "fair"
    return {"mvrv": ratio, "zone": zone}


def stock_to_flow(circulating_supply: float, annual_issuance: float) -> float:
    """Stock-to-flow scarcity ratio."""
    ensure_positive(annual_issuance, "annual_issuance")
    return circulating_supply / annual_issuance


def halving_schedule(block_height: int, initial_reward: float = 50.0, interval: int = 210_000,
                     blocks_per_day: float = 144.0) -> dict[str, Any]:
    """Current block reward, next halving height and estimated days remaining."""
    ensure_int(block_height, "block_height", minimum=0)
    era = block_height // interval
    next_height = (era + 1) * interval
    return {"era": era, "current_reward": initial_reward / 2**era, "next_halving_height": next_height,
            "blocks_remaining": next_height - block_height,
            "estimated_days_remaining": (next_height - block_height) / blocks_per_day}


def funding_rate_carry(funding_rates: ArrayLike, periods_per_day: int = 3) -> dict[str, float]:
    """Annualised perpetual swap funding (positive means longs pay shorts)."""
    f = as_array(funding_rates, "funding_rates")
    annual = float(f.mean() * periods_per_day * 365)
    return {"average_rate": float(f.mean()), "annualized": annual,
            "positive_share": float((f > 0).mean()), "basis_trade_yield": annual}


def futures_basis(spot: float, futures_price: float, days_to_expiry: float) -> dict[str, float]:
    """Annualised futures basis (cash-and-carry yield)."""
    ensure_positive(spot, "spot")
    ensure_positive(days_to_expiry, "days_to_expiry")
    basis = futures_price / spot - 1
    return {"basis": basis, "annualized_basis": (1 + basis) ** (365 / days_to_expiry) - 1,
            "structure": "contango" if basis > 0 else "backwardation"}


def crypto_correlation_regime(crypto_returns: ArrayLike, equity_returns: ArrayLike, window: int = 30) -> dict[str, Any]:
    """Rolling correlation of a crypto asset with equities and its current regime."""
    rc = rolling_correlation(crypto_returns, equity_returns, window)
    current = float(rc[-1])
    label = "risk-on (highly correlated)" if current > 0.5 else "decoupled" if abs(current) < 0.2 else "moderately correlated"
    return {"current": current, "average": float(np.nanmean(rc)), "regime": label, "series": rc.tolist()}


def onchain_activity_score(active_addresses: ArrayLike, transactions: ArrayLike, window: int = 30) -> dict[str, float]:
    """Growth of network activity versus its trailing average."""
    a = as_array(active_addresses, "active_addresses", min_length=2 * window)
    t = as_array(transactions, "transactions", min_length=2 * window)
    a_g = float(a[-window:].mean() / a[-2 * window : -window].mean() - 1)
    t_g = float(t[-window:].mean() / t[-2 * window : -window].mean() - 1)
    return {"address_growth": a_g, "transaction_growth": t_g, "activity_score": 50 + 50 * math.tanh((a_g + t_g) * 2)}


def analyze_crypto(symbol: str, prices: ArrayLike, *, equity_prices: Optional[ArrayLike] = None,
                   market_cap: Optional[float] = None, realized_cap: Optional[float] = None) -> dict[str, Any]:
    """Combined crypto asset dashboard."""
    p = as_array(prices, "prices", min_length=60)
    r = simple_returns(p)
    out: dict[str, Any] = {
        "symbol": symbol.upper(),
        "price": float(p[-1]),
        "change_24h": float(p[-1] / p[-2] - 1),
        "change_7d": float(p[-1] / p[-8] - 1),
        "change_30d": float(p[-1] / p[-31] - 1),
        "volatility": crypto_volatility(p),
        "max_drawdown": max_drawdown(r)["max_drawdown"],
        "rsi_14": float(rsi(p)[-1]),
        "trend": detect_trend(p).direction.value,
        "sharpe_ratio": sharpe_ratio(r, periods="crypto_daily"),
    }
    if equity_prices is not None:
        e = as_array(equity_prices, "equity_prices")
        n = min(len(e), len(p))
        out["equity_correlation"] = crypto_correlation_regime(simple_returns(p[-n:]), simple_returns(e[-n:]))
        out["equity_correlation"].pop("series", None)
    if market_cap is not None and realized_cap is not None:
        out["mvrv"] = mvrv_ratio(market_cap, realized_cap)
    return out


# =============================================================================
# SECTION 58. COMMODITY ANALYSIS
# =============================================================================


@dataclass
class FuturesContract(ResultBase):
    symbol: str
    expiry_months: float
    price: float
    open_interest: Optional[float] = None


def term_structure_analysis(contracts: Sequence[FuturesContract], spot: Optional[float] = None) -> dict[str, Any]:
    """Shape, slope and roll yield of a futures curve."""
    curve = sorted(contracts, key=lambda c: c.expiry_months)
    require(len(curve) >= 2, "need at least two contracts")
    front, back = curve[0], curve[-1]
    slope = (back.price / front.price - 1) / ((back.expiry_months - front.expiry_months) / 12)
    roll = (front.price / curve[1].price - 1) * 12 / (curve[1].expiry_months - front.expiry_months)
    diffs = np.diff([c.price for c in curve])
    if np.all(diffs > 0):
        shape = "contango"
    elif np.all(diffs < 0):
        shape = "backwardation"
    else:
        shape = "mixed (humped)"
    out = {"shape": shape, "annualized_slope": float(slope), "front_roll_yield": float(roll),
           "curve": [{"expiry_months": c.expiry_months, "price": c.price} for c in curve]}
    if spot is not None:
        out["spot_basis"] = float(front.price / spot - 1)
    return out


def implied_convenience_yield(spot: float, futures_price: float, rate: float, storage_cost: float, years: float) -> float:
    """Convenience yield implied by cost of carry: F = S e^{(r + u - y)T}."""
    ensure_positive(spot, "spot")
    ensure_positive(years, "years")
    return rate + storage_cost - math.log(futures_price / spot) / years


def cost_of_carry_price(spot: float, rate: float, storage_cost: float, convenience_yield: float, years: float) -> float:
    """Theoretical futures price under continuous cost of carry."""
    return spot * math.exp((rate + storage_cost - convenience_yield) * years)


def roll_return_decomposition(spot_return: float, futures_total_return: float, collateral_return: float) -> dict[str, float]:
    """Split commodity futures total return into spot, roll and collateral components."""
    roll = futures_total_return - spot_return - collateral_return
    return {"spot_return": spot_return, "roll_return": roll, "collateral_return": collateral_return,
            "total_return": futures_total_return}


def seasonality_profile(prices: pd.Series) -> pd.DataFrame:
    """Average return and hit rate by calendar month."""
    require(isinstance(prices.index, pd.DatetimeIndex), "prices need a DatetimeIndex")
    monthly = prices.resample("ME").last().pct_change().dropna()
    grouped = monthly.groupby(monthly.index.month)
    table = pd.DataFrame({"average_return": grouped.mean(), "median_return": grouped.median(),
                          "hit_rate": grouped.apply(lambda s: float((s > 0).mean())), "observations": grouped.size()})
    table.index = [calendar.month_abbr[m] for m in table.index]
    return table


def crack_spread(crude_price: float, gasoline_price: float, heating_oil_price: float,
                 ratio: tuple[int, int, int] = (3, 2, 1)) -> float:
    """3:2:1 crack spread per barrel (products in USD/gallon, crude in USD/barrel)."""
    c, g, h = ratio
    return (g * gasoline_price * 42 + h * heating_oil_price * 42 - c * crude_price) / c


def spark_spread(power_price: float, gas_price: float, heat_rate: float = 7.0) -> float:
    """Gross margin of a gas-fired plant (USD/MWh); gas in USD/MMBtu."""
    return power_price - gas_price * heat_rate


def gold_silver_ratio(gold: ArrayLike, silver: ArrayLike) -> dict[str, float]:
    """Gold/silver ratio with its percentile versus history."""
    g, s = as_array(gold, "gold"), as_array(silver, "silver")
    ensure_same_length(g, s, names=["gold", "silver"])
    ratio = g / s
    return {"current": float(ratio[-1]), "average": float(ratio.mean()),
            "percentile": float((ratio < ratio[-1]).mean() * 100), "zscore": float(zscore(ratio)[-1])}


def analyze_commodity(symbol: str, prices: Union[pd.Series, ArrayLike],
                      curve: Optional[Sequence[FuturesContract]] = None) -> dict[str, Any]:
    """Price, trend, volatility, seasonality and curve diagnostics for a commodity."""
    series = prices if isinstance(prices, pd.Series) else pd.Series(as_array(prices, "prices"))
    p = series.to_numpy(dtype=float)
    require(len(p) >= 60, "at least 60 observations are required")
    out: dict[str, Any] = {
        "symbol": symbol.upper(),
        "price": float(p[-1]),
        "change_1m": _period_change(p, 21),
        "change_3m": _period_change(p, 63),
        "change_1y": _period_change(p, 252) if len(p) > 252 else None,
        "volatility": close_to_close_volatility(p),
        "trend": detect_trend(p).direction.value,
        "percentile_1y": float((p[-252:] < p[-1]).mean() * 100),
    }
    if isinstance(series.index, pd.DatetimeIndex) and len(series) > 400:
        seas = seasonality_profile(series)
        nxt = calendar.month_abbr[(series.index[-1].month % 12) + 1]
        out["next_month_seasonality"] = seas.loc[nxt].to_dict() if nxt in seas.index else None
    if curve:
        out["term_structure"] = term_structure_analysis(curve, float(p[-1]))
    return out


# =============================================================================
# SECTION 59. MARKET VOLATILITY MONITORING
# =============================================================================


@dataclass
class VolatilityAlert(ResultBase):
    symbol: str
    alert_type: str
    severity: str
    message: str
    value: float
    threshold: float
    timestamp: str


class VolatilityMonitor:
    """Watches a universe of price series and raises volatility alerts.

    The monitor keeps per-symbol thresholds and the last alert time so that
    repeated breaches do not spam subscribers (``cooldown_minutes``).
    """

    def __init__(self, *, spike_zscore: float = 3.0, regime_ratio: float = 1.5, gap_threshold: float = 0.05,
                 cooldown_minutes: int = 60) -> None:
        self.spike_zscore = spike_zscore
        self.regime_ratio = regime_ratio
        self.gap_threshold = gap_threshold
        self.cooldown = _dt.timedelta(minutes=cooldown_minutes)
        self._last_alert: dict[tuple[str, str], _dt.datetime] = {}
        self.history: list[VolatilityAlert] = []

    def _emit(self, alert: VolatilityAlert, now: _dt.datetime) -> Optional[VolatilityAlert]:
        key = (alert.symbol, alert.alert_type)
        last = self._last_alert.get(key)
        if last is not None and now - last < self.cooldown:
            return None
        self._last_alert[key] = now
        self.history.append(alert)
        return alert

    def check(self, symbol: str, close: ArrayLike, open_: Optional[ArrayLike] = None,
              now: Optional[_dt.datetime] = None) -> list[VolatilityAlert]:
        """Evaluate one symbol and return any new alerts."""
        c = as_array(close, "close", min_length=30)
        ts = now or _dt.datetime.now(_dt.timezone.utc)
        stamp = ts.isoformat()
        r = log_returns(c)
        alerts: list[VolatilityAlert] = []
        hist = r[:-1]
        z = (r[-1] - hist.mean()) / hist.std(ddof=1) if hist.std(ddof=1) > 0 else 0.0
        if abs(z) >= self.spike_zscore:
            sev = "critical" if abs(z) >= self.spike_zscore * 1.5 else "warning"
            a = self._emit(VolatilityAlert(symbol, "return_spike", sev,
                                           f"{symbol} moved {r[-1]:+.2%} ({z:+.1f} sigma)", float(z),
                                           self.spike_zscore, stamp), ts)
            if a:
                alerts.append(a)
        regime = volatility_regime(r, 10, min(len(r), 252))
        if regime["ratio"] >= self.regime_ratio:
            a = self._emit(VolatilityAlert(symbol, "volatility_regime", "warning",
                                           f"{symbol} short-term volatility is {regime['ratio']:.1f}x its long-run level",
                                           regime["ratio"], self.regime_ratio, stamp), ts)
            if a:
                alerts.append(a)
        if open_ is not None:
            o = as_array(open_, "open")
            gap = o[-1] / c[-2] - 1
            if abs(gap) >= self.gap_threshold:
                a = self._emit(VolatilityAlert(symbol, "price_gap", "warning",
                                               f"{symbol} gapped {gap:+.2%} at the open", float(gap),
                                               self.gap_threshold, stamp), ts)
                if a:
                    alerts.append(a)
        return alerts

    def scan(self, universe: Mapping[str, ArrayLike], now: Optional[_dt.datetime] = None) -> list[VolatilityAlert]:
        """Check every symbol in a universe of close price series."""
        out: list[VolatilityAlert] = []
        for symbol, closes in universe.items():
            try:
                out.extend(self.check(symbol, closes, now=now))
            except (ValidationError, InsufficientDataError) as exc:
                logger.debug("skipping %s: %s", symbol, exc)
        return sorted(out, key=lambda a: (a.severity != "critical", -abs(a.value)))


def market_stress_index(component_zscores: Mapping[str, float], weights: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Composite stress indicator from standardised components (e.g. VIX, credit spreads)."""
    require(bool(component_zscores), "at least one component is required")
    w = weights or {k: 1.0 for k in component_zscores}
    total = sum(w.get(k, 0.0) for k in component_zscores)
    require(total > 0, "weights must be positive")
    value = sum(component_zscores[k] * w.get(k, 0.0) for k in component_zscores) / total
    level = "extreme" if value > 2 else "high" if value > 1 else "normal" if value > -1 else "complacent"
    return {"index": value, "level": level, "components": dict(component_zscores)}


def vix_term_structure_signal(vix_spot: float, vix_3m: float) -> dict[str, Any]:
    """Classic VIX/VIX3M ratio signal (backwardation signals stress)."""
    ensure_positive(vix_3m, "vix_3m")
    ratio = vix_spot / vix_3m
    return {"ratio": ratio, "structure": "backwardation" if ratio > 1 else "contango",
            "signal": "risk-off" if ratio > 1.05 else "neutral" if ratio > 0.9 else "risk-on"}


def cross_asset_volatility_dashboard(price_map: Mapping[str, ArrayLike]) -> list[dict[str, Any]]:
    """Current versus historical volatility for many assets, sorted by stress ratio."""
    rows = []
    for sym, prices in price_map.items():
        p = as_array(prices, sym, min_length=60)
        r = log_returns(p)
        reg = volatility_regime(r, 21, min(252, len(r)))
        cone = volatility_cone(r, windows=(21,))
        pct = None
        if cone:
            c0 = cone[0]
            pct = (c0["current"] - c0["min"]) / (c0["max"] - c0["min"]) * 100 if c0["max"] > c0["min"] else 50.0
        rows.append({"symbol": sym, "current_vol": reg["short_vol"], "long_run_vol": reg["long_vol"],
                     "ratio": reg["ratio"], "regime": reg["regime"], "vol_percentile": pct})
    return sorted(rows, key=lambda r: -r["ratio"])


# =============================================================================
# SECTION 60. MARKET DATA PROVIDERS
# =============================================================================


@dataclass
class PriceBar(ResultBase):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class MarketDataProvider:
    """Interface every market data source implements."""

    name = "base"

    def get_history(self, symbol: str, start: Optional[str] = None, end: Optional[str] = None,
                    interval: str = "1d") -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def get_quote(self, symbol: str) -> dict[str, Any]:
        hist = self.get_history(symbol)
        require(not hist.empty, f"no data for {symbol}")
        last, prev = hist.iloc[-1], hist.iloc[-2] if len(hist) > 1 else hist.iloc[-1]
        return {"symbol": symbol.upper(), "price": float(last["close"]), "previous_close": float(prev["close"]),
                "change": float(last["close"] - prev["close"]),
                "change_pct": float(last["close"] / prev["close"] - 1), "volume": float(last["volume"]),
                "as_of": str(hist.index[-1].date()) if hasattr(hist.index[-1], "date") else str(hist.index[-1]),
                "source": self.name}

    def get_closes(self, symbols: Sequence[str], start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
        """Aligned close prices for several symbols (inner join on dates)."""
        frames = {s.upper(): self.get_history(s, start, end)["close"] for s in symbols}
        return pd.DataFrame(frames).dropna()


# Asset parameter presets for the deterministic synthetic market used in demos
# and tests: (annual drift, annual volatility, start price, asset class).
SYNTHETIC_UNIVERSE: dict[str, tuple[float, float, float, str, str]] = {
    "AAPL": (0.15, 0.28, 150.0, "equity", "Technology"),
    "MSFT": (0.14, 0.25, 300.0, "equity", "Technology"),
    "NVDA": (0.30, 0.50, 400.0, "equity", "Technology"),
    "AMZN": (0.12, 0.32, 130.0, "equity", "Consumer Discretionary"),
    "GOOGL": (0.11, 0.27, 120.0, "equity", "Communication Services"),
    "JPM": (0.09, 0.24, 140.0, "equity", "Financials"),
    "XOM": (0.07, 0.26, 100.0, "equity", "Energy"),
    "JNJ": (0.05, 0.16, 160.0, "equity", "Health Care"),
    "PG": (0.06, 0.15, 150.0, "equity", "Consumer Staples"),
    "SPY": (0.09, 0.17, 450.0, "equity", "Index"),
    "QQQ": (0.12, 0.22, 380.0, "equity", "Index"),
    "TLT": (0.02, 0.15, 95.0, "fixed_income", "Government"),
    "IEF": (0.025, 0.07, 95.0, "fixed_income", "Government"),
    "LQD": (0.035, 0.09, 108.0, "fixed_income", "Corporate"),
    "GLD": (0.05, 0.15, 185.0, "commodity", "Precious Metals"),
    "USO": (0.03, 0.38, 70.0, "commodity", "Energy"),
    "BTC-USD": (0.40, 0.65, 40000.0, "crypto", "Digital Assets"),
    "ETH-USD": (0.35, 0.80, 2200.0, "crypto", "Digital Assets"),
    "EURUSD": (0.0, 0.08, 1.09, "fx", "Currencies"),
    "USDJPY": (0.01, 0.10, 145.0, "fx", "Currencies"),
    "GBPUSD": (0.0, 0.09, 1.26, "fx", "Currencies"),
}


class SyntheticMarketDataProvider(MarketDataProvider):
    """Deterministic, offline OHLCV generator.

    Each symbol gets a stable seed derived from its name so the same request
    always returns the same history.  Prices follow a GBM with a common
    market factor so that cross-asset correlations look realistic.
    """

    name = "synthetic"

    def __init__(self, *, days: int = 756, end: Optional[str] = None, market_correlation: float = 0.6) -> None:
        self.days = ensure_int(days, "days", minimum=30)
        self.end = parse_date(end) if end else _dt.date(2025, 12, 31)
        self.market_correlation = market_correlation
        self._cache: dict[str, pd.DataFrame] = {}

    @staticmethod
    def _seed(symbol: str) -> int:
        return int(hashlib.sha256(symbol.upper().encode()).hexdigest()[:8], 16)

    def _dates(self) -> pd.DatetimeIndex:
        return pd.bdate_range(end=pd.Timestamp(self.end), periods=self.days)

    def _market_factor(self) -> np.ndarray:
        rng = np.random.default_rng(12345)
        return rng.standard_normal(self.days)

    def _generate(self, symbol: str) -> pd.DataFrame:
        sym = symbol.upper()
        mu, sigma, start, _, _ = SYNTHETIC_UNIVERSE.get(sym, (0.08, 0.30, 100.0, "equity", "unclassified"))
        rng = np.random.default_rng(self._seed(sym))
        dt = 1 / TRADING_DAYS_PER_YEAR
        rho = self.market_correlation if SYNTHETIC_UNIVERSE.get(sym, ("", "", "", "equity"))[3] == "equity" else 0.2
        z = rho * self._market_factor() + math.sqrt(1 - rho**2) * rng.standard_normal(self.days)
        log_ret = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
        close = start * np.exp(np.cumsum(log_ret))
        intraday = sigma * math.sqrt(dt)
        open_ = close * np.exp(rng.normal(0, intraday * 0.3, self.days))
        open_[1:] = close[:-1] * np.exp(rng.normal(0, intraday * 0.3, self.days - 1))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, intraday * 0.6, self.days)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, intraday * 0.6, self.days)))
        base_volume = 5e6 if sym in SYNTHETIC_UNIVERSE else 1e6
        volume = base_volume * np.exp(rng.normal(0, 0.35, self.days) + 2 * np.abs(z) * 0.2)
        return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": np.round(volume)},
                            index=self._dates())

    def get_history(self, symbol: str, start: Optional[str] = None, end: Optional[str] = None,
                    interval: str = "1d") -> pd.DataFrame:
        require(re.fullmatch(r"[A-Za-z0-9.\-^=]{1,15}", symbol or "") is not None, f"invalid symbol '{symbol}'")
        key = symbol.upper()
        if key not in self._cache:
            self._cache[key] = self._generate(key)
        frame = self._cache[key]
        if start:
            frame = frame[frame.index >= pd.Timestamp(parse_date(start))]
        if end:
            frame = frame[frame.index <= pd.Timestamp(parse_date(end))]
        if interval == "1wk":
            frame = frame.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                 "volume": "sum"}).dropna()
        elif interval == "1mo":
            frame = frame.resample("ME").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                              "volume": "sum"}).dropna()
        elif interval != "1d":
            raise ValidationError(f"unsupported interval '{interval}'", details={"allowed": ["1d", "1wk", "1mo"]})
        return frame.copy()

    def metadata(self, symbol: str) -> dict[str, Any]:
        mu, sigma, start, asset_class, sector = SYNTHETIC_UNIVERSE.get(symbol.upper(), (0.08, 0.3, 100.0, "equity", "unclassified"))
        return {"symbol": symbol.upper(), "asset_class": asset_class, "sector": sector, "synthetic": True}


class CSVMarketDataProvider(MarketDataProvider):
    """Loads OHLCV histories from ``<directory>/<SYMBOL>.csv`` files."""

    name = "csv"

    def __init__(self, directory: str) -> None:
        self.directory = directory

    def get_history(self, symbol: str, start: Optional[str] = None, end: Optional[str] = None,
                    interval: str = "1d") -> pd.DataFrame:
        import os

        require(re.fullmatch(r"[A-Za-z0-9.\-^=]{1,15}", symbol or "") is not None, f"invalid symbol '{symbol}'")
        path = os.path.join(self.directory, f"{symbol.upper()}.csv")
        if not os.path.exists(path):
            raise NotFoundError(f"no CSV data for {symbol}")
        frame = pd.read_csv(path)
        date_col = next((c for c in frame.columns if c.lower() in {"date", "datetime", "timestamp"}), None)
        require(date_col is not None, "CSV requires a date column")
        frame.index = pd.to_datetime(frame.pop(date_col))
        frame = ohlc_frame(frame).sort_index()
        if start:
            frame = frame[frame.index >= pd.Timestamp(parse_date(start))]
        if end:
            frame = frame[frame.index <= pd.Timestamp(parse_date(end))]
        return frame[["open", "high", "low", "close", "volume"]]


class InMemoryMarketDataProvider(MarketDataProvider):
    """Provider backed by DataFrames supplied at runtime (uploads, tests)."""

    name = "memory"

    def __init__(self, data: Optional[Mapping[str, pd.DataFrame]] = None) -> None:
        self._data: dict[str, pd.DataFrame] = {k.upper(): ohlc_frame(v) for k, v in (data or {}).items()}

    def add(self, symbol: str, frame: pd.DataFrame) -> None:
        self._data[symbol.upper()] = ohlc_frame(frame)

    def get_history(self, symbol: str, start: Optional[str] = None, end: Optional[str] = None,
                    interval: str = "1d") -> pd.DataFrame:
        key = symbol.upper()
        if key not in self._data:
            raise NotFoundError(f"no data loaded for {symbol}")
        frame = self._data[key]
        if start:
            frame = frame[frame.index >= pd.Timestamp(parse_date(start))]
        if end:
            frame = frame[frame.index <= pd.Timestamp(parse_date(end))]
        return frame.copy()


class CachingMarketDataProvider(MarketDataProvider):
    """Wraps another provider with a TTL cache keyed by request arguments."""

    def __init__(self, inner: MarketDataProvider, ttl_seconds: float = 300.0, max_entries: int = 512) -> None:
        self.inner = inner
        self.name = f"cached:{inner.name}"
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._store: OrderedDict[tuple, tuple[float, pd.DataFrame]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get_history(self, symbol: str, start: Optional[str] = None, end: Optional[str] = None,
                    interval: str = "1d") -> pd.DataFrame:
        key = (symbol.upper(), start, end, interval)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry and now - entry[0] < self.ttl:
                self._store.move_to_end(key)
                self.hits += 1
                return entry[1].copy()
        frame = self.inner.get_history(symbol, start, end, interval)
        with self._lock:
            self.misses += 1
            self._store[key] = (now, frame)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return frame.copy()

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "hit_rate": self.hits / total if total else 0.0,
                "entries": len(self._store)}


def validate_price_data(frame: pd.DataFrame) -> dict[str, Any]:
    """Data quality checks: missing values, non-positive prices, OHLC consistency, gaps and outliers."""
    f = ohlc_frame(frame)
    issues: list[str] = []
    missing = int(f[["open", "high", "low", "close"]].isna().sum().sum())
    if missing:
        issues.append(f"{missing} missing OHLC values")
    nonpos = int((f[["open", "high", "low", "close"]] <= 0).sum().sum())
    if nonpos:
        issues.append(f"{nonpos} non-positive prices")
    bad_ohlc = int(((f["high"] < f[["open", "close"]].max(axis=1)) | (f["low"] > f[["open", "close"]].min(axis=1))).sum())
    if bad_ohlc:
        issues.append(f"{bad_ohlc} bars with inconsistent high/low")
    rets = f["close"].pct_change().dropna()
    outliers = int((np.abs(zscore(rets.to_numpy())) > 8).sum()) if len(rets) > 10 else 0
    if outliers:
        issues.append(f"{outliers} extreme return outliers (|z| > 8)")
    gaps = 0
    if isinstance(f.index, pd.DatetimeIndex) and len(f) > 2:
        diffs = np.diff(f.index.values).astype("timedelta64[D]").astype(int)
        gaps = int((diffs > 5).sum())
        if gaps:
            issues.append(f"{gaps} calendar gaps longer than 5 days")
        if not f.index.is_monotonic_increasing:
            issues.append("dates are not sorted")
        if f.index.has_duplicates:
            issues.append("duplicate dates present")
    return {"rows": int(len(f)), "issues": issues, "quality_score": max(0, 100 - 10 * len(issues)),
            "valid": not issues}


def clean_price_data(frame: pd.DataFrame, *, fill_method: str = "ffill", drop_duplicates: bool = True) -> pd.DataFrame:
    """Sort, de-duplicate, forward fill gaps and repair OHLC ordering."""
    f = ohlc_frame(frame)
    if isinstance(f.index, pd.DatetimeIndex):
        f = f.sort_index()
        if drop_duplicates:
            f = f[~f.index.duplicated(keep="last")]
    f = f.mask(f[["open", "high", "low", "close"]] <= 0)
    if fill_method == "ffill":
        f = f.ffill().bfill()
    elif fill_method == "drop":
        f = f.dropna()
    else:
        raise ValidationError(f"unknown fill method '{fill_method}'")
    f["high"] = f[["open", "high", "low", "close"]].max(axis=1)
    f["low"] = f[["open", "high", "low", "close"]].min(axis=1)
    return f


_DEFAULT_PROVIDER: Optional[MarketDataProvider] = None


def get_market_data_provider() -> MarketDataProvider:
    """Process-wide default provider (cached synthetic data unless replaced)."""
    global _DEFAULT_PROVIDER
    if _DEFAULT_PROVIDER is None:
        _DEFAULT_PROVIDER = CachingMarketDataProvider(SyntheticMarketDataProvider())
    return _DEFAULT_PROVIDER


def set_market_data_provider(provider: MarketDataProvider) -> None:
    """Replace the default provider (e.g. with a CSV or vendor implementation)."""
    global _DEFAULT_PROVIDER
    _DEFAULT_PROVIDER = provider
