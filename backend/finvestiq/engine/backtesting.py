"""Event-driven backtester, strategy library and walk-forward optimisation.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats as sstats

from .foundations import (
    EPSILON,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    ResultBase,
    ValidationError,
    as_array,
    as_matrix,
    deannualize_return,
    ensure_int,
    ensure_positive,
    periods_per_year,
    require,
    safe_divide,
)
from .statistics import (
    annualized_return,
)

# =============================================================================
# SECTION 31. BACKTESTING ENGINE
# =============================================================================


@dataclass
class TransactionCostModel(ResultBase):
    """Linear commission plus spread plus square-root market impact."""

    commission_bps: float = 1.0
    spread_bps: float = 2.0
    impact_coefficient: float = 0.0
    fixed_fee: float = 0.0

    def cost(self, trade_value: float, adv_value: Optional[float] = None) -> float:
        """Cost of a trade (always non-negative)."""
        value = abs(trade_value)
        if value == 0:
            return 0.0
        cost = value * (self.commission_bps + self.spread_bps / 2) / 1e4 + self.fixed_fee
        if self.impact_coefficient > 0 and adv_value:
            cost += value * self.impact_coefficient * math.sqrt(value / adv_value)
        return cost


@dataclass
class Trade(ResultBase):
    date: str
    asset: str
    quantity: float
    price: float
    value: float
    cost: float
    side: str


@dataclass
class BacktestResult(ResultBase):
    equity_curve: list[float]
    returns: list[float]
    dates: list[str]
    positions: list[dict[str, float]]
    trades: list[Trade]
    metrics: dict[str, float]
    total_costs: float
    turnover: float
    exposure: list[float]


class Backtester:
    """Vectorised-by-day, event-ordered backtester for target weight strategies.

    Signals are target weights decided using information up to the close of
    day *t* and executed at the close of day *t* (or the next day's close
    when ``execution_lag`` is 1, the default, which avoids look-ahead bias).
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        *,
        initial_capital: float = 1_000_000.0,
        cost_model: Optional[TransactionCostModel] = None,
        execution_lag: int = 1,
        allow_short: bool = True,
        max_leverage: float = 1.0,
        periods: Union[int, str] = "daily",
    ) -> None:
        require(isinstance(prices, pd.DataFrame) and not prices.empty, "prices must be a non-empty DataFrame")
        require(bool((prices > 0).all().all()), "prices must be positive")
        ensure_positive(initial_capital, "initial_capital")
        ensure_int(execution_lag, "execution_lag", minimum=0)
        self.prices = prices.sort_index()
        self.initial_capital = float(initial_capital)
        self.cost_model = cost_model or TransactionCostModel()
        self.execution_lag = execution_lag
        self.allow_short = allow_short
        self.max_leverage = float(max_leverage)
        self.periods = periods

    def _normalise_weights(self, target: pd.Series) -> pd.Series:
        w = target.reindex(self.prices.columns).fillna(0.0).astype(float)
        if not self.allow_short:
            w = w.clip(lower=0.0)
        gross = w.abs().sum()
        if gross > self.max_leverage and gross > 0:
            w = w * self.max_leverage / gross
        return w

    def run(self, weights: pd.DataFrame, *, rebalance_threshold: float = 0.0) -> BacktestResult:
        """Run with a DataFrame of target weights indexed like ``prices``."""
        require(isinstance(weights, pd.DataFrame), "weights must be a DataFrame")
        w_target = weights.reindex(self.prices.index).ffill().fillna(0.0)
        if self.execution_lag:
            w_target = w_target.shift(self.execution_lag).fillna(0.0)
        cols = list(self.prices.columns)
        px = self.prices.to_numpy(dtype=float)
        dates = [str(d.date()) if hasattr(d, "date") else str(d) for d in self.prices.index]
        cash = self.initial_capital
        holdings = np.zeros(len(cols))
        equity_curve, exposures, positions = [], [], []
        trades: list[Trade] = []
        total_costs = 0.0
        traded_value = 0.0
        for t in range(len(px)):
            value = cash + holdings @ px[t]
            target = self._normalise_weights(w_target.iloc[t]).to_numpy()
            current_w = holdings * px[t] / value if value > 0 else np.zeros(len(cols))
            drift = np.abs(target - current_w).max() if len(cols) else 0.0
            if drift > rebalance_threshold and value > 0:
                desired = target * value / px[t]
                delta = desired - holdings
                for i, dq in enumerate(delta):
                    if abs(dq) * px[t, i] < 1e-8:
                        continue
                    trade_value = dq * px[t, i]
                    fee = self.cost_model.cost(trade_value)
                    cash -= trade_value + fee
                    holdings[i] += dq
                    total_costs += fee
                    traded_value += abs(trade_value)
                    trades.append(Trade(dates[t], str(cols[i]), float(dq), float(px[t, i]),
                                        float(trade_value), float(fee), "buy" if dq > 0 else "sell"))
                value = cash + holdings @ px[t]
            equity_curve.append(float(value))
            exposures.append(float(np.abs(holdings * px[t]).sum() / value) if value > 0 else 0.0)
            positions.append({str(c): float(q) for c, q in zip(cols, holdings)})
        eq = np.array(equity_curve)
        rets = np.concatenate([[0.0], eq[1:] / eq[:-1] - 1.0])
        avg_equity = float(eq.mean())
        years = max(len(eq) / periods_per_year(self.periods), EPSILON)
        metrics = backtest_metrics(rets[1:], periods=self.periods) if len(rets) > 2 else {}
        metrics["final_equity"] = float(eq[-1])
        metrics["total_return"] = float(eq[-1] / self.initial_capital - 1)
        metrics["number_of_trades"] = float(len(trades))
        return BacktestResult(
            equity_curve=equity_curve,
            returns=rets.tolist(),
            dates=dates,
            positions=positions,
            trades=trades,
            metrics=metrics,
            total_costs=total_costs,
            turnover=traded_value / avg_equity / years if avg_equity > 0 else 0.0,
            exposure=exposures,
        )


def backtest_metrics(returns: ArrayLike, periods: Union[int, str] = "daily", risk_free: float = 0.0) -> dict[str, float]:
    """Headline performance statistics for a periodic return series."""
    r = as_array(returns, "returns", min_length=2)
    n = periods_per_year(periods)
    ann_ret = annualized_return(r, n) if np.prod(1 + r) > 0 else -1.0
    ann_vol = float(r.std(ddof=1) * math.sqrt(n))
    excess = r - deannualize_return(risk_free, n)
    downside = np.minimum(excess, 0)
    dd_vol = float(math.sqrt(np.mean(downside**2)) * math.sqrt(n))
    wealth = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    mdd = float((wealth / peak - 1).min())
    wins = r[r > 0]
    losses = r[r < 0]
    return {
        "annual_return": float(ann_ret),
        "annual_volatility": ann_vol,
        "sharpe_ratio": safe_divide(float(excess.mean()) * n, ann_vol),
        "sortino_ratio": safe_divide(float(excess.mean()) * n, dd_vol),
        "max_drawdown": mdd,
        "calmar_ratio": safe_divide(ann_ret, abs(mdd)),
        "hit_rate": float((r > 0).mean()),
        "profit_factor": safe_divide(float(wins.sum()), abs(float(losses.sum()))),
        "average_win": float(wins.mean()) if wins.size else 0.0,
        "average_loss": float(losses.mean()) if losses.size else 0.0,
        "best_period": float(r.max()),
        "worst_period": float(r.min()),
        "skewness": float(sstats.skew(r)),
        "excess_kurtosis": float(sstats.kurtosis(r)),
    }


def signals_to_weights(signals: pd.DataFrame, *, method: str = "equal", vol: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Translate discrete signals (-1/0/1) into portfolio weights.

    ``equal`` divides capital equally among active signals; ``inverse_vol``
    scales each active position by 1/volatility.
    """
    s = signals.fillna(0.0).astype(float)
    if method == "equal":
        active = s.abs().sum(axis=1).replace(0, np.nan)
        return s.div(active, axis=0).fillna(0.0)
    if method == "inverse_vol":
        require(vol is not None, "vol is required for inverse_vol weighting")
        raw = s / vol.reindex_like(s).replace(0, np.nan)
        gross = raw.abs().sum(axis=1).replace(0, np.nan)
        return raw.div(gross, axis=0).fillna(0.0)
    raise ValidationError(f"unknown weighting method '{method}'")


def trade_statistics(trades: Sequence[Trade], prices: pd.DataFrame) -> dict[str, Any]:
    """Round-trip statistics by matching trades FIFO per asset."""
    open_lots: dict[str, deque] = defaultdict(deque)
    pnl: list[float] = []
    holding: list[int] = []
    index = {str(d.date()) if hasattr(d, "date") else str(d): i for i, d in enumerate(prices.index)}
    for tr in trades:
        lots = open_lots[tr.asset]
        qty = tr.quantity
        while qty and lots and np.sign(lots[0][0]) != np.sign(qty):
            lot_qty, lot_price, lot_date = lots[0]
            matched = min(abs(qty), abs(lot_qty)) * np.sign(lot_qty)
            pnl.append(matched * (tr.price - lot_price))
            holding.append(index.get(tr.date, 0) - index.get(lot_date, 0))
            lot_qty -= matched
            qty += matched
            if abs(lot_qty) < 1e-12:
                lots.popleft()
            else:
                lots[0] = (lot_qty, lot_price, lot_date)
        if abs(qty) > 1e-12:
            lots.append((qty, tr.price, tr.date))
    arr = np.array(pnl) if pnl else np.array([0.0])
    return {
        "round_trips": len(pnl),
        "win_rate": float((arr > 0).mean()) if pnl else 0.0,
        "total_pnl": float(arr.sum()),
        "average_pnl": float(arr.mean()),
        "largest_win": float(arr.max()),
        "largest_loss": float(arr.min()),
        "average_holding_periods": float(np.mean(holding)) if holding else 0.0,
    }


# =============================================================================
# SECTION 32. STRATEGY LIBRARY
# =============================================================================


class Strategy:
    """Base class: strategies turn a price DataFrame into target weights."""

    name: str = "strategy"
    parameters: dict[str, Any]

    def __init__(self, **parameters: Any) -> None:
        self.parameters = parameters

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "parameters": dict(self.parameters), "doc": (self.__doc__ or "").strip()}


class BuyAndHoldStrategy(Strategy):
    """Equal-weight buy and hold (rebalanced only through drift tolerance)."""

    name = "buy_and_hold"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        n = prices.shape[1]
        return pd.DataFrame(1.0 / n, index=prices.index, columns=prices.columns)


class MovingAverageCrossoverStrategy(Strategy):
    """Long when the fast moving average is above the slow one."""

    name = "ma_crossover"

    def __init__(self, fast: int = 20, slow: int = 100, allow_short: bool = False) -> None:
        require(0 < fast < slow, "fast window must be shorter than the slow window")
        super().__init__(fast=fast, slow=slow, allow_short=allow_short)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        fast = prices.rolling(self.parameters["fast"]).mean()
        slow = prices.rolling(self.parameters["slow"]).mean()
        signal = (fast > slow).astype(float)
        if self.parameters["allow_short"]:
            signal = signal - (fast < slow).astype(float)
        signal[slow.isna()] = 0.0
        return signals_to_weights(signal)


class TimeSeriesMomentumStrategy(Strategy):
    """Go long (short) assets with positive (negative) trailing returns, vol scaled."""

    name = "ts_momentum"

    def __init__(self, lookback: int = 252, vol_window: int = 63, target_vol: float = 0.10,
                 allow_short: bool = True) -> None:
        super().__init__(lookback=lookback, vol_window=vol_window, target_vol=target_vol, allow_short=allow_short)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        p = self.parameters
        trailing = prices / prices.shift(p["lookback"]) - 1
        signal = np.sign(trailing)
        if not p["allow_short"]:
            signal = signal.clip(lower=0)
        vol = prices.pct_change().rolling(p["vol_window"]).std() * math.sqrt(TRADING_DAYS_PER_YEAR)
        raw = signal * (p["target_vol"] / vol)
        n = prices.shape[1]
        weights = (raw / n).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        gross = weights.abs().sum(axis=1)
        scale = np.where(gross > 1.0, 1.0 / gross, 1.0)
        return weights.mul(scale, axis=0)


class CrossSectionalMomentumStrategy(Strategy):
    """Long the top quantile and (optionally) short the bottom quantile by 12-1 momentum."""

    name = "xs_momentum"

    def __init__(self, lookback: int = 252, skip: int = 21, quantile: float = 0.3,
                 rebalance: int = 21, long_short: bool = False) -> None:
        super().__init__(lookback=lookback, skip=skip, quantile=quantile, rebalance=rebalance,
                         long_short=long_short)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        p = self.parameters
        mom = prices.shift(p["skip"]) / prices.shift(p["lookback"]) - 1
        weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        last = None
        for i, date in enumerate(prices.index):
            if i % p["rebalance"] == 0:
                row = mom.loc[date].dropna()
                w = pd.Series(0.0, index=prices.columns)
                if len(row) >= 2:
                    k = max(1, int(len(row) * p["quantile"]))
                    ranked = row.sort_values()
                    longs = ranked.index[-k:]
                    w[longs] = 1.0 / k if not p["long_short"] else 0.5 / k
                    if p["long_short"]:
                        w[ranked.index[:k]] = -0.5 / k
                last = w
            if last is not None:
                weights.loc[date] = last
        return weights


class MeanReversionStrategy(Strategy):
    """Bollinger-style z-score mean reversion: buy oversold, sell overbought."""

    name = "mean_reversion"

    def __init__(self, window: int = 20, entry_z: float = 2.0, exit_z: float = 0.5,
                 allow_short: bool = True) -> None:
        require(entry_z > exit_z >= 0, "entry_z must exceed exit_z")
        super().__init__(window=window, entry_z=entry_z, exit_z=exit_z, allow_short=allow_short)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        p = self.parameters
        mean = prices.rolling(p["window"]).mean()
        std = prices.rolling(p["window"]).std()
        z = (prices - mean) / std
        position = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        state = np.zeros(prices.shape[1])
        for i in range(len(prices)):
            zi = z.iloc[i].to_numpy()
            for j, val in enumerate(zi):
                if not math.isfinite(val):
                    continue
                if state[j] == 0:
                    if val < -p["entry_z"]:
                        state[j] = 1
                    elif val > p["entry_z"] and p["allow_short"]:
                        state[j] = -1
                elif (state[j] == 1 and val > -p["exit_z"]) or (state[j] == -1 and val < p["exit_z"]):
                    state[j] = 0
            position.iloc[i] = state
        return signals_to_weights(position)


class BreakoutStrategy(Strategy):
    """Donchian channel breakout with a shorter exit channel."""

    name = "breakout"

    def __init__(self, entry_window: int = 55, exit_window: int = 20) -> None:
        require(exit_window < entry_window, "exit window must be shorter than entry window")
        super().__init__(entry_window=entry_window, exit_window=exit_window)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        p = self.parameters
        upper = prices.rolling(p["entry_window"]).max().shift(1)
        exit_low = prices.rolling(p["exit_window"]).min().shift(1)
        pos = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        state = np.zeros(prices.shape[1])
        for i in range(len(prices)):
            px = prices.iloc[i].to_numpy()
            up = upper.iloc[i].to_numpy()
            lo = exit_low.iloc[i].to_numpy()
            for j in range(len(px)):
                if state[j] == 0 and math.isfinite(up[j]) and px[j] > up[j]:
                    state[j] = 1
                elif state[j] == 1 and math.isfinite(lo[j]) and px[j] < lo[j]:
                    state[j] = 0
            pos.iloc[i] = state
        return signals_to_weights(pos)


class PairsTradingStrategy(Strategy):
    """Trade the spread of two cointegrated assets on z-score thresholds."""

    name = "pairs"

    def __init__(self, asset_y: str, asset_x: str, window: int = 60, entry_z: float = 2.0,
                 exit_z: float = 0.5) -> None:
        super().__init__(asset_y=asset_y, asset_x=asset_x, window=window, entry_z=entry_z, exit_z=exit_z)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        p = self.parameters
        y = np.log(prices[p["asset_y"]])
        x = np.log(prices[p["asset_x"]])
        beta = y.rolling(p["window"]).cov(x) / x.rolling(p["window"]).var()
        spread = y - beta * x
        z = (spread - spread.rolling(p["window"]).mean()) / spread.rolling(p["window"]).std()
        weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        state = 0
        for i, date in enumerate(prices.index):
            zi = z.iloc[i]
            b = beta.iloc[i]
            if not (math.isfinite(zi) and math.isfinite(b)):
                continue
            if state == 0:
                state = -1 if zi > p["entry_z"] else 1 if zi < -p["entry_z"] else 0
            elif (state == 1 and zi > -p["exit_z"]) or (state == -1 and zi < p["exit_z"]):
                state = 0
            gross = 1 + abs(b)
            weights.loc[date, p["asset_y"]] = state / gross
            weights.loc[date, p["asset_x"]] = -state * b / gross
        return weights


class RiskParityStrategy(Strategy):
    """Periodically rebalanced inverse-volatility (naive risk parity) allocation."""

    name = "risk_parity"

    def __init__(self, window: int = 63, rebalance: int = 21) -> None:
        super().__init__(window=window, rebalance=rebalance)

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        p = self.parameters
        vol = prices.pct_change().rolling(p["window"]).std()
        inv = 1.0 / vol.replace(0, np.nan)
        w = inv.div(inv.sum(axis=1), axis=0)
        mask = np.arange(len(w)) % p["rebalance"] == 0
        w[~mask] = np.nan
        return w.ffill().fillna(0.0)


STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (
        BuyAndHoldStrategy,
        MovingAverageCrossoverStrategy,
        TimeSeriesMomentumStrategy,
        CrossSectionalMomentumStrategy,
        MeanReversionStrategy,
        BreakoutStrategy,
        PairsTradingStrategy,
        RiskParityStrategy,
    )
}


def build_strategy(name: str, **parameters: Any) -> Strategy:
    """Instantiate a registered strategy by name."""
    require(name in STRATEGY_REGISTRY, f"unknown strategy '{name}'", available=sorted(STRATEGY_REGISTRY))
    return STRATEGY_REGISTRY[name](**parameters)


def run_strategy_backtest(
    name: str,
    prices: pd.DataFrame,
    *,
    parameters: Optional[Mapping[str, Any]] = None,
    initial_capital: float = 1_000_000.0,
    cost_model: Optional[TransactionCostModel] = None,
    rebalance_threshold: float = 0.0,
    benchmark: Optional[pd.Series] = None,
) -> dict[str, Any]:
    """Convenience wrapper: build strategy, backtest it and compare to a benchmark."""
    strat = build_strategy(name, **(parameters or {}))
    weights = strat.generate_weights(prices)
    allow_short = bool((weights < 0).any().any())
    bt = Backtester(prices, initial_capital=initial_capital, cost_model=cost_model, allow_short=allow_short,
                    max_leverage=max(1.0, float(weights.abs().sum(axis=1).max())))
    result = bt.run(weights, rebalance_threshold=rebalance_threshold)
    out: dict[str, Any] = {"strategy": strat.describe(), "result": result}
    if benchmark is not None:
        bench = benchmark.reindex(prices.index).ffill()
        bench_ret = bench.pct_change().fillna(0.0).to_numpy()[1:]
        out["benchmark_metrics"] = backtest_metrics(bench_ret)
        out["excess_return"] = result.metrics["annual_return"] - out["benchmark_metrics"]["annual_return"]
    return out


# =============================================================================
# SECTION 33. WALK-FORWARD OPTIMISATION
# =============================================================================


def parameter_grid(space: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of parameter values."""
    keys = list(space)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(space[k] for k in keys))]


def grid_search_strategy(
    name: str,
    prices: pd.DataFrame,
    space: Mapping[str, Sequence[Any]],
    *,
    objective: str = "sharpe_ratio",
    cost_model: Optional[TransactionCostModel] = None,
    skip_invalid: bool = True,
) -> list[dict[str, Any]]:
    """Backtest every parameter combination and rank by an objective metric."""
    results = []
    for params in parameter_grid(space):
        try:
            res = run_strategy_backtest(name, prices, parameters=params, cost_model=cost_model)["result"]
        except ValidationError:
            if skip_invalid:
                continue
            raise
        score = res.metrics.get(objective, float("nan"))
        results.append({"parameters": params, "score": float(score) if math.isfinite(score) else float("-inf"),
                        "metrics": res.metrics})
    require(bool(results), "no valid parameter combinations")
    return sorted(results, key=lambda r: r["score"], reverse=True)


def walk_forward(
    name: str,
    prices: pd.DataFrame,
    space: Mapping[str, Sequence[Any]],
    *,
    train_size: int = 504,
    test_size: int = 126,
    objective: str = "sharpe_ratio",
    anchored: bool = False,
    cost_model: Optional[TransactionCostModel] = None,
) -> dict[str, Any]:
    """Walk-forward optimisation with rolling (or anchored) in-sample windows.

    For each fold the best parameters on the training window are applied
    out-of-sample on the following test window; the out-of-sample returns
    are stitched together.  Warm-up history from the training window is
    passed to the strategy so indicators are defined on the first test day.
    """
    n = len(prices)
    require(n >= train_size + test_size, "not enough data for one walk-forward fold")
    folds = []
    oos_returns: list[float] = []
    start = 0
    while start + train_size + test_size <= n:
        train_start = 0 if anchored else start
        train = prices.iloc[train_start : start + train_size]
        test_end = start + train_size + test_size
        ranking = grid_search_strategy(name, train, space, objective=objective, cost_model=cost_model)
        best = ranking[0]["parameters"]
        window = prices.iloc[train_start:test_end]
        weights = build_strategy(name, **best).generate_weights(window)
        bt = Backtester(window, cost_model=cost_model, allow_short=bool((weights < 0).any().any()),
                        max_leverage=max(1.0, float(weights.abs().sum(axis=1).max())))
        res = bt.run(weights)
        test_returns = res.returns[-test_size:]
        oos_returns.extend(test_returns)
        folds.append({
            "train_start": str(prices.index[train_start]),
            "test_start": str(prices.index[start + train_size]),
            "test_end": str(prices.index[test_end - 1]),
            "best_parameters": best,
            "in_sample_score": ranking[0]["score"],
            "out_of_sample_return": float(np.prod(1 + np.asarray(test_returns)) - 1),
        })
        start += test_size
    oos = np.asarray(oos_returns)
    in_scores = [f["in_sample_score"] for f in folds]
    oos_metrics = backtest_metrics(oos) if len(oos) > 2 else {}
    efficiency = safe_divide(oos_metrics.get("sharpe_ratio", float("nan")), float(np.mean(in_scores)))
    return {"folds": folds, "out_of_sample_metrics": oos_metrics, "walk_forward_efficiency": efficiency,
            "out_of_sample_returns": oos.tolist()}


def probability_of_backtest_overfitting(performance_matrix: Any, n_splits: int = 8) -> dict[str, float]:
    """Combinatorially symmetric cross-validation (Bailey et al.) estimate of PBO.

    ``performance_matrix`` has periods as rows and strategy configurations as
    columns (per-period returns).  Returns the probability that the in-sample
    best configuration underperforms the median out of sample.
    """
    m = as_matrix(performance_matrix, "performance_matrix", min_rows=n_splits * 2)
    require(m.shape[1] >= 2, "need at least two configurations")
    require(n_splits % 2 == 0, "n_splits must be even")
    blocks = np.array_split(np.arange(m.shape[0]), n_splits)
    logits = []
    for combo in itertools.combinations(range(n_splits), n_splits // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(n_splits) if i not in combo])

        def sharpe(idx: np.ndarray) -> np.ndarray:
            sub = m[idx]
            sd = sub.std(axis=0, ddof=1)
            return np.divide(sub.mean(axis=0), sd, out=np.zeros(m.shape[1]), where=sd > 0)

        best = int(np.argmax(sharpe(is_idx)))
        oos_sr = sharpe(oos_idx)
        rank = sstats.rankdata(oos_sr)[best] / (m.shape[1] + 1)
        logits.append(math.log(rank / (1 - rank)))
    logits_arr = np.array(logits)
    return {"pbo": float((logits_arr <= 0).mean()), "combinations": len(logits),
            "median_logit": float(np.median(logits_arr))}


def deflated_sharpe_ratio(observed_sharpe: float, n_trials: int, n_obs: int, skew: float = 0.0,
                          kurtosis: float = 3.0, sharpe_variance: Optional[float] = None) -> dict[str, float]:
    """Bailey & Lopez de Prado deflated Sharpe ratio for multiple testing.

    Sharpe inputs are per-period (not annualised).
    """
    ensure_int(n_trials, "n_trials", minimum=1)
    ensure_int(n_obs, "n_obs", minimum=2)
    var_sr = sharpe_variance if sharpe_variance is not None else 1.0 / n_obs
    euler = 0.5772156649
    if n_trials > 1:
        expected_max = math.sqrt(var_sr) * ((1 - euler) * sstats.norm.ppf(1 - 1 / n_trials)
                                            + euler * sstats.norm.ppf(1 - 1 / (n_trials * math.e)))
    else:
        expected_max = 0.0
    denom = math.sqrt(max(1 - skew * observed_sharpe + (kurtosis - 1) / 4 * observed_sharpe**2, EPSILON))
    z = (observed_sharpe - expected_max) * math.sqrt(n_obs - 1) / denom
    return {"deflated_sharpe_probability": float(sstats.norm.cdf(z)), "expected_max_sharpe": float(expected_max),
            "z_score": float(z)}
