"""Portfolio model, optimisation, efficient frontier, Black-Litterman, rebalancing, performance and attribution.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import calendar
import dataclasses
import datetime as _dt
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import optimize as sopt
from scipy import stats as sstats

from .backtesting import (
    TransactionCostModel,
)
from .foundations import (
    DEFAULT_RISK_FREE_RATE,
    EPSILON,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    NotFoundError,
    OptimizationError,
    ResultBase,
    ValidationError,
    as_array,
    as_matrix,
    clamp,
    deannualize_return,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    ensure_symmetric_psd,
    ensure_weights,
    linear_interpolate,
    logger,
    nearest_psd,
    periods_per_year,
    require,
    safe_divide,
    xirr,
)
from .simulation import (
    ols,
)
from .statistics import (
    annualized_return,
    annualized_volatility,
    constant_correlation_shrinkage,
    correlation_from_covariance,
    ewma_covariance,
    ledoit_wolf_shrinkage,
    oracle_approximating_shrinkage,
    sample_covariance,
)
from .valuation import (
    estimate_beta,
)

# =============================================================================
# SECTION 34. PORTFOLIO FOUNDATIONS
# =============================================================================


@dataclass
class Holding(ResultBase):
    """A position in a portfolio."""

    symbol: str
    quantity: float
    price: float
    asset_class: str = "equity"
    sector: str = "unclassified"
    country: str = "US"
    currency: str = "USD"
    cost_basis: Optional[float] = None
    beta: Optional[float] = None
    adv: Optional[float] = None  # average daily volume in shares

    @property
    def market_value(self) -> float:
        return self.quantity * self.price

    @property
    def unrealized_pnl(self) -> float:
        if self.cost_basis is None:
            return 0.0
        return (self.price - self.cost_basis) * self.quantity

    @property
    def unrealized_return(self) -> float:
        if not self.cost_basis:
            return 0.0
        return self.price / self.cost_basis - 1.0


@dataclass
class Portfolio(ResultBase):
    """A collection of holdings plus cash."""

    name: str
    holdings: list[Holding] = field(default_factory=list)
    cash: float = 0.0
    base_currency: str = "USD"

    def add(self, holding: Holding) -> None:
        for existing in self.holdings:
            if existing.symbol == holding.symbol:
                total = existing.quantity + holding.quantity
                if existing.cost_basis is not None and holding.cost_basis is not None and total:
                    existing.cost_basis = (existing.cost_basis * existing.quantity
                                           + holding.cost_basis * holding.quantity) / total
                existing.quantity = total
                existing.price = holding.price
                return
        self.holdings.append(holding)

    def remove(self, symbol: str) -> None:
        before = len(self.holdings)
        self.holdings = [h for h in self.holdings if h.symbol != symbol]
        if len(self.holdings) == before:
            raise NotFoundError(f"holding '{symbol}' not found")

    def get(self, symbol: str) -> Holding:
        for h in self.holdings:
            if h.symbol == symbol:
                return h
        raise NotFoundError(f"holding '{symbol}' not found")

    @property
    def symbols(self) -> list[str]:
        return [h.symbol for h in self.holdings]

    @property
    def invested_value(self) -> float:
        return float(sum(h.market_value for h in self.holdings))

    @property
    def total_value(self) -> float:
        return self.invested_value + self.cash

    @property
    def gross_exposure(self) -> float:
        return float(sum(abs(h.market_value) for h in self.holdings))

    @property
    def net_exposure(self) -> float:
        return self.invested_value

    def weights(self, *, include_cash: bool = False) -> dict[str, float]:
        total = self.total_value if include_cash else self.invested_value
        require(abs(total) > EPSILON, "portfolio value is zero")
        out = {h.symbol: h.market_value / total for h in self.holdings}
        if include_cash:
            out["CASH"] = self.cash / total
        return out

    def weight_vector(self, order: Optional[Sequence[str]] = None) -> np.ndarray:
        w = self.weights()
        keys = order or self.symbols
        return np.array([w.get(k, 0.0) for k in keys])

    def update_prices(self, prices: Mapping[str, float]) -> None:
        for h in self.holdings:
            if h.symbol in prices:
                h.price = ensure_positive(prices[h.symbol], f"price of {h.symbol}")

    def group_weights(self, attribute: str) -> dict[str, float]:
        """Weights aggregated by a holding attribute (sector, country, ...)."""
        require(attribute in {"asset_class", "sector", "country", "currency"}, f"cannot group by '{attribute}'")
        total = self.invested_value
        out: dict[str, float] = defaultdict(float)
        for h in self.holdings:
            out[getattr(h, attribute)] += h.market_value / total
        return dict(out)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "holdings": len(self.holdings),
            "invested_value": self.invested_value,
            "cash": self.cash,
            "total_value": self.total_value,
            "gross_exposure": self.gross_exposure,
            "unrealized_pnl": float(sum(h.unrealized_pnl for h in self.holdings)),
            "weights": self.weights() if self.holdings else {},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Portfolio":
        port = cls(name=str(payload.get("name", "portfolio")), cash=float(payload.get("cash", 0.0)),
                   base_currency=str(payload.get("base_currency", "USD")))
        names = {f.name for f in dataclasses.fields(Holding)}
        for raw in payload.get("holdings", []):
            port.add(Holding(**{k: v for k, v in raw.items() if k in names}))
        return port


def portfolio_return(weights: ArrayLike, expected_returns: ArrayLike) -> float:
    """Expected portfolio return w' mu."""
    w = as_array(weights, "weights")
    mu = as_array(expected_returns, "expected_returns")
    ensure_same_length(w, mu, names=["weights", "expected_returns"])
    return float(w @ mu)


def portfolio_variance(weights: ArrayLike, cov: np.ndarray) -> float:
    """Portfolio variance w' Sigma w."""
    w = as_array(weights, "weights")
    c = as_matrix(cov, "cov", square=True)
    require(c.shape[0] == len(w), "covariance dimension must match weights")
    return float(w @ c @ w)


def portfolio_volatility(weights: ArrayLike, cov: np.ndarray) -> float:
    return math.sqrt(max(portfolio_variance(weights, cov), 0.0))


def marginal_risk_contribution(weights: ArrayLike, cov: np.ndarray) -> np.ndarray:
    """d sigma_p / d w_i = (Sigma w)_i / sigma_p."""
    w = as_array(weights, "weights")
    c = as_matrix(cov, "cov", square=True)
    vol = portfolio_volatility(w, c)
    require(vol > 0, "portfolio volatility is zero")
    return c @ w / vol


def risk_contributions(weights: ArrayLike, cov: np.ndarray) -> dict[str, np.ndarray]:
    """Absolute and percentage contributions to portfolio volatility (Euler)."""
    w = as_array(weights, "weights")
    mrc = marginal_risk_contribution(w, cov)
    absolute = w * mrc
    return {"marginal": mrc, "absolute": absolute, "percent": absolute / absolute.sum()}


def diversification_ratio(weights: ArrayLike, cov: np.ndarray) -> float:
    """Weighted average volatility divided by portfolio volatility."""
    w = as_array(weights, "weights")
    c = as_matrix(cov, "cov", square=True)
    vols = np.sqrt(np.diag(c))
    return float(np.abs(w) @ vols / portfolio_volatility(w, c))


def effective_number_of_bets(weights: ArrayLike, cov: np.ndarray) -> float:
    """Meucci effective number of uncorrelated bets via PCA risk shares."""
    w = as_array(weights, "weights")
    c = as_matrix(cov, "cov", square=True)
    vals, vecs = np.linalg.eigh(c)
    exposures = vecs.T @ w
    contrib = exposures**2 * vals
    p = contrib / contrib.sum()
    p = p[p > 0]
    return float(math.exp(-np.sum(p * np.log(p))))


def portfolio_beta(weights: ArrayLike, betas: ArrayLike) -> float:
    """Weighted beta of a portfolio."""
    return float(as_array(weights, "weights") @ as_array(betas, "betas"))


def portfolio_statistics(weights: ArrayLike, expected_returns: ArrayLike, cov: np.ndarray,
                         risk_free: float = DEFAULT_RISK_FREE_RATE) -> dict[str, Any]:
    """Return, volatility, Sharpe and risk decomposition for a weight vector."""
    w = as_array(weights, "weights")
    ret = portfolio_return(w, expected_returns)
    vol = portfolio_volatility(w, cov)
    rc = risk_contributions(w, cov)
    return {
        "expected_return": ret,
        "volatility": vol,
        "sharpe_ratio": safe_divide(ret - risk_free, vol),
        "diversification_ratio": diversification_ratio(w, cov),
        "effective_bets": effective_number_of_bets(w, cov),
        "risk_contribution_pct": rc["percent"].tolist(),
        "weights": w.tolist(),
    }


def estimate_inputs(
    returns: pd.DataFrame,
    *,
    periods: Union[int, str] = "daily",
    mean_method: str = "historical",
    cov_method: str = "sample",
    ewma_lambda: float = 0.94,
) -> tuple[np.ndarray, np.ndarray]:
    """Annualised expected returns and covariance from historical returns.

    ``mean_method``: historical, geometric, ewma or shrinkage (James-Stein
    towards the grand mean).  ``cov_method``: sample, ewma, ledoit_wolf,
    constant_correlation or oas.
    """
    x = as_matrix(returns, "returns", min_rows=3)
    n = periods_per_year(periods)
    if mean_method == "historical":
        mu = x.mean(axis=0) * n
    elif mean_method == "geometric":
        mu = np.prod(1 + x, axis=0) ** (n / x.shape[0]) - 1
    elif mean_method == "ewma":
        w = (1 - ewma_lambda) * ewma_lambda ** np.arange(x.shape[0] - 1, -1, -1)
        mu = (w / w.sum()) @ x * n
    elif mean_method == "shrinkage":
        sample = x.mean(axis=0)
        grand = sample.mean()
        cov_s = np.cov(x, rowvar=False)
        k = x.shape[1]
        diff = sample - grand
        denom = x.shape[0] * float(diff @ np.linalg.pinv(cov_s) @ diff)
        shrink = clamp((k - 2) / denom, 0.0, 1.0) if denom > 0 and k > 2 else 0.0
        mu = (shrink * grand + (1 - shrink) * sample) * n
    else:
        raise ValidationError(f"unknown mean method '{mean_method}'")
    if cov_method == "sample":
        cov = sample_covariance(x)
    elif cov_method == "ewma":
        cov = ewma_covariance(x, ewma_lambda)
    elif cov_method == "ledoit_wolf":
        cov = ledoit_wolf_shrinkage(x)[0]
    elif cov_method == "constant_correlation":
        cov = constant_correlation_shrinkage(x)[0]
    elif cov_method == "oas":
        cov = oracle_approximating_shrinkage(x)[0]
    else:
        raise ValidationError(f"unknown covariance method '{cov_method}'")
    return np.asarray(mu, dtype=float), nearest_psd(cov * n)


# =============================================================================
# SECTION 35. MEAN-VARIANCE OPTIMISATION
# =============================================================================


@dataclass
class OptimizationConstraints(ResultBase):
    """Constraint set shared by the optimisers."""

    long_only: bool = True
    min_weight: float = 0.0
    max_weight: float = 1.0
    budget: float = 1.0
    max_gross_leverage: Optional[float] = None
    group_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    groups: dict[str, str] = field(default_factory=dict)  # asset -> group
    target_return: Optional[float] = None
    target_volatility: Optional[float] = None
    max_turnover: Optional[float] = None
    current_weights: Optional[list[float]] = None

    def bounds(self, n: int) -> list[tuple[float, float]]:
        low = max(self.min_weight, 0.0) if self.long_only else self.min_weight
        require(low <= self.max_weight, "min_weight must not exceed max_weight")
        require(n * self.max_weight >= self.budget - 1e-9, "max_weight is too small to reach the budget")
        return [(low, self.max_weight)] * n


@dataclass
class OptimizationResult(ResultBase):
    method: str
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float
    risk_contributions: dict[str, float]
    success: bool
    message: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _scipy_constraints(
    constraints: OptimizationConstraints,
    n: int,
    names: Sequence[str],
    mu: Optional[np.ndarray],
    cov: Optional[np.ndarray],
) -> list[dict]:
    cons: list[dict] = [{"type": "eq", "fun": lambda w: np.sum(w) - constraints.budget}]
    if constraints.target_return is not None and mu is not None:
        cons.append({"type": "eq", "fun": lambda w: w @ mu - constraints.target_return})
    if constraints.target_volatility is not None and cov is not None:
        cons.append({"type": "ineq", "fun": lambda w: constraints.target_volatility**2 - w @ cov @ w})
    if constraints.max_gross_leverage is not None:
        cons.append({"type": "ineq", "fun": lambda w: constraints.max_gross_leverage - np.sum(np.abs(w))})
    if constraints.max_turnover is not None and constraints.current_weights is not None:
        cur = np.asarray(constraints.current_weights, dtype=float)
        require(len(cur) == n, "current weights must match the number of assets")
        cons.append({"type": "ineq", "fun": lambda w: constraints.max_turnover - np.sum(np.abs(w - cur))})
    for group, (lo, hi) in constraints.group_limits.items():
        mask = np.array([constraints.groups.get(a) == group for a in names], dtype=float)
        if mask.sum() == 0:
            continue
        cons.append({"type": "ineq", "fun": lambda w, m=mask, h=hi: h - m @ w})
        cons.append({"type": "ineq", "fun": lambda w, m=mask, lo_=lo: m @ w - lo_})
    return cons


def _finalise(method: str, names: Sequence[str], w: np.ndarray, mu: np.ndarray, cov: np.ndarray,
              risk_free: float, success: bool, message: str, **diagnostics: Any) -> OptimizationResult:
    w = np.where(np.abs(w) < 1e-10, 0.0, w)
    vol = portfolio_volatility(w, cov)
    ret = float(w @ mu)
    try:
        rc = risk_contributions(w, cov)["percent"]
    except ValidationError:
        rc = np.zeros(len(w))
    return OptimizationResult(
        method=method,
        weights={str(k): float(v) for k, v in zip(names, w)},
        expected_return=ret,
        volatility=vol,
        sharpe_ratio=safe_divide(ret - risk_free, vol),
        risk_contributions={str(k): float(v) for k, v in zip(names, rc)},
        success=success,
        message=message,
        diagnostics=diagnostics,
    )


def _validate_inputs(mu: ArrayLike, cov: Any, names: Optional[Sequence[str]]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    m = as_array(mu, "expected_returns")
    c = ensure_symmetric_psd(as_matrix(cov, "cov", square=True), tol=1e-6)
    require(c.shape[0] == len(m), "covariance dimension must match expected returns")
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(len(m))]
    require(len(labels) == len(m), "names must match the number of assets")
    return m, c, labels


def mean_variance_optimize(
    expected_returns: ArrayLike,
    cov: Any,
    *,
    names: Optional[Sequence[str]] = None,
    risk_aversion: float = 3.0,
    constraints: Optional[OptimizationConstraints] = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
    transaction_cost: float = 0.0,
) -> OptimizationResult:
    """Maximise w'mu - (lambda / 2) w'Sigma w - tc * |w - w0| subject to constraints."""
    mu, c, labels = _validate_inputs(expected_returns, cov, names)
    cons = constraints or OptimizationConstraints()
    n = len(mu)
    w0 = np.asarray(cons.current_weights, dtype=float) if cons.current_weights is not None else np.full(n, cons.budget / n)

    def objective(w: np.ndarray) -> float:
        tc = transaction_cost * np.sum(np.sqrt((w - w0) ** 2 + 1e-12)) if transaction_cost else 0.0
        return -(w @ mu - 0.5 * risk_aversion * w @ c @ w - tc)

    res = sopt.minimize(objective, np.full(n, cons.budget / n), method="SLSQP", bounds=cons.bounds(n),
                        constraints=_scipy_constraints(cons, n, labels, mu, c),
                        options={"maxiter": 1000, "ftol": 1e-12})
    if not res.success:
        logger.warning("mean-variance optimisation: %s", res.message)
    return _finalise("mean_variance", labels, res.x, mu, c, risk_free, bool(res.success), str(res.message),
                     risk_aversion=risk_aversion)


def unconstrained_mean_variance(expected_returns: ArrayLike, cov: Any, risk_aversion: float = 3.0) -> np.ndarray:
    """Closed-form optimal weights (Sigma^-1 mu / lambda) with no budget constraint."""
    mu = as_array(expected_returns, "expected_returns")
    c = as_matrix(cov, "cov", square=True)
    return np.linalg.solve(c, mu) / risk_aversion


def global_minimum_variance_closed_form(cov: Any) -> np.ndarray:
    """Analytical GMV weights Sigma^-1 1 / (1' Sigma^-1 1) (shorting allowed)."""
    c = as_matrix(cov, "cov", square=True)
    ones = np.ones(c.shape[0])
    x = np.linalg.solve(c, ones)
    return x / x.sum()


def tangency_portfolio_closed_form(expected_returns: ArrayLike, cov: Any, risk_free: float = 0.0) -> np.ndarray:
    """Analytical maximum Sharpe weights Sigma^-1 (mu - rf) normalised to sum to one."""
    mu = as_array(expected_returns, "expected_returns")
    c = as_matrix(cov, "cov", square=True)
    x = np.linalg.solve(c, mu - risk_free)
    require(abs(x.sum()) > EPSILON, "tangency portfolio is undefined (weights sum to zero)")
    return x / x.sum()


def minimum_variance_portfolio(
    cov: Any,
    *,
    expected_returns: Optional[ArrayLike] = None,
    names: Optional[Sequence[str]] = None,
    constraints: Optional[OptimizationConstraints] = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> OptimizationResult:
    """Constrained global minimum variance portfolio."""
    c0 = as_matrix(cov, "cov", square=True)
    mu_in = expected_returns if expected_returns is not None else np.zeros(c0.shape[0])
    mu, c, labels = _validate_inputs(mu_in, c0, names)
    cons = constraints or OptimizationConstraints()
    n = len(mu)
    res = sopt.minimize(lambda w: w @ c @ w, np.full(n, cons.budget / n), jac=lambda w: 2 * c @ w,
                        method="SLSQP", bounds=cons.bounds(n),
                        constraints=_scipy_constraints(cons, n, labels, mu, c),
                        options={"maxiter": 1000, "ftol": 1e-14})
    return _finalise("minimum_variance", labels, res.x, mu, c, risk_free, bool(res.success), str(res.message))


def maximum_sharpe_portfolio(
    expected_returns: ArrayLike,
    cov: Any,
    *,
    names: Optional[Sequence[str]] = None,
    constraints: Optional[OptimizationConstraints] = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> OptimizationResult:
    """Constrained tangency (maximum Sharpe ratio) portfolio."""
    mu, c, labels = _validate_inputs(expected_returns, cov, names)
    require(bool(np.any(mu > risk_free)), "at least one asset must beat the risk-free rate")
    cons = constraints or OptimizationConstraints()
    n = len(mu)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = math.sqrt(max(w @ c @ w, 1e-16))
        return -(w @ mu - risk_free) / vol

    best = None
    starts = [np.full(n, cons.budget / n)]
    rng = np.random.default_rng(0)
    for _ in range(4):
        x = rng.dirichlet(np.ones(n)) * cons.budget
        starts.append(np.clip(x, *cons.bounds(n)[0]))
    for x0 in starts:
        res = sopt.minimize(neg_sharpe, x0, method="SLSQP", bounds=cons.bounds(n),
                            constraints=_scipy_constraints(cons, n, labels, mu, c),
                            options={"maxiter": 1000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise OptimizationError("maximum Sharpe optimisation failed for every starting point")
    return _finalise("maximum_sharpe", labels, best.x, mu, c, risk_free, True, str(best.message))


def target_return_portfolio(expected_returns: ArrayLike, cov: Any, target: float, **kwargs: Any) -> OptimizationResult:
    """Minimum variance portfolio achieving a target expected return."""
    cons = kwargs.pop("constraints", None) or OptimizationConstraints()
    mu = as_array(expected_returns, "expected_returns")
    if cons.long_only:
        require(mu.min() - 1e-12 <= target <= mu.max() + 1e-12,
                "target return outside the achievable long-only range", minimum=float(mu.min()),
                maximum=float(mu.max()))
    cons = dataclasses.replace(cons, target_return=target)
    result = minimum_variance_portfolio(cov, expected_returns=mu, constraints=cons, **kwargs)
    result.method = "target_return"
    return result


def target_volatility_portfolio(expected_returns: ArrayLike, cov: Any, target_vol: float,
                                **kwargs: Any) -> OptimizationResult:
    """Maximum expected return subject to a volatility ceiling."""
    mu, c, labels = _validate_inputs(expected_returns, cov, kwargs.pop("names", None))
    cons = dataclasses.replace(kwargs.pop("constraints", None) or OptimizationConstraints(), target_volatility=target_vol)
    risk_free = kwargs.pop("risk_free", DEFAULT_RISK_FREE_RATE)
    n = len(mu)
    res = sopt.minimize(lambda w: -(w @ mu), np.full(n, cons.budget / n), method="SLSQP", bounds=cons.bounds(n),
                        constraints=_scipy_constraints(cons, n, labels, mu, c),
                        options={"maxiter": 1000, "ftol": 1e-12})
    return _finalise("target_volatility", labels, res.x, mu, c, risk_free, bool(res.success), str(res.message))


def resampled_efficient_weights(
    expected_returns: ArrayLike,
    cov: Any,
    n_observations: int,
    *,
    simulations: int = 200,
    risk_aversion: float = 3.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Michaud resampling: average optimal weights across bootstrapped inputs."""
    mu = as_array(expected_returns, "expected_returns")
    c = as_matrix(cov, "cov", square=True)
    rng = np.random.default_rng(seed)
    acc = np.zeros(len(mu))
    for _ in range(simulations):
        sample = rng.multivariate_normal(mu, c, n_observations)
        mu_s = sample.mean(axis=0)
        cov_s = nearest_psd(np.cov(sample, rowvar=False))
        acc += np.array(list(mean_variance_optimize(mu_s, cov_s, risk_aversion=risk_aversion).weights.values()))
    return acc / simulations


# =============================================================================
# SECTION 36. EFFICIENT FRONTIER
# =============================================================================


@dataclass
class FrontierPoint(ResultBase):
    expected_return: float
    volatility: float
    sharpe_ratio: float
    weights: dict[str, float]


@dataclass
class EfficientFrontier(ResultBase):
    points: list[FrontierPoint]
    minimum_variance: FrontierPoint
    maximum_sharpe: FrontierPoint
    capital_market_line: list[dict[str, float]]
    asset_points: list[dict[str, float]]


def efficient_frontier(
    expected_returns: ArrayLike,
    cov: Any,
    *,
    names: Optional[Sequence[str]] = None,
    n_points: int = 40,
    constraints: Optional[OptimizationConstraints] = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> EfficientFrontier:
    """Trace the efficient frontier between the minimum variance portfolio and
    the highest achievable return under the constraints."""
    ensure_int(n_points, "n_points", minimum=2)
    mu, c, labels = _validate_inputs(expected_returns, cov, names)
    cons = constraints or OptimizationConstraints()
    gmv = minimum_variance_portfolio(c, expected_returns=mu, names=labels, constraints=cons, risk_free=risk_free)
    tan = maximum_sharpe_portfolio(mu, c, names=labels, constraints=cons, risk_free=risk_free)
    # Highest achievable return: a linear programme over the same constraints.
    n = len(mu)
    res_max = sopt.minimize(lambda w: -(w @ mu), np.full(n, cons.budget / n), method="SLSQP",
                            bounds=cons.bounds(n), constraints=_scipy_constraints(cons, n, labels, None, None))
    max_ret = float(res_max.x @ mu)
    points: list[FrontierPoint] = []
    for target in np.linspace(gmv.expected_return, max_ret, n_points):
        cons_t = dataclasses.replace(cons, target_return=float(target))
        try:
            r = minimum_variance_portfolio(c, expected_returns=mu, names=labels, constraints=cons_t, risk_free=risk_free)
        except (ValidationError, OptimizationError):
            continue
        if not r.success:
            continue
        points.append(FrontierPoint(r.expected_return, r.volatility, r.sharpe_ratio, r.weights))
    to_point = lambda r: FrontierPoint(r.expected_return, r.volatility, r.sharpe_ratio, r.weights)  # noqa: E731
    max_vol = max([p.volatility for p in points] + [tan.volatility]) * 1.2
    cml = [{"volatility": float(v), "expected_return": float(risk_free + tan.sharpe_ratio * v)}
           for v in np.linspace(0, max_vol, 20)]
    assets = [{"name": lab, "expected_return": float(mu[i]), "volatility": float(math.sqrt(c[i, i]))}
              for i, lab in enumerate(labels)]
    return EfficientFrontier(points=points, minimum_variance=to_point(gmv), maximum_sharpe=to_point(tan),
                             capital_market_line=cml, asset_points=assets)


def analytical_frontier(expected_returns: ArrayLike, cov: Any, n_points: int = 50) -> dict[str, Any]:
    """Unconstrained (shorting allowed) frontier from the Merton (1972) constants."""
    mu = as_array(expected_returns, "expected_returns")
    c = as_matrix(cov, "cov", square=True)
    inv = np.linalg.inv(c)
    ones = np.ones(len(mu))
    a = float(ones @ inv @ ones)
    b = float(ones @ inv @ mu)
    cc = float(mu @ inv @ mu)
    d = a * cc - b**2
    require(d > 0, "expected returns are collinear; frontier is degenerate")
    gmv_ret = b / a
    targets = np.linspace(gmv_ret, gmv_ret + 3 * math.sqrt(1 / a), n_points)
    vols = np.sqrt((a * targets**2 - 2 * b * targets + cc) / d)
    return {"a": a, "b": b, "c": cc, "d": d, "gmv_return": gmv_ret, "gmv_volatility": math.sqrt(1 / a),
            "returns": targets.tolist(), "volatilities": vols.tolist()}


def frontier_weight_transitions(frontier: EfficientFrontier) -> pd.DataFrame:
    """Asset weights along the frontier (rows = frontier points)."""
    rows = [{"expected_return": p.expected_return, "volatility": p.volatility, **p.weights}
            for p in frontier.points]
    return pd.DataFrame(rows)


def portfolio_efficiency_gap(weights: ArrayLike, frontier: EfficientFrontier) -> dict[str, float]:
    """Distance of a portfolio below the frontier at its own volatility."""
    pts = sorted(frontier.points, key=lambda p: p.volatility)
    require(len(pts) >= 2, "frontier has too few points")
    w = as_array(weights, "weights")
    names = list(pts[0].weights)
    mu = np.array([a["expected_return"] for a in frontier.asset_points])
    vols = np.array([a["volatility"] for a in frontier.asset_points])
    require(len(w) == len(names), "weights must match frontier assets")
    # Rebuild covariance from frontier weights is impossible; use the points' interpolation.
    ret = float(w @ mu)
    vol_upper_bound = float(np.abs(w) @ vols)
    frontier_ret = linear_interpolate(vol_upper_bound, [p.volatility for p in pts], [p.expected_return for p in pts])
    return {"portfolio_return": ret, "frontier_return_at_vol_bound": frontier_ret,
            "return_gap": frontier_ret - ret}


# =============================================================================
# SECTION 37. ALTERNATIVE PORTFOLIO CONSTRUCTION
# =============================================================================


def equal_weight_portfolio(n_assets: int) -> np.ndarray:
    """1/N allocation."""
    ensure_int(n_assets, "n_assets", minimum=1)
    return np.full(n_assets, 1.0 / n_assets)


def inverse_volatility_portfolio(cov: Any) -> np.ndarray:
    """Weights proportional to 1 / sigma_i."""
    c = as_matrix(cov, "cov", square=True)
    inv = 1.0 / np.sqrt(np.diag(c))
    return inv / inv.sum()


def inverse_variance_portfolio(cov: Any) -> np.ndarray:
    """Weights proportional to 1 / sigma_i^2."""
    c = as_matrix(cov, "cov", square=True)
    inv = 1.0 / np.diag(c)
    return inv / inv.sum()


def risk_parity_portfolio(
    cov: Any,
    *,
    risk_budget: Optional[ArrayLike] = None,
    names: Optional[Sequence[str]] = None,
    expected_returns: Optional[ArrayLike] = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
    tol: float = 1e-12,
) -> OptimizationResult:
    """Equal risk contribution (or risk budgeting) long-only portfolio.

    Solves the Spinu (2013) convex formulation
    ``min 0.5 x'Sigma x - sum(b_i log x_i)`` and normalises x to sum to one,
    which yields risk contributions proportional to the budget ``b``.
    """
    c = as_matrix(cov, "cov", square=True)
    n = c.shape[0]
    b = np.full(n, 1.0 / n) if risk_budget is None else as_array(risk_budget, "risk_budget")
    require(len(b) == n and bool(np.all(b > 0)), "risk budget must be positive with one entry per asset")
    b = b / b.sum()
    mu, c, labels = _validate_inputs(expected_returns if expected_returns is not None else np.zeros(n), c, names)

    def obj(x: np.ndarray) -> float:
        return 0.5 * x @ c @ x - b @ np.log(x)

    def grad(x: np.ndarray) -> np.ndarray:
        return c @ x - b / x

    x0 = inverse_volatility_portfolio(c)
    res = sopt.minimize(obj, x0, jac=grad, method="L-BFGS-B", bounds=[(1e-10, None)] * n,
                        options={"ftol": tol, "gtol": 1e-12, "maxiter": 5000})
    w = res.x / res.x.sum()
    rc = risk_contributions(w, c)["percent"]
    return _finalise("risk_parity", labels, w, mu, c, risk_free, bool(res.success), str(res.message),
                     max_budget_error=float(np.max(np.abs(rc - b))))


def maximum_diversification_portfolio(
    cov: Any,
    *,
    names: Optional[Sequence[str]] = None,
    constraints: Optional[OptimizationConstraints] = None,
    expected_returns: Optional[ArrayLike] = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> OptimizationResult:
    """Choueifaty maximum diversification ratio portfolio."""
    c0 = as_matrix(cov, "cov", square=True)
    n = c0.shape[0]
    mu, c, labels = _validate_inputs(expected_returns if expected_returns is not None else np.zeros(n), c0, names)
    cons = constraints or OptimizationConstraints()
    vols = np.sqrt(np.diag(c))
    res = sopt.minimize(lambda w: -(w @ vols) / math.sqrt(max(w @ c @ w, 1e-16)), np.full(n, 1.0 / n),
                        method="SLSQP", bounds=cons.bounds(n),
                        constraints=_scipy_constraints(cons, n, labels, mu, c), options={"ftol": 1e-12})
    return _finalise("maximum_diversification", labels, res.x, mu, c, risk_free, bool(res.success),
                     str(res.message), diversification_ratio=float(-res.fun))


def _correlation_distance(corr: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(0.5 * (1 - corr), 0.0, 1.0))


def _quasi_diagonal_order(link: np.ndarray, n: int) -> list[int]:
    from scipy.cluster.hierarchy import leaves_list

    return [int(i) for i in leaves_list(link) if i < n]


def hierarchical_risk_parity(
    cov: Any,
    *,
    names: Optional[Sequence[str]] = None,
    expected_returns: Optional[ArrayLike] = None,
    linkage_method: str = "single",
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> OptimizationResult:
    """Lopez de Prado (2016) Hierarchical Risk Parity."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    c0 = as_matrix(cov, "cov", square=True)
    n = c0.shape[0]
    mu, c, labels = _validate_inputs(expected_returns if expected_returns is not None else np.zeros(n), c0, names)
    if n == 1:
        return _finalise("hrp", labels, np.array([1.0]), mu, c, risk_free, True, "single asset")
    corr = correlation_from_covariance(c)
    dist = _correlation_distance(corr)
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method=linkage_method)
    order = _quasi_diagonal_order(link, n)
    weights = np.ones(n)
    clusters = [order]

    def cluster_var(idx: list[int]) -> float:
        sub = c[np.ix_(idx, idx)]
        ivp = 1.0 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            half = len(cl) // 2
            left, right = cl[:half], cl[half:]
            v_left, v_right = cluster_var(left), cluster_var(right)
            alpha = 1 - v_left / (v_left + v_right)
            weights[left] *= alpha
            weights[right] *= 1 - alpha
            nxt.extend([left, right])
        clusters = nxt
    return _finalise("hrp", labels, weights / weights.sum(), mu, c, risk_free, True, "ok",
                     order=[labels[i] for i in order])


def minimum_cvar_portfolio(
    scenario_returns: Any,
    *,
    confidence: float = 0.95,
    names: Optional[Sequence[str]] = None,
    max_weight: float = 1.0,
    target_return: Optional[float] = None,
) -> dict[str, Any]:
    """Rockafellar-Uryasev CVaR minimisation as a linear programme.

    ``scenario_returns`` is a (scenarios x assets) matrix of returns.
    """
    r = as_matrix(scenario_returns, "scenario_returns", min_rows=20)
    s, n = r.shape
    ensure_probability(confidence, "confidence")
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(n)]
    # Variables: w (n), alpha (1), u (s).
    cost = np.concatenate([np.zeros(n), [1.0], np.full(s, 1.0 / ((1 - confidence) * s))])
    # u_k >= -r_k'w - alpha  ->  -r_k'w - alpha - u_k <= 0
    a_ub = np.hstack([-r, -np.ones((s, 1)), -np.eye(s)])
    b_ub = np.zeros(s)
    if target_return is not None:
        mean = r.mean(axis=0)
        a_ub = np.vstack([a_ub, np.concatenate([-mean, [0.0], np.zeros(s)])])
        b_ub = np.append(b_ub, -target_return)
    a_eq = np.concatenate([np.ones(n), [0.0], np.zeros(s)]).reshape(1, -1)
    bounds = [(0.0, max_weight)] * n + [(None, None)] + [(0.0, None)] * s
    res = sopt.linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        raise OptimizationError(f"CVaR optimisation failed: {res.message}")
    w = res.x[:n]
    port = r @ w
    return {"weights": dict(zip(labels, w.tolist())), "cvar": float(res.fun), "var": float(res.x[n]),
            "expected_return": float(port.mean()), "success": True}


def robust_mean_variance(
    expected_returns: ArrayLike,
    cov: Any,
    n_observations: int,
    *,
    confidence: float = 0.95,
    risk_aversion: float = 3.0,
    names: Optional[Sequence[str]] = None,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
) -> OptimizationResult:
    """Robust MVO with an ellipsoidal uncertainty set on expected returns.

    Penalises ``kappa * sqrt(w' (Sigma / T) w)`` where kappa is the chi
    quantile for the given confidence.
    """
    mu, c, labels = _validate_inputs(expected_returns, cov, names)
    n = len(mu)
    kappa = math.sqrt(sstats.chi2.ppf(confidence, n))
    omega = c / n_observations

    def obj(w: np.ndarray) -> float:
        return -(w @ mu - kappa * math.sqrt(max(w @ omega @ w, 1e-16)) - 0.5 * risk_aversion * w @ c @ w)

    res = sopt.minimize(obj, np.full(n, 1.0 / n), method="SLSQP", bounds=[(0.0, 1.0)] * n,
                        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"ftol": 1e-12})
    return _finalise("robust_mean_variance", labels, res.x, mu, c, risk_free, bool(res.success), str(res.message),
                     kappa=kappa)


def kelly_weights(expected_excess_returns: ArrayLike, cov: Any, fraction: float = 0.5) -> np.ndarray:
    """(Fractional) Kelly growth-optimal leverage Sigma^-1 mu."""
    ensure_in_range(fraction, 0.0, 1.0, "fraction")
    return fraction * np.linalg.solve(as_matrix(cov, "cov", square=True), as_array(expected_excess_returns, "mu"))


def construct_portfolio(method: str, expected_returns: ArrayLike, cov: Any, *, names: Optional[Sequence[str]] = None,
                        risk_free: float = DEFAULT_RISK_FREE_RATE, **kwargs: Any) -> OptimizationResult:
    """Dispatch to a portfolio construction method by name."""
    mu = as_array(expected_returns, "expected_returns")
    c = as_matrix(cov, "cov", square=True)
    if method == "equal_weight":
        return _finalise("equal_weight", names or [f"asset_{i + 1}" for i in range(len(mu))],
                         equal_weight_portfolio(len(mu)), mu, c, risk_free, True, "ok")
    if method == "inverse_volatility":
        return _finalise("inverse_volatility", names or [f"asset_{i + 1}" for i in range(len(mu))],
                         inverse_volatility_portfolio(c), mu, c, risk_free, True, "ok")
    if method == "minimum_variance":
        return minimum_variance_portfolio(c, expected_returns=mu, names=names, risk_free=risk_free, **kwargs)
    if method == "maximum_sharpe":
        return maximum_sharpe_portfolio(mu, c, names=names, risk_free=risk_free, **kwargs)
    if method == "mean_variance":
        return mean_variance_optimize(mu, c, names=names, risk_free=risk_free, **kwargs)
    if method == "risk_parity":
        return risk_parity_portfolio(c, names=names, expected_returns=mu, risk_free=risk_free, **kwargs)
    if method == "maximum_diversification":
        return maximum_diversification_portfolio(c, names=names, expected_returns=mu, risk_free=risk_free, **kwargs)
    if method == "hrp":
        return hierarchical_risk_parity(c, names=names, expected_returns=mu, risk_free=risk_free, **kwargs)
    raise ValidationError(f"unknown construction method '{method}'",
                          details={"allowed": ["equal_weight", "inverse_volatility", "minimum_variance",
                                               "maximum_sharpe", "mean_variance", "risk_parity",
                                               "maximum_diversification", "hrp"]})


def compare_construction_methods(expected_returns: ArrayLike, cov: Any, *, names: Optional[Sequence[str]] = None,
                                 risk_free: float = DEFAULT_RISK_FREE_RATE) -> list[dict[str, Any]]:
    """Run every construction method and tabulate return, risk and concentration."""
    rows = []
    for method in ("equal_weight", "inverse_volatility", "minimum_variance", "maximum_sharpe", "risk_parity",
                   "maximum_diversification", "hrp"):
        try:
            r = construct_portfolio(method, expected_returns, cov, names=names, risk_free=risk_free)
        except (ValidationError, OptimizationError) as exc:
            rows.append({"method": method, "error": str(exc)})
            continue
        w = np.array(list(r.weights.values()))
        rows.append({"method": method, "expected_return": r.expected_return, "volatility": r.volatility,
                     "sharpe_ratio": r.sharpe_ratio, "max_weight": float(w.max()),
                     "effective_n": float(1 / np.sum(w**2)), "weights": r.weights})
    return rows


# =============================================================================
# SECTION 38. BLACK-LITTERMAN
# =============================================================================


@dataclass
class InvestorView(ResultBase):
    """An absolute or relative view.

    Absolute: ``{"AAPL": 1}`` with ``expected_return`` 0.10 means AAPL returns 10%.
    Relative: ``{"AAPL": 1, "MSFT": -1}`` with 0.02 means AAPL beats MSFT by 2%.
    ``confidence`` in (0, 1] drives the view variance via Idzorek's method.
    """

    assets: dict[str, float]
    expected_return: float
    confidence: float = 0.5
    label: str = ""


def implied_equilibrium_returns(cov: Any, market_weights: ArrayLike, risk_aversion: float = 2.5,
                                risk_free: float = 0.0) -> np.ndarray:
    """Reverse optimisation: Pi = delta * Sigma * w_mkt (+ rf for total returns)."""
    c = as_matrix(cov, "cov", square=True)
    w = as_array(market_weights, "market_weights")
    require(len(w) == c.shape[0], "market weights must match covariance")
    return risk_aversion * c @ w + risk_free


def market_implied_risk_aversion(market_return: float, market_variance: float, risk_free: float) -> float:
    """delta = (E[R_m] - rf) / sigma_m^2."""
    ensure_positive(market_variance, "market_variance")
    return (market_return - risk_free) / market_variance


def _views_to_matrices(views: Sequence[InvestorView], names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    index = {n: i for i, n in enumerate(names)}
    p = np.zeros((len(views), len(names)))
    q = np.zeros(len(views))
    for k, view in enumerate(views):
        for asset, coef in view.assets.items():
            require(asset in index, f"view references unknown asset '{asset}'")
            p[k, index[asset]] = coef
        q[k] = view.expected_return
    return p, q


@dataclass
class BlackLittermanResult(ResultBase):
    prior_returns: dict[str, float]
    posterior_returns: dict[str, float]
    posterior_covariance: list[list[float]]
    weights: dict[str, float]
    view_impact: dict[str, float]
    tau: float


def black_litterman(
    cov: Any,
    market_weights: ArrayLike,
    views: Sequence[InvestorView],
    *,
    names: Sequence[str],
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    risk_free: float = 0.0,
    omega_method: str = "idzorek",
) -> BlackLittermanResult:
    """Black-Litterman posterior returns and unconstrained optimal weights.

    ``omega_method`` is ``proportional`` (He-Litterman: diag(P tau Sigma P'))
    or ``idzorek`` (confidence-scaled view variances).
    """
    c = as_matrix(cov, "cov", square=True)
    w_mkt = as_array(market_weights, "market_weights")
    require(len(names) == c.shape[0], "names must match covariance")
    pi = implied_equilibrium_returns(c, w_mkt, risk_aversion)
    if not views:
        post = pi
        post_cov = c
    else:
        p, q = _views_to_matrices(views, names)
        tau_sigma = tau * c
        base_var = np.diag(p @ tau_sigma @ p.T)
        if omega_method == "proportional":
            omega = np.diag(base_var)
        elif omega_method == "idzorek":
            conf = np.array([clamp(v.confidence, 1e-6, 1.0) for v in views])
            # alpha = (1 - c) / c maps 100% confidence to zero view variance.
            alpha = (1 - conf) / conf
            omega = np.diag(np.maximum(alpha * base_var, 1e-12))
        else:
            raise ValidationError(f"unknown omega method '{omega_method}'")
        middle = np.linalg.inv(p @ tau_sigma @ p.T + omega)
        post = pi + tau_sigma @ p.T @ middle @ (q - p @ pi)
        m_cov = tau_sigma - tau_sigma @ p.T @ middle @ p @ tau_sigma
        post_cov = c + m_cov
    weights = np.linalg.solve(risk_aversion * post_cov, post)
    impact = {n: float(post[i] - pi[i]) for i, n in enumerate(names)}
    return BlackLittermanResult(
        prior_returns={n: float(pi[i] + risk_free) for i, n in enumerate(names)},
        posterior_returns={n: float(post[i] + risk_free) for i, n in enumerate(names)},
        posterior_covariance=post_cov.tolist(),
        weights={n: float(weights[i]) for i, n in enumerate(names)},
        view_impact=impact,
        tau=tau,
    )


def black_litterman_optimize(
    cov: Any,
    market_weights: ArrayLike,
    views: Sequence[InvestorView],
    *,
    names: Sequence[str],
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    risk_free: float = DEFAULT_RISK_FREE_RATE,
    constraints: Optional[OptimizationConstraints] = None,
) -> dict[str, Any]:
    """Black-Litterman posterior fed into a constrained mean-variance optimiser."""
    bl = black_litterman(cov, market_weights, views, names=names, risk_aversion=risk_aversion, tau=tau,
                         risk_free=risk_free)
    mu_post = np.array([bl.posterior_returns[n] for n in names])
    opt = mean_variance_optimize(mu_post, np.asarray(bl.posterior_covariance), names=names,
                                 risk_aversion=risk_aversion, constraints=constraints, risk_free=risk_free)
    return {"black_litterman": bl, "optimized": opt}


def view_consistency_check(cov: Any, market_weights: ArrayLike, views: Sequence[InvestorView], *,
                           names: Sequence[str], risk_aversion: float = 2.5, tau: float = 0.05) -> list[dict[str, Any]]:
    """Mahalanobis-style check of how far each view departs from equilibrium."""
    c = as_matrix(cov, "cov", square=True)
    pi = implied_equilibrium_returns(c, market_weights, risk_aversion)
    p, q = _views_to_matrices(views, names)
    out = []
    for k, view in enumerate(views):
        implied = float(p[k] @ pi)
        sd = math.sqrt(float(p[k] @ (tau * c) @ p[k]))
        z = (q[k] - implied) / sd if sd > 0 else float("nan")
        out.append({"view": view.label or str(view.assets), "view_return": float(q[k]),
                    "equilibrium_return": implied, "z_score": z,
                    "assessment": "aggressive" if abs(z) > 2 else "moderate" if abs(z) > 1 else "consistent"})
    return out


# =============================================================================
# SECTION 39. ASSET ALLOCATION AND REBALANCING
# =============================================================================


STRATEGIC_ALLOCATION_TEMPLATES: dict[str, dict[str, float]] = {
    "conservative": {"equity": 0.30, "fixed_income": 0.55, "real_assets": 0.05, "cash": 0.10},
    "moderate": {"equity": 0.50, "fixed_income": 0.35, "real_assets": 0.10, "cash": 0.05},
    "balanced": {"equity": 0.60, "fixed_income": 0.30, "real_assets": 0.07, "cash": 0.03},
    "growth": {"equity": 0.75, "fixed_income": 0.15, "real_assets": 0.08, "cash": 0.02},
    "aggressive": {"equity": 0.90, "fixed_income": 0.05, "real_assets": 0.05, "cash": 0.00},
}


def risk_profile_score(answers: Mapping[str, int]) -> dict[str, Any]:
    """Score a risk questionnaire (answers 1-5) and map it to an allocation template.

    Expected keys: horizon, loss_tolerance, income_stability, experience,
    liquidity_needs (higher liquidity need lowers the score).
    """
    keys = ["horizon", "loss_tolerance", "income_stability", "experience", "liquidity_needs"]
    missing = [k for k in keys if k not in answers]
    require(not missing, "questionnaire is incomplete", missing=missing)
    for k in keys:
        ensure_in_range(answers[k], 1, 5, k)
    score = (answers["horizon"] * 3 + answers["loss_tolerance"] * 3 + answers["income_stability"] * 2
             + answers["experience"] + (6 - answers["liquidity_needs"]) * 2)
    normalised = (score - 11) / (55 - 11)
    bands = [(0.2, "conservative"), (0.4, "moderate"), (0.6, "balanced"), (0.8, "growth"), (1.01, "aggressive")]
    profile = next(name for cut, name in bands if normalised < cut)
    return {"score": score, "normalised": normalised, "profile": profile,
            "allocation": STRATEGIC_ALLOCATION_TEMPLATES[profile]}


def glide_path(start_equity: float, end_equity: float, years: int, *, shape: str = "linear") -> list[float]:
    """Target-date equity glide path."""
    ensure_int(years, "years", minimum=1)
    out = []
    for t in range(years + 1):
        x = t / years
        if shape == "linear":
            frac = x
        elif shape == "convex":
            frac = x**2
        elif shape == "concave":
            frac = math.sqrt(x)
        else:
            raise ValidationError(f"unknown glide path shape '{shape}'")
        out.append(start_equity + (end_equity - start_equity) * frac)
    return out


@dataclass
class RebalanceOrder(ResultBase):
    symbol: str
    current_weight: float
    target_weight: float
    drift: float
    trade_value: float
    quantity: float
    side: str


def rebalance_orders(
    portfolio: Portfolio,
    targets: Mapping[str, float],
    *,
    threshold: float = 0.0,
    min_trade_value: float = 0.0,
    include_cash: bool = True,
    lot_size: float = 1.0,
) -> list[RebalanceOrder]:
    """Orders needed to move a portfolio to target weights.

    Positions whose absolute drift is below ``threshold`` are left alone.
    Quantities are rounded towards zero to the lot size.
    """
    total = portfolio.total_value if include_cash else portfolio.invested_value
    require(total > 0, "portfolio value must be positive")
    tsum = sum(targets.values())
    require(tsum <= 1.0 + 1e-6, "target weights must not sum to more than one", total=tsum)
    current = {h.symbol: h.market_value / total for h in portfolio.holdings}
    prices = {h.symbol: h.price for h in portfolio.holdings}
    orders = []
    for symbol in sorted(set(current) | set(targets)):
        tgt = float(targets.get(symbol, 0.0))
        cur = current.get(symbol, 0.0)
        drift = cur - tgt
        if abs(drift) < threshold:
            continue
        require(symbol in prices, f"no price for '{symbol}'; add the holding with a price first")
        value = (tgt - cur) * total
        qty = math.trunc(value / prices[symbol] / lot_size) * lot_size
        if abs(qty * prices[symbol]) < max(min_trade_value, EPSILON):
            continue
        orders.append(RebalanceOrder(symbol, cur, tgt, drift, qty * prices[symbol], qty,
                                     "buy" if qty > 0 else "sell"))
    return orders


def apply_orders(portfolio: Portfolio, orders: Sequence[RebalanceOrder], cost_model: Optional[TransactionCostModel] = None) -> float:
    """Execute orders against a portfolio in place; returns total costs."""
    cm = cost_model or TransactionCostModel(commission_bps=0, spread_bps=0)
    costs = 0.0
    for order in orders:
        holding = portfolio.get(order.symbol)
        fee = cm.cost(order.trade_value)
        holding.quantity += order.quantity
        portfolio.cash -= order.trade_value + fee
        costs += fee
    portfolio.holdings = [h for h in portfolio.holdings if abs(h.quantity) > 1e-12]
    return costs


def simulate_rebalancing_policy(
    returns: pd.DataFrame,
    target_weights: ArrayLike,
    *,
    policy: str = "calendar",
    frequency: int = 21,
    band: float = 0.05,
    cost_bps: float = 5.0,
) -> dict[str, Any]:
    """Compare calendar, threshold and buy-and-hold rebalancing on historical returns."""
    r = as_matrix(returns, "returns", min_rows=2)
    w_t = ensure_weights(target_weights, n_assets=r.shape[1])
    require(policy in {"calendar", "threshold", "none"}, "policy must be calendar, threshold or none")
    w = w_t.copy()
    value = 1.0
    path = [value]
    turnover = 0.0
    rebalances = 0
    for t in range(r.shape[0]):
        growth = w * (1 + r[t])
        port_ret = growth.sum() - 1
        value *= 1 + port_ret
        w = growth / growth.sum()
        trigger = (policy == "calendar" and (t + 1) % frequency == 0) or (
            policy == "threshold" and np.max(np.abs(w - w_t)) > band)
        if trigger:
            trade = np.abs(w - w_t).sum()
            value *= 1 - trade * cost_bps / 1e4
            turnover += trade
            rebalances += 1
            w = w_t.copy()
        path.append(value)
    rets = np.diff(path) / np.array(path[:-1])
    return {"policy": policy, "final_value": value, "rebalances": rebalances, "turnover": turnover,
            "annual_volatility": float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)),
            "tracking_error_to_target": float(np.sqrt(np.mean((w - w_t) ** 2))), "path": path}


def tax_aware_sell_selection(lots: Sequence[Mapping[str, Any]], quantity_to_sell: float, current_price: float,
                             *, method: str = "hifo") -> dict[str, Any]:
    """Choose tax lots to sell (FIFO, LIFO, HIFO or loss-first) and report the gain."""
    require(method in {"fifo", "lifo", "hifo", "loss_first"}, "unknown lot selection method")
    pool = [dict(l) for l in lots]
    if method == "fifo":
        pool.sort(key=lambda l: l["date"])
    elif method == "lifo":
        pool.sort(key=lambda l: l["date"], reverse=True)
    elif method == "hifo":
        pool.sort(key=lambda l: l["cost"], reverse=True)
    else:
        pool.sort(key=lambda l: current_price - l["cost"])
    remaining = quantity_to_sell
    chosen = []
    gain = 0.0
    for lot in pool:
        if remaining <= 0:
            break
        q = min(lot["quantity"], remaining)
        chosen.append({"date": lot["date"], "quantity": q, "cost": lot["cost"],
                       "gain": q * (current_price - lot["cost"])})
        gain += q * (current_price - lot["cost"])
        remaining -= q
    require(remaining <= 1e-9, "not enough shares in the lots to sell")
    return {"method": method, "lots": chosen, "realized_gain": gain}


def cash_flow_rebalance(current_values: Mapping[str, float], targets: Mapping[str, float], cash_flow: float) -> dict[str, float]:
    """Direct a contribution (or withdrawal) to reduce drift without selling."""
    total_after = sum(current_values.values()) + cash_flow
    require(total_after > 0, "portfolio value after the cash flow must be positive")
    gaps = {k: targets.get(k, 0.0) * total_after - current_values.get(k, 0.0) for k in set(targets) | set(current_values)}
    if cash_flow >= 0:
        positive = {k: g for k, g in gaps.items() if g > 0}
        total_gap = sum(positive.values())
        if total_gap <= 0:
            return {k: cash_flow * targets.get(k, 0.0) for k in gaps}
        scale = min(1.0, cash_flow / total_gap)
        alloc = {k: g * scale for k, g in positive.items()}
        leftover = cash_flow - sum(alloc.values())
        for k in gaps:
            alloc[k] = alloc.get(k, 0.0) + leftover * targets.get(k, 0.0)
        return alloc
    negative = {k: -g for k, g in gaps.items() if g < 0}
    total_excess = sum(negative.values())
    need = -cash_flow
    if total_excess <= 0:
        return {k: cash_flow * targets.get(k, 0.0) for k in gaps}
    scale = min(1.0, need / total_excess)
    alloc = {k: -e * scale for k, e in negative.items()}
    shortfall = need - sum(-v for v in alloc.values())
    for k in gaps:
        alloc[k] = alloc.get(k, 0.0) - shortfall * targets.get(k, 0.0)
    return alloc


# =============================================================================
# SECTION 40. PERFORMANCE METRICS
# =============================================================================


def sharpe_ratio(returns: ArrayLike, risk_free: float = 0.0, periods: Union[int, str] = "daily") -> float:
    """Annualised Sharpe ratio (risk_free is an annual rate)."""
    r = as_array(returns, "returns", min_length=2)
    n = periods_per_year(periods)
    excess = r - deannualize_return(risk_free, n)
    sd = excess.std(ddof=1)
    return safe_divide(float(excess.mean()) * math.sqrt(n), float(sd))


def sortino_ratio(returns: ArrayLike, risk_free: float = 0.0, periods: Union[int, str] = "daily",
                  target: Optional[float] = None) -> float:
    """Annualised Sortino ratio using downside deviation below the target (default rf)."""
    r = as_array(returns, "returns", min_length=2)
    n = periods_per_year(periods)
    mar = deannualize_return(risk_free, n) if target is None else target
    excess = r - mar
    downside = math.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    return safe_divide(float(excess.mean()) * math.sqrt(n), downside)


def treynor_ratio(returns: ArrayLike, market_returns: ArrayLike, risk_free: float = 0.0,
                  periods: Union[int, str] = "daily") -> float:
    """Annualised excess return per unit of beta."""
    r = as_array(returns, "returns", min_length=3)
    m = as_array(market_returns, "market_returns", min_length=3)
    n = periods_per_year(periods)
    rf = deannualize_return(risk_free, n)
    beta = estimate_beta(r - rf, m - rf)["beta"]
    return safe_divide(float((r - rf).mean()) * n, beta)


def jensens_alpha(returns: ArrayLike, market_returns: ArrayLike, risk_free: float = 0.0,
                  periods: Union[int, str] = "daily") -> dict[str, float]:
    """Annualised Jensen's alpha from the CAPM regression on excess returns."""
    r = as_array(returns, "returns", min_length=3)
    m = as_array(market_returns, "market_returns", min_length=3)
    n = periods_per_year(periods)
    rf = deannualize_return(risk_free, n)
    reg = ols(r - rf, (m - rf).reshape(-1, 1), names=["market"], keep_residuals=False)
    return {"alpha": reg.coefficients["const"] * n, "alpha_t_stat": reg.t_stats["const"],
            "alpha_p_value": reg.p_values["const"], "beta": reg.coefficients["market"],
            "r_squared": reg.r_squared}


def information_ratio(returns: ArrayLike, benchmark_returns: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Annualised active return divided by tracking error."""
    r = as_array(returns, "returns", min_length=2)
    b = as_array(benchmark_returns, "benchmark_returns", min_length=2)
    ensure_same_length(r, b, names=["returns", "benchmark"])
    active = r - b
    n = periods_per_year(periods)
    return safe_divide(float(active.mean()) * n, float(active.std(ddof=1)) * math.sqrt(n))


def tracking_error(returns: ArrayLike, benchmark_returns: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Annualised standard deviation of active returns."""
    r = as_array(returns, "returns", min_length=2)
    b = as_array(benchmark_returns, "benchmark_returns", min_length=2)
    ensure_same_length(r, b, names=["returns", "benchmark"])
    return float((r - b).std(ddof=1) * math.sqrt(periods_per_year(periods)))


def calmar_ratio(returns: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Annualised return over the absolute maximum drawdown."""
    r = as_array(returns, "returns", min_length=2)
    wealth = np.cumprod(1 + r)
    mdd = float((wealth / np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:] - 1).min())
    return safe_divide(annualized_return(r, periods), abs(mdd))


def omega_ratio(returns: ArrayLike, threshold: float = 0.0) -> float:
    """Probability-weighted gains over losses relative to a per-period threshold."""
    r = as_array(returns, "returns")
    gains = np.sum(np.maximum(r - threshold, 0))
    losses = np.sum(np.maximum(threshold - r, 0))
    return safe_divide(float(gains), float(losses), float("inf"))


def m_squared(returns: ArrayLike, benchmark_returns: ArrayLike, risk_free: float = 0.0,
              periods: Union[int, str] = "daily") -> float:
    """Modigliani-Modigliani risk-adjusted performance (annualised return units)."""
    r = as_array(returns, "returns", min_length=2)
    b = as_array(benchmark_returns, "benchmark_returns", min_length=2)
    n = periods_per_year(periods)
    sr = sharpe_ratio(r, risk_free, n)
    bench_vol = float(b.std(ddof=1) * math.sqrt(n))
    return risk_free + sr * bench_vol


def ulcer_index(returns: ArrayLike) -> float:
    """Root mean square of percentage drawdowns."""
    r = as_array(returns, "returns")
    wealth = np.cumprod(1 + r)
    dd = wealth / np.maximum.accumulate(wealth) - 1
    return float(math.sqrt(np.mean((dd * 100) ** 2)))


def gain_to_pain_ratio(returns: ArrayLike) -> float:
    """Sum of returns divided by the absolute sum of negative returns."""
    r = as_array(returns, "returns")
    return safe_divide(float(r.sum()), abs(float(r[r < 0].sum())), float("inf"))


def tail_ratio(returns: ArrayLike, quantile: float = 0.95) -> float:
    """Ratio of the right tail (95th pct) to the absolute left tail (5th pct)."""
    r = as_array(returns, "returns", min_length=20)
    return safe_divide(float(np.quantile(r, quantile)), abs(float(np.quantile(r, 1 - quantile))))


def kappa_ratio(returns: ArrayLike, order: int = 3, threshold: float = 0.0) -> float:
    """Kaplan-Knowles kappa (order 2 = Sortino-like, 3 = Kappa 3)."""
    r = as_array(returns, "returns")
    lpm = np.mean(np.maximum(threshold - r, 0) ** order)
    return safe_divide(float(r.mean() - threshold), lpm ** (1 / order))


def rolling_sharpe(returns: ArrayLike, window: int = 63, periods: Union[int, str] = "daily") -> np.ndarray:
    """Rolling annualised Sharpe ratio (rf = 0)."""
    s = pd.Series(as_array(returns, "returns", min_length=window))
    n = periods_per_year(periods)
    return (s.rolling(window).mean() / s.rolling(window).std() * math.sqrt(n)).to_numpy()


@dataclass
class PerformanceReport(ResultBase):
    annual_return: float
    cumulative_return: float
    annual_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    omega_ratio: float
    max_drawdown: float
    ulcer_index: float
    tail_ratio: float
    best_period: float
    worst_period: float
    positive_periods: float
    skewness: float
    excess_kurtosis: float
    treynor_ratio: Optional[float] = None
    jensens_alpha: Optional[float] = None
    beta: Optional[float] = None
    information_ratio: Optional[float] = None
    tracking_error: Optional[float] = None
    m_squared: Optional[float] = None


def performance_report(returns: ArrayLike, *, benchmark_returns: Optional[ArrayLike] = None,
                       risk_free: float = 0.0, periods: Union[int, str] = "daily") -> PerformanceReport:
    """Complete risk-adjusted performance report."""
    r = as_array(returns, "returns", min_length=20)
    wealth = np.cumprod(1 + r)
    mdd = float((wealth / np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:] - 1).min())
    report = PerformanceReport(
        annual_return=annualized_return(r, periods),
        cumulative_return=float(wealth[-1] - 1),
        annual_volatility=annualized_volatility(r, periods),
        sharpe_ratio=sharpe_ratio(r, risk_free, periods),
        sortino_ratio=sortino_ratio(r, risk_free, periods),
        calmar_ratio=calmar_ratio(r, periods),
        omega_ratio=omega_ratio(r),
        max_drawdown=mdd,
        ulcer_index=ulcer_index(r),
        tail_ratio=tail_ratio(r),
        best_period=float(r.max()),
        worst_period=float(r.min()),
        positive_periods=float((r > 0).mean()),
        skewness=float(sstats.skew(r)),
        excess_kurtosis=float(sstats.kurtosis(r)),
    )
    if benchmark_returns is not None:
        b = as_array(benchmark_returns, "benchmark_returns", min_length=20)
        ensure_same_length(r, b, names=["returns", "benchmark"])
        ja = jensens_alpha(r, b, risk_free, periods)
        report.treynor_ratio = treynor_ratio(r, b, risk_free, periods)
        report.jensens_alpha = ja["alpha"]
        report.beta = ja["beta"]
        report.information_ratio = information_ratio(r, b, periods)
        report.tracking_error = tracking_error(r, b, periods)
        report.m_squared = m_squared(r, b, risk_free, periods)
    return report


def calendar_returns(returns: pd.Series) -> pd.DataFrame:
    """Monthly return table (years x months) with an annual column."""
    require(isinstance(returns.index, pd.DatetimeIndex), "returns need a DatetimeIndex")
    monthly = (1 + returns).resample("ME").prod() - 1
    table = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    table.columns = [calendar.month_abbr[m] for m in table.columns]
    annual = (1 + returns).resample("YE").prod() - 1
    table["Year"] = annual.groupby(annual.index.year).first()
    return table


def time_weighted_return(values: ArrayLike, cash_flows: ArrayLike) -> float:
    """TWR from period-end values and external flows occurring at period start."""
    v = as_array(values, "values", min_length=2)
    cf = as_array(cash_flows, "cash_flows")
    require(len(cf) == len(v), "cash flows must align with values (first flow ignored)")
    growth = 1.0
    for t in range(1, len(v)):
        start = v[t - 1] + cf[t]
        require(start > 0, "start-of-period value must be positive")
        growth *= v[t] / start
    return growth - 1


def money_weighted_return(cash_flows: ArrayLike, dates: Sequence[Union[str, _dt.date]]) -> float:
    """Investor IRR (MWR) from dated flows: contributions negative, final value positive."""
    return xirr(cash_flows, dates)


def modified_dietz_return(begin_value: float, end_value: float, flows: Sequence[tuple[float, float]]) -> float:
    """Modified Dietz return. ``flows`` holds (amount, weight) with weight = fraction of period remaining."""
    net = sum(a for a, _ in flows)
    weighted = sum(a * w for a, w in flows)
    denom = begin_value + weighted
    require(abs(denom) > EPSILON, "average capital is zero")
    return (end_value - begin_value - net) / denom


# =============================================================================
# SECTION 41. PERFORMANCE ATTRIBUTION
# =============================================================================


@dataclass
class AttributionRow(ResultBase):
    segment: str
    portfolio_weight: float
    benchmark_weight: float
    portfolio_return: float
    benchmark_return: float
    allocation: float
    selection: float
    interaction: float
    total: float


@dataclass
class AttributionResult(ResultBase):
    method: str
    rows: list[AttributionRow]
    portfolio_return: float
    benchmark_return: float
    active_return: float
    total_allocation: float
    total_selection: float
    total_interaction: float


def brinson_attribution(
    portfolio_weights: Mapping[str, float],
    benchmark_weights: Mapping[str, float],
    portfolio_returns: Mapping[str, float],
    benchmark_returns: Mapping[str, float],
    *,
    method: str = "brinson_fachler",
) -> AttributionResult:
    """Single-period Brinson-Hood-Beebower or Brinson-Fachler attribution.

    Segment returns that are missing for the portfolio default to the
    benchmark segment return (no selection effect for unheld segments).
    """
    require(method in {"brinson_fachler", "bhb"}, "method must be brinson_fachler or bhb")
    segments = sorted(set(portfolio_weights) | set(benchmark_weights))
    wp = {s: float(portfolio_weights.get(s, 0.0)) for s in segments}
    wb = {s: float(benchmark_weights.get(s, 0.0)) for s in segments}
    rb = {s: float(benchmark_returns.get(s, 0.0)) for s in segments}
    rp = {s: float(portfolio_returns.get(s, rb[s])) for s in segments}
    total_p = sum(wp[s] * rp[s] for s in segments)
    total_b = sum(wb[s] * rb[s] for s in segments)
    rows = []
    for s in segments:
        if method == "bhb":
            alloc = (wp[s] - wb[s]) * rb[s]
        else:
            alloc = (wp[s] - wb[s]) * (rb[s] - total_b)
        select = wb[s] * (rp[s] - rb[s])
        inter = (wp[s] - wb[s]) * (rp[s] - rb[s])
        rows.append(AttributionRow(s, wp[s], wb[s], rp[s], rb[s], alloc, select, inter, alloc + select + inter))
    return AttributionResult(
        method=method,
        rows=rows,
        portfolio_return=total_p,
        benchmark_return=total_b,
        active_return=total_p - total_b,
        total_allocation=sum(r.allocation for r in rows),
        total_selection=sum(r.selection for r in rows),
        total_interaction=sum(r.interaction for r in rows),
    )


def carino_linking(period_results: Sequence[AttributionResult]) -> dict[str, float]:
    """Link multi-period arithmetic attribution geometrically (Carino 1999)."""
    require(len(period_results) >= 1, "at least one period is required")
    rp = np.array([r.portfolio_return for r in period_results])
    rb = np.array([r.benchmark_return for r in period_results])
    total_p = float(np.prod(1 + rp) - 1)
    total_b = float(np.prod(1 + rb) - 1)

    def k(a: float, b: float) -> float:
        return (math.log1p(a) - math.log1p(b)) / (a - b) if abs(a - b) > 1e-12 else 1 / (1 + a)

    k_total = k(total_p, total_b)
    effects = {"allocation": 0.0, "selection": 0.0, "interaction": 0.0}
    for res, p, b in zip(period_results, rp, rb):
        factor = k(float(p), float(b)) / k_total
        effects["allocation"] += res.total_allocation * factor
        effects["selection"] += res.total_selection * factor
        effects["interaction"] += res.total_interaction * factor
    effects["active_return"] = total_p - total_b
    effects["portfolio_return"] = total_p
    effects["benchmark_return"] = total_b
    return effects


def factor_attribution(
    returns: ArrayLike,
    factors: Union[pd.DataFrame, Mapping[str, ArrayLike]],
    periods: Union[int, str] = "daily",
) -> dict[str, Any]:
    """Decompose returns into factor contributions plus alpha (returns-based style)."""
    r = as_array(returns, "returns", min_length=10)
    frame = pd.DataFrame(factors)
    reg = ols(r, frame.to_numpy(dtype=float), names=list(frame.columns))
    n = periods_per_year(periods)
    contributions = {name: reg.coefficients[name] * float(frame[name].mean()) * n for name in frame.columns}
    alpha = reg.coefficients["const"] * n
    total = float(r.mean()) * n
    systematic_var = float(np.var(np.asarray(reg.fitted)))
    return {
        "exposures": {k: v for k, v in reg.coefficients.items() if k != "const"},
        "contributions": contributions,
        "alpha": alpha,
        "total_return": total,
        "unexplained": total - alpha - sum(contributions.values()),
        "r_squared": reg.r_squared,
        "systematic_risk_share": safe_divide(systematic_var, float(np.var(r))),
    }


def returns_based_style_analysis(returns: ArrayLike, style_indices: pd.DataFrame) -> dict[str, Any]:
    """Sharpe (1992) style analysis: constrained regression (weights >= 0, sum to 1)."""
    r = as_array(returns, "returns", min_length=10)
    x = as_matrix(style_indices, "style_indices", min_rows=10)
    require(x.shape[0] == len(r), "style indices must align with returns")
    k = x.shape[1]
    res = sopt.minimize(lambda w: float(np.var(r - x @ w)), np.full(k, 1 / k), method="SLSQP",
                        bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    resid = r - x @ res.x
    r2 = 1 - np.var(resid) / np.var(r)
    names = list(style_indices.columns) if isinstance(style_indices, pd.DataFrame) else [f"style_{i}" for i in range(k)]
    return {"style_weights": dict(zip(names, res.x.tolist())), "r_squared": float(r2),
            "selection_return": float(resid.mean())}


def contribution_to_return(weights: Mapping[str, float], returns: Mapping[str, float]) -> dict[str, Any]:
    """Each holding's contribution to portfolio return (w_i * r_i)."""
    contrib = {k: float(weights[k]) * float(returns.get(k, 0.0)) for k in weights}
    total = sum(contrib.values())
    ranked = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)
    return {"contributions": contrib, "total": total, "top_contributors": ranked[:5],
            "bottom_contributors": ranked[-5:][::-1]}


def currency_attribution(local_returns: Mapping[str, float], fx_returns: Mapping[str, float],
                         weights: Mapping[str, float]) -> dict[str, float]:
    """Split base-currency return into local market and currency effects."""
    market = sum(weights[k] * local_returns[k] for k in weights)
    currency = sum(weights[k] * fx_returns.get(k, 0.0) for k in weights)
    cross = sum(weights[k] * local_returns[k] * fx_returns.get(k, 0.0) for k in weights)
    return {"local_market_effect": market, "currency_effect": currency, "cross_effect": cross,
            "total_base_return": market + currency + cross}


# =============================================================================
# SECTION 42. BENCHMARK COMPARISON
# =============================================================================


def capture_ratios(returns: ArrayLike, benchmark_returns: ArrayLike) -> dict[str, float]:
    """Up-market and down-market capture ratios (geometric)."""
    r = as_array(returns, "returns", min_length=5)
    b = as_array(benchmark_returns, "benchmark_returns", min_length=5)
    ensure_same_length(r, b, names=["returns", "benchmark"])
    up, down = b > 0, b < 0

    def geo(x: np.ndarray) -> float:
        return float(np.prod(1 + x) ** (1 / len(x)) - 1) if len(x) else float("nan")

    up_cap = safe_divide(geo(r[up]), geo(b[up]))
    down_cap = safe_divide(geo(r[down]), geo(b[down]))
    return {"up_capture": up_cap, "down_capture": down_cap, "capture_ratio": safe_divide(up_cap, down_cap),
            "up_periods": int(up.sum()), "down_periods": int(down.sum())}


def batting_average(returns: ArrayLike, benchmark_returns: ArrayLike) -> float:
    """Share of periods the portfolio beat the benchmark."""
    r = as_array(returns, "returns")
    b = as_array(benchmark_returns, "benchmark_returns")
    ensure_same_length(r, b, names=["returns", "benchmark"])
    return float((r > b).mean())


def active_share(portfolio_weights: Mapping[str, float], benchmark_weights: Mapping[str, float]) -> float:
    """Cremers-Petajisto active share: 0.5 * sum |w_p - w_b|."""
    keys = set(portfolio_weights) | set(benchmark_weights)
    return 0.5 * float(sum(abs(portfolio_weights.get(k, 0.0) - benchmark_weights.get(k, 0.0)) for k in keys))


def classify_active_management(active_share_value: float, tracking_error_value: float) -> str:
    """Cremers-Petajisto classification of active management style."""
    if active_share_value >= 0.8:
        return "concentrated stock picker" if tracking_error_value >= 0.08 else "diversified stock picker"
    if active_share_value < 0.6:
        return "closet indexer" if tracking_error_value < 0.04 else "factor bets"
    return "moderately active"


def relative_performance_series(returns: ArrayLike, benchmark_returns: ArrayLike) -> dict[str, list[float]]:
    """Cumulative relative wealth and rolling 12-period active return."""
    r = as_array(returns, "returns")
    b = as_array(benchmark_returns, "benchmark_returns")
    ensure_same_length(r, b, names=["returns", "benchmark"])
    rel = np.cumprod(1 + r) / np.cumprod(1 + b)
    rolling = pd.Series(r - b).rolling(min(12, len(r))).sum().to_numpy()
    return {"relative_wealth": rel.tolist(), "rolling_active": rolling.tolist()}


def benchmark_comparison(returns: ArrayLike, benchmark_returns: ArrayLike, *, risk_free: float = 0.0,
                         periods: Union[int, str] = "daily", portfolio_weights: Optional[Mapping[str, float]] = None,
                         benchmark_weights: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Side-by-side comparison of a portfolio and its benchmark."""
    r = as_array(returns, "returns", min_length=20)
    b = as_array(benchmark_returns, "benchmark_returns", min_length=20)
    port = performance_report(r, benchmark_returns=b, risk_free=risk_free, periods=periods)
    bench = performance_report(b, risk_free=risk_free, periods=periods)
    out: dict[str, Any] = {
        "portfolio": port,
        "benchmark": bench,
        "excess_annual_return": port.annual_return - bench.annual_return,
        "capture": capture_ratios(r, b),
        "batting_average": batting_average(r, b),
        "correlation": float(np.corrcoef(r, b)[0, 1]),
    }
    if portfolio_weights is not None and benchmark_weights is not None:
        a_s = active_share(portfolio_weights, benchmark_weights)
        out["active_share"] = a_s
        out["management_style"] = classify_active_management(a_s, port.tracking_error or 0.0)
    return out


def peer_percentile(value: float, peer_values: ArrayLike, higher_is_better: bool = True) -> float:
    """Percentile rank (0-100, 100 = best) of a value within a peer group."""
    peers = as_array(peer_values, "peer_values")
    share = float((peers < value).mean() + 0.5 * (peers == value).mean())
    return 100 * (share if higher_is_better else 1 - share)


def custom_benchmark_returns(component_returns: pd.DataFrame, weights: Mapping[str, float],
                             *, rebalance: str = "monthly") -> pd.Series:
    """Blended benchmark returns rebalanced daily or at month ends."""
    w = pd.Series(weights, dtype=float)
    require(abs(w.sum() - 1) < 1e-6, "benchmark weights must sum to one")
    rets = component_returns[w.index]
    if rebalance == "daily":
        return rets @ w
    require(isinstance(rets.index, pd.DatetimeIndex), "monthly rebalancing needs a DatetimeIndex")
    out = []
    current = w.copy()
    last_month = None
    for date, row in rets.iterrows():
        if last_month is not None and date.month != last_month:
            current = w.copy()
        port = float(current @ row)
        out.append(port)
        current = current * (1 + row) / (1 + port)
        last_month = date.month
    return pd.Series(out, index=rets.index)
