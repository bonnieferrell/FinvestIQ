"""Monte Carlo, stochastic processes, regression, ARIMA, GARCH, smoothing, scenario and sensitivity analysis.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sstats

from .foundations import (
    EPSILON,
    TRADING_DAYS_PER_YEAR,
    ArrayLike,
    ConvergenceError,
    InsufficientDataError,
    ResultBase,
    ValidationError,
    as_array,
    as_matrix,
    clamp,
    ensure_in_range,
    ensure_int,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    ensure_weights,
    logger,
    nearest_psd,
    pct_change,
    periods_per_year,
    require,
    zscore,
)
from .statistics import (
    TestResult,
    _decide,
    autocorrelation,
    ljung_box_test,
    student_t_scaled_quantile,
)
from .valuation import (
    OptionType,
    black_scholes_price,
)

# =============================================================================
# SECTION 24. MONTE CARLO AND GEOMETRIC BROWNIAN MOTION
# =============================================================================


@dataclass
class SimulationSummary(ResultBase):
    paths: int
    steps: int
    horizon_years: float
    mean_terminal: float
    median_terminal: float
    std_terminal: float
    percentiles: dict[str, float]
    probability_of_loss: float
    expected_return: float
    var_95: float
    cvar_95: float


def simulate_gbm(
    s0: float,
    mu: float,
    sigma: float,
    horizon_years: float,
    steps: int = 252,
    paths: int = 10_000,
    *,
    seed: Optional[int] = None,
    antithetic: bool = False,
    max_paths: int = 1_000_000,
) -> np.ndarray:
    """Simulate geometric Brownian motion paths (shape: paths x steps+1).

    Uses the exact log-normal discretisation so there is no time-step bias.
    """
    ensure_positive(s0, "s0")
    ensure_positive(sigma, "sigma", allow_zero=True)
    ensure_positive(horizon_years, "horizon_years")
    ensure_int(steps, "steps", minimum=1)
    ensure_int(paths, "paths", minimum=1)
    require(paths <= max_paths, "too many paths requested", maximum=max_paths)
    rng = np.random.default_rng(seed)
    dt = horizon_years / steps
    if antithetic:
        half = (paths + 1) // 2
        z = rng.standard_normal((half, steps))
        z = np.vstack([z, -z])[:paths]
    else:
        z = rng.standard_normal((paths, steps))
    increments = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return s0 * np.exp(log_paths)


def summarize_simulation(paths: np.ndarray, horizon_years: float) -> SimulationSummary:
    """Summary statistics of simulated terminal values."""
    require(paths.ndim == 2 and paths.shape[1] >= 2, "paths must be a 2-D array with at least two columns")
    s0 = float(paths[0, 0])
    terminal = paths[:, -1]
    rets = terminal / s0 - 1
    q = np.quantile(terminal, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    var95 = float(-np.quantile(rets, 0.05))
    tail = rets[rets <= -var95]
    return SimulationSummary(
        paths=int(paths.shape[0]),
        steps=int(paths.shape[1] - 1),
        horizon_years=horizon_years,
        mean_terminal=float(terminal.mean()),
        median_terminal=float(q[3]),
        std_terminal=float(terminal.std(ddof=1)),
        percentiles={"p01": float(q[0]), "p05": float(q[1]), "p25": float(q[2]), "p50": float(q[3]),
                     "p75": float(q[4]), "p95": float(q[5]), "p99": float(q[6])},
        probability_of_loss=float((terminal < s0).mean()),
        expected_return=float(rets.mean()),
        var_95=var95,
        cvar_95=float(-tail.mean()) if len(tail) else var95,
    )


def simulate_correlated_gbm(
    s0: ArrayLike,
    mu: ArrayLike,
    cov: np.ndarray,
    horizon_years: float,
    steps: int = 252,
    paths: int = 5_000,
    *,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Correlated multi-asset GBM (shape: paths x steps+1 x assets) via Cholesky."""
    s = as_array(s0, "s0")
    m = as_array(mu, "mu")
    c = nearest_psd(as_matrix(cov, "cov", square=True))
    k = len(s)
    require(len(m) == k and c.shape[0] == k, "dimension mismatch between s0, mu and cov")
    chol = np.linalg.cholesky(c + 1e-14 * np.eye(k))
    rng = np.random.default_rng(seed)
    dt = horizon_years / steps
    z = rng.standard_normal((paths, steps, k)) @ chol.T
    drift = (m - 0.5 * np.diag(c)) * dt
    increments = drift + math.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((paths, 1, k)), np.cumsum(increments, axis=1)], axis=1)
    return s * np.exp(log_paths)


def monte_carlo_portfolio(
    weights: ArrayLike,
    expected_returns: ArrayLike,
    cov: np.ndarray,
    *,
    initial_value: float = 1_000_000.0,
    horizon_years: float = 1.0,
    steps: int = 252,
    paths: int = 5_000,
    rebalance: bool = True,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    """Simulate a multi-asset portfolio's value with or without rebalancing."""
    w = ensure_weights(weights)
    mu = as_array(expected_returns, "expected_returns")
    prices = simulate_correlated_gbm(np.ones(len(w)), mu, cov, horizon_years, steps, paths, seed=seed)
    if rebalance:
        asset_rets = prices[:, 1:, :] / prices[:, :-1, :] - 1
        port_rets = asset_rets @ w
        values = initial_value * np.concatenate([np.ones((paths, 1)), np.cumprod(1 + port_rets, axis=1)], axis=1)
    else:
        values = initial_value * (prices @ w)
    summary = summarize_simulation(values, horizon_years)
    running_max = np.maximum.accumulate(values, axis=1)
    drawdowns = (values / running_max - 1).min(axis=1)
    return {
        "summary": summary,
        "max_drawdown_median": float(np.median(drawdowns)),
        "max_drawdown_p05": float(np.quantile(drawdowns, 0.05)),
        "fan_chart": {
            f"p{p}": np.quantile(values, p / 100, axis=0).tolist() for p in (5, 25, 50, 75, 95)
        },
    }


def retirement_simulation(
    initial_balance: float,
    annual_contribution: float,
    annual_withdrawal: float,
    years_accumulation: int,
    years_decumulation: int,
    expected_return: float,
    volatility: float,
    *,
    inflation: float = 0.02,
    paths: int = 10_000,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    """Annual-step simulation of saving then spending; reports success probability."""
    rng = np.random.default_rng(seed)
    total = years_accumulation + years_decumulation
    log_mu = math.log1p(expected_return) - 0.5 * volatility**2
    r = np.exp(log_mu + volatility * rng.standard_normal((paths, total))) - 1
    balances = np.full(paths, float(initial_balance))
    depleted_year = np.full(paths, -1)
    path_median = []
    for year in range(total):
        balances = balances * (1 + r[:, year])
        if year < years_accumulation:
            balances += annual_contribution * (1 + inflation) ** year
        else:
            balances -= annual_withdrawal * (1 + inflation) ** year
            newly = (balances <= 0) & (depleted_year < 0)
            depleted_year[newly] = year
            balances = np.maximum(balances, 0.0)
        path_median.append(float(np.median(balances)))
    success = float((depleted_year < 0).mean())
    return {
        "success_probability": success,
        "median_terminal_balance": float(np.median(balances)),
        "p10_terminal_balance": float(np.quantile(balances, 0.10)),
        "p90_terminal_balance": float(np.quantile(balances, 0.90)),
        "median_path": path_median,
        "median_depletion_year": float(np.median(depleted_year[depleted_year >= 0])) if (depleted_year >= 0).any() else None,
    }


def control_variate_estimate(target: np.ndarray, control: np.ndarray, control_mean: float) -> dict[str, float]:
    """Variance-reduced mean estimate using a control variate with known mean."""
    t = np.asarray(target, dtype=float)
    c = np.asarray(control, dtype=float)
    require(t.shape == c.shape, "target and control must align")
    cov = np.cov(t, c, ddof=1)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
    adjusted = t - beta * (c - control_mean)
    return {
        "estimate": float(adjusted.mean()),
        "standard_error": float(adjusted.std(ddof=1) / math.sqrt(len(t))),
        "naive_standard_error": float(t.std(ddof=1) / math.sqrt(len(t))),
        "beta": float(beta),
        "variance_reduction": float(1 - adjusted.var(ddof=1) / t.var(ddof=1)) if t.var() > 0 else 0.0,
    }


def sobol_normals(paths: int, dims: int, seed: Optional[int] = None) -> np.ndarray:
    """Quasi-random standard normals from a scrambled Sobol sequence."""
    from scipy.stats import qmc

    sampler = qmc.Sobol(d=dims, scramble=True, seed=seed)
    m = int(math.ceil(math.log2(max(paths, 2))))
    u = sampler.random_base2(m)[:paths]
    u = np.clip(u, 1e-12, 1 - 1e-12)
    return sstats.norm.ppf(u)


def bootstrap_paths(returns: ArrayLike, horizon: int, paths: int = 5_000, *, block_size: int = 5,
                    seed: Optional[int] = None) -> np.ndarray:
    """Historical block-bootstrap return paths (paths x horizon)."""
    r = as_array(returns, "returns", min_length=block_size + 1)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(horizon / block_size))
    starts = rng.integers(0, len(r) - block_size + 1, (paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_size)).reshape(paths, -1)[:, :horizon]
    return r[idx]


# =============================================================================
# SECTION 25. ADVANCED STOCHASTIC PROCESSES
# =============================================================================


def simulate_merton_jump_diffusion(
    s0: float,
    mu: float,
    sigma: float,
    jump_intensity: float,
    jump_mean: float,
    jump_std: float,
    horizon_years: float,
    steps: int = 252,
    paths: int = 5_000,
    *,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Merton (1976) jump-diffusion paths.

    Jumps arrive as a Poisson process with intensity ``jump_intensity`` per
    year; log jump sizes are N(jump_mean, jump_std^2).  The drift is
    compensated so that ``mu`` remains the expected return.
    """
    ensure_positive(s0, "s0")
    ensure_positive(jump_intensity, "jump_intensity", allow_zero=True)
    rng = np.random.default_rng(seed)
    dt = horizon_years / steps
    kappa = math.exp(jump_mean + 0.5 * jump_std**2) - 1
    drift = (mu - 0.5 * sigma**2 - jump_intensity * kappa) * dt
    z = rng.standard_normal((paths, steps))
    n_jumps = rng.poisson(jump_intensity * dt, (paths, steps))
    jump_sizes = n_jumps * jump_mean + np.sqrt(n_jumps) * jump_std * rng.standard_normal((paths, steps))
    increments = drift + sigma * math.sqrt(dt) * z + jump_sizes
    return s0 * np.exp(np.concatenate([np.zeros((paths, 1)), np.cumsum(increments, axis=1)], axis=1))


def merton_jump_call_price(
    spot: float, strike: float, t: float, rate: float, sigma: float,
    jump_intensity: float, jump_mean: float, jump_std: float, terms: int = 60,
) -> float:
    """Closed-form Merton jump-diffusion call as a Poisson mixture of BS prices."""
    kappa = math.exp(jump_mean + 0.5 * jump_std**2) - 1
    lam_prime = jump_intensity * (1 + kappa)
    price = 0.0
    for n in range(terms):
        sigma_n = math.sqrt(sigma**2 + n * jump_std**2 / t)
        r_n = rate - jump_intensity * kappa + n * math.log(1 + kappa) / t
        weight = math.exp(-lam_prime * t) * (lam_prime * t) ** n / math.factorial(n)
        price += weight * black_scholes_price(spot, strike, t, r_n, sigma_n, OptionType.CALL)
    return price


def simulate_heston(
    s0: float,
    v0: float,
    mu: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    horizon_years: float,
    steps: int = 252,
    paths: int = 5_000,
    *,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Heston stochastic volatility with full-truncation Euler.

    Returns ``(prices, variances)`` each of shape paths x steps+1.
    """
    ensure_in_range(rho, -1.0, 1.0, "rho")
    ensure_positive(v0, "v0", allow_zero=True)
    rng = np.random.default_rng(seed)
    dt = horizon_years / steps
    s = np.full((paths, steps + 1), float(s0))
    v = np.full((paths, steps + 1), float(v0))
    for t in range(steps):
        z1 = rng.standard_normal(paths)
        z2 = rho * z1 + math.sqrt(1 - rho**2) * rng.standard_normal(paths)
        v_pos = np.maximum(v[:, t], 0.0)
        v[:, t + 1] = v[:, t] + kappa * (theta - v_pos) * dt + xi * np.sqrt(v_pos * dt) * z2
        s[:, t + 1] = s[:, t] * np.exp((mu - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z1)
    return s, np.maximum(v, 0.0)


def feller_condition(kappa: float, theta: float, xi: float) -> bool:
    """True when 2 kappa theta > xi^2 (variance stays strictly positive)."""
    return 2 * kappa * theta > xi**2


def simulate_ornstein_uhlenbeck(
    x0: float,
    theta: float,
    mu: float,
    sigma: float,
    horizon_years: float,
    steps: int = 252,
    paths: int = 1_000,
    *,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Exact simulation of dX = theta (mu - X) dt + sigma dW."""
    ensure_positive(theta, "theta")
    rng = np.random.default_rng(seed)
    dt = horizon_years / steps
    decay = math.exp(-theta * dt)
    sd = sigma * math.sqrt((1 - decay**2) / (2 * theta))
    x = np.empty((paths, steps + 1))
    x[:, 0] = x0
    for t in range(steps):
        x[:, t + 1] = mu + (x[:, t] - mu) * decay + sd * rng.standard_normal(paths)
    return x


def fit_ornstein_uhlenbeck(series: ArrayLike, dt: float = 1.0 / TRADING_DAYS_PER_YEAR) -> dict[str, float]:
    """Estimate OU parameters by AR(1) regression; also returns the half-life."""
    x = as_array(series, "series", min_length=10)
    y, xl = x[1:], x[:-1]
    b, a, *_ = sstats.linregress(xl, y)
    require(0 < b < 1, "series is not mean reverting (AR coefficient not in (0, 1))", ar=float(b))
    resid = y - (a + b * xl)
    theta = -math.log(b) / dt
    mu = a / (1 - b)
    sigma = float(resid.std(ddof=2)) * math.sqrt(2 * theta / (1 - b**2))
    half_life = math.log(2) / theta
    return {"theta": theta, "mu": mu, "sigma": sigma, "half_life_years": half_life,
            "half_life_periods": half_life / dt, "ar_coefficient": float(b)}


def simulate_cir(
    r0: float, kappa: float, theta: float, sigma: float, horizon_years: float,
    steps: int = 252, paths: int = 1_000, *, seed: Optional[int] = None,
) -> np.ndarray:
    """Cox-Ingersoll-Ross short rate with full truncation."""
    rng = np.random.default_rng(seed)
    dt = horizon_years / steps
    r = np.empty((paths, steps + 1))
    r[:, 0] = r0
    for t in range(steps):
        rp = np.maximum(r[:, t], 0)
        r[:, t + 1] = r[:, t] + kappa * (theta - rp) * dt + sigma * np.sqrt(rp * dt) * rng.standard_normal(paths)
    return np.maximum(r, 0)


def vasicek_zero_coupon_price(r0: float, kappa: float, theta: float, sigma: float, t: float) -> float:
    """Closed-form Vasicek zero-coupon bond price."""
    ensure_positive(kappa, "kappa")
    b = (1 - math.exp(-kappa * t)) / kappa
    a = math.exp((theta - sigma**2 / (2 * kappa**2)) * (b - t) - sigma**2 * b**2 / (4 * kappa))
    return a * math.exp(-b * r0)


def simulate_regime_switching(
    s0: float,
    mus: Sequence[float],
    sigmas: Sequence[float],
    transition: np.ndarray,
    horizon_years: float,
    steps: int = 252,
    paths: int = 2_000,
    *,
    initial_state: int = 0,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Markov regime-switching GBM; returns prices and the regime path."""
    p = as_matrix(transition, "transition", square=True)
    k = p.shape[0]
    require(len(mus) == k and len(sigmas) == k, "one mu and sigma per regime is required")
    require(np.allclose(p.sum(axis=1), 1.0), "transition rows must sum to 1")
    rng = np.random.default_rng(seed)
    dt = horizon_years / steps
    states = np.empty((paths, steps + 1), dtype=int)
    states[:, 0] = initial_state
    cum = np.cumsum(p, axis=1)
    mu_a, sig_a = np.asarray(mus), np.asarray(sigmas)
    log_s = np.zeros((paths, steps + 1))
    for t in range(steps):
        st = states[:, t]
        z = rng.standard_normal(paths)
        log_s[:, t + 1] = log_s[:, t] + (mu_a[st] - 0.5 * sig_a[st] ** 2) * dt + sig_a[st] * math.sqrt(dt) * z
        u = rng.random(paths)
        states[:, t + 1] = (u[:, None] > cum[st]).sum(axis=1)
    return s0 * np.exp(log_s), states


def brownian_bridge(start: float, end: float, steps: int, sigma: float = 1.0, *, seed: Optional[int] = None) -> np.ndarray:
    """Brownian bridge between two fixed values over unit time."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, steps + 1)
    w = np.concatenate([[0.0], np.cumsum(rng.standard_normal(steps) * math.sqrt(1 / steps))])
    return start + (end - start) * t + sigma * (w - t * w[-1])


# =============================================================================
# SECTION 26. REGRESSION ANALYSIS
# =============================================================================


@dataclass
class RegressionResult(ResultBase):
    coefficients: dict[str, float]
    std_errors: dict[str, float]
    t_stats: dict[str, float]
    p_values: dict[str, float]
    r_squared: float
    adj_r_squared: float
    f_statistic: float
    f_p_value: float
    residual_std: float
    observations: int
    durbin_watson: float
    aic: float
    bic: float
    covariance_type: str
    residuals: list[float] = field(default_factory=list)
    fitted: list[float] = field(default_factory=list)

    def predict(self, x: Mapping[str, float]) -> float:
        total = self.coefficients.get("const", 0.0)
        for name, coef in self.coefficients.items():
            if name != "const":
                total += coef * float(x.get(name, 0.0))
        return total


def ols(
    y: ArrayLike,
    X: Any,
    *,
    names: Optional[Sequence[str]] = None,
    add_constant: bool = True,
    cov_type: str = "nonrobust",
    hac_lags: Optional[int] = None,
    keep_residuals: bool = True,
) -> RegressionResult:
    """Ordinary least squares with classical, White (HC1) or Newey-West (HAC) errors."""
    yv = as_array(y, "y", min_length=3)
    xm = as_matrix(X, "X", min_rows=3)
    require(xm.shape[0] == len(yv), "X and y must have the same number of rows")
    labels = list(names) if names else [f"x{i + 1}" for i in range(xm.shape[1])]
    require(len(labels) == xm.shape[1], "names must match the number of regressors")
    if add_constant:
        xm = np.column_stack([np.ones(len(yv)), xm])
        labels = ["const"] + labels
    n, k = xm.shape
    require(n > k, "more observations than regressors are required")
    xtx_inv = np.linalg.pinv(xm.T @ xm)
    beta = xtx_inv @ xm.T @ yv
    fitted = xm @ beta
    resid = yv - fitted
    sse = float(resid @ resid)
    dof = n - k
    sigma2 = sse / dof
    if cov_type == "nonrobust":
        cov = sigma2 * xtx_inv
    elif cov_type == "HC1":
        meat = (xm * resid[:, None] ** 2).T @ xm
        cov = n / dof * xtx_inv @ meat @ xtx_inv
    elif cov_type == "HAC":
        lags = hac_lags if hac_lags is not None else int(math.floor(4 * (n / 100) ** (2 / 9)))
        u = xm * resid[:, None]
        s = u.T @ u
        for lag in range(1, lags + 1):
            w = 1 - lag / (lags + 1)
            gamma = u[lag:].T @ u[:-lag]
            s += w * (gamma + gamma.T)
        cov = xtx_inv @ s @ xtx_inv
    else:
        raise ValidationError(f"unknown covariance type '{cov_type}'")
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = 2 * sstats.t.sf(np.abs(t), dof)
    ss_tot = float(((yv - yv.mean()) ** 2).sum()) if add_constant else float(yv @ yv)
    r2 = 1 - sse / ss_tot if ss_tot > 0 else float("nan")
    adj = 1 - (1 - r2) * (n - 1) / dof if add_constant else 1 - (1 - r2) * n / dof
    df_model = k - (1 if add_constant else 0)
    if df_model > 0 and r2 < 1:
        f = (r2 / df_model) / ((1 - r2) / dof)
        f_p = float(sstats.f.sf(f, df_model, dof))
    else:
        f, f_p = float("nan"), float("nan")
    dw = float(np.sum(np.diff(resid) ** 2) / sse) if sse > 0 else float("nan")
    ll = -n / 2 * (math.log(2 * math.pi) + math.log(sse / n) + 1)
    return RegressionResult(
        coefficients=dict(zip(labels, beta.tolist())),
        std_errors=dict(zip(labels, se.tolist())),
        t_stats=dict(zip(labels, t.tolist())),
        p_values=dict(zip(labels, p.tolist())),
        r_squared=float(r2),
        adj_r_squared=float(adj),
        f_statistic=float(f),
        f_p_value=f_p,
        residual_std=math.sqrt(sigma2),
        observations=n,
        durbin_watson=dw,
        aic=float(2 * k - 2 * ll),
        bic=float(k * math.log(n) - 2 * ll),
        covariance_type=cov_type,
        residuals=resid.tolist() if keep_residuals else [],
        fitted=fitted.tolist() if keep_residuals else [],
    )


def capm_regression(asset_excess: ArrayLike, market_excess: ArrayLike, *, cov_type: str = "HC1") -> RegressionResult:
    """Single-index (CAPM) regression of excess returns."""
    return ols(asset_excess, np.asarray(market_excess, dtype=float).reshape(-1, 1), names=["market"],
               cov_type=cov_type)


def factor_regression(
    asset_excess: ArrayLike,
    factors: Union[pd.DataFrame, Mapping[str, ArrayLike]],
    *,
    cov_type: str = "HAC",
) -> RegressionResult:
    """Multi-factor regression (e.g. Fama-French) with HAC errors by default."""
    frame = pd.DataFrame(factors)
    return ols(asset_excess, frame.to_numpy(dtype=float), names=list(frame.columns), cov_type=cov_type)


def rolling_beta(asset: ArrayLike, market: ArrayLike, window: int = 60) -> np.ndarray:
    """Rolling OLS beta of an asset on the market."""
    a = pd.Series(as_array(asset, "asset", min_length=window))
    m = pd.Series(as_array(market, "market", min_length=window))
    require(len(a) == len(m), "series must have equal length")
    cov = a.rolling(window).cov(m)
    var = m.rolling(window).var()
    return (cov / var).to_numpy()


def ridge_regression(y: ArrayLike, X: Any, alpha: float = 1.0, *, names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Ridge regression on standardised regressors (intercept unpenalised)."""
    yv = as_array(y, "y", min_length=3)
    xm = as_matrix(X, "X", min_rows=3)
    mu, sd = xm.mean(axis=0), xm.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    z = (xm - mu) / sd
    k = z.shape[1]
    beta_z = np.linalg.solve(z.T @ z + alpha * np.eye(k), z.T @ (yv - yv.mean()))
    beta = beta_z / sd
    intercept = yv.mean() - mu @ beta
    labels = list(names) if names else [f"x{i + 1}" for i in range(k)]
    fitted = intercept + xm @ beta
    r2 = 1 - np.sum((yv - fitted) ** 2) / np.sum((yv - yv.mean()) ** 2)
    return {"intercept": float(intercept), "coefficients": dict(zip(labels, beta.tolist())), "r_squared": float(r2)}


def lasso_regression(y: ArrayLike, X: Any, alpha: float = 0.01, *, names: Optional[Sequence[str]] = None,
                     max_iter: int = 5_000, tol: float = 1e-8) -> dict[str, Any]:
    """Lasso by cyclic coordinate descent on standardised regressors."""
    yv = as_array(y, "y", min_length=3)
    xm = as_matrix(X, "X", min_rows=3)
    n, k = xm.shape
    mu, sd = xm.mean(axis=0), xm.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    z = (xm - mu) / sd
    yc = yv - yv.mean()
    b = np.zeros(k)
    for _ in range(max_iter):
        b_old = b.copy()
        for j in range(k):
            r = yc - z @ b + z[:, j] * b[j]
            rho = z[:, j] @ r / n
            b[j] = np.sign(rho) * max(abs(rho) - alpha, 0.0)
        if np.max(np.abs(b - b_old)) < tol:
            break
    beta = b / sd
    labels = list(names) if names else [f"x{i + 1}" for i in range(k)]
    return {"intercept": float(yv.mean() - mu @ beta), "coefficients": dict(zip(labels, beta.tolist())),
            "selected": [lab for lab, coef in zip(labels, beta) if abs(coef) > 1e-12]}


def variance_inflation_factors(X: Any, names: Optional[Sequence[str]] = None) -> dict[str, float]:
    """VIF for each regressor to diagnose multicollinearity."""
    xm = as_matrix(X, "X", min_rows=4)
    k = xm.shape[1]
    require(k >= 2, "VIF requires at least two regressors")
    labels = list(names) if names else [f"x{i + 1}" for i in range(k)]
    out = {}
    for j in range(k):
        others = np.delete(xm, j, axis=1)
        r2 = ols(xm[:, j], others, keep_residuals=False).r_squared
        out[labels[j]] = float("inf") if r2 >= 1 else 1.0 / (1.0 - r2)
    return out


def breusch_pagan_test(result: RegressionResult, X: Any, alpha: float = 0.05) -> TestResult:
    """Breusch-Pagan test for heteroskedastic residuals."""
    resid = np.asarray(result.residuals)
    require(resid.size > 0, "regression must keep residuals")
    xm = as_matrix(X, "X")
    aux = ols(resid**2, xm, keep_residuals=False)
    lm = len(resid) * aux.r_squared
    p = sstats.chi2.sf(lm, xm.shape[1])
    return _decide("Breusch-Pagan", lm, p, alpha, "homoskedastic residuals",
                   "residuals are heteroskedastic; use robust errors", "no evidence of heteroskedasticity")


def polynomial_trend(values: ArrayLike, degree: int = 1) -> dict[str, Any]:
    """Fit a polynomial time trend and report the next-period projection."""
    y = as_array(values, "values", min_length=degree + 2)
    t = np.arange(len(y), dtype=float)
    coefs = np.polyfit(t, y, degree)
    fitted = np.polyval(coefs, t)
    r2 = 1 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"coefficients": coefs.tolist(), "r_squared": float(r2),
            "next_value": float(np.polyval(coefs, len(y)))}


def logistic_regression(y: ArrayLike, X: Any, *, names: Optional[Sequence[str]] = None,
                        max_iter: int = 100) -> dict[str, Any]:
    """Binary logistic regression by Newton-Raphson (IRLS)."""
    yv = as_array(y, "y", min_length=5)
    require(set(np.unique(yv)).issubset({0.0, 1.0}), "y must be binary 0/1")
    xm = np.column_stack([np.ones(len(yv)), as_matrix(X, "X", min_rows=5)])
    beta = np.zeros(xm.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-xm @ beta))
        w = p * (1 - p)
        hess = (xm * w[:, None]).T @ xm + 1e-9 * np.eye(xm.shape[1])
        step = np.linalg.solve(hess, xm.T @ (yv - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-xm @ beta))
    cov = np.linalg.pinv((xm * (p * (1 - p))[:, None]).T @ xm)
    se = np.sqrt(np.diag(cov))
    labels = ["const"] + (list(names) if names else [f"x{i + 1}" for i in range(xm.shape[1] - 1)])
    ll = float(np.sum(yv * np.log(p + 1e-15) + (1 - yv) * np.log(1 - p + 1e-15)))
    ll0 = float(len(yv) * (yv.mean() * math.log(yv.mean() + 1e-15) + (1 - yv.mean()) * math.log(1 - yv.mean() + 1e-15)))
    return {"coefficients": dict(zip(labels, beta.tolist())), "std_errors": dict(zip(labels, se.tolist())),
            "pseudo_r_squared": 1 - ll / ll0 if ll0 else float("nan"),
            "accuracy": float(((p > 0.5) == yv).mean())}


# =============================================================================
# SECTION 27. ARIMA MODELLING
# =============================================================================


def difference(values: ArrayLike, d: int = 1) -> np.ndarray:
    """Apply ``d`` rounds of first differencing."""
    x = as_array(values, "values", min_length=d + 1)
    for _ in range(d):
        x = np.diff(x)
    return x


def undifference(forecast_diffs: ArrayLike, history: ArrayLike, d: int = 1) -> np.ndarray:
    """Invert differencing for forecasts given the original history."""
    f = as_array(forecast_diffs, "forecast")
    h = as_array(history, "history", min_length=d)
    levels = [h]
    for _ in range(d - 1):
        levels.append(np.diff(levels[-1]))
    out = f
    for level in reversed(levels):
        out = level[-1] + np.cumsum(out)
    return out


def fit_ar_yule_walker(values: ArrayLike, p: int) -> dict[str, Any]:
    """Fit an AR(p) model with the Yule-Walker equations."""
    x = as_array(values, "values", min_length=p + 5)
    mean = float(x.mean())
    rho = autocorrelation(x, p)
    r = sla.toeplitz(rho[:p])
    phi = np.linalg.solve(r, rho[1 : p + 1])
    sigma2 = float(np.var(x) * (1 - phi @ rho[1 : p + 1]))
    roots = np.roots(np.concatenate([[1.0], -phi])[::-1]) if p > 0 else np.array([])
    return {"phi": phi.tolist(), "mean": mean, "sigma2": sigma2,
            "stationary": bool(np.all(np.abs(roots) > 1.0)) if p > 0 else True}


def fit_ar_ols(values: ArrayLike, p: int) -> dict[str, Any]:
    """Fit AR(p) with an intercept by conditional least squares."""
    x = as_array(values, "values", min_length=p + 5)
    y = x[p:]
    lags = np.column_stack([x[p - k : len(x) - k] for k in range(1, p + 1)])
    res = ols(y, lags, names=[f"ar{k}" for k in range(1, p + 1)], keep_residuals=True)
    phi = np.array([res.coefficients[f"ar{k}"] for k in range(1, p + 1)])
    c = res.coefficients["const"]
    mean = c / (1 - phi.sum()) if abs(1 - phi.sum()) > EPSILON else float("nan")
    return {"const": c, "phi": phi.tolist(), "mean": mean, "sigma2": res.residual_std**2,
            "aic": res.aic, "bic": res.bic, "residuals": res.residuals}


def ar_forecast(history: ArrayLike, const: float, phi: Sequence[float], steps: int) -> np.ndarray:
    """Recursive multi-step AR forecast."""
    x = list(as_array(history, "history", min_length=len(phi)))
    out = []
    for _ in range(steps):
        value = const + sum(phi[k] * x[-1 - k] for k in range(len(phi)))
        out.append(value)
        x.append(value)
    return np.array(out)


@dataclass
class ArimaResult(ResultBase):
    order: tuple[int, int, int]
    params: dict[str, float]
    aic: float
    bic: float
    sigma2: float
    forecast: list[float]
    lower_95: list[float]
    upper_95: list[float]
    residual_ljung_box_p: float
    engine: str


def _arma_css_residuals(x: np.ndarray, const: float, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    p, q = len(phi), len(theta)
    e = np.zeros(len(x))
    for t in range(len(x)):
        ar = sum(phi[i] * x[t - 1 - i] for i in range(p) if t - 1 - i >= 0)
        ma = sum(theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= 0)
        e[t] = x[t] - const - ar - ma
    return e


def fit_arima_css(values: ArrayLike, order: tuple[int, int, int] = (1, 0, 0), *, steps: int = 10) -> ArimaResult:
    """ARIMA(p, d, q) by conditional sum of squares (pure NumPy / SciPy).

    Provides a dependency-light estimator; :func:`fit_arima` prefers the
    exact-likelihood statsmodels implementation when it is installed.
    """
    p, d, q = order
    x_full = as_array(values, "values", min_length=p + q + d + 10)
    x = difference(x_full, d) if d else x_full

    def css(params: np.ndarray) -> float:
        const, phi, theta = params[0], params[1 : 1 + p], params[1 + p :]
        e = _arma_css_residuals(x, const, phi, theta)
        return float(np.sum(e[max(p, q):] ** 2))

    x0 = np.concatenate([[x.mean()], np.full(p, 0.1), np.full(q, 0.1)])
    res = sopt.minimize(css, x0, method="L-BFGS-B")
    const, phi, theta = res.x[0], res.x[1 : 1 + p], res.x[1 + p :]
    resid = _arma_css_residuals(x, const, phi, theta)[max(p, q):]
    m = len(resid)
    sigma2 = float(resid @ resid / m)
    k = 1 + p + q
    ll = -m / 2 * (math.log(2 * math.pi * sigma2) + 1)
    # Forecast ARMA recursively, MA terms use in-sample residuals then zero.
    hist = list(x)
    errs = list(_arma_css_residuals(x, const, phi, theta))
    fc = []
    for _ in range(steps):
        val = const + sum(phi[i] * hist[-1 - i] for i in range(p)) + sum(theta[j] * errs[-1 - j] for j in range(q))
        fc.append(val)
        hist.append(val)
        errs.append(0.0)
    # Psi weights for the forecast error variance.
    psi = [1.0]
    for h in range(1, steps):
        val = (theta[h - 1] if h - 1 < q else 0.0) + sum(phi[i] * psi[h - 1 - i] for i in range(p) if h - 1 - i >= 0)
        psi.append(val)
    var_path = np.cumsum(np.array(psi) ** 2) * sigma2
    fc_arr = np.array(fc)
    if d:
        fc_arr = undifference(fc_arr, x_full, d)
        var_path = np.cumsum(var_path) if d == 1 else var_path * np.arange(1, steps + 1) ** 2
    se = np.sqrt(var_path)
    try:
        lb_p = ljung_box_test(resid, lags=min(10, m // 5), fitted_params=p + q).p_value
    except (ValidationError, InsufficientDataError):
        lb_p = float("nan")
    params = {"const": float(const)}
    params.update({f"ar{i + 1}": float(v) for i, v in enumerate(phi)})
    params.update({f"ma{j + 1}": float(v) for j, v in enumerate(theta)})
    return ArimaResult(order=order, params=params, aic=2 * k - 2 * ll, bic=k * math.log(m) - 2 * ll,
                       sigma2=sigma2, forecast=fc_arr.tolist(), lower_95=(fc_arr - 1.96 * se).tolist(),
                       upper_95=(fc_arr + 1.96 * se).tolist(), residual_ljung_box_p=float(lb_p), engine="css")


def fit_arima(values: ArrayLike, order: tuple[int, int, int] = (1, 0, 0), *, steps: int = 10,
              trend: Optional[str] = None) -> ArimaResult:
    """Fit an ARIMA model, preferring statsmodels' exact maximum likelihood."""
    x = as_array(values, "values", min_length=sum(order) + 10)
    try:
        from statsmodels.tsa.arima.model import ARIMA  # type: ignore
    except ImportError:  # pragma: no cover - optional dependency
        return fit_arima_css(x, order, steps=steps)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(x, order=order, trend=trend or ("c" if order[1] == 0 else "n"))
        fitted = model.fit()
        fc = fitted.get_forecast(steps)
        ci = fc.conf_int(alpha=0.05)
    resid = np.asarray(fitted.resid)[max(order[0], order[2]) + order[1]:]
    try:
        lb_p = ljung_box_test(resid, lags=min(10, len(resid) // 5), fitted_params=order[0] + order[2]).p_value
    except (ValidationError, InsufficientDataError):
        lb_p = float("nan")
    names = list(fitted.model.param_names)
    return ArimaResult(
        order=order,
        params={n: float(v) for n, v in zip(names, np.asarray(fitted.params))},
        aic=float(fitted.aic),
        bic=float(fitted.bic),
        sigma2=float(np.asarray(fitted.params)[-1]),
        forecast=np.asarray(fc.predicted_mean).tolist(),
        lower_95=np.asarray(ci)[:, 0].tolist(),
        upper_95=np.asarray(ci)[:, 1].tolist(),
        residual_ljung_box_p=float(lb_p),
        engine="statsmodels",
    )


def auto_arima(values: ArrayLike, max_p: int = 3, max_d: int = 2, max_q: int = 3, *, steps: int = 10,
               criterion: str = "aic") -> dict[str, Any]:
    """Grid search ARIMA orders; d is chosen by the ADF test first."""
    x = as_array(values, "values", min_length=30)
    d = 0
    series = x
    while d < max_d and not adf_test(series).reject_null:
        series = np.diff(series)
        d += 1
    candidates = []
    for p, q in itertools.product(range(max_p + 1), range(max_q + 1)):
        try:
            res = fit_arima(x, (p, d, q), steps=steps)
            candidates.append(res)
        except Exception as exc:  # noqa: BLE001 - some orders legitimately fail
            logger.debug("ARIMA(%s,%s,%s) failed: %s", p, d, q, exc)
    require(bool(candidates), "no ARIMA model could be fitted")
    candidates.sort(key=lambda r: getattr(r, criterion))
    return {"best": candidates[0],
            "ranking": [{"order": c.order, criterion: getattr(c, criterion)} for c in candidates[:10]]}


def forecast_accuracy(actual: ArrayLike, predicted: ArrayLike, *, naive: Optional[ArrayLike] = None) -> dict[str, float]:
    """MAE, RMSE, MAPE, sMAPE, directional accuracy and (optionally) MASE."""
    a = as_array(actual, "actual")
    f = as_array(predicted, "predicted")
    ensure_same_length(a, f, names=["actual", "predicted"])
    err = a - f
    nonzero = a != 0
    out = {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err**2))),
        "mape": float(np.mean(np.abs(err[nonzero] / a[nonzero]))) if nonzero.any() else float("nan"),
        "smape": float(np.mean(2 * np.abs(err) / (np.abs(a) + np.abs(f) + EPSILON))),
        "bias": float(np.mean(f - a)),
    }
    if len(a) > 1:
        out["directional_accuracy"] = float(np.mean(np.sign(np.diff(a)) == np.sign(np.diff(f))))
    if naive is not None:
        nv = as_array(naive, "naive")
        scale = np.mean(np.abs(np.diff(nv)))
        out["mase"] = float(out["mae"] / scale) if scale > 0 else float("nan")
    return out


def rolling_origin_evaluation(values: ArrayLike, order: tuple[int, int, int], *, initial: int, horizon: int = 1,
                              step: int = 1) -> dict[str, Any]:
    """Time-series cross-validation of an ARIMA order using expanding windows."""
    x = as_array(values, "values", min_length=initial + horizon)
    preds, actuals = [], []
    for start in range(initial, len(x) - horizon + 1, step):
        res = fit_arima(x[:start], order, steps=horizon)
        preds.append(res.forecast[-1])
        actuals.append(x[start + horizon - 1])
    return {"order": order, "folds": len(preds), **forecast_accuracy(actuals, preds)}


# =============================================================================
# SECTION 28. GARCH MODELLING
# =============================================================================


@dataclass
class GarchResult(ResultBase):
    model: str
    mu: float
    omega: float
    alpha: float
    beta: float
    gamma: float
    persistence: float
    long_run_volatility: float
    half_life: float
    log_likelihood: float
    aic: float
    bic: float
    conditional_volatility: list[float]
    forecast_volatility: list[float]
    distribution: str
    nu: Optional[float] = None


def _garch_variance(eps: np.ndarray, omega: float, alpha: float, beta: float, gamma: float,
                    model: str, init_var: float) -> np.ndarray:
    n = len(eps)
    sig2 = np.empty(n)
    sig2[0] = init_var
    if model == "egarch":
        log_s = math.log(init_var)
        e_abs = math.sqrt(2 / math.pi)
        for t in range(1, n):
            z = eps[t - 1] / math.sqrt(sig2[t - 1])
            log_s = omega + beta * log_s + alpha * (abs(z) - e_abs) + gamma * z
            log_s = clamp(log_s, -50.0, 50.0)
            sig2[t] = math.exp(log_s)
        return sig2
    for t in range(1, n):
        leverage = gamma * eps[t - 1] ** 2 if (model == "gjr" and eps[t - 1] < 0) else 0.0
        sig2[t] = omega + alpha * eps[t - 1] ** 2 + leverage + beta * sig2[t - 1]
    return sig2


def fit_garch(
    returns: ArrayLike,
    *,
    model: str = "garch",
    distribution: str = "normal",
    forecast_horizon: int = 10,
    periods: Union[int, str] = "daily",
) -> GarchResult:
    """Maximum likelihood GARCH(1,1), GJR-GARCH(1,1) or EGARCH(1,1).

    Returns are rescaled internally by 100 for numerical stability; reported
    parameters and volatilities are in the original units.  Volatility
    outputs are annualised with ``periods``.
    """
    require(model in {"garch", "gjr", "egarch"}, "model must be garch, gjr or egarch")
    require(distribution in {"normal", "t"}, "distribution must be normal or t")
    r = as_array(returns, "returns", min_length=50) * 100.0
    var0 = float(r.var())
    use_t = distribution == "t"

    def unpack(params: np.ndarray) -> tuple[float, float, float, float, float, float]:
        mu, omega, alpha, beta = params[:4]
        gamma = params[4] if model in {"gjr", "egarch"} else 0.0
        nu = params[-1] if use_t else float("inf")
        return mu, omega, alpha, beta, gamma, nu

    def neg_ll(params: np.ndarray) -> float:
        mu, omega, alpha, beta, gamma, nu = unpack(params)
        eps = r - mu
        if model != "egarch":
            if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta + 0.5 * gamma >= 0.9999:
                return 1e10
            if model == "gjr" and alpha + gamma < 0:
                return 1e10
        elif abs(beta) >= 0.9999:
            return 1e10
        if use_t and nu <= 2.05:
            return 1e10
        sig2 = _garch_variance(eps, omega, alpha, beta, gamma, model, var0)
        if not np.all(np.isfinite(sig2)) or np.any(sig2 <= 0):
            return 1e10
        if use_t:
            scale = (nu - 2) / nu
            z2 = eps**2 / (sig2 * scale)
            ll = (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * nu)
                  - 0.5 * np.log(sig2 * scale) - (nu + 1) / 2 * np.log1p(z2 / nu))
            return float(-np.sum(ll))
        return float(0.5 * np.sum(np.log(2 * math.pi * sig2) + eps**2 / sig2))

    if model == "egarch":
        x0 = [r.mean(), 0.05 * math.log(var0) * (1 - 0.95), 0.1, 0.95, -0.05]
        bounds = [(None, None), (-5, 5), (-1, 2), (-0.9999, 0.9999), (-1, 1)]
    else:
        x0 = [r.mean(), var0 * 0.05, 0.08, 0.88]
        bounds = [(None, None), (1e-8, None), (0.0, 1.0), (0.0, 1.0)]
        if model == "gjr":
            x0.append(0.05)
            bounds.append((-1.0, 1.0))
    if use_t:
        x0.append(8.0)
        bounds.append((2.1, 200.0))
    res = sopt.minimize(neg_ll, np.asarray(x0, dtype=float), method="L-BFGS-B", bounds=bounds)
    if not res.success or res.fun >= 1e9:
        res = sopt.minimize(neg_ll, np.asarray(x0, dtype=float), method="Nelder-Mead",
                            options={"maxiter": 20_000, "xatol": 1e-8, "fatol": 1e-8})
    if res.fun >= 1e9:
        raise ConvergenceError("GARCH likelihood optimisation failed")
    mu, omega, alpha, beta, gamma, nu = unpack(res.x)
    eps = r - mu
    sig2 = _garch_variance(eps, omega, alpha, beta, gamma, model, var0)
    n_per = periods_per_year(periods)
    if model == "egarch":
        persistence = abs(beta)
        long_run_var = math.exp(omega / (1 - beta)) if abs(beta) < 1 else float("nan")
    else:
        persistence = alpha + beta + 0.5 * gamma
        long_run_var = omega / (1 - persistence) if persistence < 1 else float("nan")
    # Multi-step variance forecast.
    last_eps = eps[-1]
    next_var = (omega + alpha * last_eps**2 + (gamma * last_eps**2 if model == "gjr" and last_eps < 0 else 0.0)
                + beta * sig2[-1]) if model != "egarch" else _garch_variance(
                    np.append(eps, 0.0), omega, alpha, beta, gamma, model, var0)[-1]
    fc_var = []
    v = next_var
    for _ in range(forecast_horizon):
        fc_var.append(v)
        if math.isfinite(long_run_var):
            v = long_run_var + persistence * (v - long_run_var)
    k = len(res.x)
    ll = -float(res.fun) - len(r) * math.log(100.0)
    half_life = math.log(0.5) / math.log(persistence) if 0 < persistence < 1 else float("inf")
    return GarchResult(
        model=model,
        mu=float(mu / 100),
        omega=float(omega / 1e4) if model != "egarch" else float(omega),
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        persistence=float(persistence),
        long_run_volatility=float(math.sqrt(long_run_var) / 100 * math.sqrt(n_per)) if math.isfinite(long_run_var) else float("nan"),
        half_life=float(half_life),
        log_likelihood=ll,
        aic=2 * k - 2 * ll,
        bic=k * math.log(len(r)) - 2 * ll,
        conditional_volatility=(np.sqrt(sig2) / 100 * math.sqrt(n_per)).tolist(),
        forecast_volatility=(np.sqrt(np.array(fc_var)) / 100 * math.sqrt(n_per)).tolist(),
        distribution=distribution,
        nu=float(nu) if use_t else None,
    )


def simulate_garch(
    omega: float, alpha: float, beta: float, n: int, *, mu: float = 0.0, gamma: float = 0.0,
    seed: Optional[int] = None, burn: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate returns from a (GJR-)GARCH(1,1) with normal innovations."""
    require(alpha + beta + 0.5 * gamma < 1, "process must be covariance stationary")
    rng = np.random.default_rng(seed)
    total = n + burn
    eps = np.empty(total)
    sig2 = np.empty(total)
    sig2[0] = omega / (1 - alpha - beta - 0.5 * gamma)
    eps[0] = math.sqrt(sig2[0]) * rng.standard_normal()
    for t in range(1, total):
        lev = gamma * eps[t - 1] ** 2 if eps[t - 1] < 0 else 0.0
        sig2[t] = omega + alpha * eps[t - 1] ** 2 + lev + beta * sig2[t - 1]
        eps[t] = math.sqrt(sig2[t]) * rng.standard_normal()
    return mu + eps[burn:], np.sqrt(sig2[burn:])


def garch_var_forecast(result: GarchResult, confidence: float = 0.99, periods: Union[int, str] = "daily") -> dict[str, float]:
    """One-step-ahead VaR from a fitted GARCH model."""
    ensure_probability(confidence, "confidence")
    vol = result.forecast_volatility[0] / math.sqrt(periods_per_year(periods))
    if result.distribution == "t" and result.nu:
        q = student_t_scaled_quantile(1 - confidence, result.nu)
    else:
        q = float(sstats.norm.ppf(1 - confidence))
    return {"volatility": vol, "var": float(-(result.mu + q * vol)), "confidence": confidence}


def compare_garch_models(returns: ArrayLike) -> list[dict[str, Any]]:
    """Fit GARCH, GJR and EGARCH (normal and t) and rank them by BIC."""
    rows = []
    for model in ("garch", "gjr", "egarch"):
        for dist in ("normal", "t"):
            try:
                res = fit_garch(returns, model=model, distribution=dist)
                rows.append({"model": model, "distribution": dist, "aic": res.aic, "bic": res.bic,
                             "persistence": res.persistence, "log_likelihood": res.log_likelihood})
            except (ConvergenceError, ValidationError) as exc:
                logger.debug("GARCH %s/%s failed: %s", model, dist, exc)
    return sorted(rows, key=lambda r: r["bic"])


# =============================================================================
# SECTION 29. TIME-SERIES UTILITIES AND SMOOTHING
# =============================================================================


def adf_test(values: ArrayLike, lags: Optional[int] = None, alpha: float = 0.05,
             regression: str = "c") -> TestResult:
    """Augmented Dickey-Fuller unit-root test.

    Uses statsmodels' MacKinnon p-values when available; otherwise computes
    the ADF regression directly and uses MacKinnon's asymptotic critical
    values to approximate the decision.
    """
    x = as_array(values, "values", min_length=20)
    try:
        from statsmodels.tsa.stattools import adfuller  # type: ignore

        stat, p, used_lag, nobs, crit, _ = adfuller(x, maxlag=lags, regression=regression,
                                                     autolag="AIC" if lags is None else None)
        return _decide("Augmented Dickey-Fuller", stat, p, alpha, "the series has a unit root",
                       "the series is stationary", "the series is non-stationary (unit root)",
                       lags=int(used_lag), critical_values={k: float(v) for k, v in crit.items()})
    except ImportError:  # pragma: no cover - optional dependency
        pass
    k = lags if lags is not None else int(math.floor(12 * (len(x) / 100) ** 0.25))
    dx = np.diff(x)
    y = dx[k:]
    cols = [x[k:-1]]
    cols += [dx[k - j : len(dx) - j] for j in range(1, k + 1)]
    res = ols(y, np.column_stack(cols), keep_residuals=False)
    stat = res.t_stats["x1"]
    crit = {"1%": -3.43, "5%": -2.86, "10%": -2.57}
    p = 0.01 if stat < crit["1%"] else 0.05 if stat < crit["5%"] else 0.10 if stat < crit["10%"] else 0.5
    return _decide("Augmented Dickey-Fuller", stat, p, alpha, "the series has a unit root",
                   "the series is stationary", "the series is non-stationary (unit root)",
                   lags=k, critical_values=crit)


def kpss_test(values: ArrayLike, alpha: float = 0.05, regression: str = "c") -> TestResult:
    """KPSS stationarity test (null: the series is stationary)."""
    x = as_array(values, "values", min_length=20)
    n = len(x)
    if regression == "ct":
        t = np.arange(n)
        resid = x - np.polyval(np.polyfit(t, x, 1), t)
        crit = {"10%": 0.119, "5%": 0.146, "2.5%": 0.176, "1%": 0.216}
    else:
        resid = x - x.mean()
        crit = {"10%": 0.347, "5%": 0.463, "2.5%": 0.574, "1%": 0.739}
    s = np.cumsum(resid)
    lags = int(math.ceil(12 * (n / 100) ** 0.25))
    gamma0 = resid @ resid / n
    lr_var = gamma0 + 2 * sum((1 - j / (lags + 1)) * (resid[j:] @ resid[:-j]) / n for j in range(1, lags + 1))
    stat = float(s @ s / (n**2 * lr_var))
    levels = [(0.216 if regression == "ct" else 0.739, 0.01), (crit["2.5%"], 0.025), (crit["5%"], 0.05), (crit["10%"], 0.10)]
    p = 0.10
    for threshold, level in levels:
        if stat >= threshold:
            p = level
            break
    else:
        p = 0.10 + 0.4 * (1 - stat / crit["10%"])
    return _decide("KPSS", stat, p, alpha, "the series is stationary",
                   "the series is non-stationary", "stationarity cannot be rejected",
                   critical_values=crit)


def stationarity_report(values: ArrayLike) -> dict[str, Any]:
    """Combine ADF and KPSS to classify stationarity."""
    adf = adf_test(values)
    kp = kpss_test(values)
    if adf.reject_null and not kp.reject_null:
        verdict = "stationary"
    elif not adf.reject_null and kp.reject_null:
        verdict = "non-stationary"
    elif adf.reject_null and kp.reject_null:
        verdict = "difference-stationary or structural break"
    else:
        verdict = "inconclusive"
    return {"adf": adf, "kpss": kp, "verdict": verdict}


def simple_exponential_smoothing(values: ArrayLike, alpha: float = 0.3, steps: int = 5) -> dict[str, Any]:
    """Simple exponential smoothing with flat forecasts."""
    x = as_array(values, "values", min_length=2)
    ensure_in_range(alpha, 0.0, 1.0, "alpha")
    level = np.empty(len(x))
    level[0] = x[0]
    for t in range(1, len(x)):
        level[t] = alpha * x[t] + (1 - alpha) * level[t - 1]
    sse = float(np.sum((x[1:] - level[:-1]) ** 2))
    return {"fitted": level.tolist(), "forecast": [float(level[-1])] * steps, "sse": sse}


def holt_linear(values: ArrayLike, alpha: float = 0.3, beta: float = 0.1, steps: int = 5,
                damped: Optional[float] = None) -> dict[str, Any]:
    """Holt's linear trend method with optional damping parameter phi."""
    x = as_array(values, "values", min_length=3)
    phi = 1.0 if damped is None else damped
    level, trend = x[0], x[1] - x[0]
    fitted = [x[0]]
    for t in range(1, len(x)):
        prev_level = level
        fitted.append(level + phi * trend)
        level = alpha * x[t] + (1 - alpha) * (prev_level + phi * trend)
        trend = beta * (level - prev_level) + (1 - beta) * phi * trend
    fc = []
    damp_sum = 0.0
    for h in range(1, steps + 1):
        damp_sum += phi**h
        fc.append(float(level + damp_sum * trend))
    sse = float(np.sum((x - np.array(fitted)) ** 2))
    return {"fitted": [float(v) for v in fitted], "forecast": fc, "level": float(level),
            "trend": float(trend), "sse": sse}


def holt_winters_additive(values: ArrayLike, season_length: int, alpha: float = 0.3, beta: float = 0.05,
                          gamma: float = 0.2, steps: int = 12) -> dict[str, Any]:
    """Additive Holt-Winters seasonal method."""
    x = as_array(values, "values", min_length=2 * season_length)
    m = season_length
    level = x[:m].mean()
    trend = (x[m : 2 * m].mean() - x[:m].mean()) / m
    season = list(x[:m] - level)
    fitted = []
    for t in range(len(x)):
        s = season[t % m]
        fitted.append(level + trend + s)
        prev_level = level
        level = alpha * (x[t] - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        season[t % m] = gamma * (x[t] - level) + (1 - gamma) * s
    n = len(x)
    fc = [float(level + h * trend + season[(n + h - 1) % m]) for h in range(1, steps + 1)]
    return {"fitted": [float(v) for v in fitted], "forecast": fc,
            "sse": float(np.sum((x - np.array(fitted)) ** 2))}


def optimize_smoothing(values: ArrayLike, method: str = "holt", season_length: int = 12) -> dict[str, Any]:
    """Choose smoothing parameters by minimising in-sample SSE."""
    x = as_array(values, "values", min_length=6)
    if method == "ses":
        res = sopt.minimize_scalar(lambda a: simple_exponential_smoothing(x, a)["sse"], bounds=(0.01, 0.99),
                                   method="bounded")
        return {"alpha": float(res.x), **simple_exponential_smoothing(x, float(res.x))}
    if method == "holt":
        res = sopt.minimize(lambda p: holt_linear(x, p[0], p[1])["sse"], [0.3, 0.1],
                            bounds=[(0.01, 0.99), (0.01, 0.99)], method="L-BFGS-B")
        a, b = res.x
        return {"alpha": float(a), "beta": float(b), **holt_linear(x, a, b)}
    if method == "holt_winters":
        res = sopt.minimize(lambda p: holt_winters_additive(x, season_length, *p)["sse"], [0.3, 0.05, 0.2],
                            bounds=[(0.01, 0.99)] * 3, method="L-BFGS-B")
        a, b, g = res.x
        return {"alpha": float(a), "beta": float(b), "gamma": float(g),
                **holt_winters_additive(x, season_length, a, b, g)}
    raise ValidationError(f"unknown smoothing method '{method}'")


def seasonal_decompose(values: ArrayLike, period: int) -> dict[str, list[float]]:
    """Classical additive decomposition into trend, seasonal and residual."""
    x = as_array(values, "values", min_length=2 * period)
    s = pd.Series(x)
    if period % 2 == 0:
        trend = s.rolling(period, center=True).mean().rolling(2, center=True).mean().shift(-1)
    else:
        trend = s.rolling(period, center=True).mean()
    detrended = s - trend
    seasonal_idx = detrended.groupby(np.arange(len(x)) % period).mean()
    seasonal_idx -= seasonal_idx.mean()
    seasonal = np.array([seasonal_idx[i % period] for i in range(len(x))])
    resid = x - trend.to_numpy() - seasonal
    return {"trend": trend.to_list(), "seasonal": seasonal.tolist(), "residual": resid.tolist()}


def hodrick_prescott_filter(values: ArrayLike, lamb: float = 1600.0) -> dict[str, list[float]]:
    """HP filter separating trend and cycle via a sparse linear solve."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    x = as_array(values, "values", min_length=4)
    n = len(x)
    d = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    trend = spsolve(sparse.eye(n) + lamb * (d.T @ d), x)
    return {"trend": np.asarray(trend).tolist(), "cycle": (x - trend).tolist()}


def detect_structural_break(values: ArrayLike, min_segment: int = 10) -> dict[str, Any]:
    """Single mean break point that maximises the Chow F-statistic."""
    x = as_array(values, "values", min_length=2 * min_segment + 1)
    n = len(x)
    sse_full = float(np.sum((x - x.mean()) ** 2))
    best = {"index": None, "f_statistic": 0.0}
    for k in range(min_segment, n - min_segment):
        a, b = x[:k], x[k:]
        sse_split = float(np.sum((a - a.mean()) ** 2) + np.sum((b - b.mean()) ** 2))
        if sse_split <= 0:
            continue
        f = ((sse_full - sse_split) / 1) / (sse_split / (n - 2))
        if f > best["f_statistic"]:
            best = {"index": k, "f_statistic": f}
    if best["index"] is not None:
        k = best["index"]
        best["p_value"] = float(sstats.f.sf(best["f_statistic"], 1, n - 2))
        best["mean_before"] = float(x[:k].mean())
        best["mean_after"] = float(x[k:].mean())
    return best


def hurst_exponent(values: ArrayLike, max_lag: int = 100) -> float:
    """Hurst exponent from the scaling of lagged differences (0.5 = random walk)."""
    x = as_array(values, "values", min_length=max_lag + 10)
    lags = np.arange(2, max_lag)
    tau = np.array([np.std(x[lag:] - x[:-lag]) for lag in lags])
    valid = tau > 0
    slope = np.polyfit(np.log(lags[valid]), np.log(tau[valid]), 1)[0]
    return float(slope)


def cointegration_test(y: ArrayLike, x: ArrayLike, alpha: float = 0.05) -> dict[str, Any]:
    """Engle-Granger two-step cointegration test with hedge ratio."""
    a = as_array(y, "y", min_length=30)
    b = as_array(x, "x", min_length=30)
    ensure_same_length(a, b, names=["y", "x"])
    reg = ols(a, b.reshape(-1, 1), names=["x"])
    spread = np.asarray(reg.residuals)
    try:
        from statsmodels.tsa.stattools import coint  # type: ignore

        stat, p, crit = coint(a, b)
        test = _decide("Engle-Granger", stat, p, alpha, "no cointegration", "the series are cointegrated",
                       "no evidence of cointegration", critical_values=[float(c) for c in crit])
    except ImportError:  # pragma: no cover
        test = adf_test(spread, alpha=alpha, regression="n")
    half_life = float("nan")
    try:
        half_life = fit_ornstein_uhlenbeck(spread, dt=1.0)["half_life_periods"]
    except ValidationError:
        pass
    return {"test": test, "hedge_ratio": reg.coefficients["x"], "intercept": reg.coefficients["const"],
            "spread_zscore": float(zscore(spread)[-1]), "half_life": half_life}


# =============================================================================
# SECTION 30. SCENARIO AND SENSITIVITY ANALYSIS
# =============================================================================


@dataclass
class Scenario(ResultBase):
    """A named set of input overrides with an optional probability."""

    name: str
    overrides: dict[str, Any]
    probability: Optional[float] = None
    description: str = ""


def run_scenarios(
    model: Callable[..., float],
    base_inputs: Mapping[str, Any],
    scenarios: Sequence[Scenario],
) -> dict[str, Any]:
    """Evaluate a model under each scenario and compute the probability-weighted value."""
    require(len(scenarios) >= 1, "at least one scenario is required")
    base_value = float(model(**base_inputs))
    rows = []
    for sc in scenarios:
        unknown = set(sc.overrides) - set(base_inputs)
        require(not unknown, f"scenario '{sc.name}' overrides unknown inputs", unknown=sorted(unknown))
        value = float(model(**{**base_inputs, **sc.overrides}))
        rows.append({"scenario": sc.name, "value": value, "change": value - base_value,
                     "change_pct": pct_change(value, base_value), "probability": sc.probability})
    probs = [sc.probability for sc in scenarios]
    expected = None
    if all(p is not None for p in probs):
        total = float(sum(probs))  # type: ignore[arg-type]
        require(abs(total - 1.0) < 1e-6, "scenario probabilities must sum to 1", total=total)
        expected = float(sum(r["value"] * r["probability"] for r in rows))
    values = [r["value"] for r in rows]
    return {"base_value": base_value, "scenarios": rows, "expected_value": expected,
            "range": [min(values), max(values)]}


def one_way_sensitivity(
    model: Callable[..., float],
    base_inputs: Mapping[str, Any],
    variable: str,
    values: Sequence[float],
) -> list[dict[str, float]]:
    """Model output as a single input varies."""
    require(variable in base_inputs, f"unknown input '{variable}'")
    base = float(model(**base_inputs))
    out = []
    for v in values:
        result = float(model(**{**base_inputs, variable: v}))
        out.append({"input": float(v), "output": result, "change_pct": pct_change(result, base)})
    return out


def two_way_sensitivity(
    model: Callable[..., float],
    base_inputs: Mapping[str, Any],
    row_variable: str,
    row_values: Sequence[float],
    col_variable: str,
    col_values: Sequence[float],
) -> pd.DataFrame:
    """Output grid across two inputs (data table)."""
    for name in (row_variable, col_variable):
        require(name in base_inputs, f"unknown input '{name}'")
    data = {}
    for cv in col_values:
        col = {}
        for rv in row_values:
            try:
                col[rv] = float(model(**{**base_inputs, row_variable: rv, col_variable: cv}))
            except (ValidationError, ZeroDivisionError):
                col[rv] = float("nan")
        data[cv] = col
    frame = pd.DataFrame(data)
    frame.index.name = row_variable
    frame.columns.name = col_variable
    return frame


def tornado_analysis(
    model: Callable[..., float],
    base_inputs: Mapping[str, Any],
    ranges: Mapping[str, tuple[float, float]],
) -> list[dict[str, float]]:
    """Low/high swings for each input, sorted by impact (tornado chart data)."""
    base = float(model(**base_inputs))
    rows = []
    for name, (low, high) in ranges.items():
        require(name in base_inputs, f"unknown input '{name}'")
        lo_val = float(model(**{**base_inputs, name: low}))
        hi_val = float(model(**{**base_inputs, name: high}))
        rows.append({"variable": name, "low_input": low, "high_input": high, "low_output": lo_val,
                     "high_output": hi_val, "swing": abs(hi_val - lo_val), "base": base})
    return sorted(rows, key=lambda r: r["swing"], reverse=True)


def elasticity(model: Callable[..., float], base_inputs: Mapping[str, Any], variable: str, bump: float = 0.01) -> float:
    """Percentage change in output for a 1% change in an input (arc elasticity)."""
    x0 = float(base_inputs[variable])
    require(x0 != 0, "cannot compute elasticity around a zero input")
    up = float(model(**{**base_inputs, variable: x0 * (1 + bump)}))
    down = float(model(**{**base_inputs, variable: x0 * (1 - bump)}))
    base = float(model(**base_inputs))
    require(base != 0, "cannot compute elasticity around a zero output")
    return (up - down) / (2 * bump * base)


def breakeven_input(
    model: Callable[..., float],
    base_inputs: Mapping[str, Any],
    variable: str,
    target: float = 0.0,
    bounds: tuple[float, float] = (-1e6, 1e6),
) -> float:
    """Value of ``variable`` at which model output equals ``target``."""
    func = lambda v: float(model(**{**base_inputs, variable: v})) - target  # noqa: E731
    lo, hi = bounds
    grid = np.linspace(lo, hi, 2001)
    vals = [func(g) for g in grid]
    for i in range(len(grid) - 1):
        if vals[i] == 0:
            return float(grid[i])
        if vals[i] * vals[i + 1] < 0:
            return float(sopt.brentq(func, grid[i], grid[i + 1]))
    raise ConvergenceError("no breakeven found within the bounds", details={"bounds": list(bounds)})


def monte_carlo_sensitivity(
    model: Callable[..., float],
    base_inputs: Mapping[str, Any],
    distributions: Mapping[str, Mapping[str, Any]],
    trials: int = 5_000,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    """Propagate input uncertainty through a model.

    ``distributions`` maps input names to specs such as
    ``{"dist": "normal", "mean": .., "std": ..}``, ``{"dist": "uniform",
    "low": .., "high": ..}`` or ``{"dist": "triangular", "low", "mode", "high"}``.
    Returns output percentiles and Spearman rank correlations of each input
    with the output (a global sensitivity measure).
    """
    rng = np.random.default_rng(seed)
    samples: dict[str, np.ndarray] = {}
    for name, spec in distributions.items():
        require(name in base_inputs, f"unknown input '{name}'")
        kind = spec.get("dist", "normal")
        if kind == "normal":
            samples[name] = rng.normal(spec["mean"], spec["std"], trials)
        elif kind == "uniform":
            samples[name] = rng.uniform(spec["low"], spec["high"], trials)
        elif kind == "triangular":
            samples[name] = rng.triangular(spec["low"], spec["mode"], spec["high"], trials)
        elif kind == "lognormal":
            samples[name] = rng.lognormal(spec["mean"], spec["sigma"], trials)
        else:
            raise ValidationError(f"unknown distribution '{kind}' for '{name}'")
    outputs = np.empty(trials)
    for i in range(trials):
        inputs = dict(base_inputs)
        for name in samples:
            inputs[name] = float(samples[name][i])
        try:
            outputs[i] = float(model(**inputs))
        except (ValidationError, ZeroDivisionError, ConvergenceError):
            outputs[i] = np.nan
    valid = np.isfinite(outputs)
    out_v = outputs[valid]
    require(out_v.size > 10, "too few valid simulation trials")
    importance = {
        name: float(sstats.spearmanr(arr[valid], out_v)[0]) for name, arr in samples.items()
    }
    return {
        "trials": int(valid.sum()),
        "mean": float(out_v.mean()),
        "std": float(out_v.std(ddof=1)),
        "percentiles": {f"p{p}": float(np.percentile(out_v, p)) for p in (5, 25, 50, 75, 95)},
        "rank_correlations": dict(sorted(importance.items(), key=lambda kv: -abs(kv[1]))),
        "failed_trials": int((~valid).sum()),
    }


def macro_scenario_library() -> list[Scenario]:
    """Standard macroeconomic scenarios used across the platform."""
    return [
        Scenario("base", {}, 0.5, "Consensus growth and inflation path."),
        Scenario("bull", {"revenue_growth": 0.12, "margin": 0.22, "discount_rate": 0.085}, 0.2,
                 "Strong demand, operating leverage and easing rates."),
        Scenario("bear", {"revenue_growth": 0.02, "margin": 0.15, "discount_rate": 0.10}, 0.2,
                 "Demand slowdown with margin compression."),
        Scenario("stagflation", {"revenue_growth": 0.01, "margin": 0.12, "discount_rate": 0.12}, 0.1,
                 "Weak growth combined with sticky inflation and higher rates."),
    ]
