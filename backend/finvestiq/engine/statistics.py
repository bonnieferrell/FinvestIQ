"""Returns, descriptive statistics, distributions, hypothesis tests, covariance and volatility estimation.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence, Union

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
    clamp,
    deannualize_return,
    ensure_in_range,
    ensure_positive,
    ensure_probability,
    ensure_same_length,
    logger,
    periods_per_year,
    require,
    safe_divide,
    zscore,
)

# =============================================================================
# SECTION 19. DESCRIPTIVE STATISTICS AND RETURNS
# =============================================================================


def simple_returns(prices: ArrayLike) -> np.ndarray:
    """Simple returns P_t / P_{t-1} - 1."""
    p = as_array(prices, "prices", min_length=2)
    require(bool(np.all(p > 0)), "prices must be positive")
    return p[1:] / p[:-1] - 1.0


def log_returns(prices: ArrayLike) -> np.ndarray:
    """Continuously compounded returns ln(P_t / P_{t-1})."""
    p = as_array(prices, "prices", min_length=2)
    require(bool(np.all(p > 0)), "prices must be positive")
    return np.diff(np.log(p))


def total_return_index(prices: ArrayLike, dividends: Optional[ArrayLike] = None, base: float = 100.0) -> np.ndarray:
    """Total return index assuming dividends are reinvested on the ex-date."""
    p = as_array(prices, "prices", min_length=2)
    d = np.zeros_like(p) if dividends is None else as_array(dividends, "dividends")
    ensure_same_length(p, d, names=["prices", "dividends"])
    r = (p[1:] + d[1:]) / p[:-1] - 1.0
    return base * np.concatenate([[1.0], np.cumprod(1 + r)])


def cumulative_returns(returns: ArrayLike) -> np.ndarray:
    """Cumulative compounded return path."""
    r = as_array(returns, "returns")
    return np.cumprod(1 + r) - 1.0


def wealth_index(returns: ArrayLike, start: float = 1.0) -> np.ndarray:
    """Growth of ``start`` under the return series (including the start)."""
    r = as_array(returns, "returns")
    return start * np.concatenate([[1.0], np.cumprod(1 + r)])


def prices_from_returns(returns: ArrayLike, start_price: float = 100.0) -> np.ndarray:
    """Rebuild a price path from simple returns."""
    return wealth_index(returns, start_price)


def annualized_return(returns: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Geometric annualised return of a periodic return series."""
    r = as_array(returns, "returns")
    n = periods_per_year(periods)
    growth = float(np.prod(1 + r))
    require(growth > 0, "the series lost 100% or more; annualised return undefined")
    return growth ** (n / len(r)) - 1.0


def annualized_volatility(returns: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Sample standard deviation scaled by sqrt(periods per year)."""
    r = as_array(returns, "returns", min_length=2)
    return float(r.std(ddof=1) * math.sqrt(periods_per_year(periods)))


def resample_returns(returns: pd.Series, rule: str = "ME") -> pd.Series:
    """Compound a dated return series into lower frequency returns."""
    require(isinstance(returns.index, pd.DatetimeIndex), "returns must have a DatetimeIndex")
    return (1 + returns).resample(rule).prod() - 1


def excess_returns(returns: ArrayLike, risk_free: Union[float, ArrayLike], periods: Union[int, str] = "daily") -> np.ndarray:
    """Returns minus the per-period risk-free rate (annual rf is de-annualised)."""
    r = as_array(returns, "returns")
    if isinstance(risk_free, (int, float)):
        rf = deannualize_return(float(risk_free), periods_per_year(periods))
        return r - rf
    rf_arr = as_array(risk_free, "risk_free")
    ensure_same_length(r, rf_arr, names=["returns", "risk_free"])
    return r - rf_arr


@dataclass
class DescriptiveStats(ResultBase):
    count: int
    mean: float
    median: float
    std: float
    variance: float
    minimum: float
    maximum: float
    skewness: float
    excess_kurtosis: float
    q01: float
    q05: float
    q25: float
    q75: float
    q95: float
    q99: float
    iqr: float
    mad: float
    semi_deviation: float
    positive_share: float
    autocorrelation_lag1: float


def describe(values: ArrayLike) -> DescriptiveStats:
    """Rich descriptive statistics for a numeric series."""
    x = as_array(values, "values", min_length=3)
    q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    downside = np.minimum(x - x.mean(), 0)
    ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if x.std() > 0 and len(x) > 3 else float("nan")
    return DescriptiveStats(
        count=int(len(x)),
        mean=float(x.mean()),
        median=float(q[3]),
        std=float(x.std(ddof=1)),
        variance=float(x.var(ddof=1)),
        minimum=float(x.min()),
        maximum=float(x.max()),
        skewness=float(sstats.skew(x, bias=False)),
        excess_kurtosis=float(sstats.kurtosis(x, fisher=True, bias=False)),
        q01=float(q[0]),
        q05=float(q[1]),
        q25=float(q[2]),
        q75=float(q[4]),
        q95=float(q[5]),
        q99=float(q[6]),
        iqr=float(q[4] - q[2]),
        mad=float(np.median(np.abs(x - np.median(x)))),
        semi_deviation=float(math.sqrt(np.mean(downside**2))),
        positive_share=float((x > 0).mean()),
        autocorrelation_lag1=ac1,
    )


def autocorrelation(values: ArrayLike, max_lag: int = 20) -> np.ndarray:
    """Sample autocorrelation function for lags 0..max_lag."""
    x = as_array(values, "values", min_length=max_lag + 2)
    x = x - x.mean()
    denom = float(x @ x)
    require(denom > 0, "series is constant")
    return np.array([float(x[: len(x) - k] @ x[k:]) / denom for k in range(max_lag + 1)])


def partial_autocorrelation(values: ArrayLike, max_lag: int = 20) -> np.ndarray:
    """PACF via the Durbin-Levinson recursion."""
    rho = autocorrelation(values, max_lag)
    pacf = np.zeros(max_lag + 1)
    pacf[0] = 1.0
    phi = np.zeros((max_lag + 1, max_lag + 1))
    for k in range(1, max_lag + 1):
        num = rho[k] - sum(phi[k - 1, j] * rho[k - j] for j in range(1, k))
        den = 1 - sum(phi[k - 1, j] * rho[j] for j in range(1, k))
        phi[k, k] = num / den if abs(den) > EPSILON else 0.0
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf[k] = phi[k, k]
    return pacf


def rolling_statistics(values: ArrayLike, window: int) -> dict[str, np.ndarray]:
    """Rolling mean, standard deviation, min and max."""
    series = pd.Series(as_array(values, "values", min_length=window))
    roll = series.rolling(window)
    return {
        "mean": roll.mean().to_numpy(),
        "std": roll.std(ddof=1).to_numpy(),
        "min": roll.min().to_numpy(),
        "max": roll.max().to_numpy(),
    }


def ewma(values: ArrayLike, span: Optional[float] = None, *, alpha: Optional[float] = None) -> np.ndarray:
    """Exponentially weighted moving average (adjust=False recursion)."""
    x = as_array(values, "values")
    if alpha is None:
        require(span is not None and span >= 1, "provide span >= 1 or alpha")
        alpha = 2.0 / (span + 1.0)
    ensure_in_range(alpha, EPSILON, 1.0, "alpha")
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def histogram(values: ArrayLike, bins: int = 30) -> dict[str, list[float]]:
    """Histogram counts and bin edges for charting."""
    x = as_array(values, "values")
    counts, edges = np.histogram(x, bins=bins)
    return {"counts": counts.astype(float).tolist(), "edges": edges.tolist()}


def returns_frame_from_prices(prices: pd.DataFrame, *, log: bool = False) -> pd.DataFrame:
    """Column-wise returns for a DataFrame of prices, dropping the first row."""
    require(isinstance(prices, pd.DataFrame), "prices must be a DataFrame")
    require(len(prices) >= 2, "need at least two price rows")
    require(bool((prices > 0).all().all()), "prices must be positive")
    out = np.log(prices / prices.shift(1)) if log else prices.pct_change()
    return out.iloc[1:]


# =============================================================================
# SECTION 20. PROBABILITY DISTRIBUTIONS
# =============================================================================


@dataclass
class DistributionFit(ResultBase):
    name: str
    params: dict[str, float]
    log_likelihood: float
    aic: float
    bic: float
    ks_statistic: float
    ks_p_value: float


_DISTRIBUTIONS: dict[str, Any] = {
    "normal": sstats.norm,
    "student_t": sstats.t,
    "laplace": sstats.laplace,
    "logistic": sstats.logistic,
    "skew_normal": sstats.skewnorm,
    "cauchy": sstats.cauchy,
    "lognormal": sstats.lognorm,
    "gamma": sstats.gamma,
}


def fit_distribution(values: ArrayLike, name: str = "normal") -> DistributionFit:
    """Maximum likelihood fit of a named distribution with goodness of fit."""
    x = as_array(values, "values", min_length=10)
    require(name in _DISTRIBUTIONS, f"unknown distribution '{name}'", allowed=sorted(_DISTRIBUTIONS))
    dist = _DISTRIBUTIONS[name]
    if name in {"lognormal", "gamma"}:
        require(bool(np.all(x > 0)), f"{name} requires strictly positive data")
        params = dist.fit(x, floc=0)
    else:
        params = dist.fit(x)
    ll = float(np.sum(dist.logpdf(x, *params)))
    k = len(params) - (1 if name in {"lognormal", "gamma"} else 0)
    n = len(x)
    ks = sstats.kstest(x, dist.cdf, args=params)
    names = (dist.shapes.split(", ") if dist.shapes else []) + ["loc", "scale"]
    return DistributionFit(
        name=name,
        params={nm: float(v) for nm, v in zip(names, params)},
        log_likelihood=ll,
        aic=2 * k - 2 * ll,
        bic=k * math.log(n) - 2 * ll,
        ks_statistic=float(ks.statistic),
        ks_p_value=float(ks.pvalue),
    )


def best_fit_distribution(values: ArrayLike, candidates: Optional[Sequence[str]] = None) -> list[DistributionFit]:
    """Fit several distributions and rank them by AIC (best first)."""
    names = candidates or ["normal", "student_t", "laplace", "logistic", "skew_normal"]
    fits = []
    for name in names:
        try:
            fits.append(fit_distribution(values, name))
        except (ValidationError, RuntimeError, ValueError, FloatingPointError):
            logger.debug("distribution %s failed to fit", name)
    require(bool(fits), "no distribution could be fitted")
    return sorted(fits, key=lambda f: f.aic)


def normal_probability(mean: float, std: float, *, below: Optional[float] = None,
                       above: Optional[float] = None) -> float:
    """P(X < below), P(X > above) or P(below < X < above) for a normal variable."""
    ensure_positive(std, "std")
    lo = sstats.norm.cdf(below, mean, std) if below is not None else None
    hi = sstats.norm.sf(above, mean, std) if above is not None else None
    if below is not None and above is not None:
        require(above <= below, "interval requires above <= below")
        return float(sstats.norm.cdf(below, mean, std) - sstats.norm.cdf(above, mean, std))
    if lo is not None:
        return float(lo)
    if hi is not None:
        return float(hi)
    raise ValidationError("provide below and/or above")


def probability_of_loss(expected_return: float, volatility: float, horizon_years: float = 1.0,
                        *, lognormal: bool = True) -> float:
    """Probability that an investment has a negative return over a horizon."""
    ensure_positive(volatility, "volatility")
    ensure_positive(horizon_years, "horizon_years")
    if lognormal:
        mu = (expected_return - 0.5 * volatility**2) * horizon_years
        sd = volatility * math.sqrt(horizon_years)
        return float(sstats.norm.cdf(-mu / sd))
    return float(sstats.norm.cdf(0, expected_return * horizon_years, volatility * math.sqrt(horizon_years)))


def shortfall_probability(expected_return: float, volatility: float, target_return: float,
                          horizon_years: float = 1.0) -> float:
    """Probability the annualised return over the horizon falls below a target (lognormal)."""
    mu = expected_return - 0.5 * volatility**2
    target_log = math.log1p(target_return)
    z = (target_log - mu) * math.sqrt(horizon_years) / volatility
    return float(sstats.norm.cdf(z))


def lognormal_price_distribution(spot: float, drift: float, vol: float, t: float) -> dict[str, float]:
    """Moments and percentiles of a GBM price at time t."""
    ensure_positive(spot, "spot")
    mu = math.log(spot) + (drift - 0.5 * vol**2) * t
    sd = vol * math.sqrt(t)
    pct = {f"p{int(p * 100):02d}": float(math.exp(mu + sd * sstats.norm.ppf(p)))
           for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}
    return {
        "mean": float(spot * math.exp(drift * t)),
        "median": float(math.exp(mu)),
        "mode": float(math.exp(mu - sd**2)),
        "std": float(spot * math.exp(drift * t) * math.sqrt(math.exp(sd**2) - 1)),
        **pct,
    }


def cornish_fisher_quantile(alpha: float, skew: float, excess_kurt: float) -> float:
    """Cornish-Fisher adjusted standard normal quantile."""
    z = sstats.norm.ppf(alpha)
    return float(
        z
        + (z**2 - 1) * skew / 6
        + (z**3 - 3 * z) * excess_kurt / 24
        - (2 * z**3 - 5 * z) * skew**2 / 36
    )


def student_t_scaled_quantile(alpha: float, dof: float) -> float:
    """Quantile of a t distribution rescaled to unit variance."""
    require(dof > 2, "degrees of freedom must exceed 2 for finite variance")
    return float(sstats.t.ppf(alpha, dof) * math.sqrt((dof - 2) / dof))


def empirical_cdf(values: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Sorted values and their empirical cumulative probabilities."""
    x = np.sort(as_array(values, "values"))
    return x, np.arange(1, len(x) + 1) / len(x)


def kernel_density(values: ArrayLike, points: int = 200) -> dict[str, list[float]]:
    """Gaussian kernel density estimate on an even grid."""
    x = as_array(values, "values", min_length=5)
    require(float(x.std()) > 0, "values are constant")
    kde = sstats.gaussian_kde(x)
    grid = np.linspace(x.min() - x.std(), x.max() + x.std(), points)
    return {"x": grid.tolist(), "density": kde(grid).tolist()}


def tail_index_hill(values: ArrayLike, tail_fraction: float = 0.05) -> float:
    """Hill estimator of the tail index of losses (larger means thinner tails)."""
    x = as_array(values, "values", min_length=50)
    losses = np.sort(-x[x < 0])[::-1]
    k = max(int(len(x) * tail_fraction), 5)
    require(len(losses) > k, "not enough losses to estimate the tail index")
    top = losses[: k + 1]
    return float(1.0 / np.mean(np.log(top[:-1] / top[-1])))


def generalized_pareto_tail(values: ArrayLike, threshold_quantile: float = 0.95) -> dict[str, float]:
    """Peaks-over-threshold GPD fit on the loss tail (extreme value theory)."""
    x = as_array(values, "values", min_length=100)
    losses = -x
    u = float(np.quantile(losses, threshold_quantile))
    exceed = losses[losses > u] - u
    require(len(exceed) >= 10, "too few exceedances for a GPD fit")
    shape, _, scale = sstats.genpareto.fit(exceed, floc=0)
    return {"threshold": u, "shape": float(shape), "scale": float(scale),
            "exceedances": int(len(exceed)), "exceedance_rate": float(len(exceed) / len(x))}


def evt_var(values: ArrayLike, confidence: float = 0.99, threshold_quantile: float = 0.95) -> dict[str, float]:
    """VaR and ES from the GPD tail fit."""
    ensure_probability(confidence, "confidence")
    tail = generalized_pareto_tail(values, threshold_quantile)
    xi, beta, u, rate = tail["shape"], tail["scale"], tail["threshold"], tail["exceedance_rate"]
    q = 1 - confidence
    if abs(xi) < 1e-8:
        var = u + beta * math.log(rate / q)
    else:
        var = u + beta / xi * ((q / rate) ** (-xi) - 1)
    es = (var + beta - xi * u) / (1 - xi) if xi < 1 else float("inf")
    return {"var": float(var), "expected_shortfall": float(es), **tail}


# =============================================================================
# SECTION 21. STATISTICAL HYPOTHESIS TESTING
# =============================================================================


@dataclass
class TestResult(ResultBase):
    test: str
    statistic: float
    p_value: float
    reject_null: bool
    alpha: float
    null_hypothesis: str
    conclusion: str
    extra: dict[str, Any] = field(default_factory=dict)


def _decide(test: str, stat: float, p: float, alpha: float, null: str, reject_msg: str,
            keep_msg: str, **extra: Any) -> TestResult:
    reject = bool(p < alpha)
    return TestResult(test=test, statistic=float(stat), p_value=float(p), reject_null=reject,
                      alpha=alpha, null_hypothesis=null,
                      conclusion=reject_msg if reject else keep_msg, extra=extra)


def t_test_mean(values: ArrayLike, mu0: float = 0.0, alpha: float = 0.05,
                alternative: str = "two-sided") -> TestResult:
    """One-sample t-test (e.g. is the mean return different from zero?)."""
    x = as_array(values, "values", min_length=3)
    res = sstats.ttest_1samp(x, mu0, alternative=alternative)
    ci = sstats.t.interval(1 - alpha, len(x) - 1, loc=x.mean(), scale=sstats.sem(x))
    return _decide("one-sample t-test", res.statistic, res.pvalue, alpha, f"mean = {mu0}",
                   f"the mean differs from {mu0}", f"no evidence the mean differs from {mu0}",
                   mean=float(x.mean()), ci_low=float(ci[0]), ci_high=float(ci[1]))


def t_test_two_sample(a: ArrayLike, b: ArrayLike, alpha: float = 0.05, *, equal_var: bool = False) -> TestResult:
    """Welch (default) or Student two-sample t-test."""
    x = as_array(a, "a", min_length=3)
    y = as_array(b, "b", min_length=3)
    res = sstats.ttest_ind(x, y, equal_var=equal_var)
    return _decide("Welch t-test" if not equal_var else "two-sample t-test", res.statistic, res.pvalue,
                   alpha, "means are equal", "the means differ", "no evidence the means differ",
                   mean_difference=float(x.mean() - y.mean()))


def paired_t_test(a: ArrayLike, b: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Paired t-test, e.g. strategy vs benchmark on the same dates."""
    x = as_array(a, "a", min_length=3)
    y = as_array(b, "b", min_length=3)
    ensure_same_length(x, y, names=["a", "b"])
    res = sstats.ttest_rel(x, y)
    return _decide("paired t-test", res.statistic, res.pvalue, alpha, "mean difference = 0",
                   "the paired means differ", "no evidence the paired means differ",
                   mean_difference=float((x - y).mean()))


def mann_whitney_test(a: ArrayLike, b: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Non-parametric test of location shift between two samples."""
    res = sstats.mannwhitneyu(as_array(a, "a"), as_array(b, "b"), alternative="two-sided")
    return _decide("Mann-Whitney U", res.statistic, res.pvalue, alpha, "distributions are equal",
                   "the distributions differ in location", "no evidence of a location shift")


def wilcoxon_signed_rank(a: ArrayLike, b: Optional[ArrayLike] = None, alpha: float = 0.05) -> TestResult:
    """Wilcoxon signed-rank test on a sample or on paired differences."""
    x = as_array(a, "a", min_length=5)
    diff = x if b is None else x - as_array(b, "b")
    res = sstats.wilcoxon(diff)
    return _decide("Wilcoxon signed-rank", res.statistic, res.pvalue, alpha, "median difference = 0",
                   "the median difference is non-zero", "no evidence of a non-zero median difference")


def jarque_bera_test(values: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Jarque-Bera normality test based on skewness and kurtosis."""
    x = as_array(values, "values", min_length=8)
    n = len(x)
    s = sstats.skew(x)
    k = sstats.kurtosis(x)
    jb = n / 6 * (s**2 + k**2 / 4)
    p = sstats.chi2.sf(jb, 2)
    return _decide("Jarque-Bera", jb, p, alpha, "data are normally distributed",
                   "returns are not normally distributed", "normality cannot be rejected",
                   skewness=float(s), excess_kurtosis=float(k))


def shapiro_wilk_test(values: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Shapiro-Wilk normality test (best for n < 5000)."""
    x = as_array(values, "values", min_length=3)
    res = sstats.shapiro(x[:5000])
    return _decide("Shapiro-Wilk", res.statistic, res.pvalue, alpha, "data are normally distributed",
                   "data are not normally distributed", "normality cannot be rejected")


def ljung_box_test(values: ArrayLike, lags: int = 10, alpha: float = 0.05, *, fitted_params: int = 0) -> TestResult:
    """Ljung-Box test for autocorrelation up to ``lags``."""
    x = as_array(values, "values", min_length=lags + 5)
    n = len(x)
    rho = autocorrelation(x, lags)
    q = n * (n + 2) * sum(rho[k] ** 2 / (n - k) for k in range(1, lags + 1))
    dof = max(lags - fitted_params, 1)
    p = sstats.chi2.sf(q, dof)
    return _decide("Ljung-Box", q, p, alpha, "no autocorrelation up to the lag",
                   "significant autocorrelation is present", "no significant autocorrelation",
                   lags=lags)


def arch_lm_test(values: ArrayLike, lags: int = 5, alpha: float = 0.05) -> TestResult:
    """Engle's ARCH-LM test for conditional heteroskedasticity."""
    x = as_array(values, "values", min_length=lags + 10)
    e2 = (x - x.mean()) ** 2
    y = e2[lags:]
    X = np.column_stack([np.ones(len(y))] + [e2[lags - k : len(e2) - k] for k in range(1, lags + 1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    lm = len(y) * r2
    p = sstats.chi2.sf(lm, lags)
    return _decide("ARCH-LM", lm, p, alpha, "no ARCH effects",
                   "volatility clustering (ARCH effects) detected", "no evidence of ARCH effects")


def runs_test(values: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Wald-Wolfowitz runs test for randomness of signs around the median."""
    x = as_array(values, "values", min_length=10)
    signs = x > np.median(x)
    n1 = int(signs.sum())
    n2 = int(len(signs) - n1)
    require(n1 > 0 and n2 > 0, "runs test needs values on both sides of the median")
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    mean = 2 * n1 * n2 / (n1 + n2) + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (runs - mean) / math.sqrt(var)
    p = 2 * sstats.norm.sf(abs(z))
    return _decide("runs test", z, p, alpha, "the sequence is random",
                   "the sequence is not random", "the sequence is consistent with randomness",
                   runs=runs, expected_runs=mean)


def variance_ratio_test(prices: ArrayLike, q: int = 2, alpha: float = 0.05) -> TestResult:
    """Lo-MacKinlay variance ratio test of the random walk hypothesis (homoskedastic)."""
    logp = np.log(as_array(prices, "prices", min_length=q * 10))
    r = np.diff(logp)
    n = len(r)
    mu = r.mean()
    var1 = np.sum((r - mu) ** 2) / (n - 1)
    rq = logp[q:] - logp[:-q]
    m = q * (n - q + 1) * (1 - q / n)
    varq = np.sum((rq - q * mu) ** 2) / m
    vr = varq / var1
    se = math.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    z = (vr - 1) / se
    p = 2 * sstats.norm.sf(abs(z))
    return _decide("variance ratio", z, p, alpha, "prices follow a random walk",
                   "the random walk is rejected" + (" (mean reversion)" if vr < 1 else " (momentum)"),
                   "consistent with a random walk", variance_ratio=float(vr), q=q)


def f_test_variances(a: ArrayLike, b: ArrayLike, alpha: float = 0.05) -> TestResult:
    """F-test for equality of two variances."""
    x = as_array(a, "a", min_length=3)
    y = as_array(b, "b", min_length=3)
    f = x.var(ddof=1) / y.var(ddof=1)
    d1, d2 = len(x) - 1, len(y) - 1
    p = 2 * min(sstats.f.cdf(f, d1, d2), sstats.f.sf(f, d1, d2))
    return _decide("F-test", f, p, alpha, "variances are equal", "the variances differ",
                   "no evidence the variances differ")


def levene_test(*samples: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Levene test for equal variances across groups (robust to non-normality)."""
    arrays = [as_array(s, "sample", min_length=3) for s in samples]
    require(len(arrays) >= 2, "provide at least two samples")
    res = sstats.levene(*arrays)
    return _decide("Levene", res.statistic, res.pvalue, alpha, "variances are equal",
                   "the variances differ", "no evidence the variances differ")


def anova_oneway(*samples: ArrayLike, alpha: float = 0.05) -> TestResult:
    """One-way ANOVA across groups."""
    arrays = [as_array(s, "sample", min_length=2) for s in samples]
    require(len(arrays) >= 2, "provide at least two samples")
    res = sstats.f_oneway(*arrays)
    return _decide("one-way ANOVA", res.statistic, res.pvalue, alpha, "all group means are equal",
                   "at least one group mean differs", "no evidence that group means differ")


def correlation_significance(x: ArrayLike, y: ArrayLike, alpha: float = 0.05, method: str = "pearson") -> TestResult:
    """Test whether a correlation is significantly different from zero."""
    a = as_array(x, "x", min_length=4)
    b = as_array(y, "y", min_length=4)
    ensure_same_length(a, b, names=["x", "y"])
    funcs = {"pearson": sstats.pearsonr, "spearman": sstats.spearmanr, "kendall": sstats.kendalltau}
    require(method in funcs, f"unknown correlation method '{method}'")
    stat, p = funcs[method](a, b)
    return _decide(f"{method} correlation", stat, p, alpha, "correlation = 0",
                   "the correlation is statistically significant", "the correlation is not significant")


def chi_square_independence(table: Any, alpha: float = 0.05) -> TestResult:
    """Chi-square test of independence on a contingency table."""
    mat = as_matrix(table, "table", min_rows=2)
    chi2, p, dof, expected = sstats.chi2_contingency(mat)
    return _decide("chi-square independence", chi2, p, alpha, "the variables are independent",
                   "the variables are associated", "no evidence of association", dof=int(dof))


def bootstrap_confidence_interval(
    values: ArrayLike,
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    confidence: float = 0.95,
    resamples: int = 5000,
    block_size: int = 1,
    seed: Optional[int] = None,
) -> dict[str, float]:
    """Percentile bootstrap CI; ``block_size`` > 1 uses a moving block bootstrap."""
    x = as_array(values, "values", min_length=5)
    rng = np.random.default_rng(seed)
    n = len(x)
    stats_out = np.empty(resamples)
    if block_size <= 1:
        for i in range(resamples):
            stats_out[i] = statistic(x[rng.integers(0, n, n)])
    else:
        n_blocks = int(math.ceil(n / block_size))
        for i in range(resamples):
            starts = rng.integers(0, n - block_size + 1, n_blocks)
            sample = np.concatenate([x[s : s + block_size] for s in starts])[:n]
            stats_out[i] = statistic(sample)
    lo, hi = np.quantile(stats_out, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    return {"estimate": float(statistic(x)), "ci_low": float(lo), "ci_high": float(hi),
            "std_error": float(stats_out.std(ddof=1))}


def sharpe_ratio_test(returns: ArrayLike, benchmark_sharpe: float = 0.0, alpha: float = 0.05) -> TestResult:
    """Lo (2002) test of a per-period Sharpe ratio against a benchmark value."""
    r = as_array(returns, "returns", min_length=10)
    sr = r.mean() / r.std(ddof=1)
    n = len(r)
    skew = sstats.skew(r)
    kurt = sstats.kurtosis(r, fisher=False)
    se = math.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr**2) / (n - 1))
    z = (sr - benchmark_sharpe) / se
    p = 2 * sstats.norm.sf(abs(z))
    return _decide("Sharpe ratio test", z, p, alpha, f"Sharpe = {benchmark_sharpe}",
                   "the Sharpe ratio differs from the benchmark",
                   "the Sharpe ratio is not significantly different", sharpe=float(sr), std_error=se)


def multiple_testing_adjust(p_values: Sequence[float], method: str = "holm") -> list[float]:
    """Bonferroni, Holm or Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    require(m > 0, "no p-values supplied")
    order = np.argsort(p)
    adjusted = np.empty(m)
    if method == "bonferroni":
        adjusted = np.minimum(p * m, 1.0)
    elif method == "holm":
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, min((m - rank) * p[idx], 1.0))
            adjusted[idx] = running
    elif method in {"bh", "fdr"}:
        running = 1.0
        for rank in range(m - 1, -1, -1):
            idx = order[rank]
            running = min(running, p[idx] * m / (rank + 1))
            adjusted[idx] = min(running, 1.0)
    else:
        raise ValidationError(f"unknown adjustment method '{method}'")
    return adjusted.tolist()


# =============================================================================
# SECTION 22. CORRELATION AND COVARIANCE MODELLING
# =============================================================================


def sample_covariance(returns: Any, ddof: int = 1) -> np.ndarray:
    """Sample covariance matrix of an (observations x assets) return matrix."""
    x = as_matrix(returns, "returns", min_rows=2)
    return np.cov(x, rowvar=False, ddof=ddof).reshape(x.shape[1], x.shape[1])


def correlation_from_covariance(cov: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix."""
    c = as_matrix(cov, "covariance", square=True)
    sd = np.sqrt(np.diag(c))
    require(bool(np.all(sd > 0)), "covariance has a zero-variance asset")
    corr = c / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def covariance_from_correlation(corr: np.ndarray, vols: ArrayLike) -> np.ndarray:
    """Rebuild covariance from correlation and volatilities."""
    c = as_matrix(corr, "correlation", square=True)
    v = as_array(vols, "vols")
    require(len(v) == c.shape[0], "vols must match correlation dimensions")
    return c * np.outer(v, v)


def ewma_covariance(returns: Any, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics exponentially weighted covariance (most recent row last)."""
    x = as_matrix(returns, "returns", min_rows=2)
    ensure_in_range(lam, 0.0, 0.9999, "lambda")
    x = x - x.mean(axis=0)
    n = x.shape[0]
    weights = (1 - lam) * lam ** np.arange(n - 1, -1, -1)
    weights /= weights.sum()
    return (x * weights[:, None]).T @ x


def ledoit_wolf_shrinkage(returns: Any) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage towards a scaled identity.

    Returns the shrunk covariance and the shrinkage intensity.
    """
    x = as_matrix(returns, "returns", min_rows=3)
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    mu = np.trace(s) / p
    target = mu * np.eye(p)
    d2 = np.sum((s - target) ** 2)
    b_bar2 = sum(np.sum((np.outer(row, row) - s) ** 2) for row in xc) / n**2
    b2 = min(b_bar2, d2)
    delta = b2 / d2 if d2 > 0 else 0.0
    return delta * target + (1 - delta) * s, float(delta)


def constant_correlation_shrinkage(returns: Any) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2003) shrinkage towards the constant-correlation model."""
    x = as_matrix(returns, "returns", min_rows=3)
    n, p = x.shape
    require(p >= 2, "need at least two assets")
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    var = np.diag(s)
    sd = np.sqrt(var)
    corr = s / np.outer(sd, sd)
    r_bar = (corr.sum() - p) / (p * (p - 1))
    f = r_bar * np.outer(sd, sd)
    np.fill_diagonal(f, var)
    y2 = xc**2
    pi_mat = (y2.T @ y2) / n - s**2
    pi_hat = pi_mat.sum()
    term1 = ((xc**3).T @ xc) / n - var[:, None] * s
    theta_ii = term1
    theta_jj = term1.T
    rho_off = 0.0
    for i in range(p):
        for j in range(p):
            if i != j:
                rho_off += r_bar / 2 * (sd[j] / sd[i] * theta_ii[i, j] + sd[i] / sd[j] * theta_jj[i, j])
    rho_hat = np.trace(pi_mat) + rho_off
    gamma = np.sum((f - s) ** 2)
    kappa = (pi_hat - rho_hat) / gamma if gamma > 0 else 0.0
    delta = float(clamp(kappa / n, 0.0, 1.0))
    return delta * f + (1 - delta) * s, delta


def oracle_approximating_shrinkage(returns: Any) -> tuple[np.ndarray, float]:
    """Chen et al. OAS shrinkage towards scaled identity."""
    x = as_matrix(returns, "returns", min_rows=3)
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    mu = np.trace(s) / p
    alpha = np.mean(s**2)
    num = alpha + mu**2
    den = (n + 1) * (alpha - mu**2 / p)
    shrink = 1.0 if den == 0 else min(num / den, 1.0)
    return (1 - shrink) * s + shrink * mu * np.eye(p), float(shrink)


def rolling_correlation(x: ArrayLike, y: ArrayLike, window: int) -> np.ndarray:
    """Rolling Pearson correlation between two series."""
    a = pd.Series(as_array(x, "x", min_length=window))
    b = pd.Series(as_array(y, "y", min_length=window))
    require(len(a) == len(b), "series must have equal length")
    return a.rolling(window).corr(b).to_numpy()


def rank_correlation_matrix(returns: Any, method: str = "spearman") -> np.ndarray:
    """Spearman or Kendall correlation matrix."""
    frame = pd.DataFrame(as_matrix(returns, "returns", min_rows=3))
    require(method in {"spearman", "kendall"}, "method must be spearman or kendall")
    return frame.corr(method=method).to_numpy()


def exceedance_correlation(x: ArrayLike, y: ArrayLike, quantile: float = 0.1) -> dict[str, float]:
    """Correlation when both series are in their lower / upper tails."""
    a = as_array(x, "x", min_length=50)
    b = as_array(y, "y", min_length=50)
    ensure_same_length(a, b, names=["x", "y"])
    za, zb = zscore(a), zscore(b)
    lo_a, lo_b = np.quantile(za, quantile), np.quantile(zb, quantile)
    hi_a, hi_b = np.quantile(za, 1 - quantile), np.quantile(zb, 1 - quantile)
    down = (za <= lo_a) | (zb <= lo_b)
    up = (za >= hi_a) | (zb >= hi_b)

    def corr(mask: np.ndarray) -> float:
        return float(np.corrcoef(a[mask], b[mask])[0, 1]) if mask.sum() > 5 else float("nan")

    return {"overall": float(np.corrcoef(a, b)[0, 1]), "downside": corr(down), "upside": corr(up)}


def average_correlation(corr: np.ndarray) -> float:
    """Average pairwise correlation (off-diagonal mean)."""
    c = as_matrix(corr, "correlation", square=True)
    p = c.shape[0]
    require(p >= 2, "need at least two assets")
    return float((c.sum() - np.trace(c)) / (p * (p - 1)))


def correlation_clusters(corr: np.ndarray, labels: Sequence[str], threshold: float = 0.7) -> list[list[str]]:
    """Group assets whose correlation exceeds a threshold (connected components)."""
    c = as_matrix(corr, "correlation", square=True)
    require(len(labels) == c.shape[0], "labels must match correlation size")
    parent = list(range(len(labels)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if c[i, j] >= threshold:
                parent[find(i)] = find(j)
    groups: dict[int, list[str]] = defaultdict(list)
    for i, lab in enumerate(labels):
        groups[find(i)].append(lab)
    return sorted(groups.values(), key=len, reverse=True)


def principal_components(returns: Any, n_components: Optional[int] = None) -> dict[str, Any]:
    """PCA of a return matrix: eigenvalues, explained variance and loadings."""
    x = as_matrix(returns, "returns", min_rows=3)
    cov = np.cov(x, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = n_components or x.shape[1]
    explained = vals / vals.sum()
    return {
        "eigenvalues": vals[:k].tolist(),
        "explained_variance": explained[:k].tolist(),
        "cumulative_explained": np.cumsum(explained)[:k].tolist(),
        "loadings": vecs[:, :k].tolist(),
        "absorption_ratio": float(np.sum(vals[: max(1, x.shape[1] // 5)]) / vals.sum()),
    }


def random_matrix_denoise(corr: np.ndarray, n_obs: int) -> np.ndarray:
    """Marchenko-Pastur eigenvalue clipping to denoise a correlation matrix."""
    c = as_matrix(corr, "correlation", square=True)
    p = c.shape[0]
    q = n_obs / p
    require(q > 1, "observations must exceed the number of assets")
    lambda_max = (1 + math.sqrt(1 / q)) ** 2
    vals, vecs = np.linalg.eigh(c)
    noise = vals < lambda_max
    if noise.any():
        vals = vals.copy()
        vals[noise] = vals[noise].mean()
    out = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(out))
    out = out / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def dcc_correlation_path(x: ArrayLike, y: ArrayLike, a: float = 0.05, b: float = 0.93) -> np.ndarray:
    """Simplified DCC(1,1) conditional correlation path for two standardised series."""
    za, zb = zscore(x), zscore(y)
    require(len(za) == len(zb), "series must have equal length")
    require(a >= 0 and b >= 0 and a + b < 1, "DCC parameters must satisfy a + b < 1")
    qbar = np.corrcoef(za, zb)
    q = qbar.copy()
    out = np.empty(len(za))
    for t in range(len(za)):
        out[t] = q[0, 1] / math.sqrt(q[0, 0] * q[1, 1])
        e = np.array([za[t], zb[t]])
        q = (1 - a - b) * qbar + a * np.outer(e, e) + b * q
    return out


# =============================================================================
# SECTION 23. VOLATILITY ESTIMATION
# =============================================================================


def close_to_close_volatility(close: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Classic volatility of log returns, annualised."""
    r = log_returns(close)
    return float(r.std(ddof=1) * math.sqrt(periods_per_year(periods)))


def parkinson_volatility(high: ArrayLike, low: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Parkinson (1980) high-low range estimator."""
    h = as_array(high, "high", min_length=2)
    lo = as_array(low, "low", min_length=2)
    ensure_same_length(h, lo, names=["high", "low"])
    require(bool(np.all(h >= lo)) and bool(np.all(lo > 0)), "require high >= low > 0")
    hl = np.log(h / lo) ** 2
    return float(math.sqrt(hl.mean() / (4 * math.log(2)) * periods_per_year(periods)))


def garman_klass_volatility(open_: ArrayLike, high: ArrayLike, low: ArrayLike, close: ArrayLike,
                            periods: Union[int, str] = "daily") -> float:
    """Garman-Klass OHLC volatility estimator."""
    o, h, lo, c = (as_array(v, n, min_length=2) for v, n in
                   ((open_, "open"), (high, "high"), (low, "low"), (close, "close")))
    ensure_same_length(o, h, lo, c, names=["open", "high", "low", "close"])
    term = 0.5 * np.log(h / lo) ** 2 - (2 * math.log(2) - 1) * np.log(c / o) ** 2
    return float(math.sqrt(term.mean() * periods_per_year(periods)))


def rogers_satchell_volatility(open_: ArrayLike, high: ArrayLike, low: ArrayLike, close: ArrayLike,
                               periods: Union[int, str] = "daily") -> float:
    """Rogers-Satchell drift-independent estimator."""
    o, h, lo, c = (as_array(v, n, min_length=2) for v, n in
                   ((open_, "open"), (high, "high"), (low, "low"), (close, "close")))
    term = np.log(h / c) * np.log(h / o) + np.log(lo / c) * np.log(lo / o)
    return float(math.sqrt(max(term.mean(), 0.0) * periods_per_year(periods)))


def yang_zhang_volatility(open_: ArrayLike, high: ArrayLike, low: ArrayLike, close: ArrayLike,
                          periods: Union[int, str] = "daily") -> float:
    """Yang-Zhang estimator combining overnight, open-close and RS components."""
    o, h, lo, c = (as_array(v, n, min_length=3) for v, n in
                   ((open_, "open"), (high, "high"), (low, "low"), (close, "close")))
    n = len(c) - 1
    overnight = np.log(o[1:] / c[:-1])
    open_close = np.log(c[1:] / o[1:])
    rs = (np.log(h[1:] / c[1:]) * np.log(h[1:] / o[1:]) + np.log(lo[1:] / c[1:]) * np.log(lo[1:] / o[1:]))
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var = overnight.var(ddof=1) + k * open_close.var(ddof=1) + (1 - k) * rs.mean()
    return float(math.sqrt(max(var, 0.0) * periods_per_year(periods)))


def ewma_volatility(returns: ArrayLike, lam: float = 0.94, periods: Union[int, str] = "daily") -> np.ndarray:
    """RiskMetrics EWMA conditional volatility path (annualised)."""
    r = as_array(returns, "returns", min_length=2)
    var = np.empty(len(r))
    var[0] = r[: min(30, len(r))].var(ddof=1) if len(r) > 2 else r[0] ** 2
    for t in range(1, len(r)):
        var[t] = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(var * periods_per_year(periods))


def rolling_volatility(returns: ArrayLike, window: int = 21, periods: Union[int, str] = "daily") -> np.ndarray:
    """Rolling annualised volatility."""
    s = pd.Series(as_array(returns, "returns", min_length=window))
    return (s.rolling(window).std(ddof=1) * math.sqrt(periods_per_year(periods))).to_numpy()


def realized_volatility(intraday_returns: ArrayLike, periods: Union[int, str] = "daily") -> float:
    """Realised volatility from high-frequency returns of a single period."""
    r = as_array(intraday_returns, "intraday_returns")
    return float(math.sqrt(np.sum(r**2) * periods_per_year(periods)))


def volatility_cone(returns: ArrayLike, windows: Sequence[int] = (10, 21, 63, 126, 252),
                    periods: Union[int, str] = "daily") -> list[dict[str, float]]:
    """Distribution of rolling volatility across horizons (vol cone)."""
    r = as_array(returns, "returns")
    rows = []
    for w in windows:
        if len(r) < w + 5:
            continue
        rv = rolling_volatility(r, w, periods)
        rv = rv[np.isfinite(rv)]
        rows.append({
            "window": w,
            "min": float(rv.min()),
            "p25": float(np.quantile(rv, 0.25)),
            "median": float(np.median(rv)),
            "p75": float(np.quantile(rv, 0.75)),
            "max": float(rv.max()),
            "current": float(rv[-1]),
        })
    return rows


def volatility_regime(returns: ArrayLike, short: int = 21, long: int = 252) -> dict[str, Any]:
    """Compare short-term with long-term volatility to label the regime."""
    r = as_array(returns, "returns", min_length=short + 1)
    short_vol = float(r[-short:].std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    long_window = r[-long:] if len(r) >= long else r
    long_vol = float(long_window.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    ratio = safe_divide(short_vol, long_vol)
    if ratio > 1.5:
        regime = "stressed"
    elif ratio > 1.15:
        regime = "elevated"
    elif ratio < 0.75:
        regime = "calm"
    else:
        regime = "normal"
    return {"short_vol": short_vol, "long_vol": long_vol, "ratio": ratio, "regime": regime}


def volatility_term_structure(implied_vols: Mapping[float, float]) -> dict[str, Any]:
    """Shape analysis of an implied volatility term structure."""
    tenors = sorted(implied_vols)
    require(len(tenors) >= 2, "need at least two tenors")
    vols = [implied_vols[t] for t in tenors]
    slope = (vols[-1] - vols[0]) / (tenors[-1] - tenors[0])
    shape = "contango (upward sloping)" if slope > 0.001 else "backwardation (inverted)" if slope < -0.001 else "flat"
    forward_vars = []
    for i in range(1, len(tenors)):
        t0, t1 = tenors[i - 1], tenors[i]
        fv = (vols[i] ** 2 * t1 - vols[i - 1] ** 2 * t0) / (t1 - t0)
        forward_vars.append({"from": t0, "to": t1, "forward_vol": math.sqrt(fv) if fv > 0 else float("nan")})
    return {"tenors": tenors, "vols": vols, "slope": slope, "shape": shape, "forward_vols": forward_vars}


def volatility_targeting_leverage(returns: ArrayLike, target_vol: float = 0.10, window: int = 63,
                                  max_leverage: float = 3.0) -> np.ndarray:
    """Leverage path that scales exposure to hit a target volatility (lagged one period)."""
    vol = rolling_volatility(returns, window)
    lev = np.where(np.isfinite(vol) & (vol > 0), target_vol / vol, 1.0)
    lev = np.clip(lev, 0.0, max_leverage)
    return np.concatenate([[1.0], lev[:-1]])
