"""
FinvestIQ Core Engine
=====================

The central computational library of the FinvestIQ platform.

This module contains the financial intelligence engine, the quantitative
research engine, the portfolio optimization engine, the risk management
engine, market intelligence analytics, the AI financial research assistant
and the enterprise services that the HTTP API and background workers build
upon.

The module is organised in numbered sections.  Each section is
self-contained and depends only on sections that come before it, which
keeps the dependency graph acyclic and makes the file navigable:

    1.  Foundations: exceptions, constants and validation
    2.  Numeric utilities and day-count conventions
    3.  Time value of money
    4.  Financial statement data model
    5.  Horizontal and vertical analysis
    6.  Financial ratio library
    7.  DuPont analysis
    8.  Cash flow analysis
    9.  Earnings quality and distress models
    10. Cost of capital
    11. Discounted cash flow valuation
    12. Dividend discount models
    13. Comparable company valuation
    14. Enterprise value
    15. Free cash flow modelling
    16. Residual income and economic value added
    17. Fixed income analytics
    18. Option pricing
    19. Descriptive statistics and returns
    20. Probability distributions
    21. Statistical hypothesis testing
    22. Correlation and covariance modelling
    23. Volatility estimation
    24. Monte Carlo and geometric Brownian motion
    25. Advanced stochastic processes
    26. Regression analysis
    27. ARIMA modelling
    28. GARCH modelling
    29. Time-series utilities and smoothing
    30. Scenario and sensitivity analysis
    31. Backtesting engine
    32. Strategy library
    33. Walk-forward optimisation
    34. Portfolio foundations
    35. Mean-variance optimisation
    36. Efficient frontier
    37. Alternative portfolio construction
    38. Black-Litterman
    39. Asset allocation and rebalancing
    40. Performance metrics
    41. Performance attribution
    42. Benchmark comparison
    43. Value at Risk and expected shortfall
    44. VaR backtesting
    45. Drawdown analytics
    46. Stress testing
    47. Liquidity risk
    48. Market risk
    49. Concentration risk
    50. Exposure analysis
    51. Risk reporting
    52. Technical indicators: trend and momentum
    53. Technical indicators: volatility and volume
    54. Trend and regime detection
    55. Equity market analysis
    56. Foreign exchange analysis
    57. Cryptocurrency analysis
    58. Commodity analysis
    59. Market volatility monitoring
    60. Market data providers
    61. Financial natural language processing
    62. Financial metric extraction
    63. Earnings report summarisation
    64. Financial anomaly detection
    65. Company comparison
    66. Natural language financial queries
    67. Automated research reports
    68. Analytical explanations
    69. Access control
    70. Audit and notifications
    71. Report generation
    72. Workflow orchestration and caching
    73. Platform facade

All monetary quantities are plain floats in a single currency unless a
function documents otherwise.  Rates are decimals (0.05 means 5%).
Return series are simple (arithmetic) periodic returns unless noted.
"""

from __future__ import annotations

import bisect
import calendar
import dataclasses
import datetime as _dt
import enum
import functools
import hashlib
import heapq
import itertools
import json
import logging
import math
import re
import statistics
import threading
import time
import uuid
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Union,
)

import numpy as np
import pandas as pd
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sstats

logger = logging.getLogger("finvestiq.core")

ArrayLike = Union[Sequence[float], np.ndarray, pd.Series]
Number = Union[int, float]


# =============================================================================
# SECTION 1. FOUNDATIONS: EXCEPTIONS, CONSTANTS AND VALIDATION
# =============================================================================


class FinvestIQError(Exception):
    """Base class for every error raised by the FinvestIQ engine."""

    code: str = "finvestiq_error"

    def __init__(self, message: str, *, details: Optional[dict] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        """Serialise the error for API responses."""
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


class ValidationError(FinvestIQError):
    """Raised when an input fails validation."""

    code = "validation_error"


class InsufficientDataError(FinvestIQError):
    """Raised when there is not enough data to compute a result."""

    code = "insufficient_data"


class ConvergenceError(FinvestIQError):
    """Raised when an iterative solver fails to converge."""

    code = "convergence_error"


class OptimizationError(FinvestIQError):
    """Raised when a portfolio optimisation problem cannot be solved."""

    code = "optimization_error"


class PermissionDenied(FinvestIQError):
    """Raised when an actor lacks the permission for an action."""

    code = "permission_denied"


class NotFoundError(FinvestIQError):
    """Raised when a requested entity does not exist."""

    code = "not_found"


class QueryParseError(FinvestIQError):
    """Raised when a natural language query cannot be understood."""

    code = "query_parse_error"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRADING_DAYS_PER_YEAR = 252
CALENDAR_DAYS_PER_YEAR = 365
WEEKS_PER_YEAR = 52
MONTHS_PER_YEAR = 12
QUARTERS_PER_YEAR = 4
CRYPTO_DAYS_PER_YEAR = 365
EPSILON = 1e-12
DEFAULT_RISK_FREE_RATE = 0.04
DEFAULT_CONFIDENCE = 0.95
MAX_ITERATIONS = 10_000

PERIODS_PER_YEAR: dict[str, int] = {
    "daily": TRADING_DAYS_PER_YEAR,
    "weekly": WEEKS_PER_YEAR,
    "monthly": MONTHS_PER_YEAR,
    "quarterly": QUARTERS_PER_YEAR,
    "annual": 1,
    "crypto_daily": CRYPTO_DAYS_PER_YEAR,
}


def periods_per_year(frequency: Union[str, int]) -> int:
    """Translate a frequency label (or integer) into periods per year.

    >>> periods_per_year("monthly")
    12
    """
    if isinstance(frequency, (int, np.integer)):
        if frequency <= 0:
            raise ValidationError("frequency must be positive")
        return int(frequency)
    key = str(frequency).strip().lower()
    if key not in PERIODS_PER_YEAR:
        raise ValidationError(
            f"unknown frequency '{frequency}'",
            details={"allowed": sorted(PERIODS_PER_YEAR)},
        )
    return PERIODS_PER_YEAR[key]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def require(condition: bool, message: str, **details: Any) -> None:
    """Raise :class:`ValidationError` when ``condition`` is false."""
    if not condition:
        raise ValidationError(message, details=details or None)


def ensure_finite(value: float, name: str = "value") -> float:
    """Return ``value`` as float, rejecting NaN and infinities."""
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric") from exc
    if not math.isfinite(out):
        raise ValidationError(f"{name} must be finite", details={"value": str(value)})
    return out


def ensure_positive(value: float, name: str = "value", *, allow_zero: bool = False) -> float:
    """Validate that ``value`` is positive (or non-negative)."""
    out = ensure_finite(value, name)
    if allow_zero:
        require(out >= 0, f"{name} must be non-negative", value=out)
    else:
        require(out > 0, f"{name} must be positive", value=out)
    return out


def ensure_probability(value: float, name: str = "probability") -> float:
    """Validate that ``value`` lies strictly between 0 and 1."""
    out = ensure_finite(value, name)
    require(0.0 < out < 1.0, f"{name} must lie strictly between 0 and 1", value=out)
    return out


def ensure_in_range(
    value: float,
    low: float,
    high: float,
    name: str = "value",
) -> float:
    """Validate that ``low <= value <= high``."""
    out = ensure_finite(value, name)
    require(low <= out <= high, f"{name} must lie in [{low}, {high}]", value=out)
    return out


def ensure_int(value: Any, name: str = "value", *, minimum: Optional[int] = None) -> int:
    """Coerce ``value`` to int and enforce an optional minimum."""
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be an integer") from exc
    if out != value and not isinstance(value, (str, np.integer)):
        if isinstance(value, float) and not value.is_integer():
            raise ValidationError(f"{name} must be a whole number")
    if minimum is not None:
        require(out >= minimum, f"{name} must be at least {minimum}", value=out)
    return out


def as_array(
    values: ArrayLike,
    name: str = "values",
    *,
    min_length: int = 1,
    allow_nan: bool = False,
) -> np.ndarray:
    """Convert a sequence into a 1-D float array with validation."""
    if isinstance(values, pd.Series):
        arr = values.to_numpy(dtype=float)
    else:
        try:
            arr = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name} must contain only numbers") from exc
    if arr.ndim == 0:
        arr = arr.reshape(1)
    require(arr.ndim == 1, f"{name} must be one-dimensional", ndim=int(arr.ndim))
    if not allow_nan:
        require(bool(np.all(np.isfinite(arr))), f"{name} contains NaN or infinite values")
    if arr.size < min_length:
        raise InsufficientDataError(
            f"{name} needs at least {min_length} observations",
            details={"received": int(arr.size)},
        )
    return arr


def as_matrix(
    values: Any,
    name: str = "matrix",
    *,
    square: bool = False,
    min_rows: int = 1,
) -> np.ndarray:
    """Convert input into a 2-D float array with validation."""
    if isinstance(values, pd.DataFrame):
        mat = values.to_numpy(dtype=float)
    else:
        try:
            mat = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name} must contain only numbers") from exc
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    require(mat.ndim == 2, f"{name} must be two-dimensional")
    require(bool(np.all(np.isfinite(mat))), f"{name} contains NaN or infinite values")
    if mat.shape[0] < min_rows:
        raise InsufficientDataError(
            f"{name} needs at least {min_rows} rows",
            details={"received": int(mat.shape[0])},
        )
    if square:
        require(mat.shape[0] == mat.shape[1], f"{name} must be square", shape=list(mat.shape))
    return mat


def ensure_same_length(*arrays: np.ndarray, names: Optional[Sequence[str]] = None) -> int:
    """Validate that all arrays share the same length and return it."""
    lengths = [len(a) for a in arrays]
    if len(set(lengths)) > 1:
        raise ValidationError(
            "inputs must have the same length",
            details={"lengths": dict(zip(names or range(len(lengths)), lengths))},
        )
    return lengths[0] if lengths else 0


def ensure_symmetric_psd(matrix: np.ndarray, name: str = "covariance", tol: float = 1e-8) -> np.ndarray:
    """Validate that a matrix is symmetric positive semi-definite."""
    mat = as_matrix(matrix, name, square=True)
    require(np.allclose(mat, mat.T, atol=1e-8), f"{name} must be symmetric")
    eigvals = np.linalg.eigvalsh((mat + mat.T) / 2.0)
    require(
        float(eigvals.min()) >= -tol * max(1.0, float(abs(eigvals).max())),
        f"{name} must be positive semi-definite",
        min_eigenvalue=float(eigvals.min()),
    )
    return mat


def ensure_weights(
    weights: ArrayLike,
    *,
    n_assets: Optional[int] = None,
    sum_to_one: bool = True,
    long_only: bool = False,
    tol: float = 1e-6,
) -> np.ndarray:
    """Validate a portfolio weight vector."""
    w = as_array(weights, "weights")
    if n_assets is not None:
        require(len(w) == n_assets, "weights length must match number of assets",
                expected=n_assets, received=len(w))
    if sum_to_one:
        require(abs(w.sum() - 1.0) <= tol, "weights must sum to 1", total=float(w.sum()))
    if long_only:
        require(bool(np.all(w >= -tol)), "weights must be non-negative for long-only portfolios")
    return w


def clean_series(values: ArrayLike, *, method: str = "drop") -> np.ndarray:
    """Remove or fill missing values in a numeric series.

    ``method`` may be ``drop`` (remove NaNs), ``ffill`` (carry forward),
    ``zero`` (replace with 0) or ``mean`` (replace with the mean).
    """
    arr = np.asarray(values, dtype=float)
    mask = np.isfinite(arr)
    if method == "drop":
        return arr[mask]
    if method == "zero":
        out = arr.copy()
        out[~mask] = 0.0
        return out
    if method == "mean":
        out = arr.copy()
        out[~mask] = float(arr[mask].mean()) if mask.any() else 0.0
        return out
    if method == "ffill":
        out = arr.copy()
        last = np.nan
        for i, v in enumerate(out):
            if math.isfinite(v):
                last = v
            else:
                out[i] = last
        return out[np.isfinite(out)] if not math.isfinite(out[0]) else out
    raise ValidationError(f"unknown cleaning method '{method}'")


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas / dataclass objects to JSON types."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (_dt.date, _dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, pd.Series):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, pd.DataFrame):
        return [
            {str(k): to_jsonable(v) for k, v in row.items()}
            for row in obj.reset_index().to_dict(orient="records")
        ]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset, deque)):
        return [to_jsonable(x) for x in obj]
    if hasattr(obj, "to_dict"):
        return to_jsonable(obj.to_dict())
    return str(obj)


@dataclass
class ResultBase:
    """Mixin giving result dataclasses a uniform ``to_dict``."""

    def to_dict(self) -> dict:
        return {f.name: to_jsonable(getattr(self, f.name)) for f in dataclasses.fields(self)}


# =============================================================================
# SECTION 2. NUMERIC UTILITIES AND DAY-COUNT CONVENTIONS
# =============================================================================


def safe_divide(numerator: float, denominator: float, default: float = float("nan")) -> float:
    """Divide two numbers, returning ``default`` when the denominator is ~0."""
    try:
        num = float(numerator)
        den = float(denominator)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num) or not math.isfinite(den) or abs(den) < EPSILON:
        return default
    return num / den


def pct_change(current: float, previous: float) -> float:
    """Percentage change from ``previous`` to ``current``.

    Uses the absolute value of the base so that a move from -100 to -50
    is reported as an improvement (+50%).
    """
    if previous is None or current is None:
        return float("nan")
    return safe_divide(float(current) - float(previous), abs(float(previous)))


def cagr(begin_value: float, end_value: float, years: float) -> float:
    """Compound annual growth rate between two values."""
    ensure_positive(years, "years")
    if begin_value <= 0 or end_value <= 0:
        raise ValidationError("CAGR requires positive begin and end values")
    return (end_value / begin_value) ** (1.0 / years) - 1.0


def round_to(value: float, digits: int = 4) -> float:
    """Round a value while passing NaN through untouched."""
    if value is None or not math.isfinite(value):
        return value
    return round(float(value), digits)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    return max(low, min(high, value))


def is_close(a: float, b: float, rel: float = 1e-9, abs_tol: float = 1e-12) -> bool:
    """Float comparison helper used by the test suite and validators."""
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def annualize_return(periodic_return: float, periods: int) -> float:
    """Geometrically annualise a periodic return."""
    return (1.0 + periodic_return) ** periods - 1.0


def deannualize_return(annual_return: float, periods: int) -> float:
    """Convert an annual return into an equivalent periodic return."""
    return (1.0 + annual_return) ** (1.0 / periods) - 1.0


def annualize_volatility(periodic_vol: float, periods: int) -> float:
    """Scale periodic volatility to annual using the square-root-of-time rule."""
    return periodic_vol * math.sqrt(periods)


def effective_annual_rate(nominal_rate: float, compounding: int) -> float:
    """Effective annual rate from a nominal rate compounded ``m`` times."""
    ensure_int(compounding, "compounding", minimum=1)
    return (1.0 + nominal_rate / compounding) ** compounding - 1.0


def nominal_rate_from_effective(effective_rate: float, compounding: int) -> float:
    """Nominal annual rate that produces ``effective_rate``."""
    ensure_int(compounding, "compounding", minimum=1)
    return compounding * ((1.0 + effective_rate) ** (1.0 / compounding) - 1.0)


def continuous_to_discrete(rate: float) -> float:
    """Convert a continuously compounded rate into an annual effective rate."""
    return math.exp(rate) - 1.0


def discrete_to_continuous(rate: float) -> float:
    """Convert an annual effective rate into a continuously compounded rate."""
    require(rate > -1.0, "rate must be greater than -100%")
    return math.log1p(rate)


def real_rate(nominal: float, inflation: float) -> float:
    """Fisher equation: exact real rate from nominal rate and inflation."""
    return (1.0 + nominal) / (1.0 + inflation) - 1.0


def weighted_average(values: ArrayLike, weights: ArrayLike) -> float:
    """Weighted arithmetic mean."""
    v = as_array(values, "values")
    w = as_array(weights, "weights")
    ensure_same_length(v, w, names=["values", "weights"])
    total = w.sum()
    require(abs(total) > EPSILON, "weights must not sum to zero")
    return float(np.dot(v, w) / total)


def geometric_mean(values: ArrayLike) -> float:
    """Geometric mean of strictly positive values."""
    arr = as_array(values)
    require(bool(np.all(arr > 0)), "geometric mean requires positive values")
    return float(np.exp(np.mean(np.log(arr))))


def harmonic_mean(values: ArrayLike) -> float:
    """Harmonic mean of strictly positive values (used for P/E averages)."""
    arr = as_array(values)
    require(bool(np.all(arr > 0)), "harmonic mean requires positive values")
    return float(len(arr) / np.sum(1.0 / arr))


def winsorize(values: ArrayLike, lower: float = 0.01, upper: float = 0.99) -> np.ndarray:
    """Clip a series at its lower / upper quantiles."""
    arr = as_array(values)
    require(0 <= lower < upper <= 1, "quantiles must satisfy 0 <= lower < upper <= 1")
    lo, hi = np.quantile(arr, [lower, upper])
    return np.clip(arr, lo, hi)


def zscore(values: ArrayLike, ddof: int = 1) -> np.ndarray:
    """Standardise a series to zero mean and unit variance."""
    arr = as_array(values, min_length=2)
    sd = arr.std(ddof=ddof)
    if sd < EPSILON:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / sd


def rank_percentile(values: ArrayLike) -> np.ndarray:
    """Percentile rank (0-1) of each element using average ranks."""
    arr = as_array(values)
    if arr.size == 1:
        return np.array([0.5])
    ranks = sstats.rankdata(arr, method="average")
    return (ranks - 1) / (arr.size - 1)


def rolling_apply(values: ArrayLike, window: int, func: Callable[[np.ndarray], float]) -> np.ndarray:
    """Apply ``func`` over a trailing window; leading values are NaN."""
    arr = np.asarray(values, dtype=float)
    ensure_int(window, "window", minimum=1)
    out = np.full(arr.shape, np.nan)
    for i in range(window - 1, len(arr)):
        out[i] = func(arr[i - window + 1 : i + 1])
    return out


def linear_interpolate(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Piecewise linear interpolation with flat extrapolation."""
    require(len(xs) == len(ys) and len(xs) > 0, "xs and ys must be non-empty and equal length")
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    idx = bisect.bisect_right(xs, x)
    x0, x1 = xs[idx - 1], xs[idx]
    y0, y1 = ys[idx - 1], ys[idx]
    return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))


def nearest_psd(matrix: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone by clipping eigenvalues."""
    mat = as_matrix(matrix, square=True)
    sym = (mat + mat.T) / 2.0
    vals, vecs = np.linalg.eigh(sym)
    vals = np.clip(vals, epsilon, None)
    out = vecs @ np.diag(vals) @ vecs.T
    return (out + out.T) / 2.0


def bisection(
    func: Callable[[float], float],
    low: float,
    high: float,
    *,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> float:
    """Robust root finder used when Newton-type methods may fail."""
    f_low = func(low)
    f_high = func(high)
    if f_low == 0:
        return low
    if f_high == 0:
        return high
    if f_low * f_high > 0:
        raise ConvergenceError("root is not bracketed", details={"low": low, "high": high})
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        f_mid = func(mid)
        if abs(f_mid) < tol or (high - low) / 2 < tol:
            return mid
        if f_low * f_mid < 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid
    raise ConvergenceError("bisection did not converge")


def newton_raphson(
    func: Callable[[float], float],
    derivative: Callable[[float], float],
    x0: float,
    *,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Newton-Raphson iteration raising :class:`ConvergenceError` on failure."""
    x = x0
    for _ in range(max_iter):
        fx = func(x)
        dfx = derivative(x)
        if abs(dfx) < EPSILON:
            raise ConvergenceError("zero derivative encountered", details={"x": x})
        step = fx / dfx
        x -= step
        if abs(step) < tol:
            return x
    raise ConvergenceError("Newton-Raphson did not converge", details={"last": x})


# ---------------------------------------------------------------------------
# Dates and day counts
# ---------------------------------------------------------------------------


class DayCount(str, enum.Enum):
    """Supported day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365F"
    ACT_ACT = "ACT/ACT"
    THIRTY_360 = "30/360"


def parse_date(value: Union[str, _dt.date, _dt.datetime]) -> _dt.date:
    """Parse ISO formatted strings into :class:`datetime.date`."""
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    try:
        return _dt.date.fromisoformat(str(value)[:10])
    except ValueError as exc:
        raise ValidationError(f"invalid date '{value}'") from exc


def year_fraction(
    start: Union[str, _dt.date],
    end: Union[str, _dt.date],
    convention: Union[DayCount, str] = DayCount.ACT_365,
) -> float:
    """Year fraction between two dates under a day-count convention."""
    d1, d2 = parse_date(start), parse_date(end)
    conv = DayCount(convention)
    if conv is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if conv is DayCount.ACT_365:
        return (d2 - d1).days / 365.0
    if conv is DayCount.THIRTY_360:
        day1 = min(d1.day, 30)
        day2 = d2.day
        if day1 == 30 and day2 == 31:
            day2 = 30
        return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)) / 360.0
    # ACT/ACT ISDA: split by calendar year
    if d1 == d2:
        return 0.0
    sign = 1.0
    if d2 < d1:
        d1, d2, sign = d2, d1, -1.0
    total = 0.0
    current = d1
    while current.year < d2.year:
        year_end = _dt.date(current.year + 1, 1, 1)
        days_in_year = 366 if calendar.isleap(current.year) else 365
        total += (year_end - current).days / days_in_year
        current = year_end
    days_in_year = 366 if calendar.isleap(d2.year) else 365
    total += (d2 - current).days / days_in_year
    return sign * total


def add_months(date: _dt.date, months: int) -> _dt.date:
    """Add calendar months, clamping the day to the month length."""
    month_index = date.month - 1 + months
    year = date.year + month_index // 12
    month = month_index % 12 + 1
    day = min(date.day, calendar.monthrange(year, month)[1])
    return _dt.date(year, month, day)


def is_business_day(date: _dt.date, holidays: Optional[set] = None) -> bool:
    """True for weekdays that are not in ``holidays``."""
    return date.weekday() < 5 and (not holidays or date not in holidays)


def business_days_between(start: _dt.date, end: _dt.date, holidays: Optional[set] = None) -> int:
    """Count business days in ``[start, end)``."""
    count = 0
    current = start
    step = _dt.timedelta(days=1)
    while current < end:
        if is_business_day(current, holidays):
            count += 1
        current += step
    return count


def business_day_range(start: _dt.date, periods: int, holidays: Optional[set] = None) -> list[_dt.date]:
    """Generate ``periods`` consecutive business days starting at ``start``."""
    out: list[_dt.date] = []
    current = start
    while len(out) < periods:
        if is_business_day(current, holidays):
            out.append(current)
        current += _dt.timedelta(days=1)
    return out


def coupon_schedule(
    issue: _dt.date,
    maturity: _dt.date,
    frequency: int = 2,
) -> list[_dt.date]:
    """Generate coupon dates backwards from maturity."""
    ensure_int(frequency, "frequency", minimum=1)
    require(maturity > issue, "maturity must be after issue")
    months = 12 // frequency
    dates = []
    current = maturity
    while current > issue:
        dates.append(current)
        current = add_months(current, -months)
    return sorted(dates)


# =============================================================================
# SECTION 3. TIME VALUE OF MONEY
# =============================================================================


def future_value(present_value: float, rate: float, periods: float) -> float:
    """Future value of a lump sum."""
    return present_value * (1.0 + rate) ** periods


def present_value(future_value_: float, rate: float, periods: float) -> float:
    """Present value of a lump sum."""
    require(rate > -1.0, "rate must be greater than -100%")
    return future_value_ / (1.0 + rate) ** periods


def discount_factor(rate: float, periods: float, *, continuous: bool = False) -> float:
    """Discount factor for a given rate and horizon."""
    if continuous:
        return math.exp(-rate * periods)
    return 1.0 / (1.0 + rate) ** periods


def pv_annuity(payment: float, rate: float, periods: int, *, due: bool = False) -> float:
    """Present value of an ordinary annuity (or annuity due)."""
    ensure_int(periods, "periods", minimum=0)
    if abs(rate) < EPSILON:
        value = payment * periods
    else:
        value = payment * (1.0 - (1.0 + rate) ** (-periods)) / rate
    return value * (1.0 + rate) if due else value


def fv_annuity(payment: float, rate: float, periods: int, *, due: bool = False) -> float:
    """Future value of an ordinary annuity (or annuity due)."""
    ensure_int(periods, "periods", minimum=0)
    if abs(rate) < EPSILON:
        value = payment * periods
    else:
        value = payment * ((1.0 + rate) ** periods - 1.0) / rate
    return value * (1.0 + rate) if due else value


def pv_growing_annuity(payment: float, rate: float, growth: float, periods: int) -> float:
    """Present value of an annuity growing at ``growth`` per period."""
    ensure_int(periods, "periods", minimum=0)
    if abs(rate - growth) < EPSILON:
        return payment * periods / (1.0 + rate)
    return payment / (rate - growth) * (1.0 - ((1.0 + growth) / (1.0 + rate)) ** periods)


def pv_perpetuity(payment: float, rate: float, growth: float = 0.0) -> float:
    """Present value of a (growing) perpetuity paid at the end of period one."""
    require(rate > growth, "rate must exceed growth for a perpetuity", rate=rate, growth=growth)
    return payment / (rate - growth)


def annuity_payment(principal: float, rate: float, periods: int) -> float:
    """Level payment that amortises ``principal`` over ``periods``."""
    ensure_int(periods, "periods", minimum=1)
    if abs(rate) < EPSILON:
        return principal / periods
    return principal * rate / (1.0 - (1.0 + rate) ** (-periods))


def npv(rate: float, cash_flows: ArrayLike, *, t0: bool = True) -> float:
    """Net present value.

    When ``t0`` is true (the default) the first cash flow occurs today and is
    not discounted, matching the convention used in corporate finance
    textbooks (and differing from spreadsheet NPV which discounts it).
    """
    cfs = as_array(cash_flows, "cash_flows")
    require(rate > -1.0, "rate must be greater than -100%")
    start = 0 if t0 else 1
    periods = np.arange(start, start + len(cfs))
    return float(np.sum(cfs / (1.0 + rate) ** periods))


def _npv_derivative(rate: float, cfs: np.ndarray) -> float:
    periods = np.arange(len(cfs))
    return float(np.sum(-periods * cfs / (1.0 + rate) ** (periods + 1)))


def irr(cash_flows: ArrayLike, guess: float = 0.1) -> float:
    """Internal rate of return.

    Tries Newton-Raphson from ``guess`` first and falls back to a bracketing
    search over a wide interval.  Requires at least one sign change.
    """
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    signs = np.sign(cfs[cfs != 0])
    require(bool(np.any(signs > 0)) and bool(np.any(signs < 0)),
            "IRR requires at least one positive and one negative cash flow")
    try:
        result = newton_raphson(lambda r: npv(r, cfs), lambda r: _npv_derivative(r, cfs), guess)
        if result > -1.0 and math.isfinite(result):
            return result
    except ConvergenceError:
        pass
    grid = np.concatenate([np.linspace(-0.99, 1.0, 400), np.linspace(1.0, 100.0, 400)])
    values = [npv(r, cfs) for r in grid]
    for i in range(len(grid) - 1):
        if values[i] == 0:
            return float(grid[i])
        if values[i] * values[i + 1] < 0:
            return bisection(lambda r: npv(r, cfs), float(grid[i]), float(grid[i + 1]))
    raise ConvergenceError("IRR could not be determined")


def multiple_irrs(cash_flows: ArrayLike) -> list[float]:
    """Return every IRR found on a dense grid (non-conventional cash flows)."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    grid = np.linspace(-0.99, 5.0, 3000)
    values = np.array([npv(r, cfs) for r in grid])
    roots: list[float] = []
    for i in range(len(grid) - 1):
        if values[i] * values[i + 1] < 0:
            roots.append(round(bisection(lambda r: npv(r, cfs), float(grid[i]), float(grid[i + 1])), 10))
    return roots


def mirr(cash_flows: ArrayLike, finance_rate: float, reinvest_rate: float) -> float:
    """Modified internal rate of return."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    n = len(cfs) - 1
    negatives = np.where(cfs < 0, cfs, 0.0)
    positives = np.where(cfs > 0, cfs, 0.0)
    pv_neg = abs(sum(negatives[t] / (1.0 + finance_rate) ** t for t in range(n + 1)))
    fv_pos = sum(positives[t] * (1.0 + reinvest_rate) ** (n - t) for t in range(n + 1))
    require(pv_neg > 0 and fv_pos > 0, "MIRR requires both inflows and outflows")
    return (fv_pos / pv_neg) ** (1.0 / n) - 1.0


def xnpv(rate: float, cash_flows: ArrayLike, dates: Sequence[Union[str, _dt.date]]) -> float:
    """NPV for irregularly spaced cash flows (ACT/365)."""
    cfs = as_array(cash_flows, "cash_flows")
    require(len(dates) == len(cfs), "dates and cash_flows must have equal length")
    parsed = [parse_date(d) for d in dates]
    t0 = parsed[0]
    return float(sum(cf / (1.0 + rate) ** ((d - t0).days / 365.0) for cf, d in zip(cfs, parsed)))


def xirr(cash_flows: ArrayLike, dates: Sequence[Union[str, _dt.date]], guess: float = 0.1) -> float:
    """IRR for irregularly spaced cash flows."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    require(bool(np.any(cfs > 0)) and bool(np.any(cfs < 0)), "XIRR needs inflows and outflows")
    func = lambda r: xnpv(r, cfs, dates)  # noqa: E731
    try:
        root = sopt.newton(func, guess, maxiter=200)
        if root > -1.0 and math.isfinite(root):
            return float(root)
    except (RuntimeError, OverflowError):
        pass
    return float(sopt.brentq(func, -0.9999, 100.0))


def payback_period(cash_flows: ArrayLike) -> float:
    """Simple payback period with linear interpolation within the year."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    cumulative = np.cumsum(cfs)
    if cumulative[-1] < 0:
        return float("inf")
    for t in range(1, len(cfs)):
        if cumulative[t] >= 0 > cumulative[t - 1]:
            return (t - 1) + (-cumulative[t - 1]) / cfs[t]
    return 0.0


def discounted_payback_period(cash_flows: ArrayLike, rate: float) -> float:
    """Payback period computed on discounted cash flows."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    discounted = cfs / (1.0 + rate) ** np.arange(len(cfs))
    return payback_period(discounted)


def profitability_index(rate: float, cash_flows: ArrayLike) -> float:
    """PV of future cash flows divided by the initial investment."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    require(cfs[0] < 0, "first cash flow must be the (negative) investment")
    return npv(rate, np.concatenate([[0.0], cfs[1:]])) / abs(cfs[0])


def equivalent_annual_annuity(rate: float, cash_flows: ArrayLike) -> float:
    """Convert a project NPV into a level annual amount (EAA)."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    n = len(cfs) - 1
    return npv(rate, cfs) * rate / (1.0 - (1.0 + rate) ** (-n)) if rate else npv(rate, cfs) / n


@dataclass
class AmortizationRow(ResultBase):
    period: int
    payment: float
    interest: float
    principal: float
    balance: float


def amortization_schedule(
    principal: float,
    annual_rate: float,
    years: float,
    payments_per_year: int = 12,
    extra_payment: float = 0.0,
) -> list[AmortizationRow]:
    """Loan amortisation schedule with optional extra principal payments."""
    ensure_positive(principal, "principal")
    ensure_positive(years, "years")
    ensure_int(payments_per_year, "payments_per_year", minimum=1)
    n = int(round(years * payments_per_year))
    r = annual_rate / payments_per_year
    payment = annuity_payment(principal, r, n)
    balance = principal
    rows: list[AmortizationRow] = []
    period = 0
    while balance > 1e-8 and period < n:
        period += 1
        interest = balance * r
        principal_paid = min(payment - interest + extra_payment, balance)
        balance -= principal_paid
        rows.append(
            AmortizationRow(
                period=period,
                payment=interest + principal_paid,
                interest=interest,
                principal=principal_paid,
                balance=max(balance, 0.0),
            )
        )
    return rows


@dataclass
class CapitalBudgetingResult(ResultBase):
    npv: float
    irr: Optional[float]
    mirr: Optional[float]
    payback: float
    discounted_payback: float
    profitability_index: float
    eaa: float
    decision: str


def evaluate_project(
    cash_flows: ArrayLike,
    discount_rate: float,
    reinvest_rate: Optional[float] = None,
) -> CapitalBudgetingResult:
    """Run the full capital budgeting toolkit on a project."""
    cfs = as_array(cash_flows, "cash_flows", min_length=2)
    value = npv(discount_rate, cfs)
    try:
        project_irr: Optional[float] = irr(cfs)
    except (ConvergenceError, ValidationError):
        project_irr = None
    try:
        project_mirr: Optional[float] = mirr(cfs, discount_rate, reinvest_rate or discount_rate)
    except ValidationError:
        project_mirr = None
    return CapitalBudgetingResult(
        npv=value,
        irr=project_irr,
        mirr=project_mirr,
        payback=payback_period(cfs),
        discounted_payback=discounted_payback_period(cfs, discount_rate),
        profitability_index=profitability_index(discount_rate, cfs) if cfs[0] < 0 else float("nan"),
        eaa=equivalent_annual_annuity(discount_rate, cfs),
        decision="accept" if value > 0 else "reject",
    )


# =============================================================================
# SECTION 4. FINANCIAL STATEMENT DATA MODEL
# =============================================================================


def _coerce_amount(value: Any) -> float:
    """Convert a reported amount ("1,234", "(56)", 7.0, None) into a float."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        return out if math.isfinite(out) else 0.0
    text = str(value).strip().replace(",", "").replace("$", "")
    if not text or text in {"-", "--", "n/a", "N/A"}:
        return 0.0
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    multiplier = 1.0
    suffixes = {"k": 1e3, "m": 1e6, "mm": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12}
    lowered = text.lower()
    for suffix in sorted(suffixes, key=len, reverse=True):
        if lowered.endswith(suffix):
            multiplier = suffixes[suffix]
            text = text[: -len(suffix)]
            break
    try:
        amount = float(text) * multiplier
    except ValueError as exc:
        raise ValidationError(f"cannot interpret amount '{value}'") from exc
    return -amount if negative else amount


@dataclass
class IncomeStatement(ResultBase):
    """A single-period income statement."""

    period: str = ""
    revenue: float = 0.0
    cost_of_revenue: float = 0.0
    selling_general_admin: float = 0.0
    research_development: float = 0.0
    depreciation_amortization: float = 0.0
    other_operating_expense: float = 0.0
    interest_expense: float = 0.0
    interest_income: float = 0.0
    other_income: float = 0.0
    income_tax: float = 0.0
    minority_interest: float = 0.0
    preferred_dividends: float = 0.0
    shares_basic: float = 0.0
    shares_diluted: float = 0.0
    dividends_per_share: float = 0.0

    @property
    def gross_profit(self) -> float:
        return self.revenue - self.cost_of_revenue

    @property
    def operating_expenses(self) -> float:
        return (
            self.selling_general_admin
            + self.research_development
            + self.depreciation_amortization
            + self.other_operating_expense
        )

    @property
    def operating_income(self) -> float:
        """EBIT."""
        return self.gross_profit - self.operating_expenses

    @property
    def ebitda(self) -> float:
        return self.operating_income + self.depreciation_amortization

    @property
    def pretax_income(self) -> float:
        return self.operating_income - self.interest_expense + self.interest_income + self.other_income

    @property
    def net_income(self) -> float:
        return self.pretax_income - self.income_tax - self.minority_interest

    @property
    def net_income_to_common(self) -> float:
        return self.net_income - self.preferred_dividends

    @property
    def effective_tax_rate(self) -> float:
        return safe_divide(self.income_tax, self.pretax_income, 0.0)

    @property
    def eps_basic(self) -> float:
        return safe_divide(self.net_income_to_common, self.shares_basic)

    @property
    def eps_diluted(self) -> float:
        shares = self.shares_diluted or self.shares_basic
        return safe_divide(self.net_income_to_common, shares)

    def derived(self) -> dict[str, float]:
        """Computed subtotals of the statement."""
        return {
            "gross_profit": self.gross_profit,
            "operating_expenses": self.operating_expenses,
            "operating_income": self.operating_income,
            "ebitda": self.ebitda,
            "pretax_income": self.pretax_income,
            "net_income": self.net_income,
            "net_income_to_common": self.net_income_to_common,
            "effective_tax_rate": self.effective_tax_rate,
            "eps_basic": self.eps_basic,
            "eps_diluted": self.eps_diluted,
        }


@dataclass
class BalanceSheet(ResultBase):
    """A point-in-time balance sheet."""

    period: str = ""
    cash: float = 0.0
    short_term_investments: float = 0.0
    receivables: float = 0.0
    inventory: float = 0.0
    other_current_assets: float = 0.0
    ppe_net: float = 0.0
    goodwill: float = 0.0
    intangibles: float = 0.0
    long_term_investments: float = 0.0
    other_noncurrent_assets: float = 0.0
    accounts_payable: float = 0.0
    accrued_liabilities: float = 0.0
    short_term_debt: float = 0.0
    other_current_liabilities: float = 0.0
    long_term_debt: float = 0.0
    lease_liabilities: float = 0.0
    other_noncurrent_liabilities: float = 0.0
    preferred_equity: float = 0.0
    minority_interest: float = 0.0
    common_equity: float = 0.0

    @property
    def current_assets(self) -> float:
        return (
            self.cash
            + self.short_term_investments
            + self.receivables
            + self.inventory
            + self.other_current_assets
        )

    @property
    def noncurrent_assets(self) -> float:
        return (
            self.ppe_net
            + self.goodwill
            + self.intangibles
            + self.long_term_investments
            + self.other_noncurrent_assets
        )

    @property
    def total_assets(self) -> float:
        return self.current_assets + self.noncurrent_assets

    @property
    def current_liabilities(self) -> float:
        return (
            self.accounts_payable
            + self.accrued_liabilities
            + self.short_term_debt
            + self.other_current_liabilities
        )

    @property
    def noncurrent_liabilities(self) -> float:
        return self.long_term_debt + self.lease_liabilities + self.other_noncurrent_liabilities

    @property
    def total_liabilities(self) -> float:
        return self.current_liabilities + self.noncurrent_liabilities

    @property
    def total_equity(self) -> float:
        return self.common_equity + self.preferred_equity + self.minority_interest

    @property
    def total_debt(self) -> float:
        return self.short_term_debt + self.long_term_debt + self.lease_liabilities

    @property
    def net_debt(self) -> float:
        return self.total_debt - self.cash - self.short_term_investments

    @property
    def working_capital(self) -> float:
        return self.current_assets - self.current_liabilities

    @property
    def operating_working_capital(self) -> float:
        """Non-cash working capital excluding short-term debt."""
        return (
            self.receivables + self.inventory + self.other_current_assets
            - self.accounts_payable - self.accrued_liabilities - self.other_current_liabilities
        )

    @property
    def tangible_book_value(self) -> float:
        return self.common_equity - self.goodwill - self.intangibles

    @property
    def invested_capital(self) -> float:
        return self.total_debt + self.total_equity - self.cash - self.short_term_investments

    def balance_check(self, tolerance: float = 0.5) -> tuple[bool, float]:
        """Return whether assets equal liabilities plus equity and the gap."""
        gap = self.total_assets - (self.total_liabilities + self.total_equity)
        return abs(gap) <= tolerance * max(1.0, abs(self.total_assets)) / 100.0, gap

    def derived(self) -> dict[str, float]:
        return {
            "current_assets": self.current_assets,
            "noncurrent_assets": self.noncurrent_assets,
            "total_assets": self.total_assets,
            "current_liabilities": self.current_liabilities,
            "noncurrent_liabilities": self.noncurrent_liabilities,
            "total_liabilities": self.total_liabilities,
            "total_equity": self.total_equity,
            "total_debt": self.total_debt,
            "net_debt": self.net_debt,
            "working_capital": self.working_capital,
            "tangible_book_value": self.tangible_book_value,
            "invested_capital": self.invested_capital,
        }


@dataclass
class CashFlowStatement(ResultBase):
    """A single-period statement of cash flows."""

    period: str = ""
    net_income: float = 0.0
    depreciation_amortization: float = 0.0
    stock_based_compensation: float = 0.0
    deferred_taxes: float = 0.0
    change_in_working_capital: float = 0.0
    other_operating: float = 0.0
    capital_expenditure: float = 0.0
    acquisitions: float = 0.0
    investment_purchases: float = 0.0
    investment_sales: float = 0.0
    other_investing: float = 0.0
    debt_issued: float = 0.0
    debt_repaid: float = 0.0
    equity_issued: float = 0.0
    share_buybacks: float = 0.0
    dividends_paid: float = 0.0
    other_financing: float = 0.0

    @property
    def operating_cash_flow(self) -> float:
        return (
            self.net_income
            + self.depreciation_amortization
            + self.stock_based_compensation
            + self.deferred_taxes
            + self.change_in_working_capital
            + self.other_operating
        )

    @property
    def investing_cash_flow(self) -> float:
        # Outflows are stored as positive magnitudes and subtracted.
        return (
            -abs(self.capital_expenditure)
            - abs(self.acquisitions)
            - abs(self.investment_purchases)
            + self.investment_sales
            + self.other_investing
        )

    @property
    def financing_cash_flow(self) -> float:
        return (
            self.debt_issued
            - abs(self.debt_repaid)
            + self.equity_issued
            - abs(self.share_buybacks)
            - abs(self.dividends_paid)
            + self.other_financing
        )

    @property
    def net_change_in_cash(self) -> float:
        return self.operating_cash_flow + self.investing_cash_flow + self.financing_cash_flow

    @property
    def free_cash_flow(self) -> float:
        return self.operating_cash_flow - abs(self.capital_expenditure)

    def derived(self) -> dict[str, float]:
        return {
            "operating_cash_flow": self.operating_cash_flow,
            "investing_cash_flow": self.investing_cash_flow,
            "financing_cash_flow": self.financing_cash_flow,
            "net_change_in_cash": self.net_change_in_cash,
            "free_cash_flow": self.free_cash_flow,
        }


_STATEMENT_ALIASES: dict[str, str] = {
    "sales": "revenue",
    "total_revenue": "revenue",
    "net_sales": "revenue",
    "cogs": "cost_of_revenue",
    "cost_of_goods_sold": "cost_of_revenue",
    "cost_of_sales": "cost_of_revenue",
    "sga": "selling_general_admin",
    "sg&a": "selling_general_admin",
    "r&d": "research_development",
    "rd": "research_development",
    "d&a": "depreciation_amortization",
    "depreciation": "depreciation_amortization",
    "taxes": "income_tax",
    "tax": "income_tax",
    "accounts_receivable": "receivables",
    "inventories": "inventory",
    "ppe": "ppe_net",
    "property_plant_equipment": "ppe_net",
    "payables": "accounts_payable",
    "shareholders_equity": "common_equity",
    "stockholders_equity": "common_equity",
    "equity": "common_equity",
    "capex": "capital_expenditure",
    "buybacks": "share_buybacks",
    "dividends": "dividends_paid",
}


# Line items that are always expenses or outflows: reported as "(600)" or
# "600" they mean the same thing, so their magnitude is stored.
_MAGNITUDE_FIELDS: frozenset[str] = frozenset({
    "cost_of_revenue", "selling_general_admin", "research_development",
    "depreciation_amortization", "other_operating_expense", "interest_expense",
    "minority_interest", "preferred_dividends", "capital_expenditure",
    "acquisitions", "investment_purchases", "debt_repaid", "share_buybacks",
    "dividends_paid",
})


def _normalise_key(key: str) -> str:
    cleaned = re.sub(r"[^a-z0-9&]+", "_", key.strip().lower()).strip("_")
    return _STATEMENT_ALIASES.get(cleaned, cleaned)


def _build_statement(cls: type, data: Mapping[str, Any], *, strict: bool = False) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}
    unknown: list[str] = []
    for raw_key, raw_value in data.items():
        key = _normalise_key(str(raw_key))
        if key == "period":
            kwargs["period"] = str(raw_value)
        elif key in names:
            amount = _coerce_amount(raw_value)
            if key in _MAGNITUDE_FIELDS and not (cls is CashFlowStatement and key == "depreciation_amortization"):
                amount = abs(amount)
            kwargs[key] = amount
        else:
            unknown.append(str(raw_key))
    if strict and unknown:
        raise ValidationError("unknown statement line items", details={"fields": unknown})
    return cls(**kwargs)


def income_statement_from_dict(data: Mapping[str, Any], *, strict: bool = False) -> IncomeStatement:
    """Build an :class:`IncomeStatement` from a loosely labelled mapping."""
    return _build_statement(IncomeStatement, data, strict=strict)


def balance_sheet_from_dict(data: Mapping[str, Any], *, strict: bool = False) -> BalanceSheet:
    """Build a :class:`BalanceSheet` from a loosely labelled mapping."""
    return _build_statement(BalanceSheet, data, strict=strict)


def cash_flow_from_dict(data: Mapping[str, Any], *, strict: bool = False) -> CashFlowStatement:
    """Build a :class:`CashFlowStatement` from a loosely labelled mapping."""
    return _build_statement(CashFlowStatement, data, strict=strict)


@dataclass
class FinancialPeriod(ResultBase):
    """The three statements for one reporting period, plus market data."""

    period: str
    income: IncomeStatement
    balance: BalanceSheet
    cash_flow: CashFlowStatement
    share_price: float = 0.0

    @property
    def market_cap(self) -> float:
        shares = self.income.shares_diluted or self.income.shares_basic
        return self.share_price * shares


@dataclass
class CompanyFinancials(ResultBase):
    """Ordered collection of reporting periods for one company."""

    ticker: str
    name: str = ""
    sector: str = ""
    currency: str = "USD"
    periods: list[FinancialPeriod] = field(default_factory=list)

    def add_period(self, period: FinancialPeriod) -> None:
        self.periods.append(period)
        self.periods.sort(key=lambda p: p.period)

    @property
    def latest(self) -> FinancialPeriod:
        if not self.periods:
            raise InsufficientDataError(f"{self.ticker} has no reporting periods")
        return self.periods[-1]

    @property
    def previous(self) -> Optional[FinancialPeriod]:
        return self.periods[-2] if len(self.periods) >= 2 else None

    def series(self, statement: str, item: str) -> list[float]:
        """Extract a line item (raw or derived) across periods."""
        out = []
        for p in self.periods:
            stmt = {"income": p.income, "balance": p.balance, "cash_flow": p.cash_flow}.get(statement)
            if stmt is None:
                raise ValidationError(f"unknown statement '{statement}'")
            if not hasattr(stmt, item):
                raise ValidationError(f"unknown line item '{item}' on {statement}")
            out.append(float(getattr(stmt, item)))
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CompanyFinancials":
        """Create from ``{"ticker":..., "periods":[{"period":..,"income":{..},...}]}``."""
        require("ticker" in payload, "payload requires a ticker")
        company = cls(
            ticker=str(payload["ticker"]).upper(),
            name=str(payload.get("name", "")),
            sector=str(payload.get("sector", "")),
            currency=str(payload.get("currency", "USD")),
        )
        for raw in payload.get("periods", []):
            label = str(raw.get("period", ""))
            company.add_period(
                FinancialPeriod(
                    period=label,
                    income=income_statement_from_dict({"period": label, **raw.get("income", {})}),
                    balance=balance_sheet_from_dict({"period": label, **raw.get("balance", {})}),
                    cash_flow=cash_flow_from_dict({"period": label, **raw.get("cash_flow", {})}),
                    share_price=_coerce_amount(raw.get("share_price", 0.0)),
                )
            )
        return company


def validate_statements(period: FinancialPeriod) -> list[str]:
    """Return human readable warnings about inconsistent statements."""
    warnings: list[str] = []
    ok, gap = period.balance.balance_check()
    if not ok:
        warnings.append(f"balance sheet does not balance (gap {gap:,.2f})")
    if period.income.revenue < 0:
        warnings.append("revenue is negative")
    if period.income.cost_of_revenue > period.income.revenue * 1.5 and period.income.revenue > 0:
        warnings.append("cost of revenue exceeds 150% of revenue")
    if period.cash_flow.net_income and period.income.net_income:
        if not math.isclose(period.cash_flow.net_income, period.income.net_income, rel_tol=0.02):
            warnings.append("net income differs between income and cash flow statements")
    if period.balance.inventory < 0 or period.balance.receivables < 0:
        warnings.append("negative working capital asset balance")
    if period.income.effective_tax_rate > 0.6:
        warnings.append("effective tax rate above 60%")
    return warnings


# =============================================================================
# SECTION 5. HORIZONTAL AND VERTICAL ANALYSIS
# =============================================================================


def _statement_items(statement: Any) -> dict[str, float]:
    """Raw and derived line items of a statement as a flat dict."""
    items = {
        f.name: float(getattr(statement, f.name))
        for f in dataclasses.fields(statement)
        if f.name != "period"
    }
    if hasattr(statement, "derived"):
        items.update(statement.derived())
    return items


@dataclass
class HorizontalLine(ResultBase):
    item: str
    previous: float
    current: float
    change: float
    change_pct: float


def horizontal_analysis(previous: Any, current: Any, *, include_zero: bool = False) -> list[HorizontalLine]:
    """Period-over-period change of every line item of two statements."""
    require(type(previous) is type(current), "statements must be of the same type")
    prev_items = _statement_items(previous)
    curr_items = _statement_items(current)
    out: list[HorizontalLine] = []
    for key, curr in curr_items.items():
        prev = prev_items.get(key, 0.0)
        if not include_zero and prev == 0 and curr == 0:
            continue
        out.append(
            HorizontalLine(
                item=key,
                previous=prev,
                current=curr,
                change=curr - prev,
                change_pct=pct_change(curr, prev),
            )
        )
    return out


def trend_analysis(values: Sequence[float], base_index: int = 0) -> list[float]:
    """Index a series to 100 at ``base_index`` (trend percentages)."""
    require(len(values) > base_index, "base_index out of range")
    base = values[base_index]
    require(base != 0, "base value cannot be zero")
    return [100.0 * v / base for v in values]


def multi_period_growth(company: CompanyFinancials, statement: str, item: str) -> dict[str, Any]:
    """Growth profile of a line item across all periods of a company."""
    values = company.series(statement, item)
    labels = [p.period for p in company.periods]
    growth = [float("nan")] + [pct_change(values[i], values[i - 1]) for i in range(1, len(values))]
    years = len(values) - 1
    try:
        compound = cagr(values[0], values[-1], years) if years > 0 else float("nan")
    except ValidationError:
        compound = float("nan")
    finite = [g for g in growth if math.isfinite(g)]
    return {
        "item": item,
        "periods": labels,
        "values": values,
        "growth": growth,
        "cagr": compound,
        "average_growth": float(np.mean(finite)) if finite else float("nan"),
        "growth_volatility": float(np.std(finite, ddof=1)) if len(finite) > 1 else float("nan"),
    }


@dataclass
class VerticalLine(ResultBase):
    item: str
    amount: float
    percent_of_base: float


def vertical_analysis(statement: Any, base_item: Optional[str] = None) -> list[VerticalLine]:
    """Common-size analysis.

    Income statements default to revenue as base, balance sheets to total
    assets and cash flow statements to operating cash flow.
    """
    if base_item is None:
        if isinstance(statement, IncomeStatement):
            base_item = "revenue"
        elif isinstance(statement, BalanceSheet):
            base_item = "total_assets"
        elif isinstance(statement, CashFlowStatement):
            base_item = "operating_cash_flow"
        else:
            raise ValidationError("base_item is required for unknown statement types")
    items = _statement_items(statement)
    require(base_item in items, f"unknown base item '{base_item}'")
    base = items[base_item]
    require(abs(base) > EPSILON, f"base item '{base_item}' is zero")
    return [
        VerticalLine(item=k, amount=v, percent_of_base=v / base)
        for k, v in items.items()
        if v != 0
    ]


def common_size_table(company: CompanyFinancials, statement: str = "income") -> pd.DataFrame:
    """Common-size percentages for every period as a DataFrame."""
    columns: dict[str, dict[str, float]] = {}
    for period in company.periods:
        stmt = {"income": period.income, "balance": period.balance, "cash_flow": period.cash_flow}[statement]
        columns[period.period] = {line.item: line.percent_of_base for line in vertical_analysis(stmt)}
    return pd.DataFrame(columns).fillna(0.0)


def balance_sheet_structure(balance: BalanceSheet) -> dict[str, float]:
    """Key structural proportions of the balance sheet."""
    ta = balance.total_assets
    return {
        "current_assets_share": safe_divide(balance.current_assets, ta),
        "fixed_assets_share": safe_divide(balance.ppe_net, ta),
        "intangible_share": safe_divide(balance.goodwill + balance.intangibles, ta),
        "cash_share": safe_divide(balance.cash + balance.short_term_investments, ta),
        "liabilities_share": safe_divide(balance.total_liabilities, ta),
        "equity_share": safe_divide(balance.total_equity, ta),
        "debt_share": safe_divide(balance.total_debt, ta),
        "short_term_debt_share_of_debt": safe_divide(balance.short_term_debt, balance.total_debt),
    }


def income_statement_structure(income: IncomeStatement) -> dict[str, float]:
    """Margin cascade of an income statement."""
    rev = income.revenue
    return {
        "gross_margin": safe_divide(income.gross_profit, rev),
        "sga_ratio": safe_divide(income.selling_general_admin, rev),
        "rd_ratio": safe_divide(income.research_development, rev),
        "ebitda_margin": safe_divide(income.ebitda, rev),
        "operating_margin": safe_divide(income.operating_income, rev),
        "pretax_margin": safe_divide(income.pretax_income, rev),
        "net_margin": safe_divide(income.net_income, rev),
        "tax_burden": safe_divide(income.income_tax, income.pretax_income),
    }


def cash_flow_structure(cash_flow: CashFlowStatement) -> dict[str, float]:
    """Composition of the sources and uses of cash."""
    ocf = cash_flow.operating_cash_flow
    return {
        "net_income_share_of_ocf": safe_divide(cash_flow.net_income, ocf),
        "non_cash_addbacks_share": safe_divide(
            cash_flow.depreciation_amortization + cash_flow.stock_based_compensation + cash_flow.deferred_taxes,
            ocf,
        ),
        "working_capital_share": safe_divide(cash_flow.change_in_working_capital, ocf),
        "capex_to_ocf": safe_divide(abs(cash_flow.capital_expenditure), ocf),
        "shareholder_returns_to_ocf": safe_divide(
            abs(cash_flow.dividends_paid) + abs(cash_flow.share_buybacks), ocf
        ),
        "fcf_conversion": safe_divide(cash_flow.free_cash_flow, cash_flow.net_income),
    }


# =============================================================================
# SECTION 6. FINANCIAL RATIO LIBRARY
# =============================================================================


class RatioCategory(str, enum.Enum):
    LIQUIDITY = "liquidity"
    SOLVENCY = "solvency"
    EFFICIENCY = "efficiency"
    PROFITABILITY = "profitability"
    MARKET = "market"
    CASH_FLOW = "cash_flow"


@dataclass
class RatioValue(ResultBase):
    name: str
    category: RatioCategory
    value: float
    formula: str
    higher_is_better: Optional[bool] = True
    benchmark: Optional[float] = None

    @property
    def assessment(self) -> str:
        if self.benchmark is None or not math.isfinite(self.value) or self.higher_is_better is None:
            return "neutral"
        better = self.value >= self.benchmark if self.higher_is_better else self.value <= self.benchmark
        return "favourable" if better else "unfavourable"

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["assessment"] = self.assessment
        return data


def _avg(current: float, previous: Optional[float]) -> float:
    """Average of opening and closing balances when the opening is known."""
    if previous is None:
        return current
    return (current + previous) / 2.0


# Rule-of-thumb benchmarks used for qualitative assessments.  Sector specific
# benchmarks can be passed to :func:`compute_ratios` to override them.
DEFAULT_RATIO_BENCHMARKS: dict[str, float] = {
    "current_ratio": 1.5,
    "quick_ratio": 1.0,
    "cash_ratio": 0.2,
    "debt_to_equity": 1.0,
    "debt_to_assets": 0.5,
    "interest_coverage": 3.0,
    "net_debt_to_ebitda": 3.0,
    "gross_margin": 0.35,
    "operating_margin": 0.10,
    "net_margin": 0.07,
    "roe": 0.12,
    "roa": 0.05,
    "roic": 0.10,
    "asset_turnover": 0.8,
    "ocf_to_net_income": 1.0,
}


def liquidity_ratios(balance: BalanceSheet, income: Optional[IncomeStatement] = None) -> dict[str, float]:
    """Short-term solvency measures."""
    cl = balance.current_liabilities
    quick_assets = balance.cash + balance.short_term_investments + balance.receivables
    out = {
        "current_ratio": safe_divide(balance.current_assets, cl),
        "quick_ratio": safe_divide(quick_assets, cl),
        "cash_ratio": safe_divide(balance.cash + balance.short_term_investments, cl),
        "working_capital": balance.working_capital,
    }
    if income is not None:
        daily_opex = (income.cost_of_revenue + income.operating_expenses - income.depreciation_amortization) / 365.0
        out["defensive_interval_days"] = safe_divide(quick_assets, daily_opex)
    return out


def solvency_ratios(balance: BalanceSheet, income: IncomeStatement, cash_flow: Optional[CashFlowStatement] = None) -> dict[str, float]:
    """Leverage and coverage measures."""
    out = {
        "debt_to_equity": safe_divide(balance.total_debt, balance.total_equity),
        "debt_to_assets": safe_divide(balance.total_debt, balance.total_assets),
        "debt_to_capital": safe_divide(balance.total_debt, balance.total_debt + balance.total_equity),
        "liabilities_to_assets": safe_divide(balance.total_liabilities, balance.total_assets),
        "equity_multiplier": safe_divide(balance.total_assets, balance.total_equity),
        "interest_coverage": safe_divide(income.operating_income, income.interest_expense),
        "ebitda_coverage": safe_divide(income.ebitda, income.interest_expense),
        "net_debt_to_ebitda": safe_divide(balance.net_debt, income.ebitda),
        "long_term_debt_to_capital": safe_divide(
            balance.long_term_debt, balance.long_term_debt + balance.total_equity
        ),
    }
    if cash_flow is not None:
        out["cash_flow_to_debt"] = safe_divide(cash_flow.operating_cash_flow, balance.total_debt)
        out["debt_service_coverage"] = safe_divide(
            cash_flow.operating_cash_flow, income.interest_expense + abs(cash_flow.debt_repaid)
        )
    return out


def efficiency_ratios(
    balance: BalanceSheet,
    income: IncomeStatement,
    previous_balance: Optional[BalanceSheet] = None,
) -> dict[str, float]:
    """Asset utilisation and the cash conversion cycle."""
    prev = previous_balance
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_receivables = _avg(balance.receivables, prev.receivables if prev else None)
    avg_inventory = _avg(balance.inventory, prev.inventory if prev else None)
    avg_payables = _avg(balance.accounts_payable, prev.accounts_payable if prev else None)
    avg_ppe = _avg(balance.ppe_net, prev.ppe_net if prev else None)
    avg_wc = _avg(balance.working_capital, prev.working_capital if prev else None)
    receivable_turnover = safe_divide(income.revenue, avg_receivables)
    inventory_turnover = safe_divide(income.cost_of_revenue, avg_inventory)
    payable_turnover = safe_divide(income.cost_of_revenue, avg_payables)
    dso = safe_divide(365.0, receivable_turnover)
    dio = safe_divide(365.0, inventory_turnover)
    dpo = safe_divide(365.0, payable_turnover)
    ccc = (
        (0.0 if math.isnan(dso) else dso)
        + (0.0 if math.isnan(dio) else dio)
        - (0.0 if math.isnan(dpo) else dpo)
    )
    return {
        "asset_turnover": safe_divide(income.revenue, avg_assets),
        "fixed_asset_turnover": safe_divide(income.revenue, avg_ppe),
        "working_capital_turnover": safe_divide(income.revenue, avg_wc),
        "receivable_turnover": receivable_turnover,
        "inventory_turnover": inventory_turnover,
        "payable_turnover": payable_turnover,
        "days_sales_outstanding": dso,
        "days_inventory_outstanding": dio,
        "days_payables_outstanding": dpo,
        "cash_conversion_cycle": ccc,
    }


def profitability_ratios(
    balance: BalanceSheet,
    income: IncomeStatement,
    previous_balance: Optional[BalanceSheet] = None,
) -> dict[str, float]:
    """Margins and returns on capital."""
    prev = previous_balance
    avg_equity = _avg(balance.common_equity, prev.common_equity if prev else None)
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_ic = _avg(balance.invested_capital, prev.invested_capital if prev else None)
    tax_rate = clamp(income.effective_tax_rate, 0.0, 0.5)
    nopat = income.operating_income * (1.0 - tax_rate)
    return {
        "gross_margin": safe_divide(income.gross_profit, income.revenue),
        "ebitda_margin": safe_divide(income.ebitda, income.revenue),
        "operating_margin": safe_divide(income.operating_income, income.revenue),
        "pretax_margin": safe_divide(income.pretax_income, income.revenue),
        "net_margin": safe_divide(income.net_income, income.revenue),
        "roe": safe_divide(income.net_income_to_common, avg_equity),
        "roa": safe_divide(income.net_income, avg_assets),
        "roic": safe_divide(nopat, avg_ic),
        "nopat": nopat,
        "return_on_tangible_equity": safe_divide(income.net_income_to_common, balance.tangible_book_value),
    }


def market_ratios(
    period: FinancialPeriod,
) -> dict[str, float]:
    """Valuation ratios using the period's share price."""
    inc, bal, cf = period.income, period.balance, period.cash_flow
    shares = inc.shares_diluted or inc.shares_basic
    price = period.share_price
    mcap = price * shares
    ev = mcap + bal.total_debt + bal.preferred_equity + bal.minority_interest - bal.cash - bal.short_term_investments
    eps = inc.eps_diluted
    bvps = safe_divide(bal.common_equity, shares)
    return {
        "market_cap": mcap,
        "enterprise_value": ev,
        "pe_ratio": safe_divide(price, eps),
        "earnings_yield": safe_divide(eps, price),
        "pb_ratio": safe_divide(price, bvps),
        "ps_ratio": safe_divide(mcap, inc.revenue),
        "pcf_ratio": safe_divide(mcap, cf.operating_cash_flow),
        "fcf_yield": safe_divide(cf.free_cash_flow, mcap),
        "dividend_yield": safe_divide(inc.dividends_per_share, price),
        "payout_ratio": safe_divide(inc.dividends_per_share * shares, inc.net_income_to_common),
        "ev_to_ebitda": safe_divide(ev, inc.ebitda),
        "ev_to_ebit": safe_divide(ev, inc.operating_income),
        "ev_to_sales": safe_divide(ev, inc.revenue),
        "book_value_per_share": bvps,
    }


def cash_flow_ratios(cash_flow: CashFlowStatement, income: IncomeStatement, balance: BalanceSheet) -> dict[str, float]:
    """Cash-based performance ratios."""
    return {
        "ocf_to_net_income": safe_divide(cash_flow.operating_cash_flow, income.net_income),
        "ocf_margin": safe_divide(cash_flow.operating_cash_flow, income.revenue),
        "fcf_margin": safe_divide(cash_flow.free_cash_flow, income.revenue),
        "capex_to_revenue": safe_divide(abs(cash_flow.capital_expenditure), income.revenue),
        "capex_to_depreciation": safe_divide(abs(cash_flow.capital_expenditure), income.depreciation_amortization),
        "ocf_to_current_liabilities": safe_divide(cash_flow.operating_cash_flow, balance.current_liabilities),
        "cash_return_on_assets": safe_divide(cash_flow.operating_cash_flow, balance.total_assets),
    }


_RATIO_META: dict[str, tuple[RatioCategory, str, Optional[bool]]] = {
    "current_ratio": (RatioCategory.LIQUIDITY, "current assets / current liabilities", True),
    "quick_ratio": (RatioCategory.LIQUIDITY, "(cash + ST investments + receivables) / current liabilities", True),
    "cash_ratio": (RatioCategory.LIQUIDITY, "(cash + ST investments) / current liabilities", True),
    "defensive_interval_days": (RatioCategory.LIQUIDITY, "quick assets / daily cash opex", True),
    "debt_to_equity": (RatioCategory.SOLVENCY, "total debt / total equity", False),
    "debt_to_assets": (RatioCategory.SOLVENCY, "total debt / total assets", False),
    "debt_to_capital": (RatioCategory.SOLVENCY, "debt / (debt + equity)", False),
    "equity_multiplier": (RatioCategory.SOLVENCY, "total assets / total equity", None),
    "interest_coverage": (RatioCategory.SOLVENCY, "EBIT / interest expense", True),
    "net_debt_to_ebitda": (RatioCategory.SOLVENCY, "net debt / EBITDA", False),
    "asset_turnover": (RatioCategory.EFFICIENCY, "revenue / average total assets", True),
    "inventory_turnover": (RatioCategory.EFFICIENCY, "COGS / average inventory", True),
    "days_sales_outstanding": (RatioCategory.EFFICIENCY, "365 / receivable turnover", False),
    "cash_conversion_cycle": (RatioCategory.EFFICIENCY, "DSO + DIO - DPO", False),
    "gross_margin": (RatioCategory.PROFITABILITY, "gross profit / revenue", True),
    "operating_margin": (RatioCategory.PROFITABILITY, "EBIT / revenue", True),
    "net_margin": (RatioCategory.PROFITABILITY, "net income / revenue", True),
    "roe": (RatioCategory.PROFITABILITY, "net income to common / average common equity", True),
    "roa": (RatioCategory.PROFITABILITY, "net income / average total assets", True),
    "roic": (RatioCategory.PROFITABILITY, "NOPAT / average invested capital", True),
    "pe_ratio": (RatioCategory.MARKET, "price / diluted EPS", None),
    "pb_ratio": (RatioCategory.MARKET, "price / book value per share", None),
    "ev_to_ebitda": (RatioCategory.MARKET, "enterprise value / EBITDA", None),
    "dividend_yield": (RatioCategory.MARKET, "DPS / price", None),
    "fcf_yield": (RatioCategory.MARKET, "free cash flow / market cap", True),
    "ocf_to_net_income": (RatioCategory.CASH_FLOW, "operating cash flow / net income", True),
    "fcf_margin": (RatioCategory.CASH_FLOW, "free cash flow / revenue", True),
}


def compute_ratios(
    period: FinancialPeriod,
    previous: Optional[FinancialPeriod] = None,
    benchmarks: Optional[Mapping[str, float]] = None,
) -> list[RatioValue]:
    """Compute the full annotated ratio set for one period."""
    marks = dict(DEFAULT_RATIO_BENCHMARKS)
    if benchmarks:
        marks.update(benchmarks)
    prev_bal = previous.balance if previous else None
    raw: dict[str, float] = {}
    raw.update(liquidity_ratios(period.balance, period.income))
    raw.update(solvency_ratios(period.balance, period.income, period.cash_flow))
    raw.update(efficiency_ratios(period.balance, period.income, prev_bal))
    raw.update(profitability_ratios(period.balance, period.income, prev_bal))
    raw.update(cash_flow_ratios(period.cash_flow, period.income, period.balance))
    if period.share_price > 0:
        raw.update(market_ratios(period))
    out: list[RatioValue] = []
    for name, value in raw.items():
        category, formula, hib = _RATIO_META.get(name, (RatioCategory.PROFITABILITY, name, None))
        if name in {"working_capital", "nopat", "market_cap", "enterprise_value"}:
            hib = None
        out.append(
            RatioValue(
                name=name,
                category=category,
                value=value,
                formula=formula,
                higher_is_better=hib,
                benchmark=marks.get(name),
            )
        )
    return out


def ratios_by_category(ratios: Iterable[RatioValue]) -> dict[str, dict[str, float]]:
    """Group a ratio list into ``{category: {name: value}}``."""
    grouped: dict[str, dict[str, float]] = defaultdict(dict)
    for r in ratios:
        grouped[r.category.value][r.name] = r.value
    return dict(grouped)


def ratio_time_series(company: CompanyFinancials) -> pd.DataFrame:
    """Ratios for every period of a company (rows = ratios, columns = periods)."""
    table: dict[str, dict[str, float]] = {}
    for idx, period in enumerate(company.periods):
        prev = company.periods[idx - 1] if idx > 0 else None
        table[period.period] = {r.name: r.value for r in compute_ratios(period, prev)}
    return pd.DataFrame(table)


# =============================================================================
# SECTION 7. DUPONT ANALYSIS
# =============================================================================


@dataclass
class DuPontThreeStep(ResultBase):
    net_margin: float
    asset_turnover: float
    equity_multiplier: float
    roe: float


@dataclass
class DuPontFiveStep(ResultBase):
    tax_burden: float
    interest_burden: float
    operating_margin: float
    asset_turnover: float
    equity_multiplier: float
    roe: float


def dupont_three_step(
    income: IncomeStatement,
    balance: BalanceSheet,
    previous_balance: Optional[BalanceSheet] = None,
) -> DuPontThreeStep:
    """ROE = net margin x asset turnover x equity multiplier."""
    prev = previous_balance
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_equity = _avg(balance.common_equity, prev.common_equity if prev else None)
    margin = safe_divide(income.net_income, income.revenue)
    turnover = safe_divide(income.revenue, avg_assets)
    multiplier = safe_divide(avg_assets, avg_equity)
    return DuPontThreeStep(
        net_margin=margin,
        asset_turnover=turnover,
        equity_multiplier=multiplier,
        roe=margin * turnover * multiplier,
    )


def dupont_five_step(
    income: IncomeStatement,
    balance: BalanceSheet,
    previous_balance: Optional[BalanceSheet] = None,
) -> DuPontFiveStep:
    """Extended DuPont: tax burden x interest burden x EBIT margin x AT x EM."""
    prev = previous_balance
    avg_assets = _avg(balance.total_assets, prev.total_assets if prev else None)
    avg_equity = _avg(balance.common_equity, prev.common_equity if prev else None)
    tax_burden = safe_divide(income.net_income, income.pretax_income)
    interest_burden = safe_divide(income.pretax_income, income.operating_income)
    op_margin = safe_divide(income.operating_income, income.revenue)
    turnover = safe_divide(income.revenue, avg_assets)
    multiplier = safe_divide(avg_assets, avg_equity)
    return DuPontFiveStep(
        tax_burden=tax_burden,
        interest_burden=interest_burden,
        operating_margin=op_margin,
        asset_turnover=turnover,
        equity_multiplier=multiplier,
        roe=tax_burden * interest_burden * op_margin * turnover * multiplier,
    )


def dupont_attribution(
    previous: DuPontFiveStep,
    current: DuPontFiveStep,
) -> dict[str, float]:
    """Attribute the change in ROE to each DuPont driver.

    Uses logarithmic decomposition so that the contributions sum exactly to
    the total change: each factor's share of ``ln(ROE1/ROE0)`` is scaled by
    the arithmetic change in ROE.  Falls back to sequential substitution when
    any factor is non-positive.
    """
    factors = ["tax_burden", "interest_burden", "operating_margin", "asset_turnover", "equity_multiplier"]
    total = current.roe - previous.roe
    values_prev = [getattr(previous, f) for f in factors]
    values_curr = [getattr(current, f) for f in factors]
    out: dict[str, float] = {}
    if all(v > 0 for v in values_prev + values_curr) and abs(math.log(current.roe / previous.roe)) > EPSILON:
        log_total = math.log(current.roe / previous.roe)
        for f, v0, v1 in zip(factors, values_prev, values_curr):
            out[f] = total * math.log(v1 / v0) / log_total
    else:
        running = list(values_prev)
        base = math.prod(running)
        for i, f in enumerate(factors):
            running[i] = values_curr[i]
            new = math.prod(running)
            out[f] = new - base
            base = new
    out["total_change"] = total
    return out


def roe_driver_diagnosis(result: DuPontFiveStep) -> list[str]:
    """Plain-English diagnosis of what drives a company's ROE."""
    notes: list[str] = []
    if result.equity_multiplier > 3:
        notes.append("ROE is heavily supported by financial leverage (equity multiplier above 3x).")
    if result.interest_burden < 0.7:
        notes.append("Interest costs absorb more than 30% of operating profit.")
    if result.tax_burden < 0.65:
        notes.append("The tax burden is high; less than 65% of pre-tax income is retained.")
    if result.operating_margin > 0.2:
        notes.append("Strong operating margins (above 20%) are a key ROE driver.")
    elif result.operating_margin < 0.05:
        notes.append("Thin operating margins (below 5%) constrain returns.")
    if result.asset_turnover > 1.5:
        notes.append("High asset turnover indicates an asset-light or high-volume model.")
    elif result.asset_turnover < 0.5:
        notes.append("Low asset turnover reflects a capital-intensive business.")
    if not notes:
        notes.append("ROE drivers are balanced with no single dominant factor.")
    return notes


# =============================================================================
# SECTION 8. CASH FLOW ANALYSIS
# =============================================================================


def fcff_from_ebit(ebit: float, tax_rate: float, depreciation: float, capex: float, delta_nwc: float) -> float:
    """Free cash flow to the firm = EBIT(1-t) + D&A - capex - increase in NWC."""
    return ebit * (1.0 - tax_rate) + depreciation - abs(capex) - delta_nwc


def fcff_from_cfo(cfo: float, interest_expense: float, tax_rate: float, capex: float) -> float:
    """FCFF = CFO + interest(1-t) - capex."""
    return cfo + interest_expense * (1.0 - tax_rate) - abs(capex)


def fcfe_from_fcff(fcff: float, interest_expense: float, tax_rate: float, net_borrowing: float) -> float:
    """FCFE = FCFF - interest(1-t) + net borrowing."""
    return fcff - interest_expense * (1.0 - tax_rate) + net_borrowing


def fcfe_from_net_income(
    net_income: float,
    depreciation: float,
    capex: float,
    delta_nwc: float,
    net_borrowing: float,
) -> float:
    """FCFE = NI + D&A - capex - increase in NWC + net borrowing."""
    return net_income + depreciation - abs(capex) - delta_nwc + net_borrowing


@dataclass
class CashFlowAnalysis(ResultBase):
    operating_cash_flow: float
    investing_cash_flow: float
    financing_cash_flow: float
    free_cash_flow: float
    fcff: float
    fcfe: float
    cash_conversion: float
    capex_intensity: float
    reinvestment_rate: float
    shareholder_yield_of_fcf: float
    self_funding_ratio: float
    pattern: str
    observations: list[str]


def classify_cash_flow_pattern(ocf: float, icf: float, fcf_: float) -> str:
    """Classify a company's life-cycle stage from the signs of its cash flows."""
    signs = ("+" if ocf >= 0 else "-", "+" if icf >= 0 else "-", "+" if fcf_ >= 0 else "-")
    patterns = {
        ("+", "-", "-"): "mature: funds investment and returns cash to capital providers",
        ("+", "-", "+"): "growth: operations plus external capital fund heavy investment",
        ("+", "+", "-"): "restructuring: divesting assets to repay capital providers",
        ("+", "+", "+"): "cash accumulation: every activity is generating cash",
        ("-", "-", "+"): "start-up: external financing funds losses and investment",
        ("-", "+", "+"): "decline: asset sales and financing cover operating shortfalls",
        ("-", "+", "-"): "distress: selling assets to cover operations and repay debt",
        ("-", "-", "-"): "cash burn: drawing down reserves across all activities",
    }
    return patterns[signs]


def analyze_cash_flows(period: FinancialPeriod, previous: Optional[FinancialPeriod] = None) -> CashFlowAnalysis:
    """Comprehensive cash flow analysis for one period."""
    inc, bal, cf = period.income, period.balance, period.cash_flow
    tax_rate = clamp(inc.effective_tax_rate, 0.0, 0.5)
    delta_nwc = (
        bal.operating_working_capital - previous.balance.operating_working_capital
        if previous
        else -cf.change_in_working_capital
    )
    net_borrowing = cf.debt_issued - abs(cf.debt_repaid)
    fcff = fcff_from_ebit(inc.operating_income, tax_rate, inc.depreciation_amortization,
                          cf.capital_expenditure, delta_nwc)
    fcfe = fcfe_from_fcff(fcff, inc.interest_expense, tax_rate, net_borrowing)
    capex = abs(cf.capital_expenditure)
    nopat = inc.operating_income * (1 - tax_rate)
    shareholder_returns = abs(cf.dividends_paid) + abs(cf.share_buybacks)
    obs: list[str] = []
    conversion = safe_divide(cf.operating_cash_flow, inc.net_income)
    if math.isfinite(conversion) and conversion < 0.8:
        obs.append("Operating cash flow trails net income; earnings may be accrual-heavy.")
    if math.isfinite(conversion) and conversion > 1.2:
        obs.append("Operating cash flow comfortably exceeds net income.")
    if cf.free_cash_flow < 0:
        obs.append("Free cash flow is negative this period.")
    if shareholder_returns > max(cf.free_cash_flow, 0) and shareholder_returns > 0:
        obs.append("Dividends and buybacks exceed free cash flow and are partly debt or cash funded.")
    if capex > 0 and inc.depreciation_amortization > 0 and capex / inc.depreciation_amortization < 0.8:
        obs.append("Capex is below depreciation, suggesting under-investment in the asset base.")
    return CashFlowAnalysis(
        operating_cash_flow=cf.operating_cash_flow,
        investing_cash_flow=cf.investing_cash_flow,
        financing_cash_flow=cf.financing_cash_flow,
        free_cash_flow=cf.free_cash_flow,
        fcff=fcff,
        fcfe=fcfe,
        cash_conversion=conversion,
        capex_intensity=safe_divide(capex, inc.revenue),
        reinvestment_rate=safe_divide(capex - inc.depreciation_amortization + delta_nwc, nopat),
        shareholder_yield_of_fcf=safe_divide(shareholder_returns, cf.free_cash_flow),
        self_funding_ratio=safe_divide(cf.operating_cash_flow, capex + abs(cf.acquisitions)),
        pattern=classify_cash_flow_pattern(cf.operating_cash_flow, cf.investing_cash_flow, cf.financing_cash_flow),
        observations=obs,
    )


def cash_burn_runway(cash: float, monthly_burn: float) -> float:
    """Months of runway for a cash-burning company (inf if not burning)."""
    if monthly_burn <= 0:
        return float("inf")
    return cash / monthly_burn


def indirect_cash_flow_bridge(
    net_income: float,
    non_cash_items: Mapping[str, float],
    working_capital_changes: Mapping[str, float],
) -> dict[str, Any]:
    """Reconstruct operating cash flow with the indirect method.

    ``working_capital_changes`` holds balance increases; increases in assets
    consume cash while increases in liabilities release it.  Keys ending in
    ``_liability`` or starting with ``payable``/``accrued`` are treated as
    liabilities.
    """
    steps = [("net_income", net_income)]
    total = net_income
    for name, amount in non_cash_items.items():
        steps.append((name, amount))
        total += amount
    for name, increase in working_capital_changes.items():
        is_liability = name.endswith("_liability") or name.startswith(("payable", "accrued", "deferred_revenue"))
        effect = increase if is_liability else -increase
        steps.append((f"change_in_{name}", effect))
        total += effect
    return {"steps": [{"item": k, "amount": v} for k, v in steps], "operating_cash_flow": total}


# =============================================================================
# SECTION 9. EARNINGS QUALITY AND DISTRESS MODELS
# =============================================================================


@dataclass
class AltmanZScore(ResultBase):
    score: float
    zone: str
    components: dict[str, float]
    model: str


def altman_z_score(
    period: FinancialPeriod,
    *,
    model: str = "public_manufacturing",
    market_value_equity: Optional[float] = None,
) -> AltmanZScore:
    """Altman Z-score bankruptcy predictor.

    Models: ``public_manufacturing`` (original 1968), ``private`` (Z') and
    ``non_manufacturing`` (Z'' for services / emerging markets).
    """
    inc, bal = period.income, period.balance
    ta = bal.total_assets
    require(ta > 0, "total assets must be positive for the Z-score")
    retained = bal.common_equity  # retained earnings proxy when not reported separately
    x1 = bal.working_capital / ta
    x2 = retained / ta
    x3 = inc.operating_income / ta
    mve = market_value_equity if market_value_equity is not None else period.market_cap
    tl = max(bal.total_liabilities, EPSILON)
    x5 = inc.revenue / ta
    if model == "public_manufacturing":
        x4 = mve / tl
        score = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
        zone = "safe" if score > 2.99 else "grey" if score >= 1.81 else "distress"
    elif model == "private":
        x4 = bal.total_equity / tl
        score = 0.717 * x1 + 0.847 * x2 + 3.107 * x3 + 0.420 * x4 + 0.998 * x5
        zone = "safe" if score > 2.9 else "grey" if score >= 1.23 else "distress"
    elif model == "non_manufacturing":
        x4 = bal.total_equity / tl
        score = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
        zone = "safe" if score > 2.6 else "grey" if score >= 1.1 else "distress"
    else:
        raise ValidationError(f"unknown Altman model '{model}'")
    return AltmanZScore(
        score=score,
        zone=zone,
        components={"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5},
        model=model,
    )


@dataclass
class PiotroskiFScore(ResultBase):
    score: int
    signals: dict[str, int]
    strength: str


def piotroski_f_score(current: FinancialPeriod, previous: FinancialPeriod) -> PiotroskiFScore:
    """Piotroski nine-point fundamental strength score."""
    ci, cb, cc = current.income, current.balance, current.cash_flow
    pi, pb = previous.income, previous.balance
    roa_c = safe_divide(ci.net_income, pb.total_assets or cb.total_assets, 0.0)
    roa_p = safe_divide(pi.net_income, pb.total_assets, 0.0)
    cfo_ta = safe_divide(cc.operating_cash_flow, pb.total_assets or cb.total_assets, 0.0)
    lev_c = safe_divide(cb.long_term_debt, cb.total_assets, 0.0)
    lev_p = safe_divide(pb.long_term_debt, pb.total_assets, 0.0)
    cr_c = safe_divide(cb.current_assets, cb.current_liabilities, 0.0)
    cr_p = safe_divide(pb.current_assets, pb.current_liabilities, 0.0)
    gm_c = safe_divide(ci.gross_profit, ci.revenue, 0.0)
    gm_p = safe_divide(pi.gross_profit, pi.revenue, 0.0)
    at_c = safe_divide(ci.revenue, pb.total_assets or cb.total_assets, 0.0)
    at_p = safe_divide(pi.revenue, pb.total_assets, 0.0)
    shares_c = ci.shares_diluted or ci.shares_basic
    shares_p = pi.shares_diluted or pi.shares_basic
    signals = {
        "positive_roa": int(roa_c > 0),
        "positive_cfo": int(cc.operating_cash_flow > 0),
        "improving_roa": int(roa_c > roa_p),
        "accruals": int(cfo_ta > roa_c),
        "lower_leverage": int(lev_c <= lev_p),
        "higher_current_ratio": int(cr_c > cr_p),
        "no_dilution": int(shares_c <= shares_p),
        "higher_gross_margin": int(gm_c > gm_p),
        "higher_asset_turnover": int(at_c > at_p),
    }
    score = sum(signals.values())
    strength = "strong" if score >= 7 else "average" if score >= 4 else "weak"
    return PiotroskiFScore(score=score, signals=signals, strength=strength)


@dataclass
class BeneishMScore(ResultBase):
    score: float
    likely_manipulator: bool
    indices: dict[str, float]


def beneish_m_score(current: FinancialPeriod, previous: FinancialPeriod) -> BeneishMScore:
    """Beneish eight-variable earnings manipulation model.

    A score above -1.78 flags a likely manipulator (the threshold used in
    the original paper).
    """
    ci, cb, cc = current.income, current.balance, current.cash_flow
    pi, pb = previous.income, previous.balance

    def ratio(a: float, b: float) -> float:
        val = safe_divide(a, b, 1.0)
        return val if math.isfinite(val) else 1.0

    dsri = ratio(safe_divide(cb.receivables, ci.revenue, 0.0), safe_divide(pb.receivables, pi.revenue, 0.0))
    gm_p = safe_divide(pi.gross_profit, pi.revenue, 0.0)
    gm_c = safe_divide(ci.gross_profit, ci.revenue, 0.0)
    gmi = ratio(gm_p, gm_c)
    aq_c = 1 - safe_divide(cb.current_assets + cb.ppe_net, cb.total_assets, 0.0)
    aq_p = 1 - safe_divide(pb.current_assets + pb.ppe_net, pb.total_assets, 0.0)
    aqi = ratio(aq_c, aq_p)
    sgi = ratio(ci.revenue, pi.revenue)
    dep_p = safe_divide(pi.depreciation_amortization, pi.depreciation_amortization + pb.ppe_net, 0.0)
    dep_c = safe_divide(ci.depreciation_amortization, ci.depreciation_amortization + cb.ppe_net, 0.0)
    depi = ratio(dep_p, dep_c)
    sgai = ratio(safe_divide(ci.selling_general_admin, ci.revenue, 0.0),
                 safe_divide(pi.selling_general_admin, pi.revenue, 0.0))
    lvgi = ratio(safe_divide(cb.total_liabilities, cb.total_assets, 0.0),
                 safe_divide(pb.total_liabilities, pb.total_assets, 0.0))
    tata = safe_divide(ci.operating_income - cc.operating_cash_flow, cb.total_assets, 0.0)
    score = (
        -4.84
        + 0.920 * dsri
        + 0.528 * gmi
        + 0.404 * aqi
        + 0.892 * sgi
        + 0.115 * depi
        - 0.172 * sgai
        + 4.679 * tata
        - 0.327 * lvgi
    )
    return BeneishMScore(
        score=score,
        likely_manipulator=score > -1.78,
        indices={"dsri": dsri, "gmi": gmi, "aqi": aqi, "sgi": sgi, "depi": depi,
                 "sgai": sgai, "lvgi": lvgi, "tata": tata},
    )


def sloan_accrual_ratio(period: FinancialPeriod, previous: Optional[FinancialPeriod] = None) -> float:
    """Balance-sheet-free accrual ratio: (NI - CFO - CFI) / average assets.

    Values beyond +/-10% are associated with low earnings persistence.
    """
    inc, cf = period.income, period.cash_flow
    avg_assets = _avg(period.balance.total_assets, previous.balance.total_assets if previous else None)
    return safe_divide(inc.net_income - cf.operating_cash_flow - cf.investing_cash_flow, avg_assets)


def cash_flow_accrual_ratio(period: FinancialPeriod, previous: FinancialPeriod) -> float:
    """Balance-sheet accrual ratio based on change in net operating assets."""
    def noa(b: BalanceSheet) -> float:
        operating_assets = b.total_assets - b.cash - b.short_term_investments
        operating_liabilities = b.total_liabilities - b.total_debt
        return operating_assets - operating_liabilities

    n1, n0 = noa(period.balance), noa(previous.balance)
    return safe_divide(n1 - n0, (n1 + n0) / 2.0)


@dataclass
class EarningsQualityReport(ResultBase):
    score: float
    grade: str
    sloan_accrual_ratio: float
    cash_conversion: float
    beneish: Optional[BeneishMScore]
    piotroski: Optional[PiotroskiFScore]
    altman: Optional[AltmanZScore]
    red_flags: list[str]
    strengths: list[str]


def earnings_quality(period: FinancialPeriod, previous: Optional[FinancialPeriod] = None) -> EarningsQualityReport:
    """Aggregate earnings-quality assessment on a 0-100 scale."""
    red: list[str] = []
    good: list[str] = []
    score = 50.0
    sloan = sloan_accrual_ratio(period, previous)
    conversion = safe_divide(period.cash_flow.operating_cash_flow, period.income.net_income)
    if math.isfinite(sloan):
        if abs(sloan) > 0.10:
            score -= 15
            red.append(f"Sloan accrual ratio of {sloan:.1%} is outside the +/-10% safe band.")
        else:
            score += 10
            good.append("Accruals are within a normal range.")
    if math.isfinite(conversion):
        if conversion >= 1.0:
            score += 15
            good.append("Earnings are fully backed by operating cash flow.")
        elif conversion < 0.7:
            score -= 15
            red.append("Less than 70% of net income converts into operating cash flow.")
    beneish = piotroski = None
    if previous is not None:
        beneish = beneish_m_score(period, previous)
        if beneish.likely_manipulator:
            score -= 20
            red.append(f"Beneish M-score of {beneish.score:.2f} exceeds the -1.78 threshold.")
        else:
            score += 10
            good.append("Beneish M-score does not indicate manipulation.")
        piotroski = piotroski_f_score(period, previous)
        score += (piotroski.score - 4.5) * 3
        dso_now = efficiency_ratios(period.balance, period.income)["days_sales_outstanding"]
        dso_prev = efficiency_ratios(previous.balance, previous.income)["days_sales_outstanding"]
        if math.isfinite(dso_now) and math.isfinite(dso_prev) and dso_now > dso_prev * 1.2:
            score -= 5
            red.append("Days sales outstanding rose by more than 20%, a possible revenue recognition concern.")
    altman: Optional[AltmanZScore] = None
    if period.balance.total_assets > 0:
        try:
            altman = altman_z_score(period, model="public_manufacturing" if period.share_price else "private")
            if altman.zone == "distress":
                score -= 10
                red.append("Altman Z-score places the company in the distress zone.")
        except ValidationError:
            altman = None
    if period.cash_flow.stock_based_compensation > 0.1 * max(period.cash_flow.operating_cash_flow, EPSILON):
        score -= 5
        red.append("Stock-based compensation exceeds 10% of operating cash flow.")
    score = clamp(score, 0.0, 100.0)
    grade = "A" if score >= 80 else "B" if score >= 65 else "C" if score >= 50 else "D" if score >= 35 else "F"
    return EarningsQualityReport(
        score=score,
        grade=grade,
        sloan_accrual_ratio=sloan,
        cash_conversion=conversion,
        beneish=beneish,
        piotroski=piotroski,
        altman=altman,
        red_flags=red,
        strengths=good,
    )


# =============================================================================
# SECTION 10. COST OF CAPITAL
# =============================================================================


def capm_cost_of_equity(
    risk_free: float,
    beta: float,
    market_risk_premium: float,
    *,
    size_premium: float = 0.0,
    country_risk_premium: float = 0.0,
    specific_risk_premium: float = 0.0,
) -> float:
    """Build-up CAPM: rf + beta * MRP + size + country + company specific."""
    return risk_free + beta * market_risk_premium + size_premium + country_risk_premium + specific_risk_premium


def fama_french_cost_of_equity(
    risk_free: float,
    betas: Mapping[str, float],
    premiums: Mapping[str, float],
) -> float:
    """Multi-factor cost of equity: rf + sum(beta_k * premium_k)."""
    missing = set(betas) - set(premiums)
    require(not missing, "a premium is required for every factor beta", missing=sorted(missing))
    return risk_free + sum(betas[k] * premiums[k] for k in betas)


def gordon_implied_cost_of_equity(price: float, next_dividend: float, growth: float) -> float:
    """Market-implied cost of equity from the Gordon growth model."""
    ensure_positive(price, "price")
    return next_dividend / price + growth


def bond_yield_plus_premium(bond_yield: float, premium: float = 0.035) -> float:
    """Bond-yield-plus-risk-premium approach to the cost of equity."""
    return bond_yield + premium


def unlever_beta(levered_beta: float, debt_to_equity: float, tax_rate: float, debt_beta: float = 0.0) -> float:
    """Hamada unlevering (with optional debt beta)."""
    return (levered_beta + debt_beta * (1 - tax_rate) * debt_to_equity) / (1 + (1 - tax_rate) * debt_to_equity)


def relever_beta(unlevered_beta: float, debt_to_equity: float, tax_rate: float, debt_beta: float = 0.0) -> float:
    """Hamada relevering (with optional debt beta)."""
    return unlevered_beta + (unlevered_beta - debt_beta) * (1 - tax_rate) * debt_to_equity


def blume_adjusted_beta(raw_beta: float, weight: float = 2.0 / 3.0) -> float:
    """Blume adjustment pulling beta towards 1."""
    return weight * raw_beta + (1 - weight) * 1.0


def vasicek_adjusted_beta(raw_beta: float, beta_se: float, prior_mean: float = 1.0, prior_sd: float = 0.5) -> float:
    """Bayesian (Vasicek) shrinkage of a regression beta."""
    ensure_positive(beta_se, "beta_se")
    ensure_positive(prior_sd, "prior_sd")
    w = prior_sd**2 / (prior_sd**2 + beta_se**2)
    return w * raw_beta + (1 - w) * prior_mean


def estimate_beta(asset_returns: ArrayLike, market_returns: ArrayLike) -> dict[str, float]:
    """OLS beta with standard error, alpha and R-squared."""
    y = as_array(asset_returns, "asset_returns", min_length=3)
    x = as_array(market_returns, "market_returns", min_length=3)
    ensure_same_length(y, x, names=["asset", "market"])
    var_x = np.var(x, ddof=1)
    require(var_x > EPSILON, "market returns have zero variance")
    beta = float(np.cov(y, x, ddof=1)[0, 1] / var_x)
    alpha = float(y.mean() - beta * x.mean())
    resid = y - alpha - beta * x
    n = len(y)
    s2 = float(resid @ resid / (n - 2)) if n > 2 else float("nan")
    se = math.sqrt(s2 / (var_x * (n - 1))) if n > 2 else float("nan")
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    return {"beta": beta, "alpha": alpha, "beta_se": se, "r_squared": r2, "observations": n}


SYNTHETIC_RATING_TABLE: list[tuple[float, str, float]] = [
    # (minimum interest coverage, rating, default spread) for large firms.
    (8.50, "AAA", 0.0059),
    (6.50, "AA", 0.0070),
    (5.50, "A+", 0.0092),
    (4.25, "A", 0.0107),
    (3.00, "A-", 0.0121),
    (2.50, "BBB", 0.0156),
    (2.25, "BB+", 0.0200),
    (2.00, "BB", 0.0240),
    (1.75, "B+", 0.0351),
    (1.50, "B", 0.0421),
    (1.25, "B-", 0.0515),
    (0.80, "CCC", 0.0820),
    (0.65, "CC", 0.0864),
    (0.20, "C", 0.1134),
    (-1e18, "D", 0.1512),
]


def synthetic_rating(interest_coverage: float) -> tuple[str, float]:
    """Map interest coverage to a synthetic credit rating and default spread."""
    if not math.isfinite(interest_coverage):
        return "AAA", SYNTHETIC_RATING_TABLE[0][2]
    for threshold, rating, spread in SYNTHETIC_RATING_TABLE:
        if interest_coverage >= threshold:
            return rating, spread
    return "D", SYNTHETIC_RATING_TABLE[-1][2]


def pre_tax_cost_of_debt(
    risk_free: float,
    *,
    interest_coverage: Optional[float] = None,
    credit_spread: Optional[float] = None,
    interest_expense: Optional[float] = None,
    average_debt: Optional[float] = None,
) -> float:
    """Cost of debt from an explicit spread, a synthetic rating, or the book rate."""
    if credit_spread is not None:
        return risk_free + credit_spread
    if interest_coverage is not None:
        return risk_free + synthetic_rating(interest_coverage)[1]
    if interest_expense is not None and average_debt:
        return interest_expense / average_debt
    raise ValidationError("provide a credit spread, interest coverage, or interest expense with debt")


@dataclass
class WACCResult(ResultBase):
    wacc: float
    cost_of_equity: float
    after_tax_cost_of_debt: float
    cost_of_preferred: float
    weight_equity: float
    weight_debt: float
    weight_preferred: float


def wacc(
    equity_value: float,
    debt_value: float,
    cost_of_equity: float,
    cost_of_debt: float,
    tax_rate: float,
    *,
    preferred_value: float = 0.0,
    cost_of_preferred: float = 0.0,
) -> WACCResult:
    """Weighted average cost of capital using market-value weights."""
    ensure_positive(equity_value, "equity_value", allow_zero=True)
    ensure_positive(debt_value, "debt_value", allow_zero=True)
    total = equity_value + debt_value + preferred_value
    require(total > 0, "total capital must be positive")
    we, wd, wp = equity_value / total, debt_value / total, preferred_value / total
    kd_after = cost_of_debt * (1 - tax_rate)
    return WACCResult(
        wacc=we * cost_of_equity + wd * kd_after + wp * cost_of_preferred,
        cost_of_equity=cost_of_equity,
        after_tax_cost_of_debt=kd_after,
        cost_of_preferred=cost_of_preferred,
        weight_equity=we,
        weight_debt=wd,
        weight_preferred=wp,
    )


def optimal_capital_structure(
    unlevered_beta: float,
    risk_free: float,
    market_risk_premium: float,
    tax_rate: float,
    ebit: float,
    firm_value: float,
    debt_ratios: Optional[Sequence[float]] = None,
) -> list[dict[str, float]]:
    """WACC across debt ratios, with synthetic ratings driving the cost of debt.

    Interest coverage is computed from EBIT and the implied interest bill
    using the spread for the previous rating iteration (fixed-point loop).
    """
    ratios = debt_ratios or [i / 10 for i in range(0, 10)]
    rows: list[dict[str, float]] = []
    for dr in ratios:
        require(0 <= dr < 1, "debt ratios must lie in [0, 1)")
        debt = dr * firm_value
        equity = firm_value - debt
        de = debt / equity
        beta = relever_beta(unlevered_beta, de, tax_rate)
        ke = risk_free + beta * market_risk_premium
        spread = SYNTHETIC_RATING_TABLE[0][2]
        rating = "AAA"
        for _ in range(20):
            interest = debt * (risk_free + spread)
            coverage = ebit / interest if interest > 0 else float("inf")
            new_rating, new_spread = synthetic_rating(coverage)
            if new_rating == rating:
                break
            rating, spread = new_rating, new_spread
        kd = risk_free + spread
        effective_tax = tax_rate if dr == 0 else min(tax_rate, tax_rate * ebit / max(debt * kd, EPSILON))
        result = wacc(equity, debt, ke, kd, effective_tax)
        rows.append(
            {
                "debt_ratio": dr,
                "beta": beta,
                "cost_of_equity": ke,
                "rating": rating,
                "cost_of_debt": kd,
                "wacc": result.wacc,
            }
        )
    return rows


def equity_risk_premium_implied(
    index_level: float,
    expected_cash_yield: float,
    growth_years: int,
    growth_rate: float,
    terminal_growth: float,
    risk_free: float,
) -> float:
    """Implied ERP from a two-stage model of index cash returns (Damodaran style)."""
    ensure_positive(index_level, "index_level")
    base_cash = index_level * expected_cash_yield

    def value_at(r: float) -> float:
        total = 0.0
        cash = base_cash
        for t in range(1, growth_years + 1):
            cash *= 1 + growth_rate
            total += cash / (1 + r) ** t
        terminal = cash * (1 + terminal_growth) / (r - terminal_growth)
        return total + terminal / (1 + r) ** growth_years - index_level

    r = sopt.brentq(value_at, terminal_growth + 1e-4, 1.0)
    return r - risk_free


# =============================================================================
# SECTION 11. DISCOUNTED CASH FLOW VALUATION
# =============================================================================


@dataclass
class DCFAssumptions(ResultBase):
    """Driver-based assumptions for a free cash flow to the firm DCF."""

    base_revenue: float
    revenue_growth: list[float]
    ebit_margin: list[float]
    tax_rate: float
    da_pct_revenue: float
    capex_pct_revenue: float
    nwc_pct_revenue: float
    wacc: float
    terminal_growth: float = 0.025
    terminal_method: str = "gordon"
    exit_multiple: float = 10.0
    mid_year: bool = True
    net_debt: float = 0.0
    minority_interest: float = 0.0
    non_operating_assets: float = 0.0
    shares_outstanding: float = 1.0

    def validate(self) -> None:
        require(self.base_revenue > 0, "base revenue must be positive")
        require(len(self.revenue_growth) >= 1, "at least one forecast year is required")
        require(len(self.ebit_margin) in (1, len(self.revenue_growth)),
                "ebit_margin must have one value or one per forecast year")
        require(0 <= self.tax_rate < 1, "tax_rate must lie in [0, 1)")
        require(self.wacc > 0, "wacc must be positive")
        require(self.terminal_method in {"gordon", "exit_multiple"}, "unknown terminal method")
        if self.terminal_method == "gordon":
            require(self.wacc > self.terminal_growth, "wacc must exceed terminal growth")
        require(self.shares_outstanding > 0, "shares outstanding must be positive")


@dataclass
class DCFYear(ResultBase):
    year: int
    revenue: float
    ebit: float
    nopat: float
    depreciation: float
    capex: float
    change_in_nwc: float
    fcff: float
    discount_factor: float
    present_value: float


@dataclass
class DCFResult(ResultBase):
    projections: list[DCFYear]
    pv_forecast: float
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    equity_value: float
    value_per_share: float
    terminal_value_share: float
    implied_exit_multiple: float
    implied_perpetual_growth: float


def project_fcff(assumptions: DCFAssumptions) -> list[DCFYear]:
    """Build year-by-year FCFF projections from the drivers."""
    a = assumptions
    a.validate()
    n = len(a.revenue_growth)
    margins = a.ebit_margin * n if len(a.ebit_margin) == 1 else a.ebit_margin
    rows: list[DCFYear] = []
    revenue = a.base_revenue
    nwc_prev = a.base_revenue * a.nwc_pct_revenue
    for t in range(1, n + 1):
        revenue = revenue * (1 + a.revenue_growth[t - 1])
        ebit = revenue * margins[t - 1]
        nopat = ebit * (1 - a.tax_rate)
        dep = revenue * a.da_pct_revenue
        capex = revenue * a.capex_pct_revenue
        nwc = revenue * a.nwc_pct_revenue
        delta = nwc - nwc_prev
        nwc_prev = nwc
        fcff = nopat + dep - capex - delta
        timing = t - 0.5 if a.mid_year else t
        df = 1.0 / (1 + a.wacc) ** timing
        rows.append(DCFYear(t, revenue, ebit, nopat, dep, capex, delta, fcff, df, fcff * df))
    return rows


def dcf_valuation(assumptions: DCFAssumptions) -> DCFResult:
    """Enterprise and equity value from an FCFF DCF."""
    a = assumptions
    rows = project_fcff(a)
    last = rows[-1]
    n = len(rows)
    pv_forecast = sum(r.present_value for r in rows)
    ebitda_last = last.ebit + last.depreciation
    if a.terminal_method == "gordon":
        tv = last.fcff * (1 + a.terminal_growth) / (a.wacc - a.terminal_growth)
    else:
        tv = ebitda_last * a.exit_multiple
    # The terminal value is discounted from the end of the final year, with a
    # half-year uplift under the mid-year convention for the Gordon method.
    tv_timing = n - 0.5 if (a.mid_year and a.terminal_method == "gordon") else n
    pv_tv = tv / (1 + a.wacc) ** tv_timing
    ev = pv_forecast + pv_tv
    equity = ev - a.net_debt - a.minority_interest + a.non_operating_assets
    implied_multiple = safe_divide(tv, ebitda_last)
    implied_growth = safe_divide(tv * a.wacc - last.fcff, tv + last.fcff)
    return DCFResult(
        projections=rows,
        pv_forecast=pv_forecast,
        terminal_value=tv,
        pv_terminal_value=pv_tv,
        enterprise_value=ev,
        equity_value=equity,
        value_per_share=equity / a.shares_outstanding,
        terminal_value_share=safe_divide(pv_tv, ev),
        implied_exit_multiple=implied_multiple,
        implied_perpetual_growth=implied_growth,
    )


def dcf_sensitivity_grid(
    assumptions: DCFAssumptions,
    wacc_values: Sequence[float],
    growth_values: Sequence[float],
) -> pd.DataFrame:
    """Value per share across WACC (rows) and terminal growth (columns)."""
    grid: dict[float, dict[float, float]] = {}
    for g in growth_values:
        column: dict[float, float] = {}
        for w in wacc_values:
            if w <= g:
                column[w] = float("nan")
                continue
            trial = dataclasses.replace(assumptions, wacc=w, terminal_growth=g)
            column[w] = dcf_valuation(trial).value_per_share
        grid[g] = column
    frame = pd.DataFrame(grid)
    frame.index.name = "wacc"
    frame.columns.name = "terminal_growth"
    return frame


def reverse_dcf_growth(assumptions: DCFAssumptions, target_price: float) -> float:
    """Constant revenue growth rate that justifies ``target_price``."""
    ensure_positive(target_price, "target_price")
    n = len(assumptions.revenue_growth)

    def gap(g: float) -> float:
        trial = dataclasses.replace(assumptions, revenue_growth=[g] * n)
        return dcf_valuation(trial).value_per_share - target_price

    try:
        return float(sopt.brentq(gap, -0.5, 2.0))
    except ValueError as exc:
        raise ConvergenceError("no growth rate in [-50%, 200%] matches the target price") from exc


def fcfe_dcf(
    fcfe_forecast: ArrayLike,
    cost_of_equity: float,
    terminal_growth: float,
    shares_outstanding: float,
) -> dict[str, float]:
    """Equity value directly from forecast free cash flow to equity."""
    cfs = as_array(fcfe_forecast, "fcfe_forecast")
    require(cost_of_equity > terminal_growth, "cost of equity must exceed terminal growth")
    n = len(cfs)
    pv = float(sum(cfs[t] / (1 + cost_of_equity) ** (t + 1) for t in range(n)))
    tv = cfs[-1] * (1 + terminal_growth) / (cost_of_equity - terminal_growth)
    pv_tv = tv / (1 + cost_of_equity) ** n
    equity = pv + pv_tv
    return {
        "pv_forecast": pv,
        "terminal_value": float(tv),
        "pv_terminal_value": float(pv_tv),
        "equity_value": float(equity),
        "value_per_share": float(equity / shares_outstanding),
    }


def apv_valuation(
    unlevered_fcf: ArrayLike,
    unlevered_cost_of_equity: float,
    terminal_growth: float,
    debt_schedule: ArrayLike,
    cost_of_debt: float,
    tax_rate: float,
    *,
    expected_bankruptcy_cost: float = 0.0,
) -> dict[str, float]:
    """Adjusted present value: unlevered value + PV of tax shields - distress costs."""
    fcf = as_array(unlevered_fcf, "unlevered_fcf")
    debt = as_array(debt_schedule, "debt_schedule")
    require(len(debt) == len(fcf), "debt schedule must match the forecast horizon")
    ku = unlevered_cost_of_equity
    require(ku > terminal_growth, "unlevered cost of equity must exceed growth")
    n = len(fcf)
    pv_fcf = float(sum(fcf[t] / (1 + ku) ** (t + 1) for t in range(n)))
    tv = fcf[-1] * (1 + terminal_growth) / (ku - terminal_growth)
    unlevered_value = pv_fcf + tv / (1 + ku) ** n
    shields = debt * cost_of_debt * tax_rate
    pv_shields = float(sum(shields[t] / (1 + cost_of_debt) ** (t + 1) for t in range(n)))
    terminal_shield = shields[-1] * (1 + terminal_growth) / (ku - terminal_growth) / (1 + ku) ** n
    total_shield = pv_shields + terminal_shield
    return {
        "unlevered_value": unlevered_value,
        "pv_tax_shields": total_shield,
        "expected_bankruptcy_cost": expected_bankruptcy_cost,
        "apv": unlevered_value + total_shield - expected_bankruptcy_cost,
    }


def dcf_from_company(
    company: CompanyFinancials,
    *,
    wacc_rate: float,
    years: int = 5,
    terminal_growth: float = 0.025,
    growth_fade_to: Optional[float] = None,
) -> DCFResult:
    """Auto-calibrate DCF drivers from historical statements and value the firm."""
    require(len(company.periods) >= 2, "at least two periods are needed to calibrate a DCF")
    revenues = company.series("income", "revenue")
    hist_growth = [pct_change(revenues[i], revenues[i - 1]) for i in range(1, len(revenues))]
    start_growth = float(np.nanmean(hist_growth))
    end_growth = terminal_growth if growth_fade_to is None else growth_fade_to
    growth_path = list(np.linspace(start_growth, end_growth, years))
    latest = company.latest
    inc, bal, cf = latest.income, latest.balance, latest.cash_flow
    margin = safe_divide(inc.operating_income, inc.revenue, 0.1)
    return dcf_valuation(
        DCFAssumptions(
            base_revenue=inc.revenue,
            revenue_growth=growth_path,
            ebit_margin=[margin],
            tax_rate=clamp(inc.effective_tax_rate, 0.0, 0.4),
            da_pct_revenue=safe_divide(inc.depreciation_amortization, inc.revenue, 0.03),
            capex_pct_revenue=safe_divide(abs(cf.capital_expenditure), inc.revenue, 0.04),
            nwc_pct_revenue=safe_divide(bal.operating_working_capital, inc.revenue, 0.1),
            wacc=wacc_rate,
            terminal_growth=terminal_growth,
            net_debt=bal.net_debt,
            minority_interest=bal.minority_interest,
            shares_outstanding=inc.shares_diluted or inc.shares_basic or 1.0,
        )
    )


# =============================================================================
# SECTION 12. DIVIDEND DISCOUNT MODELS
# =============================================================================


def gordon_growth_value(current_dividend: float, required_return: float, growth: float) -> float:
    """Constant-growth DDM: D1 / (r - g) with D1 = D0 * (1 + g)."""
    require(required_return > growth, "required return must exceed growth")
    return current_dividend * (1 + growth) / (required_return - growth)


def two_stage_ddm(
    current_dividend: float,
    required_return: float,
    high_growth: float,
    high_growth_years: int,
    stable_growth: float,
    *,
    stable_required_return: Optional[float] = None,
) -> dict[str, Any]:
    """Two-stage DDM with an optional different discount rate in maturity."""
    ensure_int(high_growth_years, "high_growth_years", minimum=1)
    r_stable = stable_required_return if stable_required_return is not None else required_return
    require(r_stable > stable_growth, "stable required return must exceed stable growth")
    dividends = []
    pv_dividends = 0.0
    dividend = current_dividend
    for t in range(1, high_growth_years + 1):
        dividend *= 1 + high_growth
        dividends.append(dividend)
        pv_dividends += dividend / (1 + required_return) ** t
    terminal = dividend * (1 + stable_growth) / (r_stable - stable_growth)
    pv_terminal = terminal / (1 + required_return) ** high_growth_years
    return {
        "dividends": dividends,
        "pv_dividends": pv_dividends,
        "terminal_price": terminal,
        "pv_terminal": pv_terminal,
        "value": pv_dividends + pv_terminal,
    }


def h_model_value(
    current_dividend: float,
    required_return: float,
    initial_growth: float,
    stable_growth: float,
    half_life_years: float,
) -> float:
    """Fuller-Hsia H-model with linearly declining growth.

    V = D0 * [(1 + gL) + H * (gS - gL)] / (r - gL), where H is half the
    length of the high-growth period.
    """
    require(required_return > stable_growth, "required return must exceed stable growth")
    return current_dividend * ((1 + stable_growth) + half_life_years * (initial_growth - stable_growth)) / (
        required_return - stable_growth
    )


def three_stage_ddm(
    current_dividend: float,
    required_return: float,
    high_growth: float,
    high_years: int,
    transition_years: int,
    stable_growth: float,
) -> dict[str, Any]:
    """Three-stage DDM with linear growth decline during the transition."""
    ensure_int(high_years, "high_years", minimum=0)
    ensure_int(transition_years, "transition_years", minimum=0)
    require(required_return > stable_growth, "required return must exceed stable growth")
    path: list[float] = [high_growth] * high_years
    for k in range(1, transition_years + 1):
        path.append(high_growth - (high_growth - stable_growth) * k / (transition_years + 1))
    dividend = current_dividend
    dividends: list[float] = []
    pv = 0.0
    for t, g in enumerate(path, start=1):
        dividend *= 1 + g
        dividends.append(dividend)
        pv += dividend / (1 + required_return) ** t
    n = len(path)
    terminal = dividend * (1 + stable_growth) / (required_return - stable_growth)
    pv_terminal = terminal / (1 + required_return) ** n
    return {
        "growth_path": path,
        "dividends": dividends,
        "pv_dividends": pv,
        "terminal_price": terminal,
        "pv_terminal": pv_terminal,
        "value": pv + pv_terminal,
    }


def sustainable_growth_rate(roe: float, payout_ratio: float) -> float:
    """g = ROE x retention ratio."""
    ensure_in_range(payout_ratio, -1.0, 2.0, "payout_ratio")
    return roe * (1 - payout_ratio)


def implied_growth_from_price(price: float, current_dividend: float, required_return: float) -> float:
    """Growth implied by the Gordon model given the market price."""
    ensure_positive(price, "price")
    return (price * required_return - current_dividend) / (price + current_dividend)


def present_value_growth_opportunities(price: float, eps: float, required_return: float) -> dict[str, float]:
    """Split price into no-growth value (E/r) and PVGO."""
    ensure_positive(required_return, "required_return")
    no_growth = eps / required_return
    return {
        "no_growth_value": no_growth,
        "pvgo": price - no_growth,
        "pvgo_share": safe_divide(price - no_growth, price),
    }


def justified_pe(payout_ratio: float, required_return: float, growth: float, *, leading: bool = True) -> float:
    """Justified P/E from the Gordon model (leading or trailing)."""
    require(required_return > growth, "required return must exceed growth")
    base = payout_ratio / (required_return - growth)
    return base if leading else base * (1 + growth)


def justified_pb(roe: float, required_return: float, growth: float) -> float:
    """Justified P/B = (ROE - g) / (r - g)."""
    require(required_return > growth, "required return must exceed growth")
    return (roe - growth) / (required_return - growth)


def dividend_safety(eps: float, dps: float, fcf_per_share: float, net_debt_to_ebitda: float) -> dict[str, Any]:
    """Score dividend sustainability on coverage and balance-sheet strength."""
    eps_cover = safe_divide(eps, dps)
    fcf_cover = safe_divide(fcf_per_share, dps)
    score = 0
    reasons = []
    if math.isfinite(eps_cover) and eps_cover >= 1.5:
        score += 1
        reasons.append("earnings cover the dividend at least 1.5x")
    if math.isfinite(fcf_cover) and fcf_cover >= 1.2:
        score += 1
        reasons.append("free cash flow covers the dividend at least 1.2x")
    if math.isfinite(net_debt_to_ebitda) and net_debt_to_ebitda < 2.5:
        score += 1
        reasons.append("leverage is moderate")
    label = {3: "safe", 2: "adequate", 1: "at risk", 0: "unsafe"}[score]
    return {"eps_coverage": eps_cover, "fcf_coverage": fcf_cover, "score": score, "label": label, "reasons": reasons}


# =============================================================================
# SECTION 13. COMPARABLE COMPANY VALUATION
# =============================================================================


@dataclass
class PeerMetrics(ResultBase):
    """Market and fundamental data for one comparable company."""

    ticker: str
    market_cap: float
    enterprise_value: float
    revenue: float
    ebitda: float
    ebit: float
    net_income: float
    book_value: float
    revenue_growth: float = 0.0
    sector: str = ""

    def multiples(self) -> dict[str, float]:
        return {
            "ev_revenue": safe_divide(self.enterprise_value, self.revenue),
            "ev_ebitda": safe_divide(self.enterprise_value, self.ebitda) if self.ebitda > 0 else float("nan"),
            "ev_ebit": safe_divide(self.enterprise_value, self.ebit) if self.ebit > 0 else float("nan"),
            "pe": safe_divide(self.market_cap, self.net_income) if self.net_income > 0 else float("nan"),
            "pb": safe_divide(self.market_cap, self.book_value) if self.book_value > 0 else float("nan"),
        }


@dataclass
class MultipleSummary(ResultBase):
    multiple: str
    count: int
    mean: float
    median: float
    harmonic_mean: float
    low_quartile: float
    high_quartile: float
    trimmed_mean: float


def summarize_multiples(peers: Sequence[PeerMetrics], *, trim: float = 0.1) -> dict[str, MultipleSummary]:
    """Statistical summary of each multiple across a peer set (NaNs excluded)."""
    require(len(peers) >= 2, "at least two peers are required")
    table = pd.DataFrame([p.multiples() for p in peers])
    out: dict[str, MultipleSummary] = {}
    for col in table.columns:
        vals = table[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        out[col] = MultipleSummary(
            multiple=col,
            count=int(len(vals)),
            mean=float(vals.mean()),
            median=float(np.median(vals)),
            harmonic_mean=harmonic_mean(vals),
            low_quartile=float(np.quantile(vals, 0.25)),
            high_quartile=float(np.quantile(vals, 0.75)),
            trimmed_mean=float(sstats.trim_mean(vals, trim)) if len(vals) >= 3 else float(vals.mean()),
        )
    return out


@dataclass
class ComparablesValuation(ResultBase):
    target: str
    implied_values: dict[str, dict[str, float]]
    football_field: list[dict[str, float]]
    blended_equity_value: float
    blended_value_per_share: float


def comparable_valuation(
    target: PeerMetrics,
    peers: Sequence[PeerMetrics],
    *,
    net_debt: float,
    shares_outstanding: float,
    weights: Optional[Mapping[str, float]] = None,
    statistic: str = "median",
) -> ComparablesValuation:
    """Value a target from peer multiples.

    EV multiples are converted to equity by subtracting net debt.  The
    football field reports the equity value per share implied by the low
    quartile, the chosen statistic and the high quartile of each multiple.
    """
    ensure_positive(shares_outstanding, "shares_outstanding")
    summary = summarize_multiples(peers)
    drivers = {
        "ev_revenue": (target.revenue, True),
        "ev_ebitda": (target.ebitda, True),
        "ev_ebit": (target.ebit, True),
        "pe": (target.net_income, False),
        "pb": (target.book_value, False),
    }
    implied: dict[str, dict[str, float]] = {}
    field_rows: list[dict[str, float]] = []
    for name, stats in summary.items():
        metric, is_ev = drivers[name]
        if metric <= 0:
            continue
        values = {}
        for label, mult in (("low", stats.low_quartile), ("mid", getattr(stats, statistic)), ("high", stats.high_quartile)):
            value = mult * metric
            equity = value - net_debt if is_ev else value
            values[label] = equity / shares_outstanding
        implied[name] = values
        field_rows.append({"multiple": name, **values})
    require(bool(implied), "no usable multiples for the target")
    w = dict(weights) if weights else {k: 1.0 for k in implied}
    total_w = sum(w.get(k, 0.0) for k in implied)
    require(total_w > 0, "weights must include at least one usable multiple")
    blended_ps = sum(implied[k]["mid"] * w.get(k, 0.0) for k in implied) / total_w
    return ComparablesValuation(
        target=target.ticker,
        implied_values=implied,
        football_field=field_rows,
        blended_equity_value=blended_ps * shares_outstanding,
        blended_value_per_share=blended_ps,
    )


def regression_multiple(peers: Sequence[PeerMetrics], multiple: str = "ev_ebitda") -> dict[str, float]:
    """Regress a multiple on revenue growth to growth-adjust peer valuations."""
    pairs = [(p.revenue_growth, p.multiples()[multiple]) for p in peers]
    pairs = [(g, m) for g, m in pairs if math.isfinite(m) and m > 0]
    require(len(pairs) >= 3, "at least three valid peers are required for a regression")
    x = np.array([g for g, _ in pairs])
    y = np.array([m for _, m in pairs])
    slope, intercept, r, p, se = sstats.linregress(x, y)
    return {"intercept": float(intercept), "slope": float(slope), "r_squared": float(r**2),
            "p_value": float(p), "std_err": float(se)}


def peg_ratio(pe: float, growth_rate_pct: float) -> float:
    """PEG ratio using growth expressed in percent (e.g. 15 for 15%)."""
    return safe_divide(pe, growth_rate_pct)


def select_peers(
    universe: Sequence[PeerMetrics],
    target: PeerMetrics,
    *,
    max_peers: int = 8,
    size_band: float = 4.0,
) -> list[PeerMetrics]:
    """Choose peers in the same sector within a market cap band, nearest first."""
    candidates = [
        p for p in universe
        if p.ticker != target.ticker
        and (not target.sector or p.sector == target.sector)
        and target.market_cap / size_band <= p.market_cap <= target.market_cap * size_band
    ]

    def distance(p: PeerMetrics) -> float:
        size = abs(math.log(max(p.market_cap, 1.0) / max(target.market_cap, 1.0)))
        growth = abs(p.revenue_growth - target.revenue_growth) * 5
        return size + growth

    return sorted(candidates, key=distance)[:max_peers]


# =============================================================================
# SECTION 14. ENTERPRISE VALUE
# =============================================================================


@dataclass
class EnterpriseValueBridge(ResultBase):
    market_cap: float
    plus_debt: float
    plus_leases: float
    plus_preferred: float
    plus_minority_interest: float
    plus_pension_deficit: float
    less_cash: float
    less_investments: float
    less_associates: float
    enterprise_value: float


def enterprise_value_bridge(
    share_price: float,
    diluted_shares: float,
    *,
    total_debt: float = 0.0,
    leases: float = 0.0,
    preferred: float = 0.0,
    minority_interest: float = 0.0,
    pension_deficit: float = 0.0,
    cash: float = 0.0,
    investments: float = 0.0,
    associates: float = 0.0,
) -> EnterpriseValueBridge:
    """Market capitalisation to enterprise value bridge."""
    mcap = share_price * diluted_shares
    ev = mcap + total_debt + leases + preferred + minority_interest + pension_deficit - cash - investments - associates
    return EnterpriseValueBridge(
        market_cap=mcap,
        plus_debt=total_debt,
        plus_leases=leases,
        plus_preferred=preferred,
        plus_minority_interest=minority_interest,
        plus_pension_deficit=pension_deficit,
        less_cash=cash,
        less_investments=investments,
        less_associates=associates,
        enterprise_value=ev,
    )


def equity_value_from_ev(
    enterprise_value: float,
    *,
    net_debt: float,
    preferred: float = 0.0,
    minority_interest: float = 0.0,
    non_operating_assets: float = 0.0,
) -> float:
    """Reverse bridge from EV to equity value."""
    return enterprise_value - net_debt - preferred - minority_interest + non_operating_assets


def treasury_stock_method(
    basic_shares: float,
    share_price: float,
    options: Sequence[tuple[float, float]],
    *,
    rsus: float = 0.0,
) -> dict[str, float]:
    """Diluted share count via the treasury stock method.

    ``options`` is a list of ``(count, strike)`` tranches.  Only in-the-money
    tranches dilute; exercise proceeds repurchase shares at market.
    """
    ensure_positive(share_price, "share_price")
    new_shares = 0.0
    repurchased = 0.0
    for count, strike in options:
        if strike < share_price:
            new_shares += count
            repurchased += count * strike / share_price
    diluted = basic_shares + new_shares - repurchased + rsus
    return {
        "basic_shares": basic_shares,
        "options_exercised": new_shares,
        "shares_repurchased": repurchased,
        "rsus": rsus,
        "diluted_shares": diluted,
        "dilution_pct": safe_divide(diluted - basic_shares, basic_shares),
    }


def convertible_dilution(
    basic_shares: float,
    net_income: float,
    convertible_face: float,
    conversion_price: float,
    coupon_rate: float,
    tax_rate: float,
) -> dict[str, Any]:
    """If-converted method: is the convertible dilutive to EPS?"""
    ensure_positive(conversion_price, "conversion_price")
    extra_shares = convertible_face / conversion_price
    interest_saved = convertible_face * coupon_rate * (1 - tax_rate)
    basic_eps = net_income / basic_shares
    if_converted_eps = (net_income + interest_saved) / (basic_shares + extra_shares)
    dilutive = if_converted_eps < basic_eps
    return {
        "basic_eps": basic_eps,
        "if_converted_eps": if_converted_eps,
        "dilutive": dilutive,
        "diluted_eps": if_converted_eps if dilutive else basic_eps,
        "additional_shares": extra_shares if dilutive else 0.0,
    }


def ev_multiples(enterprise_value: float, income: IncomeStatement, *, ufcf: Optional[float] = None) -> dict[str, float]:
    """Core EV-based multiples for a company."""
    out = {
        "ev_revenue": safe_divide(enterprise_value, income.revenue),
        "ev_gross_profit": safe_divide(enterprise_value, income.gross_profit),
        "ev_ebitda": safe_divide(enterprise_value, income.ebitda),
        "ev_ebit": safe_divide(enterprise_value, income.operating_income),
    }
    if ufcf is not None:
        out["ev_ufcf"] = safe_divide(enterprise_value, ufcf)
        out["ufcf_yield"] = safe_divide(ufcf, enterprise_value)
    return out


def implied_share_price_from_ev(
    enterprise_value: float,
    net_debt: float,
    diluted_shares: float,
    *,
    other_claims: float = 0.0,
) -> float:
    """Value per share implied by an enterprise value."""
    ensure_positive(diluted_shares, "diluted_shares")
    return (enterprise_value - net_debt - other_claims) / diluted_shares


def accretion_dilution(
    acquirer_net_income: float,
    acquirer_shares: float,
    target_net_income: float,
    purchase_price: float,
    acquirer_share_price: float,
    *,
    stock_pct: float = 0.5,
    debt_rate: float = 0.06,
    cash_yield: float = 0.03,
    cash_used: float = 0.0,
    synergies: float = 0.0,
    tax_rate: float = 0.25,
) -> dict[str, float]:
    """Pro forma EPS accretion / dilution for an acquisition."""
    ensure_in_range(stock_pct, 0.0, 1.0, "stock_pct")
    ensure_positive(acquirer_share_price, "acquirer_share_price")
    new_shares = purchase_price * stock_pct / acquirer_share_price
    debt_funded = max(purchase_price * (1 - stock_pct) - cash_used, 0.0)
    after_tax_interest = debt_funded * debt_rate * (1 - tax_rate)
    foregone_interest = cash_used * cash_yield * (1 - tax_rate)
    pro_forma_ni = (
        acquirer_net_income + target_net_income + synergies * (1 - tax_rate)
        - after_tax_interest - foregone_interest
    )
    standalone = acquirer_net_income / acquirer_shares
    pro_forma = pro_forma_ni / (acquirer_shares + new_shares)
    return {
        "standalone_eps": standalone,
        "pro_forma_eps": pro_forma,
        "accretion_pct": pro_forma / standalone - 1.0,
        "new_shares_issued": new_shares,
        "new_debt": debt_funded,
        "breakeven_synergies": max(
            0.0,
            (standalone * (acquirer_shares + new_shares) - (pro_forma_ni - synergies * (1 - tax_rate)))
            / (1 - tax_rate),
        ),
    }


# =============================================================================
# SECTION 15. FREE CASH FLOW MODELLING
# =============================================================================


@dataclass
class OperatingModelDrivers(ResultBase):
    """Per-year drivers for a three-statement style operating model."""

    revenue_growth: list[float]
    gross_margin: list[float]
    opex_pct_revenue: list[float]
    da_pct_ppe: float = 0.10
    capex_pct_revenue: float = 0.05
    tax_rate: float = 0.25
    dso: float = 45.0
    dio: float = 60.0
    dpo: float = 40.0
    interest_rate_on_debt: float = 0.05
    interest_rate_on_cash: float = 0.02
    mandatory_debt_repayment: float = 0.0
    payout_ratio: float = 0.0
    minimum_cash: float = 0.0

    def horizon(self) -> int:
        lengths = {len(self.revenue_growth), len(self.gross_margin), len(self.opex_pct_revenue)}
        require(len(lengths) == 1, "driver lists must share the same length")
        return len(self.revenue_growth)


@dataclass
class ModelYear(ResultBase):
    year: int
    revenue: float
    gross_profit: float
    opex: float
    depreciation: float
    ebit: float
    interest_expense: float
    interest_income: float
    pretax_income: float
    taxes: float
    net_income: float
    receivables: float
    inventory: float
    payables: float
    net_working_capital: float
    change_in_nwc: float
    capex: float
    ppe: float
    cfo: float
    fcf: float
    dividends: float
    debt: float
    cash: float
    equity: float
    revolver_draw: float


def build_operating_model(
    drivers: OperatingModelDrivers,
    *,
    base_revenue: float,
    base_ppe: float,
    base_debt: float,
    base_cash: float,
    base_equity: float,
    base_nwc: Optional[float] = None,
) -> list[ModelYear]:
    """Integrated income statement, balance sheet and cash flow projection.

    Interest is computed on opening balances to avoid circularity.  When cash
    would drop below ``minimum_cash`` a revolver is drawn; surplus cash first
    repays the revolver.
    """
    n = drivers.horizon()
    revenue = base_revenue
    ppe = base_ppe
    debt = base_debt
    cash = base_cash
    equity = base_equity
    revolver = 0.0
    prev_nwc = base_nwc if base_nwc is not None else base_revenue * (drivers.dso + drivers.dio - drivers.dpo) / 365.0
    rows: list[ModelYear] = []
    for t in range(n):
        revenue *= 1 + drivers.revenue_growth[t]
        gross = revenue * drivers.gross_margin[t]
        cogs = revenue - gross
        opex = revenue * drivers.opex_pct_revenue[t]
        dep = ppe * drivers.da_pct_ppe
        ebit = gross - opex - dep
        interest_exp = (debt + revolver) * drivers.interest_rate_on_debt
        interest_inc = cash * drivers.interest_rate_on_cash
        pretax = ebit - interest_exp + interest_inc
        taxes = max(pretax, 0.0) * drivers.tax_rate
        ni = pretax - taxes
        receivables = revenue * drivers.dso / 365.0
        inventory = cogs * drivers.dio / 365.0
        payables = cogs * drivers.dpo / 365.0
        nwc = receivables + inventory - payables
        delta_nwc = nwc - prev_nwc
        prev_nwc = nwc
        capex = revenue * drivers.capex_pct_revenue
        ppe = ppe + capex - dep
        cfo = ni + dep - delta_nwc
        fcf = cfo - capex
        dividends = max(ni, 0.0) * drivers.payout_ratio
        repayment = min(drivers.mandatory_debt_repayment, debt)
        debt -= repayment
        cash = cash + fcf - dividends - repayment
        draw = 0.0
        if cash < drivers.minimum_cash:
            draw = drivers.minimum_cash - cash
            revolver += draw
            cash = drivers.minimum_cash
        elif revolver > 0:
            paydown = min(revolver, cash - drivers.minimum_cash)
            revolver -= paydown
            cash -= paydown
            draw = -paydown
        equity = equity + ni - dividends
        rows.append(
            ModelYear(
                year=t + 1, revenue=revenue, gross_profit=gross, opex=opex, depreciation=dep,
                ebit=ebit, interest_expense=interest_exp, interest_income=interest_inc,
                pretax_income=pretax, taxes=taxes, net_income=ni, receivables=receivables,
                inventory=inventory, payables=payables, net_working_capital=nwc,
                change_in_nwc=delta_nwc, capex=capex, ppe=ppe, cfo=cfo, fcf=fcf,
                dividends=dividends, debt=debt + revolver, cash=cash, equity=equity,
                revolver_draw=draw,
            )
        )
    return rows


def model_to_frame(rows: Sequence[ModelYear]) -> pd.DataFrame:
    """Convert model years into a DataFrame indexed by year."""
    return pd.DataFrame([r.to_dict() for r in rows]).set_index("year")


def fcf_margin_path(start_margin: float, target_margin: float, years: int, *, curve: str = "linear") -> list[float]:
    """Margin glide path from current to target level."""
    ensure_int(years, "years", minimum=1)
    if curve == "linear":
        return [start_margin + (target_margin - start_margin) * (t / years) for t in range(1, years + 1)]
    if curve == "exponential":
        k = 3.0 / years
        return [target_margin + (start_margin - target_margin) * math.exp(-k * t) for t in range(1, years + 1)]
    raise ValidationError(f"unknown curve '{curve}'")


def growth_fade(initial: float, terminal: float, years: int) -> list[float]:
    """Linearly fade growth from ``initial`` to ``terminal`` over ``years``."""
    ensure_int(years, "years", minimum=1)
    if years == 1:
        return [terminal]
    return [initial + (terminal - initial) * t / (years - 1) for t in range(years)]


def reinvestment_rate_growth(roic: float, reinvestment_rate: float) -> float:
    """Fundamental growth: g = ROIC x reinvestment rate."""
    return roic * reinvestment_rate


def value_driver_formula(nopat: float, growth: float, roic: float, wacc_rate: float) -> float:
    """McKinsey value driver formula: NOPAT(1 - g/ROIC) / (WACC - g)."""
    require(wacc_rate > growth, "WACC must exceed growth")
    require(roic != 0, "ROIC cannot be zero")
    return nopat * (1 + growth) * (1 - growth / roic) / (wacc_rate - growth)


def fcf_volatility_profile(fcf_history: ArrayLike) -> dict[str, float]:
    """Stability statistics for a free cash flow history."""
    arr = as_array(fcf_history, "fcf_history", min_length=3)
    mean = float(arr.mean())
    return {
        "mean": mean,
        "std": float(arr.std(ddof=1)),
        "coefficient_of_variation": safe_divide(float(arr.std(ddof=1)), abs(mean)),
        "positive_years_pct": float((arr > 0).mean()),
        "trend_slope": float(np.polyfit(np.arange(len(arr)), arr, 1)[0]),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


# =============================================================================
# SECTION 16. RESIDUAL INCOME AND ECONOMIC VALUE ADDED
# =============================================================================


def residual_income_valuation(
    book_value: float,
    forecast_eps: ArrayLike,
    forecast_dps: ArrayLike,
    cost_of_equity: float,
    *,
    persistence: float = 1.0,
    terminal_growth: float = 0.0,
) -> dict[str, Any]:
    """Residual income model with clean-surplus book value roll-forward.

    ``persistence`` (omega) in [0, 1] controls how the final residual income
    fades: 1 means a perpetuity growing at ``terminal_growth``; values below
    one use the fading formula RI_T * w / (1 + r - w).
    """
    eps = as_array(forecast_eps, "forecast_eps")
    dps = as_array(forecast_dps, "forecast_dps")
    ensure_same_length(eps, dps, names=["eps", "dps"])
    ensure_in_range(persistence, 0.0, 1.0, "persistence")
    bv = book_value
    rows = []
    pv_ri = 0.0
    ri = 0.0
    for t in range(len(eps)):
        ri = eps[t] - cost_of_equity * bv
        pv = ri / (1 + cost_of_equity) ** (t + 1)
        pv_ri += pv
        rows.append({"year": t + 1, "opening_book_value": bv, "eps": float(eps[t]),
                     "residual_income": float(ri), "present_value": float(pv)})
        bv = bv + eps[t] - dps[t]
    n = len(eps)
    if persistence >= 1.0:
        require(cost_of_equity > terminal_growth, "cost of equity must exceed terminal growth")
        terminal = ri * (1 + terminal_growth) / (cost_of_equity - terminal_growth)
    else:
        terminal = ri * persistence / (1 + cost_of_equity - persistence)
    pv_terminal = terminal / (1 + cost_of_equity) ** n
    return {
        "rows": rows,
        "book_value": book_value,
        "pv_residual_income": pv_ri,
        "terminal_value": terminal,
        "pv_terminal": pv_terminal,
        "value": book_value + pv_ri + pv_terminal,
    }


def economic_value_added(nopat: float, invested_capital: float, wacc_rate: float) -> float:
    """EVA = NOPAT - WACC x invested capital."""
    return nopat - wacc_rate * invested_capital


def market_value_added(market_value: float, invested_capital: float) -> float:
    """MVA = market value of capital - invested capital."""
    return market_value - invested_capital


def eva_valuation(
    invested_capital: float,
    eva_forecast: ArrayLike,
    wacc_rate: float,
    terminal_growth: float = 0.0,
) -> dict[str, float]:
    """Firm value = invested capital + PV of future EVA."""
    eva = as_array(eva_forecast, "eva_forecast")
    require(wacc_rate > terminal_growth, "WACC must exceed terminal growth")
    pv = float(sum(eva[t] / (1 + wacc_rate) ** (t + 1) for t in range(len(eva))))
    tv = eva[-1] * (1 + terminal_growth) / (wacc_rate - terminal_growth)
    pv_tv = tv / (1 + wacc_rate) ** len(eva)
    return {"invested_capital": invested_capital, "pv_eva": pv, "pv_terminal_eva": float(pv_tv),
            "firm_value": invested_capital + pv + float(pv_tv)}


def roic_wacc_spread_analysis(roic_series: ArrayLike, wacc_rate: float) -> dict[str, Any]:
    """Track value creation through the ROIC - WACC spread."""
    roic = as_array(roic_series, "roic_series")
    spread = roic - wacc_rate
    return {
        "spread": spread.tolist(),
        "average_spread": float(spread.mean()),
        "years_creating_value": int((spread > 0).sum()),
        "years_destroying_value": int((spread <= 0).sum()),
        "verdict": "value creating" if spread.mean() > 0 else "value destroying",
    }


def abnormal_earnings_growth_value(
    eps_next: float,
    dps_next: float,
    eps_after: float,
    cost_of_equity: float,
    agr_growth: float = 0.0,
) -> float:
    """Ohlson-Juettner-Nauroth abnormal earnings growth model (single step).

    AEG_2 = EPS_2 + r * DPS_1 - (1 + r) * EPS_1; value = (EPS_1 + AEG/(r - g)) / r.
    """
    r = cost_of_equity
    require(r > agr_growth, "cost of equity must exceed AEG growth")
    aeg = eps_after + r * dps_next - (1 + r) * eps_next
    return (eps_next + aeg / (r - agr_growth)) / r


# =============================================================================
# SECTION 17. FIXED INCOME ANALYTICS
# =============================================================================


def bond_cash_flows(face: float, coupon_rate: float, years: float, frequency: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Times (in years) and cash flows of a plain-vanilla bullet bond."""
    ensure_positive(face, "face")
    ensure_positive(years, "years")
    ensure_int(frequency, "frequency", minimum=1)
    n = int(round(years * frequency))
    require(n >= 1, "bond must have at least one payment")
    times = np.arange(1, n + 1) / frequency
    cfs = np.full(n, face * coupon_rate / frequency)
    cfs[-1] += face
    return times, cfs


def bond_price(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Clean price of a bullet bond on a coupon date."""
    times, cfs = bond_cash_flows(face, coupon_rate, years, frequency)
    periods = times * frequency
    return float(np.sum(cfs / (1 + ytm / frequency) ** periods))


def bond_ytm(price: float, face: float, coupon_rate: float, years: float, frequency: int = 2) -> float:
    """Yield to maturity solving the bond price equation."""
    ensure_positive(price, "price")
    func = lambda y: bond_price(face, coupon_rate, y, years, frequency) - price  # noqa: E731
    return float(sopt.brentq(func, -0.99 * frequency + 1e-6, 5.0))


def current_yield(annual_coupon: float, price: float) -> float:
    return safe_divide(annual_coupon, price)


def macaulay_duration(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Macaulay duration in years."""
    times, cfs = bond_cash_flows(face, coupon_rate, years, frequency)
    dfs = (1 + ytm / frequency) ** (-times * frequency)
    pv = cfs * dfs
    return float(np.sum(times * pv) / np.sum(pv))


def modified_duration(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Modified duration = Macaulay / (1 + y/m)."""
    return macaulay_duration(face, coupon_rate, ytm, years, frequency) / (1 + ytm / frequency)


def bond_convexity(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Annualised convexity of a bullet bond."""
    times, cfs = bond_cash_flows(face, coupon_rate, years, frequency)
    periods = times * frequency
    y = ytm / frequency
    price = np.sum(cfs / (1 + y) ** periods)
    conv = np.sum(cfs * periods * (periods + 1) / (1 + y) ** (periods + 2)) / price
    return float(conv / frequency**2)


def effective_duration(price_func: Callable[[float], float], ytm: float, bump: float = 1e-4) -> float:
    """Numerical (effective) duration from any pricing function of yield."""
    p0, up, down = price_func(ytm), price_func(ytm + bump), price_func(ytm - bump)
    return (down - up) / (2 * p0 * bump)


def effective_convexity(price_func: Callable[[float], float], ytm: float, bump: float = 1e-4) -> float:
    """Numerical (effective) convexity."""
    p0, up, down = price_func(ytm), price_func(ytm + bump), price_func(ytm - bump)
    return (down + up - 2 * p0) / (p0 * bump**2)


def dv01(face: float, coupon_rate: float, ytm: float, years: float, frequency: int = 2) -> float:
    """Dollar value of a basis point."""
    up = bond_price(face, coupon_rate, ytm + 0.0001, years, frequency)
    down = bond_price(face, coupon_rate, ytm - 0.0001, years, frequency)
    return (down - up) / 2


def price_change_estimate(modified_dur: float, convexity: float, price: float, dy: float) -> float:
    """Duration-convexity approximation of a price move."""
    return price * (-modified_dur * dy + 0.5 * convexity * dy**2)


def accrued_interest(
    face: float,
    coupon_rate: float,
    last_coupon: Union[str, _dt.date],
    settlement: Union[str, _dt.date],
    next_coupon: Union[str, _dt.date],
    frequency: int = 2,
    convention: Union[DayCount, str] = DayCount.ACT_ACT,
) -> float:
    """Accrued interest between coupon dates."""
    accrued_frac = year_fraction(last_coupon, settlement, convention)
    period_frac = year_fraction(last_coupon, next_coupon, convention)
    require(period_frac > 0, "next coupon must follow the last coupon")
    return face * coupon_rate / frequency * accrued_frac / period_frac


def bootstrap_zero_curve(par_yields: Mapping[float, float], frequency: int = 1) -> dict[float, float]:
    """Bootstrap annually compounded zero rates from par yields.

    Keys are maturities in years that must form a regular grid of
    ``1/frequency`` steps.
    """
    maturities = sorted(par_yields)
    zeros: dict[float, float] = {}
    dfs: dict[float, float] = {}
    step = 1.0 / frequency
    for i, m in enumerate(maturities):
        require(abs(m - step * (i + 1)) < 1e-9, "maturities must form a regular grid starting at one period")
        c = par_yields[m] / frequency
        sum_prev = sum(c * dfs[maturities[j]] for j in range(i))
        df = (1 - sum_prev) / (1 + c)
        require(df > 0, "bootstrapped discount factor is not positive", maturity=m)
        dfs[m] = df
        zeros[m] = df ** (-1.0 / m) - 1.0
    return zeros


def forward_rate(zero_t1: float, t1: float, zero_t2: float, t2: float) -> float:
    """Implied annual forward rate between t1 and t2 from zero rates."""
    require(t2 > t1 >= 0, "t2 must exceed t1")
    return ((1 + zero_t2) ** t2 / (1 + zero_t1) ** t1) ** (1.0 / (t2 - t1)) - 1.0


def nelson_siegel(t: ArrayLike, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Nelson-Siegel yield curve."""
    tt = np.maximum(as_array(t, "t"), 1e-8)
    x = tt / tau
    factor = (1 - np.exp(-x)) / x
    return beta0 + beta1 * factor + beta2 * (factor - np.exp(-x))


def fit_nelson_siegel(maturities: ArrayLike, yields: ArrayLike) -> dict[str, float]:
    """Least-squares Nelson-Siegel fit."""
    m = as_array(maturities, "maturities", min_length=4)
    y = as_array(yields, "yields", min_length=4)

    def loss(params: np.ndarray) -> float:
        b0, b1, b2, tau = params
        if tau <= 0.05:
            return 1e6
        return float(np.sum((nelson_siegel(m, b0, b1, b2, tau) - y) ** 2))

    res = sopt.minimize(loss, x0=[y[-1], y[0] - y[-1], 0.0, 2.0], method="Nelder-Mead",
                        options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-12})
    b0, b1, b2, tau = res.x
    return {"beta0": float(b0), "beta1": float(b1), "beta2": float(b2), "tau": float(tau),
            "rmse": float(math.sqrt(res.fun / len(m)))}


def credit_spread_pd(spread: float, recovery_rate: float = 0.4) -> float:
    """Approximate annual default probability from a credit spread."""
    ensure_in_range(recovery_rate, 0.0, 0.999, "recovery_rate")
    return spread / (1 - recovery_rate)


def expected_loss(pd_: float, lgd: float, ead: float) -> float:
    """Expected credit loss = PD x LGD x EAD."""
    ensure_in_range(pd_, 0.0, 1.0, "pd")
    ensure_in_range(lgd, 0.0, 1.0, "lgd")
    return pd_ * lgd * ead


@dataclass
class BondAnalytics(ResultBase):
    price: float
    ytm: float
    current_yield: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


def analyze_bond(face: float, coupon_rate: float, years: float, *, price: Optional[float] = None,
                 ytm: Optional[float] = None, frequency: int = 2) -> BondAnalytics:
    """Full analytics for a bullet bond given either its price or its yield."""
    require((price is None) != (ytm is None), "provide exactly one of price or ytm")
    if ytm is None:
        ytm = bond_ytm(price, face, coupon_rate, years, frequency)  # type: ignore[arg-type]
    if price is None:
        price = bond_price(face, coupon_rate, ytm, years, frequency)
    return BondAnalytics(
        price=price,
        ytm=ytm,
        current_yield=current_yield(face * coupon_rate, price),
        macaulay_duration=macaulay_duration(face, coupon_rate, ytm, years, frequency),
        modified_duration=modified_duration(face, coupon_rate, ytm, years, frequency),
        convexity=bond_convexity(face, coupon_rate, ytm, years, frequency),
        dv01=dv01(face, coupon_rate, ytm, years, frequency),
    )


# =============================================================================
# SECTION 18. OPTION PRICING
# =============================================================================


class OptionType(str, enum.Enum):
    CALL = "call"
    PUT = "put"


def _d1_d2(spot: float, strike: float, t: float, rate: float, vol: float, dividend: float) -> tuple[float, float]:
    ensure_positive(spot, "spot")
    ensure_positive(strike, "strike")
    ensure_positive(t, "time_to_expiry")
    ensure_positive(vol, "volatility")
    d1 = (math.log(spot / strike) + (rate - dividend + 0.5 * vol**2) * t) / (vol * math.sqrt(t))
    return d1, d1 - vol * math.sqrt(t)


def black_scholes_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> float:
    """Black-Scholes-Merton price of a European option with continuous yield."""
    kind = OptionType(option_type)
    d1, d2 = _d1_d2(spot, strike, t, rate, vol, dividend)
    df_r = math.exp(-rate * t)
    df_q = math.exp(-dividend * t)
    if kind is OptionType.CALL:
        return spot * df_q * sstats.norm.cdf(d1) - strike * df_r * sstats.norm.cdf(d2)
    return strike * df_r * sstats.norm.cdf(-d2) - spot * df_q * sstats.norm.cdf(-d1)


@dataclass
class Greeks(ResultBase):
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    vanna: float
    volga: float
    charm: float


def black_scholes_greeks(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> Greeks:
    """Analytical Black-Scholes Greeks.

    Vega and rho are per 1.00 change (divide by 100 for per-point values);
    theta is per year (divide by 365 for per-day decay).
    """
    kind = OptionType(option_type)
    d1, d2 = _d1_d2(spot, strike, t, rate, vol, dividend)
    sqrt_t = math.sqrt(t)
    pdf = sstats.norm.pdf(d1)
    df_r = math.exp(-rate * t)
    df_q = math.exp(-dividend * t)
    price = black_scholes_price(spot, strike, t, rate, vol, kind, dividend)
    gamma = df_q * pdf / (spot * vol * sqrt_t)
    vega = spot * df_q * pdf * sqrt_t
    vanna = -df_q * pdf * d2 / vol
    volga = vega * d1 * d2 / vol
    if kind is OptionType.CALL:
        delta = df_q * sstats.norm.cdf(d1)
        theta = (-spot * df_q * pdf * vol / (2 * sqrt_t)
                 - rate * strike * df_r * sstats.norm.cdf(d2)
                 + dividend * spot * df_q * sstats.norm.cdf(d1))
        rho = strike * t * df_r * sstats.norm.cdf(d2)
        charm = dividend * df_q * sstats.norm.cdf(d1) - df_q * pdf * (
            2 * (rate - dividend) * t - d2 * vol * sqrt_t) / (2 * t * vol * sqrt_t)
    else:
        delta = -df_q * sstats.norm.cdf(-d1)
        theta = (-spot * df_q * pdf * vol / (2 * sqrt_t)
                 + rate * strike * df_r * sstats.norm.cdf(-d2)
                 - dividend * spot * df_q * sstats.norm.cdf(-d1))
        rho = -strike * t * df_r * sstats.norm.cdf(-d2)
        charm = -dividend * df_q * sstats.norm.cdf(-d1) - df_q * pdf * (
            2 * (rate - dividend) * t - d2 * vol * sqrt_t) / (2 * t * vol * sqrt_t)
    return Greeks(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta,
                  rho=rho, vanna=vanna, volga=volga, charm=charm)


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    t: float,
    rate: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> float:
    """Implied volatility by Brent's method on [1e-4, 5]."""
    kind = OptionType(option_type)
    intrinsic = max(0.0, (spot * math.exp(-dividend * t) - strike * math.exp(-rate * t))
                    * (1 if kind is OptionType.CALL else -1))
    require(price > intrinsic - 1e-10, "option price is below intrinsic value", intrinsic=intrinsic)
    func = lambda v: black_scholes_price(spot, strike, t, rate, v, kind, dividend) - price  # noqa: E731
    try:
        return float(sopt.brentq(func, 1e-4, 5.0, xtol=1e-12))
    except ValueError as exc:
        raise ConvergenceError("implied volatility not found in [0.01%, 500%]") from exc


def put_call_parity_gap(call: float, put: float, spot: float, strike: float, t: float, rate: float,
                        dividend: float = 0.0) -> float:
    """C - P - (S e^{-qT} - K e^{-rT}); zero when parity holds."""
    return call - put - (spot * math.exp(-dividend * t) - strike * math.exp(-rate * t))


def binomial_tree_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    steps: int = 200,
    option_type: Union[OptionType, str] = OptionType.CALL,
    american: bool = False,
    dividend: float = 0.0,
) -> float:
    """Cox-Ross-Rubinstein binomial tree (European or American)."""
    kind = OptionType(option_type)
    ensure_int(steps, "steps", minimum=1)
    dt = t / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((rate - dividend) * dt) - d) / (u - d)
    require(0 < p < 1, "risk-neutral probability outside (0, 1); increase steps")
    disc = math.exp(-rate * dt)
    j = np.arange(steps + 1)
    prices = spot * u ** (steps - j) * d**j
    sign = 1 if kind is OptionType.CALL else -1
    values = np.maximum(sign * (prices - strike), 0.0)
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            prices = spot * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
            values = np.maximum(values, sign * (prices - strike))
    return float(values[0])


def monte_carlo_option_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    *,
    option_type: Union[OptionType, str] = OptionType.CALL,
    paths: int = 100_000,
    seed: Optional[int] = None,
    antithetic: bool = True,
) -> dict[str, float]:
    """European option by Monte Carlo with optional antithetic variates."""
    kind = OptionType(option_type)
    rng = np.random.default_rng(seed)
    half = paths // 2 if antithetic else paths
    z = rng.standard_normal(half)
    if antithetic:
        z = np.concatenate([z, -z])
    st = spot * np.exp((rate - 0.5 * vol**2) * t + vol * math.sqrt(t) * z)
    payoff = np.maximum(st - strike, 0) if kind is OptionType.CALL else np.maximum(strike - st, 0)
    disc = math.exp(-rate * t) * payoff
    if antithetic:
        pair = 0.5 * (disc[:half] + disc[half:])
        se = float(pair.std(ddof=1) / math.sqrt(half))
    else:
        se = float(disc.std(ddof=1) / math.sqrt(len(disc)))
    price = float(disc.mean())
    return {"price": price, "standard_error": se,
            "ci_low": price - 1.96 * se, "ci_high": price + 1.96 * se}


def asian_option_mc(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    *,
    steps: int = 52,
    paths: int = 50_000,
    option_type: Union[OptionType, str] = OptionType.CALL,
    seed: Optional[int] = None,
) -> dict[str, float]:
    """Arithmetic-average Asian option priced by Monte Carlo."""
    kind = OptionType(option_type)
    rng = np.random.default_rng(seed)
    dt = t / steps
    z = rng.standard_normal((paths, steps))
    log_paths = np.cumsum((rate - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * z, axis=1)
    avg = spot * np.exp(log_paths).mean(axis=1)
    payoff = np.maximum(avg - strike, 0) if kind is OptionType.CALL else np.maximum(strike - avg, 0)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths))}


def quantlib_european_price(
    spot: float,
    strike: float,
    t: float,
    rate: float,
    vol: float,
    option_type: Union[OptionType, str] = OptionType.CALL,
    dividend: float = 0.0,
) -> Optional[float]:
    """Price a European option with QuantLib when it is installed.

    Used as an independent reference implementation; returns ``None`` when
    QuantLib is unavailable so callers can degrade gracefully.
    """
    try:
        import QuantLib as ql  # type: ignore
    except ImportError:  # pragma: no cover - optional dependency
        return None
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    days = int(round(t * 365))
    maturity = today + days
    kind = ql.Option.Call if OptionType(option_type) is OptionType.CALL else ql.Option.Put
    payoff = ql.PlainVanillaPayoff(kind, strike)
    exercise = ql.EuropeanExercise(maturity)
    dc = ql.Actual365Fixed()
    spot_h = ql.QuoteHandle(ql.SimpleQuote(spot))
    rate_h = ql.YieldTermStructureHandle(ql.FlatForward(today, rate, dc))
    div_h = ql.YieldTermStructureHandle(ql.FlatForward(today, dividend, dc))
    vol_h = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), vol, dc))
    process = ql.BlackScholesMertonProcess(spot_h, div_h, rate_h, vol_h)
    option = ql.VanillaOption(payoff, exercise)
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
    return float(option.NPV())


def option_strategy_payoff(legs: Sequence[Mapping[str, Any]], spot_range: ArrayLike) -> dict[str, Any]:
    """Payoff at expiry of a multi-leg option strategy.

    Each leg: ``{"type": "call"|"put"|"stock", "strike": K, "quantity": q,
    "premium": p}`` where positive quantity means long.
    """
    s = as_array(spot_range, "spot_range")
    total = np.zeros_like(s)
    net_premium = 0.0
    for leg in legs:
        qty = float(leg.get("quantity", 1))
        premium = float(leg.get("premium", 0.0))
        kind = leg.get("type", "call")
        if kind == "stock":
            total += qty * (s - premium)
            continue
        k = float(leg["strike"])
        intrinsic = np.maximum(s - k, 0) if kind == "call" else np.maximum(k - s, 0)
        total += qty * (intrinsic - premium)
        net_premium += qty * premium
    breakevens = []
    for i in range(len(s) - 1):
        if total[i] == 0:
            breakevens.append(float(s[i]))
        elif total[i] * total[i + 1] < 0:
            breakevens.append(float(s[i] - total[i] * (s[i + 1] - s[i]) / (total[i + 1] - total[i])))
    return {"spot": s.tolist(), "payoff": total.tolist(), "max_profit": float(total.max()),
            "max_loss": float(total.min()), "breakevens": breakevens, "net_premium": net_premium}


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
    n = len(x)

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
        strat_ret = np.asarray(result.returns[1:])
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


# =============================================================================
# SECTION 43. VALUE AT RISK AND EXPECTED SHORTFALL
# =============================================================================


@dataclass
class VaRResult(ResultBase):
    method: str
    confidence: float
    horizon_days: int
    var: float
    expected_shortfall: float
    var_amount: Optional[float] = None
    es_amount: Optional[float] = None
    details: dict[str, Any] = field(default_factory=dict)


def _scale(value: float, horizon: int) -> float:
    return value * math.sqrt(horizon)


def historical_var(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE, horizon_days: int = 1,
                   portfolio_value: Optional[float] = None) -> VaRResult:
    """Historical simulation VaR and ES (losses reported as positive numbers).

    Multi-day figures use overlapping h-day compounded returns when enough
    data exists, otherwise square-root-of-time scaling.
    """
    ensure_probability(confidence, "confidence")
    r = as_array(returns, "returns", min_length=20)
    ensure_int(horizon_days, "horizon_days", minimum=1)
    scaled = False
    if horizon_days > 1 and len(r) >= horizon_days * 50:
        wealth = np.cumprod(1 + r)
        wealth = np.concatenate([[1.0], wealth])
        r_h = wealth[horizon_days:] / wealth[:-horizon_days] - 1
    else:
        r_h = r
        scaled = horizon_days > 1
    q = float(np.quantile(r_h, 1 - confidence, method="lower"))
    tail = r_h[r_h <= q]
    var = -q
    es = -float(tail.mean())
    if scaled:
        var, es = _scale(var, horizon_days), _scale(es, horizon_days)
    return VaRResult("historical", confidence, horizon_days, var, es,
                     var * portfolio_value if portfolio_value else None,
                     es * portfolio_value if portfolio_value else None,
                     {"observations": int(len(r_h)), "sqrt_time_scaled": scaled})


def parametric_var(returns: Optional[ArrayLike] = None, confidence: float = DEFAULT_CONFIDENCE,
                   horizon_days: int = 1, portfolio_value: Optional[float] = None, *, mean: Optional[float] = None,
                   std: Optional[float] = None, distribution: str = "normal", dof: Optional[float] = None) -> VaRResult:
    """Variance-covariance VaR under a normal, Student-t or Cornish-Fisher model."""
    ensure_probability(confidence, "confidence")
    if returns is not None:
        r = as_array(returns, "returns", min_length=10)
        mu = float(r.mean()) if mean is None else mean
        sd = float(r.std(ddof=1)) if std is None else std
    else:
        require(mean is not None and std is not None, "provide returns or both mean and std")
        r = None
        mu, sd = float(mean), float(std)
    alpha = 1 - confidence
    h = horizon_days
    mu_h, sd_h = mu * h, sd * math.sqrt(h)
    details: dict[str, Any] = {"mean": mu, "std": sd}
    if distribution == "normal":
        z = float(sstats.norm.ppf(alpha))
        es_z = float(sstats.norm.pdf(z) / alpha)
        var = -(mu_h + z * sd_h)
        es = -(mu_h - es_z * sd_h)
    elif distribution == "t":
        if dof is None:
            require(r is not None, "dof is required without return data")
            dof = float(sstats.t.fit(r)[0])
        require(dof > 2, "degrees of freedom must exceed 2")
        scale = math.sqrt((dof - 2) / dof)
        tq = float(sstats.t.ppf(alpha, dof))
        var = -(mu_h + tq * scale * sd_h)
        es_t = sstats.t.pdf(tq, dof) / alpha * (dof + tq**2) / (dof - 1)
        es = -(mu_h - es_t * scale * sd_h)
        details["dof"] = dof
    elif distribution == "cornish_fisher":
        require(r is not None, "Cornish-Fisher VaR needs return data")
        s, k = float(sstats.skew(r)), float(sstats.kurtosis(r))
        zcf = cornish_fisher_quantile(alpha, s, k)
        var = -(mu_h + zcf * sd_h)
        # ES by numerically averaging CF quantiles across the tail.
        grid = np.linspace(alpha / 200, alpha, 200)
        es = -float(np.mean([mu_h + cornish_fisher_quantile(a, s, k) * sd_h for a in grid]))
        details.update({"skewness": s, "excess_kurtosis": k, "cf_quantile": zcf})
    else:
        raise ValidationError(f"unknown distribution '{distribution}'")
    return VaRResult(f"parametric_{distribution}", confidence, h, float(var), float(es),
                     var * portfolio_value if portfolio_value else None,
                     es * portfolio_value if portfolio_value else None, details)


def monte_carlo_var(weights: ArrayLike, expected_returns: ArrayLike, cov: Any, *,
                    confidence: float = DEFAULT_CONFIDENCE, horizon_days: int = 1,
                    portfolio_value: Optional[float] = None, simulations: int = 100_000,
                    distribution: str = "normal", dof: float = 5.0, seed: Optional[int] = None) -> VaRResult:
    """Monte Carlo VaR from daily expected returns and covariance (normal or multivariate t)."""
    w = as_array(weights, "weights")
    mu = as_array(expected_returns, "expected_returns")
    c = nearest_psd(as_matrix(cov, "cov", square=True))
    require(len(w) == len(mu) == c.shape[0], "dimension mismatch")
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(c + 1e-14 * np.eye(len(w)))
    z = rng.standard_normal((simulations, len(w)))
    if distribution == "t":
        require(dof > 2, "dof must exceed 2")
        chi = rng.chisquare(dof, simulations) / dof
        z = z / np.sqrt(chi)[:, None] * math.sqrt((dof - 2) / dof)
    sims = mu * horizon_days + (z @ chol.T) * math.sqrt(horizon_days)
    port = sims @ w
    q = float(np.quantile(port, 1 - confidence))
    var = -q
    es = -float(port[port <= q].mean())
    se = math.sqrt(confidence * (1 - confidence) / simulations) / max(
        float(sstats.gaussian_kde(port)(q)[0]), EPSILON)
    return VaRResult("monte_carlo", confidence, horizon_days, var, es,
                     var * portfolio_value if portfolio_value else None,
                     es * portfolio_value if portfolio_value else None,
                     {"simulations": simulations, "distribution": distribution, "var_standard_error": se})


def filtered_historical_var(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE, lam: float = 0.94,
                            portfolio_value: Optional[float] = None) -> VaRResult:
    """Filtered historical simulation: devolatilise with EWMA, rescale by current vol."""
    r = as_array(returns, "returns", min_length=50)
    var_path = np.empty(len(r) + 1)
    var_path[0] = r[:30].var(ddof=1)
    for t in range(len(r)):
        var_path[t + 1] = lam * var_path[t] + (1 - lam) * r[t] ** 2
    std_resid = r / np.sqrt(var_path[:-1])
    scaled = std_resid * math.sqrt(var_path[-1])
    res = historical_var(scaled, confidence, 1, portfolio_value)
    res.method = "filtered_historical"
    res.details["current_volatility"] = float(math.sqrt(var_path[-1]))
    return res


def portfolio_var_components(weights: ArrayLike, cov: Any, confidence: float = DEFAULT_CONFIDENCE,
                             portfolio_value: float = 1.0, names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Parametric marginal, component and incremental VaR (Euler decomposition)."""
    w = as_array(weights, "weights")
    c = as_matrix(cov, "cov", square=True)
    z = float(sstats.norm.ppf(confidence))
    vol = portfolio_volatility(w, c)
    require(vol > 0, "portfolio volatility is zero")
    total_var = z * vol * portfolio_value
    marginal = z * (c @ w) / vol
    component = w * marginal * portfolio_value
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(len(w))]
    incremental = {}
    for i, lab in enumerate(labels):
        w_ex = w.copy()
        w_ex[i] = 0.0
        vol_ex = portfolio_volatility(w_ex, c) if np.any(w_ex) else 0.0
        incremental[lab] = total_var - z * vol_ex * portfolio_value
    return {
        "portfolio_var": total_var,
        "marginal_var": dict(zip(labels, marginal.tolist())),
        "component_var": dict(zip(labels, component.tolist())),
        "component_var_pct": dict(zip(labels, (component / total_var).tolist())),
        "incremental_var": incremental,
        "diversification_benefit": float(z * np.abs(w) @ np.sqrt(np.diag(c)) * portfolio_value - total_var),
    }


def conditional_var(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE) -> float:
    """Expected shortfall (CVaR) from historical returns, as a positive loss."""
    return historical_var(returns, confidence).expected_shortfall


def var_comparison(returns: ArrayLike, confidence: float = DEFAULT_CONFIDENCE,
                   portfolio_value: Optional[float] = None) -> list[VaRResult]:
    """Compute VaR under every univariate method for side-by-side comparison."""
    r = as_array(returns, "returns", min_length=50)
    results = [
        historical_var(r, confidence, 1, portfolio_value),
        parametric_var(r, confidence, 1, portfolio_value),
        parametric_var(r, confidence, 1, portfolio_value, distribution="t"),
        parametric_var(r, confidence, 1, portfolio_value, distribution="cornish_fisher"),
        filtered_historical_var(r, confidence, portfolio_value=portfolio_value),
    ]
    try:
        evt = evt_var(r, confidence)
        results.append(VaRResult("extreme_value", confidence, 1, evt["var"], evt["expected_shortfall"],
                                 evt["var"] * portfolio_value if portfolio_value else None,
                                 evt["expected_shortfall"] * portfolio_value if portfolio_value else None,
                                 {"gpd_shape": evt["shape"]}))
    except (ValidationError, InsufficientDataError):
        pass
    return results


def rolling_var(returns: ArrayLike, window: int = 250, confidence: float = DEFAULT_CONFIDENCE,
                method: str = "historical") -> np.ndarray:
    """One-day-ahead VaR forecasts on a rolling window (NaN during warm-up)."""
    r = as_array(returns, "returns", min_length=window + 1)
    out = np.full(len(r), np.nan)
    for t in range(window, len(r)):
        sample = r[t - window : t]
        if method == "historical":
            out[t] = historical_var(sample, confidence).var
        elif method == "parametric":
            out[t] = parametric_var(sample, confidence).var
        else:
            raise ValidationError(f"unknown rolling VaR method '{method}'")
    return out


# =============================================================================
# SECTION 44. VAR BACKTESTING
# =============================================================================


def var_exceptions(returns: ArrayLike, var_forecasts: ArrayLike) -> np.ndarray:
    """Boolean array of days where the loss exceeded the VaR forecast."""
    r = as_array(returns, "returns", allow_nan=False)
    v = np.asarray(var_forecasts, dtype=float)
    require(len(r) == len(v), "returns and VaR forecasts must align")
    valid = np.isfinite(v)
    out = np.zeros(len(r), dtype=bool)
    out[valid] = -r[valid] > v[valid]
    return out


def kupiec_pof_test(exceptions: ArrayLike, confidence: float, alpha: float = 0.05) -> TestResult:
    """Kupiec proportion-of-failures likelihood ratio test."""
    x = np.asarray(exceptions, dtype=bool)
    n = len(x)
    k = int(x.sum())
    p = 1 - confidence
    require(n > 0, "no observations")
    phat = k / n
    if k == 0:
        lr = -2 * n * math.log(1 - p)
    elif k == n:
        lr = -2 * n * math.log(p)
    else:
        lr = -2 * ((n - k) * math.log(1 - p) + k * math.log(p) - (n - k) * math.log(1 - phat) - k * math.log(phat))
    pval = float(sstats.chi2.sf(lr, 1))
    return _decide("Kupiec POF", lr, pval, alpha, "the exception rate equals 1 - confidence",
                   "the model mis-estimates risk (wrong exception frequency)",
                   "the exception frequency is consistent with the model",
                   exceptions=k, observations=n, expected=n * p, exception_rate=phat)


def christoffersen_independence_test(exceptions: ArrayLike, alpha: float = 0.05) -> TestResult:
    """Christoffersen test that exceptions do not cluster."""
    x = np.asarray(exceptions, dtype=int)
    require(len(x) > 2, "need at least three observations")
    prev, curr = x[:-1], x[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi0 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi1 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(p: float, a: int, b: int) -> float:
        out = 0.0
        if a:
            out += a * math.log(1 - p) if p < 1 else -1e9
        if b:
            out += b * math.log(p) if p > 0 else -1e9
        return out

    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    lr = max(lr, 0.0)
    pval = float(sstats.chi2.sf(lr, 1))
    return _decide("Christoffersen independence", lr, pval, alpha, "exceptions are independent",
                   "exceptions cluster in time", "no evidence of exception clustering",
                   transitions={"n00": n00, "n01": n01, "n10": n10, "n11": n11})


def christoffersen_conditional_coverage(exceptions: ArrayLike, confidence: float, alpha: float = 0.05) -> TestResult:
    """Joint test of correct coverage and independence (LR_cc = LR_pof + LR_ind)."""
    pof = kupiec_pof_test(exceptions, confidence, alpha)
    ind = christoffersen_independence_test(exceptions, alpha)
    lr = pof.statistic + ind.statistic
    pval = float(sstats.chi2.sf(lr, 2))
    return _decide("Christoffersen conditional coverage", lr, pval, alpha,
                   "correct coverage with independent exceptions", "the VaR model is rejected",
                   "the VaR model passes conditional coverage")


def basel_traffic_light(exceptions: int, observations: int = 250, confidence: float = 0.99) -> dict[str, Any]:
    """Basel II traffic light zone and capital multiplier plus factor."""
    p = 1 - confidence
    cumulative = float(sstats.binom.cdf(exceptions, observations, p))
    if cumulative < 0.95:
        zone, plus = "green", 0.0
    elif cumulative < 0.9999:
        zone = "yellow"
        plus_table = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
        plus = plus_table.get(exceptions, 0.85 if exceptions > 9 else 0.40)
    else:
        zone, plus = "red", 1.0
    return {"zone": zone, "exceptions": exceptions, "cumulative_probability": cumulative,
            "plus_factor": plus, "capital_multiplier": 3.0 + plus}


def expected_shortfall_backtest(returns: ArrayLike, var_forecasts: ArrayLike, es_forecasts: ArrayLike) -> dict[str, float]:
    """Acerbi-Szekely Z2 style test statistic for ES forecasts."""
    r = as_array(returns, "returns")
    v = np.asarray(var_forecasts, dtype=float)
    e = np.asarray(es_forecasts, dtype=float)
    require(len(r) == len(v) == len(e), "inputs must align")
    valid = np.isfinite(v) & np.isfinite(e) & (e > 0)
    r, v, e = r[valid], v[valid], e[valid]
    exc = -r > v
    n = len(r)
    require(n > 0, "no valid forecasts")
    alpha = float(exc.mean()) if exc.any() else 1e-9
    z1 = float(np.sum(exc * (-r) / e) / max(exc.sum(), 1) - 1) if exc.any() else 0.0
    return {"z1": z1, "exceptions": int(exc.sum()), "observations": n,
            "average_loss_beyond_var": float(-r[exc].mean()) if exc.any() else 0.0,
            "average_es_forecast": float(e[exc].mean()) if exc.any() else float(e.mean()),
            "observed_alpha": alpha}


def backtest_var_model(returns: ArrayLike, *, window: int = 250, confidence: float = 0.99,
                       method: str = "historical") -> dict[str, Any]:
    """Generate rolling VaR forecasts and run the standard backtest battery."""
    r = as_array(returns, "returns", min_length=window + 50)
    forecasts = rolling_var(r, window, confidence, method)
    exc = var_exceptions(r, forecasts)[window:]
    test_returns = r[window:]
    return {
        "method": method,
        "confidence": confidence,
        "kupiec": kupiec_pof_test(exc, confidence),
        "independence": christoffersen_independence_test(exc),
        "conditional_coverage": christoffersen_conditional_coverage(exc, confidence),
        "traffic_light": basel_traffic_light(int(exc[-250:].sum()), min(250, len(exc)), confidence),
        "exception_dates_index": (np.where(exc)[0] + window).tolist(),
        "average_var": float(np.nanmean(forecasts[window:])),
        "realized_volatility": float(test_returns.std(ddof=1)),
    }


# =============================================================================
# SECTION 45. DRAWDOWN ANALYTICS
# =============================================================================


@dataclass
class DrawdownEpisode(ResultBase):
    peak_index: int
    trough_index: int
    recovery_index: Optional[int]
    depth: float
    length_to_trough: int
    recovery_length: Optional[int]
    total_length: Optional[int]


def drawdown_series(returns: ArrayLike) -> np.ndarray:
    """Percentage drawdown from the running peak (0 at highs, negative otherwise)."""
    wealth = wealth_index(returns)
    return wealth / np.maximum.accumulate(wealth) - 1.0


def max_drawdown(returns: ArrayLike) -> dict[str, Any]:
    """Maximum drawdown with peak, trough and recovery indices (wealth index positions)."""
    wealth = wealth_index(returns)
    peaks = np.maximum.accumulate(wealth)
    dd = wealth / peaks - 1
    trough = int(np.argmin(dd))
    peak = int(np.argmax(wealth[: trough + 1]))
    recovery = None
    for i in range(trough, len(wealth)):
        if wealth[i] >= wealth[peak]:
            recovery = i
            break
    return {"max_drawdown": float(dd[trough]), "peak_index": peak, "trough_index": trough,
            "recovery_index": recovery, "duration_to_trough": trough - peak,
            "recovery_duration": None if recovery is None else recovery - trough}


def drawdown_episodes(returns: ArrayLike, min_depth: float = 0.0) -> list[DrawdownEpisode]:
    """Every distinct drawdown episode deeper than ``min_depth`` (sorted by depth)."""
    wealth = wealth_index(returns)
    episodes: list[DrawdownEpisode] = []
    peak_idx = 0
    in_dd = False
    trough_idx = 0
    for i in range(1, len(wealth)):
        if wealth[i] >= wealth[peak_idx]:
            if in_dd:
                depth = wealth[trough_idx] / wealth[peak_idx] - 1
                if depth <= -min_depth:
                    episodes.append(DrawdownEpisode(peak_idx, trough_idx, i, float(depth), trough_idx - peak_idx,
                                                    i - trough_idx, i - peak_idx))
                in_dd = False
            peak_idx = i
        else:
            if not in_dd:
                in_dd = True
                trough_idx = i
            elif wealth[i] < wealth[trough_idx]:
                trough_idx = i
    if in_dd:
        depth = wealth[trough_idx] / wealth[peak_idx] - 1
        if depth <= -min_depth:
            episodes.append(DrawdownEpisode(peak_idx, trough_idx, None, float(depth), trough_idx - peak_idx,
                                            None, None))
    return sorted(episodes, key=lambda e: e.depth)


def drawdown_statistics(returns: ArrayLike, periods: Union[int, str] = "daily") -> dict[str, Any]:
    """Summary of drawdown behaviour including pain index and conditional drawdown."""
    dd = drawdown_series(returns)
    episodes = drawdown_episodes(returns)
    depths = np.array([e.depth for e in episodes]) if episodes else np.array([0.0])
    lengths = [e.total_length for e in episodes if e.total_length is not None]
    mdd = max_drawdown(returns)
    worst5 = np.sort(depths)[: max(1, int(math.ceil(len(depths) * 0.05)))]
    ann = annualized_return(returns, periods)
    return {
        "max_drawdown": mdd["max_drawdown"],
        "current_drawdown": float(dd[-1]),
        "average_drawdown": float(depths.mean()),
        "pain_index": float(-dd.mean()),
        "pain_ratio": safe_divide(ann, float(-dd.mean())),
        "conditional_drawdown_5pct": float(worst5.mean()),
        "episodes": len(episodes),
        "average_recovery_periods": float(np.mean(lengths)) if lengths else None,
        "longest_drawdown_periods": int(max(lengths)) if lengths else None,
        "time_underwater_pct": float((dd < 0).mean()),
        "sterling_ratio": safe_divide(ann, abs(float(depths.mean())) + 0.10),
        "burke_ratio": safe_divide(ann, float(math.sqrt(np.sum(depths**2)))),
    }


def drawdown_at_risk(returns: ArrayLike, confidence: float = 0.95, horizon: int = 252, simulations: int = 2_000,
                     block_size: int = 10, seed: Optional[int] = None) -> dict[str, float]:
    """Distribution of maximum drawdown over a horizon via block bootstrap."""
    paths = bootstrap_paths(returns, horizon, simulations, block_size=block_size, seed=seed)
    wealth = np.cumprod(1 + paths, axis=1)
    wealth = np.concatenate([np.ones((simulations, 1)), wealth], axis=1)
    mdd = (wealth / np.maximum.accumulate(wealth, axis=1) - 1).min(axis=1)
    return {"median_max_drawdown": float(np.median(mdd)),
            "drawdown_at_risk": float(np.quantile(mdd, 1 - confidence)),
            "expected_worst_drawdown": float(mdd[mdd <= np.quantile(mdd, 1 - confidence)].mean())}


def recovery_time_estimate(drawdown: float, expected_return: float, periods: Union[int, str] = "daily") -> float:
    """Periods needed to recover a drawdown at a constant annual expected return."""
    require(-1 < drawdown <= 0, "drawdown must lie in (-100%, 0]")
    if drawdown == 0:
        return 0.0
    require(expected_return > 0, "expected return must be positive to recover")
    per = deannualize_return(expected_return, periods_per_year(periods))
    return math.log(1 / (1 + drawdown)) / math.log1p(per)


# =============================================================================
# SECTION 46. STRESS TESTING
# =============================================================================


@dataclass
class StressScenario(ResultBase):
    """Factor or asset-class shocks applied instantaneously.

    ``shocks`` maps a risk factor (asset class, sector, symbol or
    ``rates_bp``/``fx_usd``/``vol_points``) to a return shock (or basis
    point move for rates).
    """

    name: str
    shocks: dict[str, float]
    description: str = ""
    historical: bool = False


HISTORICAL_STRESS_SCENARIOS: list[StressScenario] = [
    StressScenario("Global Financial Crisis (2008)",
                   {"equity": -0.50, "fixed_income": 0.06, "real_assets": -0.35, "commodity": -0.45,
                    "crypto": 0.0, "credit": -0.25, "Financials": -0.75, "rates_bp": -200.0},
                   "Peak-to-trough moves from Oct 2007 to Mar 2009.", True),
    StressScenario("COVID-19 Crash (2020)",
                   {"equity": -0.34, "fixed_income": 0.03, "real_assets": -0.40, "commodity": -0.30,
                    "crypto": -0.50, "Energy": -0.55, "Industrials": -0.40, "rates_bp": -150.0},
                   "February to March 2020 drawdown.", True),
    StressScenario("Dot-com Bust (2000-2002)",
                   {"equity": -0.49, "fixed_income": 0.10, "Technology": -0.78, "commodity": 0.05,
                    "rates_bp": -450.0}, "Mar 2000 to Oct 2002.", True),
    StressScenario("2022 Inflation Shock",
                   {"equity": -0.25, "fixed_income": -0.17, "Technology": -0.35, "crypto": -0.65,
                    "commodity": 0.20, "rates_bp": 300.0}, "Rate hiking cycle of 2022.", True),
    StressScenario("1987 Black Monday",
                   {"equity": -0.22, "fixed_income": 0.02, "rates_bp": -50.0}, "Single-day crash of Oct 19 1987.", True),
    StressScenario("Taper Tantrum (2013)",
                   {"equity": -0.06, "fixed_income": -0.05, "real_assets": -0.12, "rates_bp": 100.0},
                   "May-June 2013 bond sell-off.", True),
]


def hypothetical_scenarios() -> list[StressScenario]:
    """Forward-looking hypothetical shocks maintained by the risk team."""
    return [
        StressScenario("Equity -20%", {"equity": -0.20}, "Broad equity sell-off."),
        StressScenario("Rates +200bp", {"rates_bp": 200.0, "equity": -0.08, "real_assets": -0.10},
                       "Parallel shift up in yields."),
        StressScenario("USD +10%", {"fx_usd": 0.10, "commodity": -0.08}, "Broad dollar strength."),
        StressScenario("Credit spreads +300bp", {"credit": -0.12, "equity": -0.15, "fixed_income": -0.03},
                       "Credit event with flight to quality."),
        StressScenario("Crypto winter", {"crypto": -0.70, "Technology": -0.10}, "Collapse in digital assets."),
        StressScenario("Oil shock +50%", {"commodity": 0.35, "Energy": 0.25, "Consumer Discretionary": -0.12,
                                          "equity": -0.05}, "Supply disruption."),
    ]


def _holding_shock(holding: Holding, scenario: StressScenario, duration: Optional[float] = None) -> float:
    shocks = scenario.shocks
    for key in (holding.symbol, holding.sector, holding.asset_class):
        if key in shocks:
            base = shocks[key]
            break
    else:
        base = 0.0
    if holding.asset_class == "fixed_income" and "rates_bp" in shocks:
        dur = duration if duration is not None else 6.0
        base_rate = -dur * shocks["rates_bp"] / 1e4
        base = base_rate if holding.symbol not in shocks else base
    if "fx_usd" in shocks and holding.currency != "USD":
        base = (1 + base) * (1 - shocks["fx_usd"]) - 1
    if holding.beta is not None and holding.asset_class == "equity" and holding.symbol not in shocks \
            and holding.sector not in shocks and "equity" in shocks:
        base = holding.beta * shocks["equity"]
    return base


def run_stress_test(portfolio: Portfolio, scenario: StressScenario,
                    durations: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Apply a scenario to every holding and report the P&L."""
    total = portfolio.total_value
    require(total > 0, "portfolio value must be positive")
    rows = []
    pnl_total = 0.0
    for h in portfolio.holdings:
        shock = _holding_shock(h, scenario, (durations or {}).get(h.symbol))
        pnl = h.market_value * shock
        pnl_total += pnl
        rows.append({"symbol": h.symbol, "asset_class": h.asset_class, "sector": h.sector,
                     "market_value": h.market_value, "shock": shock, "pnl": pnl})
    rows.sort(key=lambda r: r["pnl"])
    return {"scenario": scenario.name, "description": scenario.description, "pnl": pnl_total,
            "return": pnl_total / total, "post_stress_value": total + pnl_total,
            "worst_positions": rows[:5], "positions": rows}


def stress_test_suite(portfolio: Portfolio, scenarios: Optional[Sequence[StressScenario]] = None,
                      durations: Optional[Mapping[str, float]] = None) -> list[dict[str, Any]]:
    """Run historical and hypothetical scenarios, worst first."""
    scs = list(scenarios) if scenarios is not None else HISTORICAL_STRESS_SCENARIOS + hypothetical_scenarios()
    results = [run_stress_test(portfolio, s, durations) for s in scs]
    return sorted(results, key=lambda r: r["return"])


def historical_replay(weights: ArrayLike, asset_returns: Any, window_start: int, window_end: int) -> dict[str, Any]:
    """Replay a historical window of asset returns on today's weights."""
    w = as_array(weights, "weights")
    r = as_matrix(asset_returns, "asset_returns", min_rows=2)
    require(0 <= window_start < window_end <= r.shape[0], "invalid replay window")
    port = r[window_start:window_end] @ w
    wealth = np.cumprod(1 + port)
    return {"cumulative_return": float(wealth[-1] - 1), "max_drawdown": float(max_drawdown(port)["max_drawdown"]),
            "worst_day": float(port.min()), "path": wealth.tolist()}


def reverse_stress_test(portfolio: Portfolio, loss_threshold: float, factor: str = "equity",
                        bounds: tuple[float, float] = (-0.99, 0.0)) -> dict[str, Any]:
    """Find the shock to one factor that produces a given portfolio loss."""
    require(0 < loss_threshold < 1, "loss threshold must be a fraction in (0, 1)")

    def gap(shock: float) -> float:
        return run_stress_test(portfolio, StressScenario("reverse", {factor: shock}))["return"] + loss_threshold

    lo, hi = bounds
    if gap(lo) * gap(hi) > 0:
        return {"factor": factor, "found": False,
                "message": f"no {factor} shock within bounds produces a {loss_threshold:.0%} loss"}
    shock = float(sopt.brentq(gap, lo, hi))
    return {"factor": factor, "found": True, "required_shock": shock, "loss_threshold": loss_threshold}


def correlation_stress(cov: Any, stressed_correlation: float = 0.9, vol_multiplier: float = 1.5) -> np.ndarray:
    """Covariance with correlations pushed towards a crisis level and vols scaled."""
    c = as_matrix(cov, "cov", square=True)
    vols = np.sqrt(np.diag(c)) * vol_multiplier
    corr = correlation_from_covariance(c)
    stressed = corr + (stressed_correlation - corr) * (1 - np.eye(len(vols)))
    stressed = np.where(np.eye(len(vols)) == 1, 1.0, np.maximum(corr, stressed))
    return nearest_psd(stressed * np.outer(vols, vols))


def sensitivity_ladder(portfolio: Portfolio, factor: str = "equity",
                       shocks: Sequence[float] = (-0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2)) -> list[dict[str, float]]:
    """Portfolio P&L across a ladder of shocks to one factor."""
    return [{"shock": s, **{k: v for k, v in run_stress_test(portfolio, StressScenario("ladder", {factor: s})).items()
                            if k in ("pnl", "return")}} for s in shocks]


# =============================================================================
# SECTION 47. LIQUIDITY RISK
# =============================================================================


def days_to_liquidate(quantity: float, adv: float, participation: float = 0.2) -> float:
    """Trading days needed to exit a position at a share of average daily volume."""
    ensure_positive(adv, "adv")
    ensure_in_range(participation, 1e-6, 1.0, "participation")
    return abs(quantity) / (adv * participation)


def liquidity_profile(portfolio: Portfolio, participation: float = 0.2,
                      buckets: Sequence[int] = (1, 5, 20, 60)) -> dict[str, Any]:
    """Share of portfolio value that can be liquidated within each horizon."""
    total = portfolio.invested_value
    require(total > 0, "portfolio has no invested value")
    rows = []
    liquid_by_bucket = {b: 0.0 for b in buckets}
    unknown = 0.0
    for h in portfolio.holdings:
        if not h.adv:
            unknown += abs(h.market_value)
            rows.append({"symbol": h.symbol, "days_to_liquidate": None, "market_value": h.market_value})
            continue
        days = days_to_liquidate(h.quantity, h.adv, participation)
        rows.append({"symbol": h.symbol, "days_to_liquidate": days, "market_value": h.market_value})
        for b in buckets:
            liquid_by_bucket[b] += abs(h.market_value) * min(1.0, b / days)
    gross = sum(abs(h.market_value) for h in portfolio.holdings)
    return {
        "participation": participation,
        "liquidity_buckets": {f"{b}d": v / gross for b, v in liquid_by_bucket.items()},
        "unknown_liquidity_share": unknown / gross,
        "positions": sorted(rows, key=lambda r: -(r["days_to_liquidate"] or 0)),
        "weighted_days_to_liquidate": float(sum((r["days_to_liquidate"] or 0) * abs(r["market_value"]) for r in rows) / gross),
    }


def liquidity_adjusted_var(var_amount: float, position_value: float, spread: float, spread_volatility: float = 0.0,
                           confidence_multiplier: float = 2.33) -> dict[str, float]:
    """Bangia et al. LVaR: VaR plus half the (stressed) bid-ask spread cost."""
    cost = 0.5 * position_value * (spread + confidence_multiplier * spread_volatility)
    return {"var": var_amount, "liquidity_cost": cost, "lvar": var_amount + cost,
            "liquidity_share": safe_divide(cost, var_amount + cost)}


def market_impact_cost(order_value: float, adv_value: float, daily_volatility: float,
                       coefficient: float = 0.1) -> dict[str, float]:
    """Square-root market impact model: cost = c * sigma * sqrt(Q / ADV)."""
    ensure_positive(adv_value, "adv_value")
    participation = abs(order_value) / adv_value
    impact = coefficient * daily_volatility * math.sqrt(participation)
    return {"participation": participation, "impact_pct": impact, "impact_cost": impact * abs(order_value)}


def amihud_illiquidity(returns: ArrayLike, dollar_volume: ArrayLike) -> float:
    """Amihud (2002) ratio: mean |r| / dollar volume (scaled by 1e6)."""
    r = as_array(returns, "returns")
    v = as_array(dollar_volume, "dollar_volume")
    ensure_same_length(r, v, names=["returns", "dollar_volume"])
    require(bool(np.all(v > 0)), "dollar volume must be positive")
    return float(np.mean(np.abs(r) / v) * 1e6)


def roll_spread_estimate(prices: ArrayLike) -> float:
    """Roll (1984) effective spread from negative serial covariance of price changes."""
    dp = np.diff(as_array(prices, "prices", min_length=10))
    cov = float(np.cov(dp[1:], dp[:-1])[0, 1])
    return 2 * math.sqrt(-cov) if cov < 0 else 0.0


def funding_liquidity_coverage(liquid_assets: float, stressed_outflows_30d: float) -> dict[str, Any]:
    """Liquidity coverage ratio style metric."""
    ensure_positive(stressed_outflows_30d, "stressed_outflows_30d")
    lcr = liquid_assets / stressed_outflows_30d
    return {"coverage_ratio": lcr, "compliant": lcr >= 1.0,
            "buffer": liquid_assets - stressed_outflows_30d}


# =============================================================================
# SECTION 48. MARKET RISK
# =============================================================================


def factor_exposures(asset_returns: Any, factor_returns: Any, *, asset_names: Optional[Sequence[str]] = None,
                     factor_names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Regression betas of each asset on a set of factors (rows = assets)."""
    a = as_matrix(asset_returns, "asset_returns", min_rows=10)
    f = as_matrix(factor_returns, "factor_returns", min_rows=10)
    require(a.shape[0] == f.shape[0], "asset and factor returns must align")
    an = list(asset_names) if asset_names else [f"asset_{i + 1}" for i in range(a.shape[1])]
    fn = list(factor_names) if factor_names else [f"factor_{j + 1}" for j in range(f.shape[1])]
    x = np.column_stack([np.ones(len(f)), f])
    beta, *_ = np.linalg.lstsq(x, a, rcond=None)
    resid = a - x @ beta
    out = pd.DataFrame(beta[1:].T, index=an, columns=fn)
    out["alpha"] = beta[0]
    out["idiosyncratic_vol"] = resid.std(axis=0, ddof=x.shape[1]) * math.sqrt(TRADING_DAYS_PER_YEAR)
    return out


def factor_risk_decomposition(weights: ArrayLike, exposures: Any, factor_cov: Any,
                              specific_variance: ArrayLike, *, factor_names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Split portfolio variance into factor and specific risk (Barra style)."""
    w = as_array(weights, "weights")
    b = as_matrix(exposures, "exposures")
    fc = as_matrix(factor_cov, "factor_cov", square=True)
    s = as_array(specific_variance, "specific_variance")
    require(b.shape == (len(w), fc.shape[0]) and len(s) == len(w), "dimension mismatch")
    port_exp = b.T @ w
    factor_var = float(port_exp @ fc @ port_exp)
    spec_var = float(np.sum(w**2 * s))
    total = factor_var + spec_var
    contrib = port_exp * (fc @ port_exp)
    names = list(factor_names) if factor_names else [f"factor_{j + 1}" for j in range(fc.shape[0])]
    return {"total_volatility": math.sqrt(total), "factor_volatility": math.sqrt(factor_var),
            "specific_volatility": math.sqrt(spec_var), "factor_share": factor_var / total,
            "portfolio_exposures": dict(zip(names, port_exp.tolist())),
            "factor_contributions_pct": dict(zip(names, (contrib / total).tolist()))}


def rate_sensitivity(portfolio_duration: float, portfolio_value: float, convexity: float = 0.0,
                     shifts_bp: Sequence[float] = (-200, -100, -50, -25, 25, 50, 100, 200)) -> list[dict[str, float]]:
    """P&L of a fixed income book across parallel yield shifts."""
    rows = []
    for bp in shifts_bp:
        dy = bp / 1e4
        pct = -portfolio_duration * dy + 0.5 * convexity * dy**2
        rows.append({"shift_bp": float(bp), "return": pct, "pnl": pct * portfolio_value})
    return rows


def key_rate_durations(cash_flow_times: ArrayLike, cash_flows: ArrayLike, zero_curve: Mapping[float, float],
                       key_rates: Sequence[float] = (1, 2, 5, 10, 30), bump_bp: float = 1.0) -> dict[float, float]:
    """Key rate durations using triangular bumps of an annually compounded zero curve."""
    t = as_array(cash_flow_times, "times")
    cf = as_array(cash_flows, "cash_flows")
    tenors = sorted(zero_curve)
    rates = [zero_curve[k] for k in tenors]

    def price(bumped: Callable[[float], float]) -> float:
        return float(sum(c / (1 + bumped(x)) ** x for x, c in zip(t, cf)))

    base = price(lambda x: linear_interpolate(x, tenors, rates))
    keys = list(key_rates)
    out = {}
    for i, k in enumerate(keys):
        left = keys[i - 1] if i > 0 else None
        right = keys[i + 1] if i + 1 < len(keys) else None

        def weight(x: float, k=k, left=left, right=right) -> float:
            if x == k:
                return 1.0
            if x < k:
                return 1.0 if left is None else max(0.0, (x - left) / (k - left))
            return 1.0 if right is None else max(0.0, (right - x) / (right - k))

        up = price(lambda x: linear_interpolate(x, tenors, rates) + weight(x) * bump_bp / 1e4)
        down = price(lambda x: linear_interpolate(x, tenors, rates) - weight(x) * bump_bp / 1e4)
        out[float(k)] = (down - up) / (2 * base * bump_bp / 1e4)
    return out


def option_book_greeks(positions: Sequence[Mapping[str, Any]], *, rate: float = 0.04) -> dict[str, float]:
    """Aggregate Black-Scholes Greeks of an option book.

    Each position: spot, strike, t, vol, type, quantity, multiplier (default 100).
    """
    totals = defaultdict(float)
    for pos in positions:
        g = black_scholes_greeks(pos["spot"], pos["strike"], pos["t"], rate, pos["vol"], pos.get("type", "call"),
                                 pos.get("dividend", 0.0))
        scale = float(pos.get("quantity", 1)) * float(pos.get("multiplier", 100))
        totals["delta_shares"] += g.delta * scale
        totals["dollar_delta"] += g.delta * scale * pos["spot"]
        totals["gamma"] += g.gamma * scale
        totals["dollar_gamma_1pct"] += 0.5 * g.gamma * scale * (0.01 * pos["spot"]) ** 2
        totals["vega_per_vol_point"] += g.vega * scale / 100
        totals["theta_per_day"] += g.theta * scale / 365
        totals["market_value"] += g.price * scale
    return dict(totals)


def delta_gamma_var(dollar_delta: float, gamma_dollar: float, daily_vol: float, confidence: float = 0.99) -> dict[str, float]:
    """Delta-gamma (Cornish-Fisher) VaR of an option position for a 1-day horizon.

    ``gamma_dollar`` is d2V/dS2 * S^2 so that dV = delta*S*r + 0.5*gamma*S^2*r^2.
    """
    mean = 0.5 * gamma_dollar * daily_vol**2
    var = (dollar_delta * daily_vol) ** 2 + 0.5 * (gamma_dollar * daily_vol**2) ** 2
    sd = math.sqrt(var)
    skew = (3 * dollar_delta**2 * gamma_dollar * daily_vol**4 + gamma_dollar**3 * daily_vol**6) / sd**3 if sd > 0 else 0.0
    z = cornish_fisher_quantile(1 - confidence, skew, 0.0)
    return {"delta_normal_var": -sstats.norm.ppf(1 - confidence) * abs(dollar_delta) * daily_vol,
            "delta_gamma_var": float(-(mean + z * sd)), "skewness": skew}


def beta_adjusted_exposure(portfolio: Portfolio) -> dict[str, float]:
    """Net and gross exposure scaled by each holding's beta (missing beta = 1)."""
    total = portfolio.total_value
    net = sum(h.market_value * (h.beta if h.beta is not None else 1.0) for h in portfolio.holdings)
    gross = sum(abs(h.market_value) * abs(h.beta if h.beta is not None else 1.0) for h in portfolio.holdings)
    return {"beta_adjusted_net": net / total, "beta_adjusted_gross": gross / total,
            "portfolio_beta": net / portfolio.invested_value if portfolio.invested_value else 0.0}


def hedge_ratio_futures(portfolio_beta_value: float, portfolio_value: float, futures_price: float,
                        multiplier: float = 50.0, target_beta: float = 0.0) -> dict[str, float]:
    """Number of index futures contracts to move portfolio beta to a target."""
    ensure_positive(futures_price, "futures_price")
    contracts = (target_beta - portfolio_beta_value) * portfolio_value / (futures_price * multiplier)
    return {"contracts": contracts, "rounded_contracts": float(round(contracts)),
            "notional": contracts * futures_price * multiplier}


def minimum_variance_hedge_ratio(spot_returns: ArrayLike, hedge_returns: ArrayLike) -> dict[str, float]:
    """h* = Cov(S, F) / Var(F) and the variance reduction it achieves."""
    s = as_array(spot_returns, "spot_returns", min_length=5)
    f = as_array(hedge_returns, "hedge_returns", min_length=5)
    ensure_same_length(s, f, names=["spot", "hedge"])
    h = float(np.cov(s, f, ddof=1)[0, 1] / np.var(f, ddof=1))
    hedged = s - h * f
    return {"hedge_ratio": h, "hedge_effectiveness": float(1 - hedged.var(ddof=1) / s.var(ddof=1))}


# =============================================================================
# SECTION 49. CONCENTRATION RISK
# =============================================================================


def herfindahl_index(weights: ArrayLike) -> float:
    """Herfindahl-Hirschman index of absolute weights (normalised to sum to one)."""
    w = np.abs(as_array(weights, "weights"))
    require(w.sum() > 0, "weights sum to zero")
    w = w / w.sum()
    return float(np.sum(w**2))


def effective_number_of_holdings(weights: ArrayLike) -> float:
    """1 / HHI."""
    return 1.0 / herfindahl_index(weights)


def gini_coefficient(weights: ArrayLike) -> float:
    """Gini coefficient of position sizes (0 = equal, 1 = single position)."""
    w = np.sort(np.abs(as_array(weights, "weights")))
    n = len(w)
    require(w.sum() > 0, "weights sum to zero")
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * w) / (n * w.sum())) - (n + 1) / n)


def top_n_concentration(weights: Mapping[str, float], n: int = 10) -> dict[str, Any]:
    """Share of the portfolio in the n largest positions."""
    ranked = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
    gross = sum(abs(v) for _, v in ranked)
    require(gross > 0, "weights sum to zero")
    top = ranked[:n]
    return {"n": n, "share": sum(abs(v) for _, v in top) / gross, "positions": top}


def concentration_report(portfolio: Portfolio, *, single_name_limit: float = 0.10, sector_limit: float = 0.30,
                         country_limit: float = 0.60) -> dict[str, Any]:
    """Concentration metrics and limit breaches for a portfolio."""
    weights = portfolio.weights()
    w = np.array(list(weights.values()))
    breaches = []
    for sym, wt in weights.items():
        if abs(wt) > single_name_limit:
            breaches.append({"type": "single_name", "name": sym, "weight": wt, "limit": single_name_limit})
    sectors = portfolio.group_weights("sector")
    for sec, wt in sectors.items():
        if abs(wt) > sector_limit:
            breaches.append({"type": "sector", "name": sec, "weight": wt, "limit": sector_limit})
    countries = portfolio.group_weights("country")
    for ctry, wt in countries.items():
        if abs(wt) > country_limit:
            breaches.append({"type": "country", "name": ctry, "weight": wt, "limit": country_limit})
    return {
        "hhi": herfindahl_index(w),
        "effective_holdings": effective_number_of_holdings(w),
        "gini": gini_coefficient(w) if len(w) > 1 else 1.0,
        "top_5": top_n_concentration(weights, 5),
        "top_10": top_n_concentration(weights, 10),
        "sector_hhi": herfindahl_index(list(sectors.values())),
        "sector_weights": sectors,
        "country_weights": countries,
        "limit_breaches": breaches,
        "status": "breach" if breaches else "within limits",
    }


def issuer_concentration(exposures: Mapping[str, float], capital: float, limit: float = 0.25) -> list[dict[str, Any]]:
    """Large exposure check: issuer exposure as a share of capital."""
    ensure_positive(capital, "capital")
    rows = [{"issuer": k, "exposure": v, "share_of_capital": v / capital, "breach": v / capital > limit}
            for k, v in exposures.items()]
    return sorted(rows, key=lambda r: -r["share_of_capital"])


def granularity_adjustment(exposures: ArrayLike, pd_: float = 0.02, lgd: float = 0.45) -> float:
    """Simplified Gordy granularity add-on proportional to the exposure HHI."""
    hhi = herfindahl_index(exposures)
    return float(0.5 * hhi * lgd * (1 + pd_) * 4.83 * pd_ ** 0.5)


# =============================================================================
# SECTION 50. EXPOSURE ANALYSIS
# =============================================================================


def exposure_breakdown(portfolio: Portfolio, attribute: str) -> list[dict[str, float]]:
    """Long, short, gross and net exposure by an attribute, as shares of NAV."""
    require(attribute in {"asset_class", "sector", "country", "currency"}, f"cannot group by '{attribute}'")
    nav = portfolio.total_value
    require(nav > 0, "portfolio NAV must be positive")
    groups: dict[str, dict[str, float]] = defaultdict(lambda: {"long": 0.0, "short": 0.0})
    for h in portfolio.holdings:
        key = getattr(h, attribute)
        if h.market_value >= 0:
            groups[key]["long"] += h.market_value
        else:
            groups[key]["short"] += h.market_value
    rows = []
    for key, g in groups.items():
        rows.append({"group": key, "long": g["long"] / nav, "short": g["short"] / nav,
                     "gross": (g["long"] - g["short"]) / nav, "net": (g["long"] + g["short"]) / nav})
    return sorted(rows, key=lambda r: -r["gross"])


def exposure_summary(portfolio: Portfolio) -> dict[str, Any]:
    """Headline exposures used by the risk dashboard."""
    nav = portfolio.total_value
    require(nav > 0, "portfolio NAV must be positive")
    longs = sum(h.market_value for h in portfolio.holdings if h.market_value > 0)
    shorts = sum(h.market_value for h in portfolio.holdings if h.market_value < 0)
    return {
        "nav": nav,
        "long_exposure": longs / nav,
        "short_exposure": shorts / nav,
        "gross_exposure": (longs - shorts) / nav,
        "net_exposure": (longs + shorts) / nav,
        "cash_share": portfolio.cash / nav,
        "leverage": (longs - shorts) / nav,
        "long_short_ratio": safe_divide(longs, abs(shorts), float("inf")),
        "by_asset_class": exposure_breakdown(portfolio, "asset_class"),
        "by_sector": exposure_breakdown(portfolio, "sector"),
        "by_country": exposure_breakdown(portfolio, "country"),
        "by_currency": exposure_breakdown(portfolio, "currency"),
        **beta_adjusted_exposure(portfolio),
    }


def currency_exposure(portfolio: Portfolio, hedges: Optional[Mapping[str, float]] = None) -> list[dict[str, float]]:
    """Unhedged and hedged currency exposure relative to the base currency."""
    nav = portfolio.total_value
    hedge = hedges or {}
    gross: dict[str, float] = defaultdict(float)
    for h in portfolio.holdings:
        gross[h.currency] += h.market_value
    gross[portfolio.base_currency] += portfolio.cash
    rows = []
    for ccy, value in gross.items():
        hedged = hedge.get(ccy, 0.0)
        rows.append({"currency": ccy, "exposure": value / nav, "hedge": hedged / nav,
                     "net_exposure": (value - hedged) / nav, "is_base": ccy == portfolio.base_currency})
    return sorted(rows, key=lambda r: -abs(r["net_exposure"]))


def style_exposures(holdings_characteristics: pd.DataFrame, weights: Mapping[str, float],
                    universe: Optional[pd.DataFrame] = None) -> dict[str, float]:
    """Weighted z-score exposures to style characteristics (value, size, momentum...).

    ``holdings_characteristics`` is indexed by symbol with one column per
    characteristic; z-scores use ``universe`` statistics when provided.
    """
    ref = universe if universe is not None else holdings_characteristics
    mu, sd = ref.mean(), ref.std(ddof=0).replace(0, 1.0)
    z = (holdings_characteristics - mu) / sd
    w = pd.Series(weights, dtype=float).reindex(z.index).fillna(0.0)
    require(abs(w.sum()) > EPSILON, "weights do not cover any holding")
    return {col: float((z[col] * w).sum() / w.abs().sum()) for col in z.columns}


def look_through_exposure(fund_holdings: Mapping[str, Mapping[str, float]], fund_weights: Mapping[str, float]) -> dict[str, float]:
    """Aggregate underlying exposures of funds-of-funds via look-through."""
    out: dict[str, float] = defaultdict(float)
    for fund, w in fund_weights.items():
        require(fund in fund_holdings, f"no look-through data for fund '{fund}'")
        for name, inner in fund_holdings[fund].items():
            out[name] += w * inner
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def exposure_limits_check(summary: Mapping[str, Any], limits: Mapping[str, float]) -> list[dict[str, Any]]:
    """Compare headline exposures with a limits dictionary (e.g. gross_exposure: 2.0)."""
    breaches = []
    for key, limit in limits.items():
        value = summary.get(key)
        if value is None:
            continue
        if abs(float(value)) > limit:
            breaches.append({"metric": key, "value": float(value), "limit": float(limit)})
    return breaches


# =============================================================================
# SECTION 51. RISK REPORTING
# =============================================================================


@dataclass
class RiskLimits(ResultBase):
    var_99_pct: float = 0.05
    max_drawdown: float = 0.25
    gross_exposure: float = 1.5
    single_name: float = 0.10
    sector: float = 0.30
    tracking_error: float = 0.06
    beta_range: tuple[float, float] = (0.7, 1.3)


@dataclass
class RiskReport(ResultBase):
    portfolio: str
    as_of: str
    nav: float
    volatility: float
    var: dict[str, VaRResult]
    expected_shortfall_99: float
    drawdown: dict[str, Any]
    exposures: dict[str, Any]
    concentration: dict[str, Any]
    stress_tests: list[dict[str, Any]]
    liquidity: Optional[dict[str, Any]]
    risk_contributions: dict[str, float]
    limit_breaches: list[dict[str, Any]]
    risk_score: float
    risk_rating: str
    commentary: list[str]


def _risk_rating(score: float) -> str:
    if score >= 80:
        return "very high"
    if score >= 60:
        return "high"
    if score >= 40:
        return "moderate"
    if score >= 20:
        return "low"
    return "very low"


def build_risk_report(
    portfolio: Portfolio,
    asset_returns: pd.DataFrame,
    *,
    benchmark_returns: Optional[ArrayLike] = None,
    limits: Optional[RiskLimits] = None,
    as_of: Optional[str] = None,
) -> RiskReport:
    """Aggregate every risk engine into a single report for a portfolio.

    ``asset_returns`` holds daily returns with one column per holding symbol.
    """
    lim = limits or RiskLimits()
    symbols = portfolio.symbols
    missing = [s for s in symbols if s not in asset_returns.columns]
    require(not missing, "asset returns are missing for some holdings", missing=missing)
    rets = asset_returns[symbols].dropna()
    require(len(rets) >= 60, "at least 60 return observations are required")
    w = portfolio.weight_vector(symbols) * portfolio.invested_value / portfolio.total_value
    port_ret = rets.to_numpy() @ w
    nav = portfolio.total_value
    cov = np.cov(rets.to_numpy(), rowvar=False) * TRADING_DAYS_PER_YEAR
    cov = np.atleast_2d(cov)
    vol = portfolio_volatility(w, cov)
    var95 = historical_var(port_ret, 0.95, 1, nav)
    var99 = historical_var(port_ret, 0.99, 1, nav)
    pvar99 = parametric_var(port_ret, 0.99, 1, nav)
    dd = drawdown_statistics(port_ret)
    exposures = exposure_summary(portfolio)
    conc = concentration_report(portfolio, single_name_limit=lim.single_name, sector_limit=lim.sector)
    stress = stress_test_suite(portfolio)[:5]
    liq = liquidity_profile(portfolio) if any(h.adv for h in portfolio.holdings) else None
    try:
        rc = risk_contributions(w, cov)["percent"]
        rc_map = {s: float(v) for s, v in zip(symbols, rc)}
    except ValidationError:
        rc_map = {}
    breaches = list(conc["limit_breaches"])
    if var99.var > lim.var_99_pct:
        breaches.append({"type": "var_99", "value": var99.var, "limit": lim.var_99_pct})
    if abs(dd["max_drawdown"]) > lim.max_drawdown:
        breaches.append({"type": "max_drawdown", "value": dd["max_drawdown"], "limit": -lim.max_drawdown})
    if exposures["gross_exposure"] > lim.gross_exposure:
        breaches.append({"type": "gross_exposure", "value": exposures["gross_exposure"], "limit": lim.gross_exposure})
    commentary: list[str] = []
    if benchmark_returns is not None:
        b = as_array(benchmark_returns, "benchmark_returns")
        b = b[-len(port_ret):]
        te = tracking_error(port_ret[-len(b):], b)
        beta = estimate_beta(port_ret[-len(b):], b)["beta"]
        if te > lim.tracking_error:
            breaches.append({"type": "tracking_error", "value": te, "limit": lim.tracking_error})
        if not lim.beta_range[0] <= beta <= lim.beta_range[1]:
            breaches.append({"type": "beta", "value": beta, "limit": list(lim.beta_range)})
        commentary.append(f"Ex-post tracking error is {te:.1%} with a beta of {beta:.2f}.")
    # Composite 0-100 score: volatility, tail risk, drawdown and concentration.
    score = (
        clamp(vol / 0.40, 0, 1) * 35
        + clamp(var99.expected_shortfall / 0.08, 0, 1) * 25
        + clamp(abs(dd["max_drawdown"]) / 0.5, 0, 1) * 20
        + clamp(conc["hhi"] / 0.3, 0, 1) * 20
    )
    commentary.insert(0, f"Annualised volatility is {vol:.1%}; 1-day 99% VaR is {var99.var:.2%} of NAV "
                         f"({var99.var_amount:,.0f}).")
    worst = stress[0] if stress else None
    if worst:
        commentary.append(f"The worst stress scenario is '{worst['scenario']}' with a {worst['return']:.1%} loss.")
    if conc["limit_breaches"]:
        commentary.append(f"{len(conc['limit_breaches'])} concentration limit(s) are breached.")
    if rc_map:
        top = max(rc_map.items(), key=lambda kv: kv[1])
        commentary.append(f"{top[0]} contributes the most risk ({top[1]:.0%} of volatility).")
    return RiskReport(
        portfolio=portfolio.name,
        as_of=as_of or _dt.date.today().isoformat(),
        nav=nav,
        volatility=vol,
        var={"historical_95": var95, "historical_99": var99, "parametric_99": pvar99},
        expected_shortfall_99=var99.expected_shortfall,
        drawdown=dd,
        exposures=exposures,
        concentration=conc,
        stress_tests=[{k: v for k, v in s.items() if k != "positions"} for s in stress],
        liquidity=liq,
        risk_contributions=rc_map,
        limit_breaches=breaches,
        risk_score=float(score),
        risk_rating=_risk_rating(score),
        commentary=commentary,
    )


def risk_dashboard_payload(report: RiskReport) -> dict[str, Any]:
    """Compact JSON payload for the risk dashboard cards and charts."""
    return {
        "headline": {
            "nav": report.nav,
            "volatility": report.volatility,
            "var_99": report.var["historical_99"].var,
            "es_99": report.expected_shortfall_99,
            "max_drawdown": report.drawdown["max_drawdown"],
            "risk_score": report.risk_score,
            "risk_rating": report.risk_rating,
        },
        "risk_contributions": [{"symbol": k, "share": v} for k, v in report.risk_contributions.items()],
        "stress": [{"scenario": s["scenario"], "return": s["return"]} for s in report.stress_tests],
        "sectors": [{"sector": k, "weight": v} for k, v in report.concentration["sector_weights"].items()],
        "breaches": report.limit_breaches,
        "commentary": report.commentary,
    }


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


# =============================================================================
# SECTION 61. FINANCIAL NATURAL LANGUAGE PROCESSING
# =============================================================================

# Compact finance-domain sentiment lexicons in the spirit of the
# Loughran-McDonald categories (curated for this project, not copied).
POSITIVE_TERMS: frozenset[str] = frozenset("""
accelerate accelerated accelerating achieve achieved achievement advance advanced advantage beat beats benefit
benefited boost boosted breakthrough strong stronger strongest strength strengthen strengthened exceed exceeded
exceeding exceeds excellent expand expanded expansion favorable gain gained gains grew grow growing growth
improve improved improvement improving increase increased innovative leadership momentum outperform
outperformed profitable profitability progress record resilient robust solid success successful surge surpass
surpassed upgrade upgraded upside win won tailwind tailwinds optimistic confident confidence efficient
efficiency rebound recovered recovery healthy raise raised raising accretive
""".split())

NEGATIVE_TERMS: frozenset[str] = frozenset("""
adverse adversely challenge challenged challenging concern concerns decline declined declining decrease
decreased deficit deteriorate deteriorated deterioration difficult difficulty disappoint disappointed
disappointing downgrade downgraded downturn drop dropped fail failed failure fall fell headwind headwinds
impair impaired impairment lawsuit litigation lose loss losses lower miss missed negative penalty pressure
pressured recall restructuring risk risks shortfall slow slowdown slowed slowing soft softer softness
uncertain uncertainty unfavorable volatile volatility weak weaker weakness writedown write-down layoff
layoffs default delinquent delinquencies dilution dilutive bankruptcy investigation subpoena warning
""".split())

UNCERTAINTY_TERMS: frozenset[str] = frozenset("""
approximately believe could depend depends depending estimate estimated expect may might possible
possibly predict probable risk uncertain uncertainty unclear unknown unpredictable variable fluctuate
fluctuation assume assumption anticipate appear appears roughly tentative
""".split())

LITIGIOUS_TERMS: frozenset[str] = frozenset("""
allegation allegations allege alleged arbitration claim claims class-action complaint court defendant
indictment injunction lawsuit lawsuits litigation plaintiff regulatory settlement subpoena tribunal verdict
""".split())

NEGATORS: frozenset[str] = frozenset({"not", "no", "never", "neither", "nor", "without", "hardly", "barely", "didn't",
                                      "doesn't", "isn't", "wasn't", "weren't", "won't", "cannot", "can't"})

INTENSIFIERS: dict[str, float] = {"very": 1.5, "significantly": 1.6, "substantially": 1.6, "sharply": 1.7,
                                  "strongly": 1.5, "slightly": 0.6, "modestly": 0.7, "marginally": 0.5,
                                  "materially": 1.4, "dramatically": 1.8, "meaningfully": 1.4}

STOPWORDS: frozenset[str] = frozenset("""
a an and are as at be been being but by for from has have had he her his i if in into is it its itself me
more most my of on or our ours over she so such than that the their them then there these they this those
to too under up was we were what when where which while who whom why will with would you your also
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']*|\$?\d[\d,]*\.?\d*%?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def tokenize(text: str, *, lower: bool = True, remove_stopwords: bool = False) -> list[str]:
    """Word and number tokens (keeps hyphenated words and percentages)."""
    tokens = _TOKEN_RE.findall(text or "")
    if lower:
        tokens = [t.lower() for t in tokens]
    if remove_stopwords:
        tokens = [t for t in tokens if t.lower() not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while protecting common abbreviations and decimals."""
    if not text:
        return []
    protected = re.sub(r"\b(Inc|Corp|Co|Ltd|Mr|Mrs|Ms|Dr|vs|U\.S|e\.g|i\.e|approx|est)\.", lambda m: m.group(0).replace(".", "<DOT>"), text)
    parts = _SENTENCE_RE.split(protected.strip())
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def stem(word: str) -> str:
    """Very small suffix-stripping stemmer adequate for keyword matching."""
    w = word.lower()
    for suffix in ("ational", "ization", "fulness", "ousness", "iveness", "ations", "ments", "ingly",
                   "ation", "ment", "ness", "ings", "edly", "ies", "ing", "ers", "ed", "ly", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


@dataclass
class SentimentResult(ResultBase):
    score: float
    label: str
    positive_hits: int
    negative_hits: int
    uncertainty_hits: int
    litigious_hits: int
    word_count: int
    tone: float
    top_positive: list[str]
    top_negative: list[str]


def lexicon_sentiment(text: str) -> SentimentResult:
    """Finance lexicon sentiment with negation handling and intensifiers.

    ``score`` lies in [-1, 1]; ``tone`` is (pos - neg) / words * 100.
    """
    tokens = tokenize(text)
    pos = neg = 0.0
    pos_words: Counter = Counter()
    neg_words: Counter = Counter()
    unc = lit = 0
    for i, tok in enumerate(tokens):
        window = tokens[max(0, i - 3) : i]
        negated = any(w in NEGATORS for w in window)
        weight = 1.0
        if i > 0 and tokens[i - 1] in INTENSIFIERS:
            weight = INTENSIFIERS[tokens[i - 1]]
        if tok in POSITIVE_TERMS:
            if negated:
                neg += weight
                neg_words[f"not {tok}"] += 1
            else:
                pos += weight
                pos_words[tok] += 1
        elif tok in NEGATIVE_TERMS:
            if negated:
                pos += weight * 0.5
                pos_words[f"not {tok}"] += 1
            else:
                neg += weight
                neg_words[tok] += 1
        if tok in UNCERTAINTY_TERMS:
            unc += 1
        if tok in LITIGIOUS_TERMS:
            lit += 1
    total = pos + neg
    score = (pos - neg) / total if total else 0.0
    words = max(len(tokens), 1)
    label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
    return SentimentResult(score=float(score), label=label, positive_hits=int(round(pos)), negative_hits=int(round(neg)),
                           uncertainty_hits=unc, litigious_hits=lit, word_count=len(tokens),
                           tone=float((pos - neg) / words * 100),
                           top_positive=[w for w, _ in pos_words.most_common(5)],
                           top_negative=[w for w, _ in neg_words.most_common(5)])


def sentence_sentiments(text: str) -> list[dict[str, Any]]:
    """Sentiment for each sentence (useful for highlighting)."""
    return [{"sentence": s, "score": lexicon_sentiment(s).score, "label": lexicon_sentiment(s).label}
            for s in split_sentences(text)]


def readability(text: str) -> dict[str, float]:
    """Flesch reading ease, Flesch-Kincaid grade and Gunning fog index."""
    sentences = max(len(split_sentences(text)), 1)
    words = [t for t in tokenize(text) if t[0].isalpha()]
    n_words = max(len(words), 1)

    def syllables(word: str) -> int:
        w = word.lower().strip("'")
        groups = re.findall(r"[aeiouy]+", w)
        count = len(groups)
        if w.endswith("e") and count > 1 and not w.endswith(("le", "ee")):
            count -= 1
        return max(count, 1)

    syl = [syllables(w) for w in words]
    complex_words = sum(1 for s in syl if s >= 3)
    wps = n_words / sentences
    spw = sum(syl) / n_words
    return {"flesch_reading_ease": 206.835 - 1.015 * wps - 84.6 * spw,
            "flesch_kincaid_grade": 0.39 * wps + 11.8 * spw - 15.59,
            "gunning_fog": 0.4 * (wps + 100 * complex_words / n_words),
            "words": float(n_words), "sentences": float(sentences)}


def keyword_frequencies(text: str, top_n: int = 20, *, min_length: int = 3) -> list[tuple[str, int]]:
    """Most frequent content words (stopwords and numbers removed)."""
    tokens = [t for t in tokenize(text, remove_stopwords=True) if t[0].isalpha() and len(t) >= min_length]
    return Counter(tokens).most_common(top_n)


def ngrams(tokens: Sequence[str], n: int = 2) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def key_phrases(text: str, top_n: int = 10) -> list[tuple[str, int]]:
    """Frequent bigrams/trigrams of content words (RAKE-like)."""
    sentences = split_sentences(text)
    counts: Counter = Counter()
    for s in sentences:
        toks = tokenize(s)
        phrase: list[str] = []
        for t in toks + ["."]:
            if t in STOPWORDS or not t[0].isalpha():
                if 2 <= len(phrase) <= 4:
                    counts[" ".join(phrase)] += 1
                phrase = []
            else:
                phrase.append(t)
    return counts.most_common(top_n)


def tfidf_vectors(documents: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """TF-IDF matrix (documents x vocabulary) with L2-normalised rows."""
    require(len(documents) >= 1, "at least one document is required")
    docs = [[stem(t) for t in tokenize(d, remove_stopwords=True) if t[0].isalpha()] for d in documents]
    vocab = sorted({t for d in docs for t in d})
    index = {t: i for i, t in enumerate(vocab)}
    mat = np.zeros((len(docs), len(vocab)))
    for r, d in enumerate(docs):
        for t, cnt in Counter(d).items():
            mat[r, index[t]] = cnt / max(len(d), 1)
    df = (mat > 0).sum(axis=0)
    idf = np.log((1 + len(docs)) / (1 + df)) + 1
    mat *= idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return vocab, np.divide(mat, norms, out=np.zeros_like(mat), where=norms > 0)


def document_similarity(doc_a: str, doc_b: str) -> float:
    """Cosine similarity of TF-IDF vectors of two documents."""
    _, mat = tfidf_vectors([doc_a, doc_b])
    return float(mat[0] @ mat[1])


def detect_forward_looking(text: str) -> list[str]:
    """Sentences that contain guidance or forward-looking language."""
    markers = re.compile(r"\b(expect|expects|anticipate|guidance|outlook|forecast|plan|plans|intend|target|"
                         r"will|next (quarter|year)|fiscal (20\d\d|year)|going forward|project(ed|s)?)\b", re.I)
    return [s for s in split_sentences(text) if markers.search(s)]


def named_entities(text: str) -> dict[str, list[str]]:
    """Lightweight pattern-based entity extraction for financial text."""
    tickers = sorted(set(re.findall(r"(?:\$|\b(?:NYSE|NASDAQ|ticker)[:\s]+)([A-Z]{1,5})\b", text)))
    companies = sorted(set(m.strip() for m in re.findall(
        r"\b((?:[A-Z][a-zA-Z&]+\s){0,3}[A-Z][a-zA-Z&]+(?:,)?\s(?:Inc|Corp|Corporation|Ltd|LLC|plc|Group|Holdings|Co)\.?)",
        text)))
    money = re.findall(r"(?:US)?\$\s?\d[\d,]*(?:\.\d+)?\s?(?:billion|million|thousand|bn|mn|m|b|k)?", text, re.I)
    percents = re.findall(r"-?\d+(?:\.\d+)?\s?(?:%|percent|per cent|basis points|bps)", text, re.I)
    quarters = sorted(set(re.findall(r"\b(?:Q[1-4]|first|second|third|fourth)[\s-]*(?:quarter)?\s*(?:of\s*)?(?:fiscal\s*)?(?:20\d\d|FY\d\d)\b", text, re.I)))
    dates = re.findall(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b", text)
    return {"tickers": tickers, "companies": companies, "money": [m.strip() for m in money],
            "percentages": [p.strip() for p in percents], "periods": quarters, "dates": dates}


# =============================================================================
# SECTION 62. FINANCIAL METRIC EXTRACTION
# =============================================================================

METRIC_PATTERNS: dict[str, list[str]] = {
    "revenue": [r"(?:total\s+)?(?:net\s+)?(?:revenue|revenues|sales|turnover)"],
    "net_income": [r"net\s+(?:income|earnings|profit)", r"profit\s+attributable"],
    "operating_income": [r"operating\s+(?:income|profit)", r"\bEBIT\b(?!DA)"],
    "ebitda": [r"(?:adjusted\s+)?EBITDA"],
    "gross_margin": [r"gross\s+margin"],
    "operating_margin": [r"operating\s+margin"],
    "eps": [r"(?:diluted\s+)?(?:earnings|EPS)\s+per\s+(?:diluted\s+)?share", r"\bdiluted\s+EPS\b", r"\bEPS\b"],
    "free_cash_flow": [r"free\s+cash\s+flow"],
    "operating_cash_flow": [r"operating\s+cash\s+flows?",
                            r"(?:cash\s+(?:flow\s+)?from|net\s+cash\s+provided\s+by)\s+operat\w+(?:\s+activities)?"],
    "capex": [r"capital\s+expenditures?", r"\bcapex\b"],
    "dividend": [r"(?:quarterly\s+)?dividend"],
    "buyback": [r"(?:share\s+)?(?:repurchase|buyback)s?(?:\s+program)?"],
    "cash": [r"(?<!operating\s)(?<!free\s)cash(?!\s+flow)(?:\s+and\s+(?:cash\s+)?equivalents)?(?:\s+and\s+(?:short-term\s+)?(?:marketable\s+securities|investments))?"],
    "debt": [r"(?:total|long-term)\s+debt"],
    "users": [r"(?:monthly\s+)?active\s+users|subscribers|customers"],
}

_SCALE_WORDS: dict[str, float] = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mn": 1e6, "m": 1e6, "mm": 1e6,
                                  "billion": 1e9, "bn": 1e9, "b": 1e9, "trillion": 1e12, "tn": 1e12}

_NUMBER_RE = re.compile(
    r"(?P<neg>\(|-|negative\s)?(?P<cur>US\$|\$|€|£|¥)?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?"
    r"(?P<scale>thousand|million|billion|trillion|mn|bn|tn|mm|[kmb](?![a-z]))?\s?(?P<pct>%|percent|per cent|bps|basis points)?",
    re.I,
)


@dataclass
class ExtractedMetric(ResultBase):
    metric: str
    value: float
    unit: str
    raw: str
    sentence: str
    change: Optional[float] = None
    period: Optional[str] = None
    confidence: float = 0.5


def parse_number(text: str) -> Optional[tuple[float, str]]:
    """Parse the first number in text into (value, unit) with scale words applied."""
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    value = float(m.group("num").replace(",", ""))
    scale = (m.group("scale") or "").lower()
    pct = (m.group("pct") or "").lower()
    if pct in {"bps", "basis points"}:
        return value / 1e4, "ratio"
    if pct:
        return value / 100.0, "ratio"
    value *= _SCALE_WORDS.get(scale, 1.0)
    if m.group("neg"):
        value = -value
    unit = "currency" if m.group("cur") else "number"
    return value, unit


def _change_near(sentence: str, start: int) -> Optional[float]:
    tail = sentence[start : start + 140]
    m = re.search(r"\b(up|increased?|rose|grew|growth of|higher by|gain of|down|decreased?|declined?|fell|lower by|"
                  r"drop of)\b[^.%]{0,25}?(\d+(?:\.\d+)?)\s?(%|percent|bps|basis points)", tail, re.I)
    if not m:
        return None
    val = float(m.group(2)) / (1e4 if m.group(3).lower() in {"bps", "basis points"} else 100.0)
    return -val if m.group(1).lower().startswith(("down", "decreas", "declin", "fell", "lower", "drop")) else val


def extract_metrics(text: str, metrics: Optional[Sequence[str]] = None) -> list[ExtractedMetric]:
    """Find financial metrics with their values, YoY change and period in free text."""
    wanted = list(metrics) if metrics else list(METRIC_PATTERNS)
    period_re = re.compile(r"\b(?:Q[1-4]\s?(?:FY)?\s?'?\d{2,4}|(?:first|second|third|fourth)\s+quarter(?:\s+of)?(?:\s+fiscal)?\s+\d{4}|"
                           r"(?:fiscal\s+(?:year\s+)?|FY\s?)\d{2,4}|full[- ]year\s+\d{4})\b", re.I)
    found: list[ExtractedMetric] = []
    for sentence in split_sentences(text):
        period_match = period_re.search(sentence)
        period = period_match.group(0) if period_match else None
        for metric in wanted:
            for pattern in METRIC_PATTERNS.get(metric, []):
                for m in re.finditer(pattern, sentence, re.I):
                    window = sentence[m.end() : m.end() + 80]
                    num_match = re.search(r"(?:of|was|were|at|to|reached|totaled|totalled|came in at|:|is|=)?\s*"
                                          r"((?:\(|-)?(?:US\$|\$|€|£)?\s?\d[\d,]*(?:\.\d+)?\s?"
                                          r"(?:thousand|million|billion|trillion|mn|bn|[kmb](?![a-z]))?\s?(?:%|percent|bps)?)", window, re.I)
                    if not num_match:
                        continue
                    parsed = parse_number(num_match.group(1))
                    if not parsed:
                        continue
                    value, unit = parsed
                    if metric.endswith("margin") and unit != "ratio":
                        continue
                    confidence = 0.6 + (0.2 if unit in ("currency", "ratio") else 0.0) + (0.1 if period else 0.0)
                    found.append(ExtractedMetric(metric=metric, value=value, unit=unit,
                                                 raw=num_match.group(1).strip(), sentence=sentence,
                                                 change=_change_near(sentence, m.end()), period=period,
                                                 confidence=min(confidence, 0.95)))
                    break
                else:
                    continue
                break
    # Keep the highest-confidence, first-mentioned value per metric and period.
    best: dict[tuple[str, Optional[str]], ExtractedMetric] = {}
    for item in found:
        key = (item.metric, item.period)
        if key not in best or item.confidence > best[key].confidence:
            best[key] = item
    return list(best.values())


def metrics_to_dict(items: Sequence[ExtractedMetric]) -> dict[str, float]:
    """Flatten extracted metrics into ``{metric: value}`` (first period wins)."""
    out: dict[str, float] = {}
    for it in items:
        out.setdefault(it.metric, it.value)
    return out


def extract_tables(text: str) -> list[pd.DataFrame]:
    """Parse whitespace or pipe delimited numeric tables embedded in text."""
    tables: list[pd.DataFrame] = []
    block: list[list[str]] = []

    def flush() -> None:
        if len(block) >= 2:
            width = max(len(r) for r in block)
            rows = [r + [""] * (width - len(r)) for r in block]
            frame = pd.DataFrame(rows[1:], columns=[c or f"col{i}" for i, c in enumerate(rows[0])])
            tables.append(frame)
        block.clear()

    for line in (text or "").splitlines():
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            block.append(cells)
        elif re.search(r"\S+\s{2,}\S+", line) and re.search(r"\d", line):
            block.append(re.split(r"\s{2,}", line.strip()))
        else:
            flush()
    flush()
    return tables


def guidance_extraction(text: str) -> list[dict[str, Any]]:
    """Extract numeric guidance ranges such as 'revenue of $10.2 to $10.5 billion'."""
    out = []
    pattern = re.compile(r"(revenue|sales|EPS|earnings per share|operating margin|gross margin|capex|capital expenditures|"
                         r"free cash flow)[^.]{0,60}?(?:between|of|in the range of|to be)?\s*"
                         r"((?:\$)?\d[\d,]*(?:\.\d+)?)\s*(?:%|billion|million)?\s*(?:to|-|and)\s*((?:\$)?\d[\d,]*(?:\.\d+)?)\s*"
                         r"(%|billion|million|bn|mn)?", re.I)
    for sentence in detect_forward_looking(text):
        for m in pattern.finditer(sentence):
            scale = (m.group(4) or "").lower()
            mult = _SCALE_WORDS.get(scale, 1.0)
            low = float(m.group(2).replace("$", "").replace(",", ""))
            high = float(m.group(3).replace("$", "").replace(",", ""))
            if scale == "%":
                low, high, mult = low / 100, high / 100, 1.0
            out.append({"metric": m.group(1).lower(), "low": low * mult, "high": high * mult,
                        "midpoint": (low + high) / 2 * mult, "sentence": sentence})
    return out


# =============================================================================
# SECTION 63. EARNINGS REPORT SUMMARISATION
# =============================================================================


def _sentence_scores(sentences: Sequence[str], *, damping: float = 0.85, iterations: int = 50) -> np.ndarray:
    """TextRank over a TF-IDF cosine similarity graph."""
    if len(sentences) == 1:
        return np.array([1.0])
    _, mat = tfidf_vectors(sentences)
    sim = mat @ mat.T
    np.fill_diagonal(sim, 0.0)
    row_sums = sim.sum(axis=1, keepdims=True)
    trans = np.divide(sim, row_sums, out=np.full_like(sim, 1.0 / len(sentences)), where=row_sums > 0)
    scores = np.full(len(sentences), 1.0 / len(sentences))
    for _ in range(iterations):
        new = (1 - damping) / len(sentences) + damping * trans.T @ scores
        if np.abs(new - scores).sum() < 1e-9:
            scores = new
            break
        scores = new
    return scores


def extractive_summary(text: str, max_sentences: int = 5, *, boost_numbers: bool = True) -> list[str]:
    """Pick the most central sentences (TextRank) in their original order.

    Sentences with figures and financial vocabulary receive a small boost so
    summaries of earnings releases keep the key numbers.
    """
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return sentences
    scores = _sentence_scores(sentences)
    if boost_numbers:
        for i, s in enumerate(sentences):
            if re.search(r"\d", s):
                scores[i] *= 1.25
            if re.search(r"\b(revenue|income|margin|EPS|guidance|cash flow|growth)\b", s, re.I):
                scores[i] *= 1.2
            if i == 0:
                scores[i] *= 1.1
    top = sorted(np.argsort(scores)[::-1][:max_sentences])
    return [sentences[i] for i in top]


@dataclass
class EarningsSummary(ResultBase):
    company: Optional[str]
    period: Optional[str]
    headline: str
    key_points: list[str]
    metrics: dict[str, float]
    metric_details: list[ExtractedMetric]
    guidance: list[dict[str, Any]]
    sentiment: SentimentResult
    forward_looking: list[str]
    risks: list[str]
    beat_miss: dict[str, str]


def summarize_earnings_report(text: str, *, company: Optional[str] = None,
                              consensus: Optional[Mapping[str, float]] = None,
                              max_points: int = 5) -> EarningsSummary:
    """Structured summary of an earnings release or call transcript."""
    require(bool(text and text.strip()), "report text is empty")
    details = extract_metrics(text)
    metrics = metrics_to_dict(details)
    sentiment = lexicon_sentiment(text)
    entities = named_entities(text)
    period = next((d.period for d in details if d.period), entities["periods"][0] if entities["periods"] else None)
    name = company or (entities["companies"][0] if entities["companies"] else None)
    risks = [s for s in split_sentences(text)
             if any(t in NEGATIVE_TERMS or t in LITIGIOUS_TERMS for t in tokenize(s))][:5]
    beat_miss: dict[str, str] = {}
    for key, expected in (consensus or {}).items():
        if key in metrics and expected:
            diff = metrics[key] / expected - 1
            beat_miss[key] = f"{'beat' if diff > 0.005 else 'miss' if diff < -0.005 else 'in line'} ({diff:+.1%} vs consensus)"
    parts = []
    if "revenue" in metrics:
        rev = next(d for d in details if d.metric == "revenue")
        chg = f", {rev.change:+.1%} year over year" if rev.change is not None else ""
        parts.append(f"revenue of {format_money(metrics['revenue'])}{chg}")
    if "eps" in metrics:
        parts.append(f"EPS of {metrics['eps']:.2f}")
    if "net_income" in metrics:
        parts.append(f"net income of {format_money(metrics['net_income'])}")
    headline = (f"{name or 'The company'} reported " + ", ".join(parts) if parts
                else f"{name or 'The company'} report tone is {sentiment.label}")
    if period:
        headline += f" for {period}"
    headline += f"; overall tone is {sentiment.label}."
    return EarningsSummary(company=name, period=period, headline=headline,
                           key_points=extractive_summary(text, max_points), metrics=metrics, metric_details=details,
                           guidance=guidance_extraction(text), sentiment=sentiment,
                           forward_looking=detect_forward_looking(text)[:5], risks=risks, beat_miss=beat_miss)


def format_money(value: float, currency: str = "$") -> str:
    """Human readable money with K/M/B/T suffixes."""
    if value is None or not math.isfinite(value):
        return "n/a"
    sign = "-" if value < 0 else ""
    v = abs(value)
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= threshold:
            return f"{sign}{currency}{v / threshold:,.2f}{suffix}"
    return f"{sign}{currency}{v:,.2f}"


def format_pct(value: Optional[float], digits: int = 1) -> str:
    """Percentage formatting that tolerates None / NaN."""
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def compare_reports(previous_text: str, current_text: str) -> dict[str, Any]:
    """Language changes between two reports: similarity, tone shift, new risk terms."""
    prev_tokens = set(tokenize(previous_text))
    curr_tokens = set(tokenize(current_text))
    new_negative = sorted((curr_tokens - prev_tokens) & NEGATIVE_TERMS)
    dropped_positive = sorted((prev_tokens - curr_tokens) & POSITIVE_TERMS)
    s_prev, s_curr = lexicon_sentiment(previous_text), lexicon_sentiment(current_text)
    return {"similarity": document_similarity(previous_text, current_text), "tone_change": s_curr.tone - s_prev.tone,
            "sentiment_change": s_curr.score - s_prev.score, "new_negative_terms": new_negative,
            "dropped_positive_terms": dropped_positive,
            "uncertainty_change": s_curr.uncertainty_hits / max(s_curr.word_count, 1)
            - s_prev.uncertainty_hits / max(s_prev.word_count, 1)}


# =============================================================================
# SECTION 64. FINANCIAL ANOMALY DETECTION
# =============================================================================


def zscore_anomalies(values: ArrayLike, threshold: float = 3.0, *, robust: bool = True) -> list[dict[str, Any]]:
    """Points whose (robust) z-score exceeds the threshold."""
    x = as_array(values, "values", min_length=5)
    if robust:
        med = np.median(x)
        mad = np.median(np.abs(x - med)) * 1.4826
        if mad > 0:
            z = (x - med) / mad
        else:
            # More than half the values are identical: fall back to the mean
            # absolute deviation so isolated departures are still detected.
            mean_ad = np.mean(np.abs(x - med)) * 1.2533
            z = (x - med) / mean_ad if mean_ad > 0 else np.zeros_like(x)
    else:
        z = zscore(x)
    return [{"index": int(i), "value": float(x[i]), "zscore": float(z[i])} for i in np.where(np.abs(z) > threshold)[0]]


def iqr_anomalies(values: ArrayLike, k: float = 1.5) -> list[dict[str, Any]]:
    """Tukey fence outliers."""
    x = as_array(values, "values", min_length=4)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return [{"index": int(i), "value": float(x[i]), "side": "high" if x[i] > hi else "low"}
            for i in np.where((x < lo) | (x > hi))[0]]


def isolation_forest_anomalies(features: Any, contamination: float = 0.05, seed: int = 0,
                               names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Multivariate anomaly detection with scikit-learn's IsolationForest."""
    x = as_matrix(features, "features", min_rows=10)
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(contamination=contamination, random_state=seed, n_estimators=200)
    labels = model.fit_predict(x)
    scores = -model.score_samples(x)
    idx = np.where(labels == -1)[0]
    rows = [{"index": int(i), "score": float(scores[i]), "label": names[i] if names else None} for i in idx]
    return {"anomalies": sorted(rows, key=lambda r: -r["score"]), "scores": scores.tolist(),
            "threshold": float(np.min(scores[idx])) if len(idx) else None}


def benford_analysis(values: ArrayLike, alpha: float = 0.05) -> dict[str, Any]:
    """First-digit Benford's law test (chi-square and mean absolute deviation)."""
    x = np.abs(as_array(values, "values", min_length=50))
    x = x[x >= 1]
    require(len(x) >= 50, "at least 50 values >= 1 are required for a Benford test")
    first = np.array([int(str(int(v))[0]) for v in x])
    observed = np.array([(first == d).mean() for d in range(1, 10)])
    expected = np.log10(1 + 1 / np.arange(1, 10))
    chi2 = float(len(x) * np.sum((observed - expected) ** 2 / expected))
    p = float(sstats.chi2.sf(chi2, 8))
    mad = float(np.mean(np.abs(observed - expected)))
    conformity = ("close conformity" if mad < 0.006 else "acceptable conformity" if mad < 0.012
                  else "marginal conformity" if mad < 0.015 else "nonconformity")
    return {"observed": observed.tolist(), "expected": expected.tolist(), "chi_square": chi2, "p_value": p,
            "mad": mad, "conformity": conformity, "suspicious": p < alpha and mad >= 0.015, "n": int(len(x))}


def ratio_anomalies(company_ratios: Mapping[str, float], peer_ratios: Mapping[str, Sequence[float]],
                    threshold: float = 2.0) -> list[dict[str, Any]]:
    """Ratios that deviate strongly from the peer distribution (robust z-score)."""
    out = []
    for name, value in company_ratios.items():
        peers = np.asarray(peer_ratios.get(name, []), dtype=float)
        peers = peers[np.isfinite(peers)]
        if len(peers) < 3 or not math.isfinite(value):
            continue
        med = float(np.median(peers))
        mad = float(np.median(np.abs(peers - med)) * 1.4826) or float(peers.std(ddof=1)) or 1e-9
        z = (value - med) / mad
        if abs(z) >= threshold:
            out.append({"ratio": name, "value": value, "peer_median": med, "robust_z": z,
                        "direction": "above peers" if z > 0 else "below peers"})
    return sorted(out, key=lambda r: -abs(r["robust_z"]))


def statement_anomalies(company: CompanyFinancials, growth_threshold: float = 0.5) -> list[dict[str, Any]]:
    """Red flags across periods: divergent growth rates and unusual line item jumps."""
    flags: list[dict[str, Any]] = []
    periods = company.periods
    for prev, curr in zip(periods, periods[1:]):
        rev_g = pct_change(curr.income.revenue, prev.income.revenue)
        rec_g = pct_change(curr.balance.receivables, prev.balance.receivables)
        inv_g = pct_change(curr.balance.inventory, prev.balance.inventory)
        ni_g = pct_change(curr.income.net_income, prev.income.net_income)
        ocf_g = pct_change(curr.cash_flow.operating_cash_flow, prev.cash_flow.operating_cash_flow)
        if math.isfinite(rec_g) and math.isfinite(rev_g) and rec_g - rev_g > 0.2:
            flags.append({"period": curr.period, "flag": "receivables growing much faster than revenue",
                          "receivables_growth": rec_g, "revenue_growth": rev_g})
        if math.isfinite(inv_g) and math.isfinite(rev_g) and inv_g - rev_g > 0.25:
            flags.append({"period": curr.period, "flag": "inventory build-up outpacing sales",
                          "inventory_growth": inv_g, "revenue_growth": rev_g})
        if math.isfinite(ni_g) and math.isfinite(ocf_g) and ni_g > 0.1 and ocf_g < -0.1:
            flags.append({"period": curr.period, "flag": "earnings up while operating cash flow fell",
                          "net_income_growth": ni_g, "ocf_growth": ocf_g})
        for item in ("selling_general_admin", "research_development", "other_operating_expense"):
            g = pct_change(getattr(curr.income, item), getattr(prev.income, item))
            if math.isfinite(g) and abs(g) > growth_threshold and getattr(prev.income, item) > 0:
                flags.append({"period": curr.period, "flag": f"{item.replace('_', ' ')} changed by {g:+.0%}",
                              "growth": g})
        gm_prev = safe_divide(prev.income.gross_profit, prev.income.revenue)
        gm_curr = safe_divide(curr.income.gross_profit, curr.income.revenue)
        if math.isfinite(gm_prev) and math.isfinite(gm_curr) and abs(gm_curr - gm_prev) > 0.05:
            flags.append({"period": curr.period, "flag": f"gross margin moved {gm_curr - gm_prev:+.1%}",
                          "previous": gm_prev, "current": gm_curr})
    return flags


def transaction_anomalies(amounts: ArrayLike, timestamps: Optional[Sequence[Any]] = None, *, round_threshold: float = 0.2,
                          z_threshold: float = 3.5) -> dict[str, Any]:
    """Journal-entry style tests: outliers, round-number concentration, duplicates and weekend postings."""
    x = as_array(amounts, "amounts", min_length=10)
    outliers = zscore_anomalies(x, z_threshold)
    round_share = float(np.mean(np.isclose(np.mod(np.abs(x), 1000), 0)))
    counts = Counter(np.round(x, 2).tolist())
    duplicates = [{"amount": k, "count": v} for k, v in counts.items() if v > 1]
    weekend = 0
    if timestamps is not None:
        weekend = int(sum(1 for t in pd.to_datetime(list(timestamps)) if t.weekday() >= 5))
    flags = []
    if round_share > round_threshold:
        flags.append(f"{round_share:.0%} of amounts are round thousands")
    if duplicates:
        flags.append(f"{len(duplicates)} duplicated amounts")
    if weekend:
        flags.append(f"{weekend} entries posted on weekends")
    if outliers:
        flags.append(f"{len(outliers)} statistical outliers")
    return {"outliers": outliers, "round_number_share": round_share, "duplicates": duplicates[:20],
            "weekend_entries": weekend, "benford": benford_analysis(x) if np.sum(np.abs(x) >= 1) >= 50 else None,
            "flags": flags}


def price_anomalies(close: ArrayLike, volume: Optional[ArrayLike] = None, window: int = 20,
                    threshold: float = 4.0) -> list[dict[str, Any]]:
    """Unusual price moves, optionally confirmed by abnormal volume."""
    c = as_array(close, "close", min_length=window + 2)
    r = simple_returns(c)
    s = pd.Series(r)
    z = ((s - s.rolling(window).mean().shift(1)) / s.rolling(window).std().shift(1)).to_numpy()
    rel_vol = relative_volume(volume, window)[1:] if volume is not None else None
    out = []
    for i in np.where(np.abs(np.nan_to_num(z)) > threshold)[0]:
        row = {"index": int(i + 1), "return": float(r[i]), "zscore": float(z[i])}
        if rel_vol is not None and math.isfinite(rel_vol[i]):
            row["relative_volume"] = float(rel_vol[i])
            row["volume_confirmed"] = bool(rel_vol[i] > 2)
        out.append(row)
    return out


# =============================================================================
# SECTION 65. COMPANY COMPARISON
# =============================================================================


@dataclass
class CompanyProfile(ResultBase):
    """Normalised fundamentals used for side-by-side comparisons."""

    ticker: str
    name: str
    sector: str
    metrics: dict[str, float]

    @classmethod
    def from_financials(cls, company: CompanyFinancials) -> "CompanyProfile":
        latest = company.latest
        prev = company.previous
        ratios = {r.name: r.value for r in compute_ratios(latest, prev)}
        inc = latest.income
        metrics = {
            "revenue": inc.revenue,
            "net_income": inc.net_income,
            "ebitda": inc.ebitda,
            "free_cash_flow": latest.cash_flow.free_cash_flow,
            "revenue_growth": pct_change(inc.revenue, prev.income.revenue) if prev else float("nan"),
            "eps_growth": pct_change(inc.eps_diluted, prev.income.eps_diluted) if prev else float("nan"),
            **{k: v for k, v in ratios.items() if isinstance(v, (int, float))},
        }
        return cls(company.ticker, company.name or company.ticker, company.sector, metrics)


COMPARISON_DIMENSIONS: dict[str, list[tuple[str, bool]]] = {
    # dimension -> [(metric, higher_is_better)]
    "growth": [("revenue_growth", True), ("eps_growth", True)],
    "profitability": [("gross_margin", True), ("operating_margin", True), ("net_margin", True), ("roe", True),
                      ("roic", True)],
    "financial_health": [("current_ratio", True), ("debt_to_equity", False), ("interest_coverage", True),
                         ("net_debt_to_ebitda", False)],
    "efficiency": [("asset_turnover", True), ("cash_conversion_cycle", False), ("inventory_turnover", True)],
    "cash_generation": [("fcf_margin", True), ("ocf_to_net_income", True)],
    "valuation": [("pe_ratio", False), ("ev_to_ebitda", False), ("pb_ratio", False), ("fcf_yield", True)],
}


def compare_companies(profiles: Sequence[CompanyProfile], *, dimensions: Optional[Sequence[str]] = None,
                      weights: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Rank companies on each dimension using percentile scores and build a composite."""
    require(len(profiles) >= 2, "at least two companies are required for a comparison")
    dims = list(dimensions) if dimensions else list(COMPARISON_DIMENSIONS)
    for d in dims:
        require(d in COMPARISON_DIMENSIONS, f"unknown dimension '{d}'", allowed=sorted(COMPARISON_DIMENSIONS))
    w = {d: 1.0 for d in dims}
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    tickers = [p.ticker for p in profiles]
    dim_scores: dict[str, dict[str, float]] = {t: {} for t in tickers}
    metric_table: dict[str, dict[str, float]] = {t: {} for t in tickers}
    for dim in dims:
        per_metric: list[np.ndarray] = []
        for metric, hib in COMPARISON_DIMENSIONS[dim]:
            vals = np.array([p.metrics.get(metric, float("nan")) for p in profiles], dtype=float)
            for t, v in zip(tickers, vals):
                metric_table[t][metric] = float(v)
            mask = np.isfinite(vals)
            if mask.sum() < 2:
                continue
            if metric in {"pe_ratio", "ev_to_ebitda", "pb_ratio"}:
                mask &= vals > 0
                if mask.sum() < 2:
                    continue
            ranks = np.full(len(vals), np.nan)
            pct = rank_percentile(vals[mask])
            ranks[mask] = pct if hib else 1 - pct
            per_metric.append(ranks)
        if per_metric:
            stacked = np.vstack(per_metric)
            avg = np.nanmean(np.where(np.isfinite(stacked), stacked, np.nan), axis=0)
            for t, s in zip(tickers, avg):
                dim_scores[t][dim] = float(s * 100) if math.isfinite(s) else float("nan")
    composite = {}
    for t in tickers:
        valid = {d: s for d, s in dim_scores[t].items() if math.isfinite(s)}
        total_w = sum(w[d] for d in valid)
        composite[t] = sum(s * w[d] for d, s in valid.items()) / total_w if total_w else float("nan")
    ranking = sorted(tickers, key=lambda t: -composite[t] if math.isfinite(composite[t]) else float("inf"))
    leaders = {d: max(tickers, key=lambda t: dim_scores[t].get(d, -1) if math.isfinite(dim_scores[t].get(d, float("nan"))) else -1)
               for d in dims}
    return {"ranking": ranking, "composite_scores": composite, "dimension_scores": dim_scores,
            "dimension_leaders": leaders, "metrics": metric_table}


def comparison_narrative(result: Mapping[str, Any]) -> list[str]:
    """Plain-English takeaways from :func:`compare_companies`."""
    lines = []
    ranking = result["ranking"]
    scores = result["composite_scores"]
    lines.append(f"{ranking[0]} ranks first overall with a composite score of {scores[ranking[0]]:.0f}/100, "
                 f"ahead of {', '.join(ranking[1:3])}.")
    for dim, leader in result["dimension_leaders"].items():
        score = result["dimension_scores"][leader].get(dim)
        if score is not None and math.isfinite(score):
            lines.append(f"{leader} leads on {dim.replace('_', ' ')} ({score:.0f}/100).")
    weakest = ranking[-1]
    weak_dims = sorted(((d, s) for d, s in result["dimension_scores"][weakest].items() if math.isfinite(s)),
                       key=lambda kv: kv[1])[:2]
    if weak_dims:
        lines.append(f"{weakest} trails the group, mainly on " + " and ".join(d.replace("_", " ") for d, _ in weak_dims) + ".")
    return lines


def peer_benchmark_table(target: CompanyProfile, peers: Sequence[CompanyProfile],
                         metrics: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
    """Target metric vs peer median, quartiles and percentile rank."""
    names = list(metrics) if metrics else sorted({m for dim in COMPARISON_DIMENSIONS.values() for m, _ in dim})
    hib_map = {m: h for dim in COMPARISON_DIMENSIONS.values() for m, h in dim}
    rows = []
    for m in names:
        vals = np.array([p.metrics.get(m, float("nan")) for p in peers], dtype=float)
        vals = vals[np.isfinite(vals)]
        tv = target.metrics.get(m, float("nan"))
        if len(vals) == 0 or not math.isfinite(tv):
            continue
        rows.append({"metric": m, "target": tv, "peer_median": float(np.median(vals)),
                     "peer_q1": float(np.quantile(vals, 0.25)), "peer_q3": float(np.quantile(vals, 0.75)),
                     "percentile": peer_percentile(tv, vals, hib_map.get(m, True))})
    return rows


def similarity_matrix(profiles: Sequence[CompanyProfile], metrics: Sequence[str]) -> dict[str, Any]:
    """Cosine similarity of standardised metric vectors (find closest comparables)."""
    mat = np.array([[p.metrics.get(m, np.nan) for m in metrics] for p in profiles], dtype=float)
    col_mean = np.nanmean(mat, axis=0)
    col_std = np.nanstd(mat, axis=0)
    col_std[col_std == 0] = 1.0
    z = np.nan_to_num((mat - col_mean) / col_std)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    unit = np.divide(z, norms, out=np.zeros_like(z), where=norms > 0)
    sim = unit @ unit.T
    tickers = [p.ticker for p in profiles]
    closest = {}
    for i, t in enumerate(tickers):
        order = [j for j in np.argsort(sim[i])[::-1] if j != i]
        closest[t] = [tickers[j] for j in order[:3]]
    return {"tickers": tickers, "matrix": sim.tolist(), "closest": closest}


# =============================================================================
# SECTION 66. NATURAL LANGUAGE FINANCIAL QUERIES
# =============================================================================


class QueryIntent(str, enum.Enum):
    PRICE = "price"
    PERFORMANCE = "performance"
    VOLATILITY = "volatility"
    RISK = "risk"
    TECHNICAL = "technical"
    COMPARE = "compare"
    CORRELATION = "correlation"
    OPTIMIZE = "optimize"
    VALUATION = "valuation"
    FORECAST = "forecast"
    DEFINITION = "definition"
    CALCULATION = "calculation"
    BACKTEST = "backtest"
    UNKNOWN = "unknown"


@dataclass
class ParsedQuery(ResultBase):
    text: str
    intent: QueryIntent
    symbols: list[str]
    period_days: Optional[int]
    metric: Optional[str]
    parameters: dict[str, Any]
    confidence: float


_INTENT_KEYWORDS: list[tuple[QueryIntent, tuple[str, ...]]] = [
    (QueryIntent.OPTIMIZE, ("optimize", "optimise", "optimal portfolio", "efficient frontier", "max sharpe",
                            "maximum sharpe", "minimum variance", "risk parity", "allocate")),
    (QueryIntent.BACKTEST, ("backtest", "back-test", "strategy", "crossover strategy", "momentum strategy")),
    (QueryIntent.FORECAST, ("forecast", "predict", "projection", "next month", "next week", "arima", "garch")),
    (QueryIntent.CORRELATION, ("correlation", "correlated", "covariance")),
    (QueryIntent.COMPARE, ("compare", " vs ", " versus ", "better than", "outperform")),
    (QueryIntent.RISK, ("var", "value at risk", "expected shortfall", "cvar", "drawdown", "risk", "stress")),
    (QueryIntent.VOLATILITY, ("volatility", "volatile", "vol ", "standard deviation")),
    (QueryIntent.TECHNICAL, ("rsi", "macd", "bollinger", "moving average", "sma", "ema", "atr", "stochastic",
                             "support", "resistance", "trend", "technical")),
    (QueryIntent.VALUATION, ("valuation", "dcf", "intrinsic value", "fair value", "undervalued", "overvalued",
                             "discounted cash flow", "dividend discount")),
    (QueryIntent.CALCULATION, ("calculate", "compute", "npv", "irr", "present value", "future value", "loan",
                               "payment", "cagr", "black-scholes", "option price")),
    (QueryIntent.PERFORMANCE, ("return", "performance", "perform", "gain", "how did", "sharpe", "sortino",
                               "ytd", "year to date")),
    (QueryIntent.DEFINITION, ("what is", "what are", "define", "explain", "meaning of", "how does")),
    (QueryIntent.PRICE, ("price", "quote", "trading at", "how much is", "worth", "cost of")),
]

_PERIOD_PATTERNS: list[tuple[str, int]] = [
    (r"\b(\d+)\s*(?:trading\s+)?days?\b", 1), (r"\b(\d+)\s*weeks?\b", 5), (r"\b(\d+)\s*months?\b", 21),
    (r"\b(\d+)\s*(?:years?|yrs?)\b", 252),
]

_NAMED_PERIODS: dict[str, int] = {"today": 1, "this week": 5, "past week": 5, "last week": 5, "this month": 21,
                                  "past month": 21, "last month": 21, "quarter": 63, "last quarter": 63,
                                  "ytd": 252, "year to date": 252, "this year": 252, "past year": 252,
                                  "last year": 252, "annual": 252, "decade": 2520}

_COMPANY_ALIASES: dict[str, str] = {
    "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "amazon": "AMZN", "google": "GOOGL",
    "alphabet": "GOOGL", "jpmorgan": "JPM", "jp morgan": "JPM", "exxon": "XOM", "exxonmobil": "XOM",
    "johnson & johnson": "JNJ", "johnson and johnson": "JNJ", "procter": "PG", "s&p 500": "SPY", "s&p": "SPY",
    "nasdaq": "QQQ", "treasuries": "TLT", "long bonds": "TLT", "gold": "GLD", "oil": "USO",
    "bitcoin": "BTC-USD", "btc": "BTC-USD", "ethereum": "ETH-USD", "eth": "ETH-USD", "euro": "EURUSD",
    "yen": "USDJPY", "pound": "GBPUSD", "sterling": "GBPUSD",
}

_NON_TICKERS: frozenset[str] = frozenset({"I", "A", "VS", "AND", "OR", "THE", "VAR", "CVAR", "ES", "RSI", "MACD",
                                          "ATR", "SMA", "EMA", "DCF", "NPV", "IRR", "YTD", "USD", "EPS", "PE",
                                          "ROE", "ROA", "GDP", "CAGR", "ETF", "WHAT", "HOW", "IS", "OF", "FOR",
                                          "MY", "ME", "TO", "IN", "ON", "AT", "IT", "BY", "BE", "DO", "IF", "AN"})


def extract_symbols(text: str, known: Optional[Iterable[str]] = None) -> list[str]:
    """Find ticker symbols and company names mentioned in a query."""
    found: list[str] = []
    lowered = text.lower()
    for alias in sorted(_COMPANY_ALIASES, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", lowered):
            sym = _COMPANY_ALIASES[alias]
            if sym not in found:
                found.append(sym)
    known_set = {k.upper() for k in (known or SYNTHETIC_UNIVERSE)}
    for tok in re.findall(r"\$?\b[A-Z]{1,5}(?:-USD)?\b", text):
        sym = tok.lstrip("$").upper()
        if sym in _NON_TICKERS:
            continue
        if tok.startswith("$") or sym in known_set:
            if sym not in found:
                found.append(sym)
    return found


def extract_period(text: str) -> Optional[int]:
    """Translate phrases like '6 months' or 'year to date' into trading days."""
    lowered = text.lower()
    for pattern, mult in _PERIOD_PATTERNS:
        m = re.search(pattern, lowered)
        if m:
            return int(m.group(1)) * mult
    for phrase in sorted(_NAMED_PERIODS, key=len, reverse=True):
        if phrase in lowered:
            return _NAMED_PERIODS[phrase]
    return None


def _extract_numbers(text: str) -> list[float]:
    vals = []
    for m in re.finditer(r"-?\$?\d[\d,]*(?:\.\d+)?\s?(%|k|m|bn|b|million|billion)?", text, re.I):
        parsed = parse_number(m.group(0).replace("$", ""))
        if parsed:
            vals.append(parsed[0])
    return vals


def parse_financial_query(text: str) -> ParsedQuery:
    """Rule-based intent and entity extraction for natural language questions."""
    require(bool(text and text.strip()), "query is empty")
    require(len(text) <= 1000, "query is too long (max 1000 characters)")
    lowered = f" {text.lower()} "
    scores: Counter = Counter()
    for intent, keywords in _INTENT_KEYWORDS:
        for kw in keywords:
            if kw in lowered:
                scores[intent] += 2 if " " in kw.strip() else 1
    symbols = extract_symbols(text)
    if len(symbols) >= 2 and not scores:
        scores[QueryIntent.COMPARE] += 1
    if scores:
        intent, top = scores.most_common(1)[0]
        confidence = min(0.95, 0.5 + 0.15 * top - 0.1 * (len(scores) - 1))
    else:
        intent, confidence = (QueryIntent.PRICE, 0.4) if symbols else (QueryIntent.UNKNOWN, 0.1)
    if intent is QueryIntent.DEFINITION and symbols:
        # "What is the price of AAPL?" asks for data about a symbol, not a definition.
        others = [i for i, _ in scores.most_common() if i is not QueryIntent.DEFINITION]
        intent = others[0] if others else QueryIntent.PRICE
    params: dict[str, Any] = {}
    m = re.search(r"(\d{2}(?:\.\d+)?)\s*%?\s*(?:confidence|var)", lowered)
    if m:
        params["confidence"] = float(m.group(1)) / 100
    indicator = next((k for k in ("rsi", "macd", "bollinger", "atr", "stochastic", "sma", "ema", "adx")
                      if k in lowered), None)
    if indicator:
        params["indicator"] = indicator
    method = next((k for k, v in {"max_sharpe": ("sharpe",), "min_variance": ("minimum variance", "min variance"),
                                  "risk_parity": ("risk parity",), "hrp": ("hierarchical",)}.items()
                   if any(x in lowered for x in v)), None)
    if method:
        params["method"] = method
    numbers = _extract_numbers(text)
    if numbers:
        params["numbers"] = numbers
    metric = next((k for k in ("sharpe", "sortino", "beta", "alpha", "drawdown", "return", "volatility",
                               "var", "correlation", "npv", "irr", "cagr") if k in lowered), None)
    if intent is QueryIntent.DEFINITION:
        term = re.sub(r"^(what is|what are|define|explain|meaning of|how does)\s+(an?\s+|the\s+)?", "",
                      text.strip().lower()).strip(" ?.")
        params["term"] = term
    return ParsedQuery(text=text.strip(), intent=intent, symbols=symbols, period_days=extract_period(text),
                       metric=metric, parameters=params, confidence=float(max(confidence, 0.1)))


FINANCIAL_GLOSSARY: dict[str, str] = {
    "sharpe ratio": "Excess return over the risk-free rate per unit of total volatility; higher means better "
                    "risk-adjusted performance.",
    "sortino ratio": "Like the Sharpe ratio but only penalises downside volatility below a target return.",
    "beta": "Sensitivity of an asset's returns to market returns; 1.0 moves with the market, above 1 amplifies it.",
    "alpha": "Return earned beyond what the asset's market exposure (beta) explains.",
    "value at risk": "The loss that is not expected to be exceeded over a horizon at a given confidence level.",
    "var": "Value at Risk: the loss threshold that should only be exceeded with a small probability, e.g. 5%.",
    "expected shortfall": "The average loss in the worst cases beyond the VaR threshold (also called CVaR).",
    "maximum drawdown": "The largest peak-to-trough decline in value before a new high is reached.",
    "volatility": "The annualised standard deviation of returns, the most common measure of risk.",
    "dcf": "Discounted cash flow valuation: the present value of expected future free cash flows.",
    "wacc": "Weighted average cost of capital: the blended required return of debt and equity holders.",
    "ebitda": "Earnings before interest, taxes, depreciation and amortisation, a proxy for operating cash profit.",
    "rsi": "Relative Strength Index: a 0-100 momentum oscillator; above 70 is overbought, below 30 oversold.",
    "macd": "Moving Average Convergence Divergence: the gap between a 12- and 26-period EMA and its signal line.",
    "bollinger bands": "A moving average with bands two standard deviations above and below it.",
    "efficient frontier": "The set of portfolios with the highest expected return for each level of risk.",
    "risk parity": "An allocation in which every asset contributes the same amount of portfolio risk.",
    "p/e ratio": "Share price divided by earnings per share; how much investors pay for one unit of earnings.",
    "roe": "Return on equity: net income divided by shareholders' equity.",
    "duration": "The sensitivity of a bond's price to changes in interest rates, measured in years.",
    "free cash flow": "Operating cash flow minus capital expenditure: cash available to capital providers.",
    "dupont analysis": "A decomposition of ROE into margin, asset turnover and financial leverage.",
    "cagr": "Compound annual growth rate: the constant yearly rate that links a start and end value.",
    "black-scholes": "A closed-form model for European option prices based on lognormal stock prices.",
    "garch": "A model in which today's variance depends on yesterday's shock and variance (volatility clustering).",
    "arima": "AutoRegressive Integrated Moving Average: a linear model for forecasting time series.",
    "monte carlo simulation": "Estimating outcomes by simulating many random scenarios of the underlying variables.",
    "black-litterman": "A portfolio model that blends market-implied returns with an investor's own views.",
    "information ratio": "Active return relative to a benchmark divided by tracking error.",
    "tracking error": "The volatility of the difference between portfolio and benchmark returns.",
}


def define_term(term: str) -> Optional[str]:
    """Look up a glossary definition with fuzzy matching."""
    key = term.strip().lower().rstrip("?. ")
    if key in FINANCIAL_GLOSSARY:
        return FINANCIAL_GLOSSARY[key]
    import difflib

    match = difflib.get_close_matches(key, list(FINANCIAL_GLOSSARY), n=1, cutoff=0.6)
    if match:
        return FINANCIAL_GLOSSARY[match[0]]
    for k, v in FINANCIAL_GLOSSARY.items():
        if k in key or key in k:
            return v
    return None


@dataclass
class QueryAnswer(ResultBase):
    query: ParsedQuery
    answer: str
    data: dict[str, Any]
    follow_ups: list[str]


class FinancialQueryEngine:
    """Answers natural language questions using the analytics engines.

    Answers are produced deterministically from computed results so every
    number in the response is traceable to a calculation.
    """

    def __init__(self, provider: Optional[MarketDataProvider] = None, risk_free: float = DEFAULT_RISK_FREE_RATE) -> None:
        self.provider = provider or get_market_data_provider()
        self.risk_free = risk_free

    def _closes(self, symbol: str, days: Optional[int]) -> np.ndarray:
        hist = self.provider.get_history(symbol)
        closes = hist["close"].to_numpy(float)
        if days:
            closes = closes[-(days + 1):]
        require(len(closes) >= 3, f"not enough data for {symbol}")
        return closes

    def answer(self, text: str) -> QueryAnswer:
        q = parse_financial_query(text)
        handler = getattr(self, f"_handle_{q.intent.value}", self._handle_unknown)
        try:
            answer, data, follow = handler(q)
        except (NotFoundError, InsufficientDataError, ValidationError) as exc:
            answer, data, follow = f"I could not complete that analysis: {exc.message}", {"error": exc.to_dict()}, []
        return QueryAnswer(query=q, answer=answer, data=data, follow_ups=follow)

    def _need_symbol(self, q: ParsedQuery, n: int = 1) -> list[str]:
        if len(q.symbols) < n:
            raise ValidationError(f"please mention at least {n} ticker symbol(s) or company name(s)")
        return q.symbols

    def _handle_price(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        quote = self.provider.get_quote(sym)
        return (f"{sym} last closed at {quote['price']:,.2f}, {quote['change_pct']:+.2%} on the day.",
                quote, [f"How volatile has {sym} been over the last 3 months?", f"What is the RSI of {sym}?"])

    def _handle_performance(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        days = q.period_days or 252
        c = self._closes(sym, days)
        r = simple_returns(c)
        total = float(c[-1] / c[0] - 1)
        sr = sharpe_ratio(r, self.risk_free) if len(r) > 2 else float("nan")
        mdd = max_drawdown(r)["max_drawdown"]
        data = {"symbol": sym, "period_days": days, "total_return": total, "sharpe_ratio": sr, "max_drawdown": mdd,
                "annualized_volatility": annualized_volatility(r) if len(r) > 2 else float("nan")}
        return (f"Over the last {days} trading days {sym} returned {total:+.2%} with a Sharpe ratio of {sr:.2f} "
                f"and a maximum drawdown of {mdd:.2%}.", data,
                [f"Compare {sym} with SPY", f"What is the 95% VaR of {sym}?"])

    def _handle_volatility(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        c = self._closes(sym, q.period_days or 252)
        r = log_returns(c)
        vol = float(r.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        regime = volatility_regime(r, min(21, len(r) - 1), len(r))
        return (f"{sym}'s annualised volatility is {vol:.1%}; recent volatility is {regime['regime']} "
                f"({regime['ratio']:.2f}x the longer-run level).", {"symbol": sym, "volatility": vol, **regime},
                [f"Fit a GARCH model to {sym}", f"What is the maximum drawdown of {sym}?"])

    def _handle_risk(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        conf = float(q.parameters.get("confidence", 0.95))
        c = self._closes(sym, q.period_days or 504)
        r = simple_returns(c)
        h = historical_var(r, conf)
        p = parametric_var(r, conf)
        dd = max_drawdown(r)
        data = {"symbol": sym, "confidence": conf, "historical_var": h.var, "parametric_var": p.var,
                "expected_shortfall": h.expected_shortfall, "max_drawdown": dd["max_drawdown"]}
        return (f"At {conf:.0%} confidence the 1-day historical VaR of {sym} is {h.var:.2%} "
                f"(parametric {p.var:.2%}) with expected shortfall of {h.expected_shortfall:.2%}. "
                f"Its maximum drawdown in the window was {dd['max_drawdown']:.2%}.", data,
                [f"Stress test a portfolio holding {sym}", f"Backtest the VaR model for {sym}"])

    def _handle_technical(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        hist = self.provider.get_history(sym)
        snap = analyze_equity(sym, hist)
        ind = q.parameters.get("indicator", "rsi")
        c = hist["close"].to_numpy(float)
        detail: dict[str, Any] = {"trend": snap.trend, "rsi_14": snap.rsi_14, "signals": snap.signals}
        if ind == "macd":
            m = macd(c)
            detail.update({"macd": float(m["macd"][-1]), "signal": float(m["signal"][-1])})
        elif ind == "bollinger":
            b = bollinger_bands(c)
            detail.update({"upper": float(b["upper"][-1]), "lower": float(b["lower"][-1]), "percent_b": float(b["percent_b"][-1])})
        elif ind == "atr":
            detail["atr"] = float(atr(hist["high"], hist["low"], hist["close"])[-1])
        text = f"{sym} is in a {snap.trend} with RSI at {snap.rsi_14:.1f}."
        if snap.signals:
            text += " Signals: " + "; ".join(snap.signals[:3]) + "."
        return text, detail, [f"Find support and resistance for {sym}", f"Backtest a moving average strategy on {sym}"]

    def _handle_compare(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        syms = self._need_symbol(q, 2)[:5]
        days = q.period_days or 252
        rows = []
        for s in syms:
            c = self._closes(s, days)
            r = simple_returns(c)
            rows.append({"symbol": s, "return": float(c[-1] / c[0] - 1), "volatility": annualized_volatility(r),
                         "sharpe_ratio": sharpe_ratio(r, self.risk_free),
                         "max_drawdown": max_drawdown(r)["max_drawdown"]})
        best = max(rows, key=lambda r: r["sharpe_ratio"])
        text = "; ".join(f"{r['symbol']} {r['return']:+.1%} (Sharpe {r['sharpe_ratio']:.2f})" for r in rows)
        return (f"Over {days} trading days: {text}. {best['symbol']} had the best risk-adjusted return.",
                {"comparison": rows}, [f"What is the correlation between {syms[0]} and {syms[1]}?"])

    def _handle_correlation(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        syms = self._need_symbol(q, 2)[:8]
        closes = self.provider.get_closes(syms).iloc[-((q.period_days or 252) + 1):]
        corr = closes.pct_change().dropna().corr()
        pair = float(corr.iloc[0, 1])
        strength = "strong" if abs(pair) > 0.7 else "moderate" if abs(pair) > 0.4 else "weak"
        return (f"The correlation of daily returns between {syms[0]} and {syms[1]} is {pair:.2f} ({strength}).",
                {"matrix": {k: {kk: float(vv) for kk, vv in row.items()} for k, row in corr.to_dict().items()}},
                [f"Optimize a portfolio of {', '.join(syms)}"])

    def _handle_optimize(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        syms = self._need_symbol(q, 2)[:15]
        closes = self.provider.get_closes(syms)
        mu, cov = estimate_inputs(closes.pct_change().dropna(), cov_method="ledoit_wolf")
        method = q.parameters.get("method", "max_sharpe")
        method_map = {"max_sharpe": "maximum_sharpe", "min_variance": "minimum_variance", "risk_parity": "risk_parity",
                      "hrp": "hrp"}
        res = construct_portfolio(method_map.get(method, "maximum_sharpe"), mu, cov, names=list(closes.columns),
                                  risk_free=self.risk_free)
        alloc = ", ".join(f"{k} {v:.0%}" for k, v in sorted(res.weights.items(), key=lambda kv: -kv[1]) if v > 0.005)
        return (f"The {res.method.replace('_', ' ')} portfolio allocates {alloc}, with an expected return of "
                f"{res.expected_return:.1%} and volatility of {res.volatility:.1%} (Sharpe {res.sharpe_ratio:.2f}).",
                res.to_dict(), ["Show the efficient frontier for these assets"])

    def _handle_valuation(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        nums = q.parameters.get("numbers", [])
        if len(nums) >= 3:
            dividend, rate, growth = nums[:3]
            if rate > 1:
                rate /= 100
            if growth > 1:
                growth /= 100
            value = gordon_growth_value(dividend, rate, growth)
            return (f"With a dividend of {dividend:.2f}, required return {rate:.1%} and growth {growth:.1%}, the "
                    f"Gordon growth value is {value:,.2f}.", {"value": value}, [])
        return ("Valuation needs company financial statements. Upload statements in the Financial Analysis module "
                "to run DCF, DDM and comparable company valuations.", {}, ["Explain DCF valuation"])

    def _handle_forecast(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        c = self._closes(sym, 504)
        r = log_returns(c)
        horizon = min(q.period_days or 21, 63)
        g = fit_garch(r, forecast_horizon=horizon)
        drift = float(r.mean())
        expected = float(c[-1] * math.exp(drift * horizon))
        vol_h = g.forecast_volatility[-1] / math.sqrt(TRADING_DAYS_PER_YEAR) * math.sqrt(horizon)
        lo, hi = expected * math.exp(-1.96 * vol_h), expected * math.exp(1.96 * vol_h)
        return (f"A drift-plus-GARCH model projects {sym} near {expected:,.2f} in {horizon} trading days with a 95% "
                f"range of {lo:,.2f} to {hi:,.2f}. Forecasts are statistical estimates, not investment advice.",
                {"expected_price": expected, "low_95": lo, "high_95": hi, "garch_persistence": g.persistence},
                [f"How volatile is {sym}?"])

    def _handle_definition(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        term = q.parameters.get("term", q.text)
        definition = define_term(term)
        if definition is None:
            return (f"I do not have a definition for '{term}' yet.", {"term": term},
                    ["What is the Sharpe ratio?", "What is Value at Risk?"])
        return definition, {"term": term}, []

    def _handle_calculation(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        lowered = q.text.lower()
        nums = q.parameters.get("numbers", [])
        if "cagr" in lowered and len(nums) >= 3:
            value = cagr(nums[0], nums[1], nums[2])
            return f"The CAGR from {nums[0]:,.2f} to {nums[1]:,.2f} over {nums[2]:g} years is {value:.2%}.", {"cagr": value}, []
        if ("loan" in lowered or "payment" in lowered or "mortgage" in lowered) and len(nums) >= 3:
            principal, rate, years = nums[0], nums[1], nums[2]
            rate = rate / 100 if rate > 1 else rate
            pmt = annuity_payment(principal, rate / 12, int(round(years * 12)))
            return (f"A {principal:,.0f} loan at {rate:.2%} over {years:g} years costs {pmt:,.2f} per month.",
                    {"monthly_payment": pmt}, [])
        if ("future value" in lowered or "grow" in lowered) and len(nums) >= 3:
            pv, rate, years = nums[0], nums[1], nums[2]
            rate = rate / 100 if rate > 1 else rate
            fv = future_value(pv, rate, years)
            return f"{pv:,.2f} growing at {rate:.2%} for {years:g} years becomes {fv:,.2f}.", {"future_value": fv}, []
        if ("present value" in lowered or "discount" in lowered) and len(nums) >= 3:
            fv, rate, years = nums[0], nums[1], nums[2]
            rate = rate / 100 if rate > 1 else rate
            pv = present_value(fv, rate, years)
            return f"The present value of {fv:,.2f} in {years:g} years at {rate:.2%} is {pv:,.2f}.", {"present_value": pv}, []
        return ("Tell me the numbers to use, for example: 'calculate the monthly payment on a 300000 loan at 6% "
                "for 30 years'.", {}, [])

    def _handle_backtest(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        sym = self._need_symbol(q)[0]
        prices = self.provider.get_history(sym)[["close"]].rename(columns={"close": sym})
        name = "ts_momentum" if "momentum" in q.text.lower() else "mean_reversion" if "reversion" in q.text.lower() else "ma_crossover"
        res = run_strategy_backtest(name, prices)["result"]
        bh = (prices[sym].iloc[-1] / prices[sym].iloc[0]) - 1
        return (f"The {name.replace('_', ' ')} strategy on {sym} returned {res.metrics['total_return']:+.1%} "
                f"(Sharpe {res.metrics['sharpe_ratio']:.2f}, max drawdown {res.metrics['max_drawdown']:.1%}) "
                f"versus {bh:+.1%} for buy and hold.", {"metrics": res.metrics, "buy_and_hold_return": float(bh)},
                [f"Run a walk-forward test on {sym}"])

    def _handle_unknown(self, q: ParsedQuery) -> tuple[str, dict, list[str]]:
        return ("I can answer questions about prices, performance, volatility, risk (VaR), technical indicators, "
                "comparisons, correlations, portfolio optimisation, forecasts, valuation and financial terms.",
                {}, ["What is the Sharpe ratio?", "Compare AAPL and MSFT over 6 months", "What is the 99% VaR of SPY?"])


# =============================================================================
# SECTION 67. AUTOMATED RESEARCH REPORTS
# =============================================================================


@dataclass
class ReportSection(ResultBase):
    title: str
    body: str
    data: dict[str, Any] = field(default_factory=dict)
    charts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ResearchReport(ResultBase):
    title: str
    subject: str
    generated_at: str
    rating: Optional[str]
    summary: str
    sections: list[ReportSection]
    disclaimer: str = ("This report was generated automatically from quantitative models and the data provided. "
                       "It is for informational purposes only and is not investment advice.")

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "", f"*Generated {self.generated_at}*", ""]
        if self.rating:
            lines += [f"**Model rating:** {self.rating}", ""]
        lines += ["## Summary", "", self.summary, ""]
        for sec in self.sections:
            lines += [f"## {sec.title}", "", sec.body, ""]
            if sec.data:
                rows = [(k, v) for k, v in sec.data.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)]
                if rows:
                    lines += ["| Metric | Value |", "|---|---|"]
                    for k, v in rows:
                        shown = f"{v:,.4g}" if isinstance(v, float) else str(v)
                        lines.append(f"| {k.replace('_', ' ')} | {shown} |")
                    lines.append("")
        lines += ["---", "", f"_{self.disclaimer}_", ""]
        return "\n".join(lines)

    def to_html(self) -> str:
        import html as _html

        md = self.to_markdown()
        out = []
        in_table = False
        for line in md.splitlines():
            esc = _html.escape(line)
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if set("".join(cells)) <= set("-"):
                    continue
                if not in_table:
                    out.append("<table>")
                    in_table = True
                out.append("<tr>" + "".join(f"<td>{_html.escape(c)}</td>" for c in cells) + "</tr>")
                continue
            if in_table:
                out.append("</table>")
                in_table = False
            if line.startswith("# "):
                out.append(f"<h1>{_html.escape(line[2:])}</h1>")
            elif line.startswith("## "):
                out.append(f"<h2>{_html.escape(line[3:])}</h2>")
            elif line.strip() == "---":
                out.append("<hr/>")
            elif line.strip():
                esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
                esc = re.sub(r"(?<!\*)\*(?!\*)(.+?)\*", r"<em>\1</em>", esc)
                esc = re.sub(r"_(.+?)_", r"<em>\1</em>", esc)
                out.append(f"<p>{esc}</p>")
        if in_table:
            out.append("</table>")
        return "<article class=\"finvestiq-report\">" + "\n".join(out) + "</article>"


def _rating_from_score(score: float) -> str:
    if score >= 75:
        return "Strong"
    if score >= 60:
        return "Favourable"
    if score >= 40:
        return "Neutral"
    if score >= 25:
        return "Cautious"
    return "Weak"


def company_research_report(company: CompanyFinancials, *, wacc_rate: Optional[float] = None,
                            terminal_growth: float = 0.025, peers: Optional[Sequence[CompanyProfile]] = None,
                            narrative_text: Optional[str] = None) -> ResearchReport:
    """Fundamental research report built from a company's statements."""
    latest = company.latest
    prev = company.previous
    ratios = {r.name: r.value for r in compute_ratios(latest, prev)}
    sections: list[ReportSection] = []
    score = 50.0
    inc = latest.income
    growth = pct_change(inc.revenue, prev.income.revenue) if prev else float("nan")
    body = (f"Revenue was {format_money(inc.revenue)} with a gross margin of {format_pct(ratios.get('gross_margin'))}, "
            f"an operating margin of {format_pct(ratios.get('operating_margin'))} and a net margin of "
            f"{format_pct(ratios.get('net_margin'))}.")
    if math.isfinite(growth):
        body += f" Revenue changed {growth:+.1%} versus the prior period."
        score += clamp(growth * 100, -15, 15)
    sections.append(ReportSection("Business Performance", body, {
        "revenue": inc.revenue, "revenue_growth": growth, "gross_margin": ratios.get("gross_margin"),
        "operating_margin": ratios.get("operating_margin"), "net_margin": ratios.get("net_margin")}))
    dupont = dupont_five_step(inc, latest.balance, prev.balance if prev else None)
    diagnosis = " ".join(roe_driver_diagnosis(dupont))
    sections.append(ReportSection("Returns and DuPont Analysis",
                                  f"Return on equity is {format_pct(dupont.roe)}. {diagnosis}", dupont.to_dict()))
    score += clamp((dupont.roe - 0.10) * 100, -10, 15) if math.isfinite(dupont.roe) else 0
    health = (f"The current ratio is {ratios.get('current_ratio', float('nan')):.2f}, debt to equity is "
              f"{ratios.get('debt_to_equity', float('nan')):.2f} and interest coverage is "
              f"{ratios.get('interest_coverage', float('nan')):.1f}x.")
    nd = ratios.get("net_debt_to_ebitda", float("nan"))
    if math.isfinite(nd):
        health += f" Net debt is {nd:.1f}x EBITDA."
        score += 5 if nd < 2 else -10 if nd > 4 else 0
    sections.append(ReportSection("Financial Health", health, {k: ratios.get(k) for k in (
        "current_ratio", "quick_ratio", "debt_to_equity", "interest_coverage", "net_debt_to_ebitda")}))
    cfa = analyze_cash_flows(latest, prev)
    sections.append(ReportSection("Cash Flow", f"Free cash flow was {format_money(cfa.free_cash_flow)} with cash "
                                  f"conversion of {cfa.cash_conversion:.2f}x. Pattern: {cfa.pattern}. "
                                  + " ".join(cfa.observations), {"fcff": cfa.fcff, "fcfe": cfa.fcfe,
                                                                 "free_cash_flow": cfa.free_cash_flow}))
    eq = earnings_quality(latest, prev)
    score += (eq.score - 50) * 0.3
    sections.append(ReportSection("Earnings Quality",
                                  f"Earnings quality grade {eq.grade} ({eq.score:.0f}/100). "
                                  + (" Red flags: " + " ".join(eq.red_flags) if eq.red_flags else " No major red flags."),
                                  {"score": eq.score, "grade": eq.grade, "sloan_accrual_ratio": eq.sloan_accrual_ratio}))
    if wacc_rate is not None and len(company.periods) >= 2:
        try:
            dcf = dcf_from_company(company, wacc_rate=wacc_rate, terminal_growth=terminal_growth)
            text = (f"A {len(dcf.projections)}-year DCF at a {wacc_rate:.1%} WACC and {terminal_growth:.1%} terminal "
                    f"growth gives an enterprise value of {format_money(dcf.enterprise_value)} and "
                    f"{dcf.value_per_share:,.2f} per share. The terminal value represents "
                    f"{dcf.terminal_value_share:.0%} of enterprise value.")
            data = {"enterprise_value": dcf.enterprise_value, "equity_value": dcf.equity_value,
                    "value_per_share": dcf.value_per_share}
            if latest.share_price:
                upside = dcf.value_per_share / latest.share_price - 1
                text += f" Against the share price of {latest.share_price:,.2f} that implies {upside:+.1%}."
                data["upside"] = upside
                score += clamp(upside * 50, -15, 15)
            sections.append(ReportSection("Valuation", text, data))
        except (ValidationError, ConvergenceError) as exc:
            sections.append(ReportSection("Valuation", f"DCF valuation was not possible: {exc.message}"))
    if peers:
        target = CompanyProfile.from_financials(company)
        comp = compare_companies([target, *peers])
        sections.append(ReportSection("Peer Comparison", " ".join(comparison_narrative(comp)),
                                      {"rank": comp["ranking"].index(target.ticker) + 1,
                                       "composite_score": comp["composite_scores"][target.ticker]}))
    if narrative_text:
        summ = summarize_earnings_report(narrative_text, company=company.name or company.ticker)
        sections.append(ReportSection("Management Commentary", " ".join(summ.key_points[:3]) +
                                      f" Overall tone: {summ.sentiment.label}.", {"tone": summ.sentiment.tone}))
    score = clamp(score, 0, 100)
    rating = _rating_from_score(score)
    summary = (f"{company.name or company.ticker} receives a model rating of {rating} ({score:.0f}/100) based on "
               f"growth, profitability, balance sheet strength, cash generation and earnings quality.")
    return ResearchReport(title=f"{company.name or company.ticker} ({company.ticker}) Fundamental Research",
                          subject=company.ticker, generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                          rating=rating, summary=summary, sections=sections)


def market_research_report(symbol: str, provider: Optional[MarketDataProvider] = None,
                           benchmark: str = "SPY") -> ResearchReport:
    """Quantitative market report: price action, technicals, risk and forecast."""
    prov = provider or get_market_data_provider()
    hist = prov.get_history(symbol)
    bench = prov.get_history(benchmark)["close"].to_numpy(float)
    snap = analyze_equity(symbol, hist, market_close=bench, dates=list(hist.index))
    c = hist["close"].to_numpy(float)
    r = simple_returns(c)
    n = min(len(r), len(bench) - 1)
    perf = performance_report(r[-n:], benchmark_returns=simple_returns(bench)[-n:])
    var = historical_var(r, 0.99)
    sr = support_resistance_levels(hist["high"], hist["low"], hist["close"])
    sections = [
        ReportSection("Price Action", f"{symbol.upper()} closed at {snap.last_price:,.2f}, {snap.change_1m:+.1%} over one "
                      f"month and {snap.change_3m:+.1%} over three months. It trades {snap.distance_from_high:.1%} from its "
                      f"52-week high.", {"last_price": snap.last_price, "change_1m": snap.change_1m,
                                         "change_3m": snap.change_3m, "high_52w": snap.high_52w, "low_52w": snap.low_52w}),
        ReportSection("Technical Picture", f"The trend is {snap.trend} and RSI(14) is {snap.rsi_14:.1f}. "
                      + ("; ".join(snap.signals) + "." if snap.signals else ""),
                      {"nearest_support": sr["support"][0]["level"] if sr["support"] else None,
                       "nearest_resistance": sr["resistance"][0]["level"] if sr["resistance"] else None}),
        ReportSection("Risk and Performance", f"Annualised volatility is {perf.annual_volatility:.1%}, the Sharpe ratio is "
                      f"{perf.sharpe_ratio:.2f} and the maximum drawdown is {perf.max_drawdown:.1%}. Beta to {benchmark} "
                      f"is {perf.beta:.2f}. One-day 99% VaR is {var.var:.2%}.",
                      {"annual_return": perf.annual_return, "volatility": perf.annual_volatility,
                       "sharpe_ratio": perf.sharpe_ratio, "beta": perf.beta, "var_99": var.var}),
    ]
    trend_score = detect_trend(c).score
    score = clamp(50 + trend_score * 0.3 + perf.sharpe_ratio * 8, 0, 100)
    return ResearchReport(title=f"{symbol.upper()} Market Intelligence Report", subject=symbol.upper(),
                          generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                          rating=_rating_from_score(score),
                          summary=f"{symbol.upper()} is in a {snap.trend} with {snap.regime} conditions; "
                                  f"risk-adjusted performance versus {benchmark} gives a model score of {score:.0f}/100.",
                          sections=sections)


def portfolio_research_report(portfolio: Portfolio, provider: Optional[MarketDataProvider] = None) -> ResearchReport:
    """Portfolio review combining risk report, optimisation suggestion and diversification."""
    prov = provider or get_market_data_provider()
    closes = prov.get_closes(portfolio.symbols)
    rets = closes.pct_change().dropna()
    risk = build_risk_report(portfolio, rets)
    mu, cov = estimate_inputs(rets, cov_method="ledoit_wolf")
    current = portfolio.weight_vector(list(closes.columns))
    cur_stats = portfolio_statistics(current, mu, cov)
    opt = maximum_sharpe_portfolio(mu, cov, names=list(closes.columns),
                                   constraints=OptimizationConstraints(max_weight=0.4))
    sections = [
        ReportSection("Risk Profile", " ".join(risk.commentary), risk_dashboard_payload(risk)["headline"]),
        ReportSection("Diversification", f"The portfolio has {len(portfolio.holdings)} holdings, an effective number of "
                      f"{risk.concentration['effective_holdings']:.1f} positions and a diversification ratio of "
                      f"{cur_stats['diversification_ratio']:.2f}.", {"hhi": risk.concentration["hhi"]}),
        ReportSection("Optimisation Opportunity", f"Historical estimates suggest a maximum-Sharpe allocation (40% cap) "
                      f"with Sharpe {opt.sharpe_ratio:.2f} versus {cur_stats['sharpe_ratio']:.2f} today. Estimates of "
                      f"expected returns are noisy; treat this as a starting point for review.",
                      {"current_sharpe": cur_stats["sharpe_ratio"], "optimized_sharpe": opt.sharpe_ratio}),
    ]
    return ResearchReport(title=f"Portfolio Review: {portfolio.name}", subject=portfolio.name,
                          generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                          rating=risk.risk_rating.title() + " risk", summary=risk.commentary[0], sections=sections)


# =============================================================================
# SECTION 68. ANALYTICAL EXPLANATIONS
# =============================================================================


def explain_ratio(name: str, value: float, benchmark: Optional[float] = None) -> str:
    """One-paragraph explanation of a ratio value."""
    meta = _RATIO_META.get(name)
    formula = meta[1] if meta else name
    hib = meta[2] if meta else None
    if not math.isfinite(value):
        return f"{name.replace('_', ' ').title()} could not be calculated because an input is zero or missing."
    pct_style = name.endswith(("margin", "yield")) or name in {"roe", "roa", "roic", "payout_ratio"}
    shown = f"{value:.1%}" if pct_style else f"{value:,.2f}"
    text = f"{name.replace('_', ' ').title()} is {shown}, calculated as {formula}."
    if benchmark is not None and hib is not None:
        better = value >= benchmark if hib else value <= benchmark
        ref = f"{benchmark:.1%}" if pct_style else f"{benchmark:,.2f}"
        text += f" This is {'better' if better else 'worse'} than the reference level of {ref}."
    return text


def explain_var(result: VaRResult) -> str:
    """Plain-language explanation of a VaR result."""
    amount = f" ({result.var_amount:,.0f})" if result.var_amount else ""
    es_amount = f" ({result.es_amount:,.0f})" if result.es_amount else ""
    return (f"Using the {result.method.replace('_', ' ')} method, there is a {1 - result.confidence:.0%} chance of "
            f"losing more than {result.var:.2%}{amount} over {result.horizon_days} day(s). When such a loss does occur, "
            f"the average loss is expected to be {result.expected_shortfall:.2%}{es_amount}.")


def explain_optimization(result: OptimizationResult) -> str:
    """Narrative for an optimisation result."""
    top = sorted(result.weights.items(), key=lambda kv: -abs(kv[1]))[:3]
    holdings = ", ".join(f"{k} ({v:.0%})" for k, v in top)
    risk_top = max(result.risk_contributions.items(), key=lambda kv: kv[1]) if result.risk_contributions else None
    text = (f"The {result.method.replace('_', ' ')} portfolio's largest positions are {holdings}. It targets an "
            f"expected return of {result.expected_return:.1%} with {result.volatility:.1%} volatility, a Sharpe ratio "
            f"of {result.sharpe_ratio:.2f}.")
    if risk_top:
        text += f" {risk_top[0]} contributes the largest share of risk ({risk_top[1]:.0%})."
    if not result.success:
        text += f" Note: the optimiser reported '{result.message}'."
    return text


def explain_dcf(result: DCFResult, share_price: Optional[float] = None) -> str:
    """Narrative for a DCF valuation."""
    text = (f"The forecast cash flows are worth {format_money(result.pv_forecast)} today and the terminal value adds "
            f"{format_money(result.pv_terminal_value)}, giving an enterprise value of {format_money(result.enterprise_value)} "
            f"and {result.value_per_share:,.2f} per share. {result.terminal_value_share:.0%} of the value comes from "
            f"beyond the forecast horizon")
    text += ", so the result is sensitive to the terminal assumptions." if result.terminal_value_share > 0.75 else "."
    if share_price:
        gap = result.value_per_share / share_price - 1
        text += f" Relative to the market price of {share_price:,.2f} this suggests {gap:+.1%}."
    return text


def explain_performance(report: PerformanceReport) -> str:
    """Narrative for a performance report."""
    text = (f"The strategy earned {report.annual_return:.1%} a year with {report.annual_volatility:.1%} volatility, "
            f"a Sharpe ratio of {report.sharpe_ratio:.2f} and a Sortino ratio of {report.sortino_ratio:.2f}. The worst "
            f"peak-to-trough loss was {report.max_drawdown:.1%}.")
    if report.beta is not None and report.jensens_alpha is not None:
        text += (f" Against its benchmark, beta is {report.beta:.2f} and Jensen's alpha is {report.jensens_alpha:.2%} "
                 f"a year with an information ratio of {report.information_ratio:.2f}.")
    if report.skewness < -0.5:
        text += " Returns are negatively skewed, so large losses are more common than large gains."
    if report.excess_kurtosis > 3:
        text += " Fat tails mean normal-distribution risk estimates understate extreme moves."
    return text


def explain_test(result: TestResult) -> str:
    """Explain a hypothesis test outcome for a non-statistician."""
    return (f"The {result.test} returned a statistic of {result.statistic:.3f} with a p-value of {result.p_value:.4f}. "
            f"Because the p-value is {'below' if result.reject_null else 'above'} {result.alpha:.0%}, we "
            f"{'reject' if result.reject_null else 'cannot reject'} the null hypothesis that {result.null_hypothesis}: "
            f"{result.conclusion}.")


def explain_garch(result: GarchResult) -> str:
    """Narrative for a fitted GARCH model."""
    return (f"The {result.model.upper()} model finds a volatility persistence of {result.persistence:.3f}; shocks to "
            f"volatility decay with a half-life of about {result.half_life:.0f} periods. Long-run volatility is "
            f"{result.long_run_volatility:.1%} and the next-period forecast is {result.forecast_volatility[0]:.1%}"
            + (" with a negative-return leverage effect." if result.gamma > 0.01 and result.model != "egarch" else "."))


def explain(obj: Any, **kwargs: Any) -> str:
    """Dispatch to the right explanation for a result object."""
    if isinstance(obj, VaRResult):
        return explain_var(obj)
    if isinstance(obj, OptimizationResult):
        return explain_optimization(obj)
    if isinstance(obj, DCFResult):
        return explain_dcf(obj, kwargs.get("share_price"))
    if isinstance(obj, PerformanceReport):
        return explain_performance(obj)
    if isinstance(obj, TestResult):
        return explain_test(obj)
    if isinstance(obj, GarchResult):
        return explain_garch(obj)
    if isinstance(obj, RatioValue):
        return explain_ratio(obj.name, obj.value, obj.benchmark)
    raise ValidationError(f"no explanation available for {type(obj).__name__}")


# =============================================================================
# SECTION 69. ACCESS CONTROL
# =============================================================================


class Role(str, enum.Enum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    PORTFOLIO_MANAGER = "portfolio_manager"
    RISK_MANAGER = "risk_manager"
    ORG_ADMIN = "org_admin"
    SUPER_ADMIN = "super_admin"


class Permission(str, enum.Enum):
    VIEW_MARKET_DATA = "market:view"
    RUN_ANALYTICS = "analytics:run"
    RUN_SIMULATIONS = "simulations:run"
    VIEW_PORTFOLIOS = "portfolios:view"
    EDIT_PORTFOLIOS = "portfolios:edit"
    DELETE_PORTFOLIOS = "portfolios:delete"
    OPTIMIZE_PORTFOLIOS = "portfolios:optimize"
    VIEW_RISK = "risk:view"
    MANAGE_RISK_LIMITS = "risk:limits"
    SAVE_ANALYSES = "analyses:save"
    VIEW_REPORTS = "reports:view"
    GENERATE_REPORTS = "reports:generate"
    USE_AI_ASSISTANT = "ai:use"
    MANAGE_USERS = "users:manage"
    MANAGE_ORGANIZATION = "org:manage"
    VIEW_AUDIT_LOG = "audit:view"
    MANAGE_PLATFORM = "platform:manage"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {}
_viewer = frozenset({Permission.VIEW_MARKET_DATA, Permission.VIEW_PORTFOLIOS, Permission.VIEW_REPORTS,
                     Permission.VIEW_RISK})
_analyst = _viewer | {Permission.RUN_ANALYTICS, Permission.RUN_SIMULATIONS, Permission.SAVE_ANALYSES,
                      Permission.GENERATE_REPORTS, Permission.USE_AI_ASSISTANT}
_pm = _analyst | {Permission.EDIT_PORTFOLIOS, Permission.DELETE_PORTFOLIOS, Permission.OPTIMIZE_PORTFOLIOS}
_risk = _analyst | {Permission.MANAGE_RISK_LIMITS, Permission.OPTIMIZE_PORTFOLIOS}
_org_admin = _pm | _risk | {Permission.MANAGE_USERS, Permission.MANAGE_ORGANIZATION, Permission.VIEW_AUDIT_LOG}
ROLE_PERMISSIONS.update({
    Role.VIEWER: _viewer,
    Role.ANALYST: frozenset(_analyst),
    Role.PORTFOLIO_MANAGER: frozenset(_pm),
    Role.RISK_MANAGER: frozenset(_risk),
    Role.ORG_ADMIN: frozenset(_org_admin),
    Role.SUPER_ADMIN: frozenset(Permission),
})

ROLE_HIERARCHY: dict[Role, int] = {Role.VIEWER: 10, Role.ANALYST: 20, Role.PORTFOLIO_MANAGER: 30,
                                   Role.RISK_MANAGER: 30, Role.ORG_ADMIN: 40, Role.SUPER_ADMIN: 50}


@dataclass
class Principal(ResultBase):
    """The authenticated actor making a request."""

    user_id: str
    organization_id: Optional[str]
    roles: list[Role]
    extra_permissions: list[Permission] = field(default_factory=list)
    denied_permissions: list[Permission] = field(default_factory=list)
    is_active: bool = True

    @property
    def permissions(self) -> frozenset[Permission]:
        perms: set[Permission] = set()
        for role in self.roles:
            perms |= ROLE_PERMISSIONS[Role(role)]
        perms |= set(self.extra_permissions)
        perms -= set(self.denied_permissions)
        return frozenset(perms)

    @property
    def highest_role(self) -> Role:
        return max((Role(r) for r in self.roles), key=lambda r: ROLE_HIERARCHY[r], default=Role.VIEWER)

    def has(self, permission: Union[Permission, str]) -> bool:
        return self.is_active and Permission(permission) in self.permissions


def authorize(principal: Principal, permission: Union[Permission, str], *,
              resource_org_id: Optional[str] = None, resource_owner_id: Optional[str] = None) -> None:
    """Raise :class:`PermissionDenied` unless the principal may perform the action.

    Organisation isolation is enforced: only super admins may act on
    resources that belong to another organisation.  Owners may always view
    their own resources.
    """
    if not principal.is_active:
        raise PermissionDenied("account is disabled")
    perm = Permission(permission)
    is_super = Role.SUPER_ADMIN in [Role(r) for r in principal.roles]
    if resource_org_id is not None and resource_org_id != principal.organization_id and not is_super:
        raise PermissionDenied("resource belongs to another organization")
    if resource_owner_id is not None and resource_owner_id == principal.user_id and perm.value.endswith(":view"):
        return
    if not principal.has(perm):
        raise PermissionDenied(f"missing permission '{perm.value}'",
                               details={"required": perm.value, "roles": [Role(r).value for r in principal.roles]})


def can_assign_role(actor: Principal, role: Union[Role, str]) -> bool:
    """Actors may only grant roles strictly below their own level (super admins grant anything)."""
    target = Role(role)
    if Role.SUPER_ADMIN in [Role(r) for r in actor.roles]:
        return True
    if not actor.has(Permission.MANAGE_USERS):
        return False
    return ROLE_HIERARCHY[target] < ROLE_HIERARCHY[actor.highest_role]


def requires(permission: Union[Permission, str]) -> Callable:
    """Decorator for service functions whose first argument is a Principal."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(principal: Principal, *args: Any, **kwargs: Any) -> Any:
            authorize(principal, permission)
            return func(principal, *args, **kwargs)
        wrapper.required_permission = Permission(permission)  # type: ignore[attr-defined]
        return wrapper
    return decorator


def permission_matrix() -> dict[str, list[str]]:
    """Role -> sorted permission values (for the admin dashboard)."""
    return {role.value: sorted(p.value for p in perms) for role, perms in ROLE_PERMISSIONS.items()}


_PASSWORD_RULES: list[tuple[str, str]] = [
    (r".{12,}", "at least 12 characters"),
    (r"[A-Z]", "an uppercase letter"),
    (r"[a-z]", "a lowercase letter"),
    (r"\d", "a digit"),
    (r"[^A-Za-z0-9]", "a symbol"),
]


def password_policy_violations(password: str, *, user_inputs: Sequence[str] = ()) -> list[str]:
    """List the password policy rules that a password breaks (empty when valid)."""
    problems = [f"must contain {msg}" for pattern, msg in _PASSWORD_RULES if not re.search(pattern, password or "")]
    lowered = (password or "").lower()
    for value in user_inputs:
        token = (value or "").split("@")[0].lower()
        if len(token) >= 4 and token in lowered:
            problems.append("must not contain your name or email")
            break
    if re.search(r"(.)\1{3,}", password or ""):
        problems.append("must not repeat the same character four or more times")
    common = {"password", "123456", "qwerty", "letmein", "welcome", "finvestiq"}
    if any(c in lowered for c in common):
        problems.append("must not contain a common password")
    return problems


# =============================================================================
# SECTION 70. AUDIT AND NOTIFICATIONS
# =============================================================================


@dataclass
class AuditEvent(ResultBase):
    event_id: str
    timestamp: str
    actor_id: Optional[str]
    organization_id: Optional[str]
    action: str
    resource_type: str
    resource_id: Optional[str]
    outcome: str
    ip_address: Optional[str]
    details: dict[str, Any]
    previous_hash: str
    hash: str


class AuditTrail:
    """Append-only, hash-chained audit log.

    Each event's hash covers its content and the previous event's hash, so
    any modification or deletion breaks :meth:`verify`.  Sensitive keys in
    ``details`` are redacted before storage.
    """

    SENSITIVE_KEYS = frozenset({"password", "token", "secret", "authorization", "api_key", "refresh_token",
                                "access_token", "hashed_password"})

    def __init__(self, sink: Optional[Callable[[AuditEvent], None]] = None) -> None:
        self._events: list[AuditEvent] = []
        self._lock = threading.Lock()
        self._sink = sink

    @classmethod
    def redact(cls, details: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in details.items():
            if k.lower() in cls.SENSITIVE_KEYS:
                out[k] = "[REDACTED]"
            elif isinstance(v, Mapping):
                out[k] = cls.redact(v)
            else:
                out[k] = v
        return out

    @staticmethod
    def _digest(payload: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(to_jsonable(payload), sort_keys=True).encode()).hexdigest()

    def record(self, action: str, resource_type: str, *, actor_id: Optional[str] = None,
               organization_id: Optional[str] = None, resource_id: Optional[str] = None, outcome: str = "success",
               ip_address: Optional[str] = None, details: Optional[Mapping[str, Any]] = None,
               timestamp: Optional[str] = None) -> AuditEvent:
        require(bool(action) and bool(resource_type), "action and resource type are required")
        require(outcome in {"success", "failure", "denied"}, "outcome must be success, failure or denied")
        with self._lock:
            prev = self._events[-1].hash if self._events else "0" * 64
            body = {
                "event_id": str(uuid.uuid4()),
                "timestamp": timestamp or _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "actor_id": actor_id, "organization_id": organization_id, "action": action,
                "resource_type": resource_type, "resource_id": resource_id, "outcome": outcome,
                "ip_address": ip_address, "details": self.redact(details or {}), "previous_hash": prev,
            }
            event = AuditEvent(**body, hash=self._digest(body))
            self._events.append(event)
        if self._sink:
            try:
                self._sink(event)
            except Exception:  # noqa: BLE001 - sinks must never break the caller
                logger.exception("audit sink failed")
        return event

    def verify(self) -> dict[str, Any]:
        prev = "0" * 64
        for i, ev in enumerate(self._events):
            body = {k: v for k, v in ev.to_dict().items() if k != "hash"}
            if ev.previous_hash != prev or self._digest(body) != ev.hash:
                return {"valid": False, "broken_at": i, "event_id": ev.event_id}
            prev = ev.hash
        return {"valid": True, "events": len(self._events)}

    def query(self, *, actor_id: Optional[str] = None, organization_id: Optional[str] = None,
              action: Optional[str] = None, resource_type: Optional[str] = None, outcome: Optional[str] = None,
              since: Optional[str] = None, limit: int = 100) -> list[AuditEvent]:
        out = []
        for ev in reversed(self._events):
            if actor_id and ev.actor_id != actor_id:
                continue
            if organization_id and ev.organization_id != organization_id:
                continue
            if action and not ev.action.startswith(action):
                continue
            if resource_type and ev.resource_type != resource_type:
                continue
            if outcome and ev.outcome != outcome:
                continue
            if since and ev.timestamp < since:
                continue
            out.append(ev)
            if len(out) >= limit:
                break
        return out

    def summary(self) -> dict[str, Any]:
        actions = Counter(ev.action for ev in self._events)
        outcomes = Counter(ev.outcome for ev in self._events)
        return {"events": len(self._events), "by_action": dict(actions.most_common(20)),
                "by_outcome": dict(outcomes), "denied_last_100": sum(1 for ev in self._events[-100:] if ev.outcome == "denied")}

    def __len__(self) -> int:
        return len(self._events)


class NotificationChannel(str, enum.Enum):
    IN_APP = "in_app"
    EMAIL = "email"
    WEBHOOK = "webhook"


class NotificationPriority(str, enum.Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Notification(ResultBase):
    notification_id: str
    user_id: str
    title: str
    message: str
    category: str
    priority: NotificationPriority
    channels: list[NotificationChannel]
    created_at: str
    read: bool = False
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class NotificationPreferences(ResultBase):
    channels: dict[str, list[NotificationChannel]] = field(default_factory=dict)
    muted_categories: list[str] = field(default_factory=list)
    minimum_priority: NotificationPriority = NotificationPriority.LOW
    quiet_hours: Optional[tuple[int, int]] = None


_PRIORITY_ORDER = {NotificationPriority.LOW: 0, NotificationPriority.NORMAL: 1, NotificationPriority.HIGH: 2,
                   NotificationPriority.CRITICAL: 3}


class NotificationService:
    """In-process notification router with per-user preferences.

    Delivery to external channels goes through pluggable transports
    (callables) so the service is testable without an SMTP server.
    """

    def __init__(self) -> None:
        self._inbox: dict[str, list[Notification]] = defaultdict(list)
        self._prefs: dict[str, NotificationPreferences] = {}
        self._transports: dict[NotificationChannel, Callable[[Notification], None]] = {}
        self.delivery_log: list[dict[str, Any]] = []

    def register_transport(self, channel: NotificationChannel, transport: Callable[[Notification], None]) -> None:
        self._transports[NotificationChannel(channel)] = transport

    def set_preferences(self, user_id: str, prefs: NotificationPreferences) -> None:
        self._prefs[user_id] = prefs

    def preferences(self, user_id: str) -> NotificationPreferences:
        return self._prefs.get(user_id, NotificationPreferences())

    def notify(self, user_id: str, title: str, message: str, *, category: str = "general",
               priority: Union[NotificationPriority, str] = NotificationPriority.NORMAL,
               data: Optional[Mapping[str, Any]] = None, now: Optional[_dt.datetime] = None) -> Optional[Notification]:
        prio = NotificationPriority(priority)
        prefs = self.preferences(user_id)
        if category in prefs.muted_categories and prio is not NotificationPriority.CRITICAL:
            return None
        if _PRIORITY_ORDER[prio] < _PRIORITY_ORDER[NotificationPriority(prefs.minimum_priority)]:
            return None
        channels = list(prefs.channels.get(category, [NotificationChannel.IN_APP]))
        if NotificationChannel.IN_APP not in channels:
            channels.insert(0, NotificationChannel.IN_APP)
        ts = now or _dt.datetime.now(_dt.timezone.utc)
        if prefs.quiet_hours and prio is not NotificationPriority.CRITICAL:
            start, end = prefs.quiet_hours
            hour = ts.hour
            quiet = start <= hour < end if start < end else hour >= start or hour < end
            if quiet:
                channels = [NotificationChannel.IN_APP]
        note = Notification(str(uuid.uuid4()), user_id, title[:200], message[:4000], category, prio, channels,
                            ts.isoformat(), data=dict(data or {}))
        self._inbox[user_id].append(note)
        for ch in channels:
            if ch is NotificationChannel.IN_APP:
                continue
            transport = self._transports.get(ch)
            status = "skipped"
            if transport:
                try:
                    transport(note)
                    status = "delivered"
                except Exception as exc:  # noqa: BLE001
                    status = f"failed: {exc}"
            self.delivery_log.append({"notification_id": note.notification_id, "channel": ch.value, "status": status})
        return note

    def inbox(self, user_id: str, *, unread_only: bool = False, limit: int = 50) -> list[Notification]:
        items = [n for n in reversed(self._inbox.get(user_id, [])) if not (unread_only and n.read)]
        return items[:limit]

    def mark_read(self, user_id: str, notification_id: Optional[str] = None) -> int:
        count = 0
        for n in self._inbox.get(user_id, []):
            if (notification_id is None or n.notification_id == notification_id) and not n.read:
                n.read = True
                count += 1
        return count

    def unread_count(self, user_id: str) -> int:
        return sum(1 for n in self._inbox.get(user_id, []) if not n.read)

    def broadcast(self, user_ids: Iterable[str], title: str, message: str, **kwargs: Any) -> int:
        return sum(1 for uid in user_ids if self.notify(uid, title, message, **kwargs) is not None)


def risk_limit_notifications(report: RiskReport, user_ids: Sequence[str], service: NotificationService) -> int:
    """Notify portfolio stakeholders about every limit breach in a risk report."""
    sent = 0
    for breach in report.limit_breaches:
        kind = breach.get("type", "limit")
        msg = f"{report.portfolio}: {kind.replace('_', ' ')} at {breach.get('value')} breaches limit {breach.get('limit')}."
        sent += service.broadcast(user_ids, "Risk limit breach", msg, category="risk",
                                  priority=NotificationPriority.HIGH, data=breach)
    return sent


# =============================================================================
# SECTION 71. REPORT GENERATION
# =============================================================================


class ReportFormat(str, enum.Enum):
    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"
    CSV = "csv"


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (int, float)) for v in value):
        out[prefix] = ";".join(f"{v:.6g}" for v in value)
    elif isinstance(value, (list, tuple)):
        out[prefix] = json.dumps(to_jsonable(value))[:500]
    else:
        out[prefix] = value


def flatten_result(result: Any) -> dict[str, Any]:
    """Flatten a nested result into dotted keys for tabular export."""
    out: dict[str, Any] = {}
    _flatten("", to_jsonable(result), out)
    return out


def _csv_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    # Neutralise spreadsheet formula injection.
    if text and text[0] in "=+-@\t\r" and not re.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?", text):
        text = "'" + text
    if any(ch in text for ch in ',"\n'):
        text = '"' + text.replace('"', '""') + '"'
    return text


def rows_to_csv(rows: Sequence[Mapping[str, Any]], columns: Optional[Sequence[str]] = None) -> str:
    """Serialise a list of dicts to CSV (formula injection safe)."""
    if not rows:
        return ""
    cols = list(columns) if columns else list(dict.fromkeys(k for r in rows for k in r))
    lines = [",".join(_csv_escape(c) for c in cols)]
    for r in rows:
        lines.append(",".join(_csv_escape(to_jsonable(r.get(c))) for c in cols))
    return "\n".join(lines) + "\n"


def render_report(content: Any, fmt: Union[ReportFormat, str] = ReportFormat.JSON, *, title: str = "FinvestIQ Report") -> str:
    """Render any analysis result into JSON, Markdown, HTML or CSV text."""
    f = ReportFormat(fmt)
    if isinstance(content, ResearchReport):
        if f is ReportFormat.MARKDOWN:
            return content.to_markdown()
        if f is ReportFormat.HTML:
            return content.to_html()
    data = to_jsonable(content)
    if f is ReportFormat.JSON:
        return json.dumps({"title": title, "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                           "data": data}, indent=2, sort_keys=True)
    if f is ReportFormat.CSV:
        if isinstance(data, list) and data and all(isinstance(r, Mapping) for r in data):
            return rows_to_csv([flatten_result(r) for r in data])
        flat = flatten_result(data)
        return rows_to_csv([{"metric": k, "value": v} for k, v in flat.items()])
    flat = flatten_result(data)
    if f is ReportFormat.MARKDOWN:
        lines = [f"# {title}", "", "| Metric | Value |", "|---|---|"]
        for k, v in flat.items():
            shown = f"{v:,.6g}" if isinstance(v, float) else str(v)
            lines.append(f"| {k} | {shown.replace('|', '/')} |")
        return "\n".join(lines) + "\n"
    import html as _html

    rows = "".join(f"<tr><th>{_html.escape(str(k))}</th><td>{_html.escape(f'{v:,.6g}' if isinstance(v, float) else str(v))}</td></tr>"
                   for k, v in flat.items())
    return f"<section><h1>{_html.escape(title)}</h1><table>{rows}</table></section>"


@dataclass
class ReportTemplate(ResultBase):
    name: str
    sections: list[str]
    description: str = ""


REPORT_TEMPLATES: dict[str, ReportTemplate] = {
    "portfolio_risk": ReportTemplate("portfolio_risk", ["summary", "var", "drawdown", "stress", "concentration",
                                                        "exposures", "breaches"], "Daily portfolio risk pack."),
    "performance": ReportTemplate("performance", ["returns", "risk_adjusted", "benchmark", "attribution"],
                                  "Monthly performance review."),
    "company": ReportTemplate("company", ["performance", "dupont", "health", "cash_flow", "quality", "valuation"],
                              "Fundamental company analysis."),
}


def risk_report_document(report: RiskReport, fmt: Union[ReportFormat, str] = ReportFormat.MARKDOWN) -> str:
    """Render a :class:`RiskReport` as a formatted risk pack."""
    f = ReportFormat(fmt)
    if f in (ReportFormat.JSON, ReportFormat.CSV):
        return render_report(risk_dashboard_payload(report), f, title=f"Risk report: {report.portfolio}")
    sections = [
        ReportSection("Headline", " ".join(report.commentary), risk_dashboard_payload(report)["headline"]),
        ReportSection("Value at Risk", " ".join(explain_var(v) for v in report.var.values())),
        ReportSection("Drawdowns", f"Maximum drawdown {report.drawdown['max_drawdown']:.2%}, currently "
                                   f"{report.drawdown['current_drawdown']:.2%} below the peak, underwater "
                                   f"{report.drawdown['time_underwater_pct']:.0%} of the time."),
        ReportSection("Stress Tests", "; ".join(f"{s['scenario']}: {s['return']:.1%}" for s in report.stress_tests)),
        ReportSection("Limit Breaches", "None." if not report.limit_breaches else
                      "; ".join(f"{b.get('type')} {b.get('name', '')} {b.get('value')}" for b in report.limit_breaches)),
    ]
    doc = ResearchReport(title=f"Risk Report: {report.portfolio}", subject=report.portfolio,
                         generated_at=report.as_of, rating=f"{report.risk_rating} ({report.risk_score:.0f}/100)",
                         summary=report.commentary[0] if report.commentary else "", sections=sections)
    return doc.to_markdown() if f is ReportFormat.MARKDOWN else doc.to_html()


# =============================================================================
# SECTION 72. WORKFLOW ORCHESTRATION AND CACHING
# =============================================================================


class TTLCache:
    """Thread-safe LRU cache with per-entry time-to-live."""

    def __init__(self, max_size: int = 1024, ttl_seconds: float = 300.0) -> None:
        self.max_size = ensure_int(max_size, "max_size", minimum=1)
        self.ttl = float(ttl_seconds)
        self._data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            item = self._data.get(key)
            if item is None or time.monotonic() - item[0] > self.ttl:
                if item is not None:
                    del self._data[key]
                self.misses += 1
                return default
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def invalidate(self, prefix: Optional[str] = None) -> int:
        with self._lock:
            if prefix is None:
                n = len(self._data)
                self._data.clear()
                return n
            keys = [k for k in self._data if str(k).startswith(prefix)]
            for k in keys:
                del self._data[k]
            return len(keys)

    def __len__(self) -> int:
        return len(self._data)


def cache_key(*parts: Any) -> str:
    """Stable hash key for arbitrary (JSON-able) arguments."""
    return hashlib.sha256(json.dumps(to_jsonable(parts), sort_keys=True, default=str).encode()).hexdigest()


def cached(cache: TTLCache, namespace: str) -> Callable:
    """Memoise a function in a :class:`TTLCache` keyed by its arguments."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = f"{namespace}:{cache_key(args, kwargs)}"
            hit = cache.get(key, _MISSING)
            if hit is not _MISSING:
                return hit
            value = func(*args, **kwargs)
            cache.set(key, value)
            return value
        return wrapper
    return decorator


_MISSING = object()


class RateLimiter:
    """Token bucket rate limiter keyed by client identifier."""

    def __init__(self, rate_per_minute: int = 120, burst: Optional[int] = None) -> None:
        self.rate = rate_per_minute / 60.0
        self.capacity = float(burst or rate_per_minute)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, cost: float = 1.0, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, t))
            tokens = min(self.capacity, tokens + (t - last) * self.rate)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, t)
                return True
            self._buckets[key] = (tokens, t)
            return False

    def retry_after(self, key: str, cost: float = 1.0) -> float:
        tokens, _ = self._buckets.get(key, (self.capacity, time.monotonic()))
        return max(0.0, (cost - tokens) / self.rate)


@dataclass
class PipelineStep:
    name: str
    func: Callable[..., Any]
    depends_on: list[str] = field(default_factory=list)
    retries: int = 0
    optional: bool = False


@dataclass
class PipelineRun(ResultBase):
    pipeline: str
    status: str
    results: dict[str, Any]
    errors: dict[str, str]
    timings_ms: dict[str, float]
    order: list[str]


class AnalysisPipeline:
    """Small DAG executor for multi-step analytics workflows.

    Each step receives the shared context plus the outputs of its
    dependencies as keyword arguments.  Failures of optional steps are
    recorded without aborting the pipeline.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.steps: dict[str, PipelineStep] = {}

    def add(self, name: str, func: Callable[..., Any], *, depends_on: Sequence[str] = (), retries: int = 0,
            optional: bool = False) -> "AnalysisPipeline":
        require(name not in self.steps, f"duplicate step '{name}'")
        self.steps[name] = PipelineStep(name, func, list(depends_on), retries, optional)
        return self

    def order(self) -> list[str]:
        indeg = {n: 0 for n in self.steps}
        for s in self.steps.values():
            for d in s.depends_on:
                require(d in self.steps, f"step '{s.name}' depends on unknown step '{d}'")
                indeg[s.name] += 1
        ready = deque(sorted(n for n, k in indeg.items() if k == 0))
        out = []
        while ready:
            n = ready.popleft()
            out.append(n)
            for s in self.steps.values():
                if n in s.depends_on:
                    indeg[s.name] -= 1
                    if indeg[s.name] == 0:
                        ready.append(s.name)
        require(len(out) == len(self.steps), "pipeline contains a cycle")
        return out

    def run(self, **context: Any) -> PipelineRun:
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        timings: dict[str, float] = {}
        status = "success"
        order = self.order()
        for name in order:
            step = self.steps[name]
            if any(d in errors for d in step.depends_on):
                errors[name] = "skipped: dependency failed"
                continue
            kwargs = {**context, **{d: results[d] for d in step.depends_on}}
            attempt = 0
            start = time.perf_counter()
            while True:
                try:
                    results[name] = step.func(**kwargs)
                    break
                except Exception as exc:  # noqa: BLE001 - recorded in the run
                    attempt += 1
                    if attempt > step.retries:
                        errors[name] = f"{type(exc).__name__}: {exc}"
                        if not step.optional:
                            status = "failed"
                        elif status == "success":
                            status = "partial"
                        break
            timings[name] = (time.perf_counter() - start) * 1000
            if status == "failed":
                break
        return PipelineRun(self.name, status, results, errors, timings, order)


def due_diligence_pipeline() -> AnalysisPipeline:
    """Reference pipeline: statements -> ratios, quality, valuation -> report."""
    pipe = AnalysisPipeline("company_due_diligence")
    pipe.add("ratios", lambda company, **_: {r.name: r.value for r in compute_ratios(company.latest, company.previous)})
    pipe.add("quality", lambda company, **_: earnings_quality(company.latest, company.previous))
    pipe.add("valuation", lambda company, wacc_rate=0.09, **_: dcf_from_company(company, wacc_rate=wacc_rate),
             optional=True)
    pipe.add("report", lambda company, wacc_rate=0.09, ratios=None, quality=None, **_:
             company_research_report(company, wacc_rate=wacc_rate), depends_on=["ratios", "quality"])
    return pipe


class JobRegistry:
    """Tracks background analytics jobs (used by the Celery integration and API)."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, kind: str, owner_id: Optional[str], params: Mapping[str, Any]) -> str:
        job_id = str(uuid.uuid4())
        with self._lock:
            self._jobs[job_id] = {"job_id": job_id, "kind": kind, "owner_id": owner_id, "params": dict(params),
                                  "status": "queued", "progress": 0.0, "result": None, "error": None,
                                  "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat()}
        return job_id

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise NotFoundError(f"job '{job_id}' not found")
            self._jobs[job_id].update(fields)

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise NotFoundError(f"job '{job_id}' not found")
            return dict(self._jobs[job_id])

    def run_inline(self, job_id: str, func: Callable[[], Any]) -> dict[str, Any]:
        self.update(job_id, status="running", progress=0.1)
        try:
            self.update(job_id, status="completed", progress=1.0, result=to_jsonable(func()))
        except Exception as exc:  # noqa: BLE001
            self.update(job_id, status="failed", error=str(exc))
        return self.get(job_id)

    def list(self, owner_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs.values() if owner_id is None or j["owner_id"] == owner_id]


# =============================================================================
# SECTION 73. CREDIT RISK ANALYTICS
# =============================================================================


def merton_distance_to_default(equity_value: float, equity_vol: float, debt_face: float, risk_free: float,
                               horizon: float = 1.0, *, drift: Optional[float] = None) -> dict[str, float]:
    """Merton structural model: solve for asset value and volatility, then distance to default.

    Equity is a call on the firm's assets struck at the face value of debt:
    E = V N(d1) - D e^{-rT} N(d2) and sigma_E E = N(d1) sigma_V V.
    """
    ensure_positive(equity_value, "equity_value")
    ensure_positive(equity_vol, "equity_vol")
    ensure_positive(debt_face, "debt_face")

    def equations(x: np.ndarray) -> list[float]:
        v, sv = x
        if v <= 0 or sv <= 0:
            return [1e6, 1e6]
        d1 = (math.log(v / debt_face) + (risk_free + 0.5 * sv**2) * horizon) / (sv * math.sqrt(horizon))
        d2 = d1 - sv * math.sqrt(horizon)
        e = v * sstats.norm.cdf(d1) - debt_face * math.exp(-risk_free * horizon) * sstats.norm.cdf(d2)
        return [e - equity_value, sstats.norm.cdf(d1) * sv * v - equity_vol * equity_value]

    v0 = equity_value + debt_face * math.exp(-risk_free * horizon)
    sv0 = equity_vol * equity_value / v0
    sol, info, ier, msg = sopt.fsolve(equations, [v0, sv0], full_output=True)
    if ier != 1:
        raise ConvergenceError(f"Merton model did not converge: {msg}")
    v, sv = float(sol[0]), float(sol[1])
    mu = risk_free if drift is None else drift
    dd = (math.log(v / debt_face) + (mu - 0.5 * sv**2) * horizon) / (sv * math.sqrt(horizon))
    pd_ = float(sstats.norm.cdf(-dd))
    debt_value = v - equity_value
    spread = -math.log(debt_value / (debt_face * math.exp(-risk_free * horizon))) / horizon if debt_value > 0 else float("nan")
    return {"asset_value": v, "asset_volatility": sv, "distance_to_default": dd, "default_probability": pd_,
            "market_value_of_debt": debt_value, "credit_spread": spread, "leverage": debt_face / v}


def hazard_rate_from_spread(spread: float, recovery: float = 0.4) -> float:
    """Constant hazard rate lambda = s / (1 - R)."""
    ensure_in_range(recovery, 0.0, 0.999, "recovery")
    return spread / (1 - recovery)


def survival_probability(hazard_rate: float, t: float) -> float:
    return math.exp(-hazard_rate * t)


def cumulative_default_probability(hazard_rate: float, t: float) -> float:
    return 1 - survival_probability(hazard_rate, t)


def cds_par_spread(hazard_rate: float, recovery: float, risk_free: float, maturity: float,
                   payments_per_year: int = 4) -> dict[str, float]:
    """Par CDS spread with a flat hazard rate and flat risk-free curve."""
    dt = 1.0 / payments_per_year
    times = np.arange(dt, maturity + 1e-9, dt)
    df = np.exp(-risk_free * times)
    surv = np.exp(-hazard_rate * times)
    prev_surv = np.concatenate([[1.0], surv[:-1]])
    premium_leg = float(np.sum(df * dt * (surv + prev_surv) / 2))
    protection_leg = float((1 - recovery) * np.sum(df * (prev_surv - surv)))
    spread = protection_leg / premium_leg
    return {"par_spread": spread, "par_spread_bp": spread * 1e4, "risky_annuity": premium_leg,
            "protection_leg_pv": protection_leg}


def credit_scorecard(features: Mapping[str, float], weights: Optional[Mapping[str, float]] = None,
                     *, base_score: float = 600.0, pdo: float = 20.0, base_odds: float = 50.0) -> dict[str, Any]:
    """Logistic scorecard: points = offset + factor * ln(odds of being good).

    ``features`` are pre-scaled risk drivers (weight-of-evidence style values).
    """
    default_weights = {"interest_coverage": 0.35, "debt_to_ebitda": -0.45, "current_ratio": 0.25,
                       "profit_margin": 0.30, "years_in_business": 0.10, "payment_history": 0.55}
    w = dict(default_weights if weights is None else weights)
    log_odds = math.log(base_odds) + sum(w.get(k, 0.0) * float(v) for k, v in features.items())
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_odds)
    score = offset + factor * log_odds
    pd_ = 1 / (1 + math.exp(log_odds))
    grade = next(g for cut, g in ((750, "A"), (700, "B"), (650, "C"), (600, "D"), (550, "E"), (-1e9, "F")) if score >= cut)
    return {"score": score, "probability_of_default": pd_, "grade": grade,
            "contributions": {k: w.get(k, 0.0) * float(v) * factor for k, v in features.items()}}


def rating_migration_forecast(transition_matrix: Any, initial_distribution: ArrayLike, years: int,
                              ratings: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Project a rating distribution forward with a Markov transition matrix."""
    p = as_matrix(transition_matrix, "transition_matrix", square=True)
    require(np.allclose(p.sum(axis=1), 1.0, atol=1e-6), "transition matrix rows must sum to 1")
    x = as_array(initial_distribution, "initial_distribution")
    require(len(x) == p.shape[0], "distribution must match matrix size")
    labels = list(ratings) if ratings else [f"R{i}" for i in range(len(x))]
    path = [x.copy()]
    for _ in range(years):
        x = x @ p
        path.append(x.copy())
    multi = np.linalg.matrix_power(p, years)
    return {"distribution": dict(zip(labels, x.tolist())), "path": [v.tolist() for v in path],
            "cumulative_default_by_rating": dict(zip(labels, multi[:, -1].tolist()))}


def generator_matrix_from_transitions(annual_matrix: Any) -> np.ndarray:
    """Approximate continuous-time generator via the matrix logarithm (negatives clipped)."""
    p = as_matrix(annual_matrix, "annual_matrix", square=True)
    q = np.real(sla.logm(p))
    off = q - np.diag(np.diag(q))
    off = np.maximum(off, 0)
    np.fill_diagonal(off, -off.sum(axis=1))
    return off


def portfolio_expected_loss(exposures: ArrayLike, pds: ArrayLike, lgds: ArrayLike) -> dict[str, float]:
    """Expected loss of a loan book."""
    e, p, l = as_array(exposures, "exposures"), as_array(pds, "pds"), as_array(lgds, "lgds")
    ensure_same_length(e, p, l, names=["exposures", "pds", "lgds"])
    el = e * p * l
    return {"expected_loss": float(el.sum()), "expected_loss_rate": float(el.sum() / e.sum()),
            "total_exposure": float(e.sum())}


def vasicek_portfolio_loss(pd_: float, rho: float, confidence: float = 0.999, lgd: float = 0.45) -> dict[str, float]:
    """Asymptotic single risk factor (Basel IRB) loss quantile and capital."""
    ensure_probability(pd_, "pd")
    ensure_in_range(rho, 0.0, 0.999, "rho")
    wcdr = float(sstats.norm.cdf((sstats.norm.ppf(pd_) + math.sqrt(rho) * sstats.norm.ppf(confidence)) / math.sqrt(1 - rho)))
    return {"worst_case_default_rate": wcdr, "unexpected_loss_capital": lgd * (wcdr - pd_),
            "expected_loss": lgd * pd_}


def basel_corporate_correlation(pd_: float) -> float:
    """Basel II corporate asset correlation as a function of PD."""
    k = (1 - math.exp(-50 * pd_)) / (1 - math.exp(-50))
    return 0.12 * k + 0.24 * (1 - k)


def simulate_credit_portfolio_losses(exposures: ArrayLike, pds: ArrayLike, lgds: ArrayLike, rho: float = 0.2,
                                     simulations: int = 20_000, seed: Optional[int] = None) -> dict[str, Any]:
    """One-factor Gaussian copula Monte Carlo of portfolio credit losses."""
    e, p, l = as_array(exposures, "exposures"), as_array(pds, "pds"), as_array(lgds, "lgds")
    ensure_same_length(e, p, l, names=["exposures", "pds", "lgds"])
    rng = np.random.default_rng(seed)
    thresholds = sstats.norm.ppf(np.clip(p, 1e-12, 1 - 1e-12))
    losses = np.empty(simulations)
    batch = 2_000
    for start in range(0, simulations, batch):
        n = min(batch, simulations - start)
        m = rng.standard_normal((n, 1))
        eps = rng.standard_normal((n, len(e)))
        latent = math.sqrt(rho) * m + math.sqrt(1 - rho) * eps
        losses[start : start + n] = ((latent < thresholds) * (e * l)).sum(axis=1)
    el = float(losses.mean())
    q99, q999 = np.quantile(losses, [0.99, 0.999])
    return {"expected_loss": el, "var_99": float(q99), "var_999": float(q999),
            "economic_capital_999": float(q999 - el),
            "expected_shortfall_99": float(losses[losses >= q99].mean()),
            "loss_distribution": histogram(losses, 40)}


def credit_valuation_adjustment(expected_exposure: ArrayLike, times: ArrayLike, hazard_rate: float,
                                recovery: float = 0.4, risk_free: float = 0.03) -> float:
    """Unilateral CVA = (1 - R) * sum EE(t) * DF(t) * PD(t_{i-1}, t_i)."""
    ee = as_array(expected_exposure, "expected_exposure")
    t = as_array(times, "times")
    ensure_same_length(ee, t, names=["expected_exposure", "times"])
    prev = np.concatenate([[0.0], t[:-1]])
    marginal_pd = np.exp(-hazard_rate * prev) - np.exp(-hazard_rate * t)
    return float((1 - recovery) * np.sum(ee * np.exp(-risk_free * t) * marginal_pd))


def loan_pricing(principal: float, pd_: float, lgd: float, funding_cost: float, operating_cost_rate: float,
                 capital_ratio: float, target_roe: float, tax_rate: float = 0.25) -> dict[str, float]:
    """Risk-based loan pricing: required rate covering funding, EL, costs and return on capital."""
    el = pd_ * lgd
    capital = principal * capital_ratio
    required_profit = capital * target_roe / (1 - tax_rate)
    rate = funding_cost * (1 - capital_ratio) + el + operating_cost_rate + required_profit / principal
    return {"required_rate": rate, "expected_loss_rate": el, "capital": capital,
            "risk_adjusted_return": (rate - funding_cost * (1 - capital_ratio) - el - operating_cost_rate)
            * principal * (1 - tax_rate) / capital}


def z_spread(price: float, cash_flows: ArrayLike, times: ArrayLike, zero_rates: ArrayLike) -> float:
    """Constant spread over the zero curve that reprices a bond (continuous compounding)."""
    cf, t, z = as_array(cash_flows, "cash_flows"), as_array(times, "times"), as_array(zero_rates, "zero_rates")
    ensure_same_length(cf, t, z, names=["cash_flows", "times", "zero_rates"])
    func = lambda s: float(np.sum(cf * np.exp(-(z + s) * t))) - price  # noqa: E731
    return float(sopt.brentq(func, -0.5, 2.0))


# =============================================================================
# SECTION 74. INTEREST RATE DERIVATIVES
# =============================================================================


@dataclass
class DiscountCurve:
    """Zero curve with log-linear interpolation of discount factors."""

    times: list[float]
    zero_rates: list[float]  # continuously compounded

    def __post_init__(self) -> None:
        require(len(self.times) == len(self.zero_rates) and len(self.times) >= 1, "times and rates must align")
        require(all(t > 0 for t in self.times), "curve times must be positive")
        order = np.argsort(self.times)
        self.times = [float(self.times[i]) for i in order]
        self.zero_rates = [float(self.zero_rates[i]) for i in order]

    def discount(self, t: float) -> float:
        if t <= 0:
            return 1.0
        log_dfs = [-r * tt for r, tt in zip(self.zero_rates, self.times)]
        if t <= self.times[0]:
            return math.exp(-self.zero_rates[0] * t)
        if t >= self.times[-1]:
            return math.exp(-self.zero_rates[-1] * t)
        return math.exp(linear_interpolate(t, self.times, log_dfs))

    def zero(self, t: float) -> float:
        return -math.log(self.discount(t)) / t if t > 0 else self.zero_rates[0]

    def forward(self, t1: float, t2: float) -> float:
        """Simple (money-market) forward rate between t1 and t2."""
        require(t2 > t1 >= 0, "t2 must exceed t1")
        return (self.discount(t1) / self.discount(t2) - 1) / (t2 - t1)

    def shifted(self, bp: float) -> "DiscountCurve":
        return DiscountCurve(list(self.times), [r + bp / 1e4 for r in self.zero_rates])

    @classmethod
    def flat(cls, rate: float, max_t: float = 50.0) -> "DiscountCurve":
        return cls([0.25, 1.0, 5.0, 10.0, max_t], [rate] * 5)


def fra_rate(curve: DiscountCurve, start: float, end: float) -> float:
    """Fair forward rate agreement rate."""
    return curve.forward(start, end)


def fra_value(curve: DiscountCurve, notional: float, contract_rate: float, start: float, end: float,
              pay_fixed: bool = True) -> float:
    """Mark-to-market of a FRA (pay fixed receives floating)."""
    tau = end - start
    fwd = curve.forward(start, end)
    sign = 1 if pay_fixed else -1
    return sign * notional * (fwd - contract_rate) * tau * curve.discount(end)


def swap_schedule(maturity: float, frequency: int) -> np.ndarray:
    ensure_positive(maturity, "maturity")
    n = int(round(maturity * frequency))
    require(n >= 1, "swap must have at least one period")
    return np.arange(1, n + 1) / frequency


def par_swap_rate(curve: DiscountCurve, maturity: float, frequency: int = 2, start: float = 0.0) -> float:
    """Par fixed rate of a (forward starting) vanilla interest rate swap."""
    times = start + swap_schedule(maturity, frequency)
    annuity = sum(curve.discount(t) / frequency for t in times)
    return (curve.discount(start) - curve.discount(times[-1])) / annuity


def swap_value(curve: DiscountCurve, notional: float, fixed_rate: float, maturity: float, frequency: int = 2,
               pay_fixed: bool = True) -> dict[str, float]:
    """Value, PV01 and par rate of a payer (or receiver) swap starting today."""
    times = swap_schedule(maturity, frequency)
    annuity = sum(curve.discount(t) / frequency for t in times)
    fixed_leg = notional * fixed_rate * annuity
    float_leg = notional * (1 - curve.discount(times[-1]))
    value = (float_leg - fixed_leg) if pay_fixed else (fixed_leg - float_leg)
    up = curve.shifted(1.0)
    annuity_up = sum(up.discount(t) / frequency for t in times)
    value_up_float = notional * (1 - up.discount(times[-1]))
    value_up = (value_up_float - notional * fixed_rate * annuity_up) * (1 if pay_fixed else -1)
    return {"value": value, "fixed_leg_pv": fixed_leg, "floating_leg_pv": float_leg,
            "par_rate": (1 - curve.discount(times[-1])) / annuity, "pv01": value_up - value,
            "annuity": annuity * notional}


def bootstrap_swap_curve(swap_rates: Mapping[float, float], frequency: int = 1) -> DiscountCurve:
    """Bootstrap a discount curve from par swap rates on a regular grid."""
    maturities = sorted(swap_rates)
    dfs: dict[float, float] = {}
    step = 1.0 / frequency
    for i, m in enumerate(maturities):
        require(abs(m - step * (i + 1)) < 1e-9, "swap maturities must form a regular grid from one period")
        s = swap_rates[m]
        annuity_prev = sum(dfs[t] * step for t in maturities[:i])
        dfs[m] = (1 - s * annuity_prev) / (1 + s * step)
    return DiscountCurve(list(dfs), [-math.log(d) / t for t, d in dfs.items()])


def black_caplet(curve: DiscountCurve, notional: float, strike: float, start: float, end: float, vol: float,
                 is_cap: bool = True) -> float:
    """Black-76 caplet (or floorlet) price."""
    tau = end - start
    f = curve.forward(start, end)
    df = curve.discount(end)
    if start <= 0:
        intrinsic = max(f - strike, 0) if is_cap else max(strike - f, 0)
        return notional * tau * df * intrinsic
    sd = vol * math.sqrt(start)
    d1 = (math.log(f / strike) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    if is_cap:
        return notional * tau * df * (f * sstats.norm.cdf(d1) - strike * sstats.norm.cdf(d2))
    return notional * tau * df * (strike * sstats.norm.cdf(-d2) - f * sstats.norm.cdf(-d1))


def cap_floor_price(curve: DiscountCurve, notional: float, strike: float, maturity: float, vol: float,
                    frequency: int = 4, is_cap: bool = True) -> dict[str, Any]:
    """Cap or floor as a strip of caplets (first fixing excluded)."""
    times = swap_schedule(maturity, frequency)
    starts = np.concatenate([[0.0], times[:-1]])
    lets = [black_caplet(curve, notional, strike, s, e, vol, is_cap) for s, e in zip(starts[1:], times[1:])]
    return {"price": float(sum(lets)), "caplets": lets, "type": "cap" if is_cap else "floor"}


def black_swaption(curve: DiscountCurve, notional: float, strike: float, expiry: float, tenor: float, vol: float,
                   frequency: int = 2, payer: bool = True) -> dict[str, float]:
    """European swaption price under Black-76 on the forward swap rate."""
    ensure_positive(expiry, "expiry")
    times = expiry + swap_schedule(tenor, frequency)
    annuity = sum(curve.discount(t) / frequency for t in times)
    fwd = (curve.discount(expiry) - curve.discount(times[-1])) / annuity
    sd = vol * math.sqrt(expiry)
    d1 = (math.log(fwd / strike) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    if payer:
        price = notional * annuity * (fwd * sstats.norm.cdf(d1) - strike * sstats.norm.cdf(d2))
    else:
        price = notional * annuity * (strike * sstats.norm.cdf(-d2) - fwd * sstats.norm.cdf(-d1))
    return {"price": float(price), "forward_swap_rate": fwd, "annuity": annuity * notional}


def futures_fair_value(spot: float, rate: float, dividend_yield: float, years: float) -> float:
    """Equity index futures fair value under continuous carry."""
    return spot * math.exp((rate - dividend_yield) * years)


def convexity_adjustment(futures_rate: float, sigma: float, t1: float, t2: float) -> float:
    """Ho-Lee style convexity adjustment: forward = futures - 0.5 sigma^2 t1 t2."""
    return futures_rate - 0.5 * sigma**2 * t1 * t2


def swap_curve_risk(curve: DiscountCurve, notional: float, fixed_rate: float, maturity: float,
                    buckets: Sequence[float] = (1, 2, 5, 10, 30), frequency: int = 2) -> dict[float, float]:
    """Bucketed DV01 of a payer swap by bumping each curve node by 1bp."""
    base = swap_value(curve, notional, fixed_rate, maturity, frequency)["value"]
    out: dict[float, float] = {}
    for b in buckets:
        times = list(curve.times)
        rates = list(curve.zero_rates)
        if b not in times:
            rates.append(curve.zero(b))
            times.append(float(b))
        bumped = DiscountCurve(times, [r + (1e-4 if t == b else 0.0) for t, r in zip(times, rates)])
        out[float(b)] = swap_value(bumped, notional, fixed_rate, maturity, frequency)["value"] - base
    return out


# =============================================================================
# SECTION 75. FIXED INCOME PORTFOLIO MANAGEMENT
# =============================================================================


@dataclass
class BondPosition(ResultBase):
    identifier: str
    face: float
    coupon_rate: float
    years_to_maturity: float
    ytm: float
    frequency: int = 2
    rating: str = "BBB"
    sector: str = "corporate"

    @property
    def price(self) -> float:
        return bond_price(100.0, self.coupon_rate, self.ytm, self.years_to_maturity, self.frequency)

    @property
    def market_value(self) -> float:
        return self.face * self.price / 100.0

    @property
    def modified_duration(self) -> float:
        return modified_duration(100.0, self.coupon_rate, self.ytm, self.years_to_maturity, self.frequency)

    @property
    def convexity(self) -> float:
        return bond_convexity(100.0, self.coupon_rate, self.ytm, self.years_to_maturity, self.frequency)


def bond_portfolio_analytics(positions: Sequence[BondPosition]) -> dict[str, Any]:
    """Market value weighted duration, convexity, yield and rating mix."""
    require(len(positions) >= 1, "portfolio has no bonds")
    mv = np.array([p.market_value for p in positions])
    w = mv / mv.sum()
    dur = np.array([p.modified_duration for p in positions])
    conv = np.array([p.convexity for p in positions])
    ytm = np.array([p.ytm for p in positions])
    mats = np.array([p.years_to_maturity for p in positions])
    ratings: dict[str, float] = defaultdict(float)
    sectors: dict[str, float] = defaultdict(float)
    for p, wi in zip(positions, w):
        ratings[p.rating] += wi
        sectors[p.sector] += wi
    return {"market_value": float(mv.sum()), "modified_duration": float(w @ dur), "convexity": float(w @ conv),
            "yield": float(w @ ytm), "average_maturity": float(w @ mats),
            "dv01": float(mv.sum() * (w @ dur) * 1e-4), "rating_mix": dict(ratings), "sector_mix": dict(sectors)}


def immunization_weights(target_duration: float, duration_short: float, duration_long: float) -> dict[str, float]:
    """Two-bond barbell weights matching a target duration."""
    require(duration_short < target_duration < duration_long, "target must lie between the two bond durations")
    w_long = (target_duration - duration_short) / (duration_long - duration_short)
    return {"short_weight": 1 - w_long, "long_weight": w_long}


def redington_immunization_check(asset_pv: float, asset_duration: float, asset_convexity: float,
                                 liability_pv: float, liability_duration: float, liability_convexity: float) -> dict[str, Any]:
    """Redington conditions: PV_A >= PV_L, matched durations, convexity_A >= convexity_L."""
    dollar_gap = asset_pv * asset_duration - liability_pv * liability_duration
    return {"pv_condition": asset_pv >= liability_pv,
            "duration_gap": asset_duration - liability_duration,
            "dollar_duration_gap": dollar_gap,
            "convexity_condition": asset_convexity >= liability_convexity,
            "immunized": asset_pv >= liability_pv and abs(asset_duration - liability_duration) < 0.05
            and asset_convexity >= liability_convexity}


def cash_flow_matching(liabilities: Mapping[float, float], bonds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cheapest bond portfolio whose cash flows cover each liability (LP).

    ``bonds``: each with ``price``, ``coupon`` (per 100 face, annual) and
    ``maturity`` (whole years).  Surplus cash is carried forward at 0%.
    """
    years = sorted(liabilities)
    require(bool(years), "no liabilities supplied")
    n = len(bonds)
    horizon = int(max(years))
    cf = np.zeros((horizon, n))
    for j, b in enumerate(bonds):
        m = int(b["maturity"])
        for t in range(1, min(m, horizon) + 1):
            cf[t - 1, j] = b["coupon"] + (100.0 if t == m else 0.0)
    prices = np.array([b["price"] for b in bonds], dtype=float)
    # Variables: x_j (units) and surplus s_t; cumulative cover constraints.
    cost = np.concatenate([prices, np.zeros(horizon)])
    a_eq = np.zeros((horizon, n + horizon))
    b_eq = np.zeros(horizon)
    for t in range(horizon):
        a_eq[t, :n] = cf[t]
        a_eq[t, n + t] = -1.0
        if t > 0:
            a_eq[t, n + t - 1] = 1.0
        b_eq[t] = liabilities.get(float(t + 1), liabilities.get(t + 1, 0.0))
    res = sopt.linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=[(0, None)] * (n + horizon), method="highs")
    if not res.success:
        raise OptimizationError(f"cash flow matching infeasible: {res.message}")
    units = res.x[:n]
    return {"units": units.tolist(), "cost": float(res.fun), "surplus": res.x[n:].tolist(),
            "bonds_used": [bonds[j].get("id", j) for j in range(n) if units[j] > 1e-9]}


def bond_ladder(total: float, start_year: int, end_year: int, yields: Mapping[int, float]) -> list[dict[str, float]]:
    """Equal-weighted ladder of zero-coupon rungs with maturity values."""
    require(end_year >= start_year >= 1, "invalid ladder range")
    rungs = list(range(start_year, end_year + 1))
    each = total / len(rungs)
    return [{"maturity": y, "investment": each, "yield": yields.get(y, float("nan")),
             "maturity_value": each * (1 + yields.get(y, 0.0)) ** y} for y in rungs]


def horizon_return(price_now: float, coupon: float, years: float, price_at_horizon: float,
                   reinvestment_rate: float, frequency: int = 2) -> float:
    """Total annualised return over a holding period including reinvested coupons."""
    n = int(round(years * frequency))
    c = coupon / frequency
    fv_coupons = fv_annuity(c, reinvestment_rate / frequency, n)
    total = price_at_horizon + fv_coupons
    return (total / price_now) ** (1 / years) - 1


def roll_down_return(curve: Mapping[float, float], maturity: float, horizon: float = 1.0) -> dict[str, float]:
    """Carry plus roll-down of a zero-coupon bond on an unchanged curve."""
    tenors = sorted(curve)
    y_now = linear_interpolate(maturity, tenors, [curve[t] for t in tenors])
    y_later = linear_interpolate(maturity - horizon, tenors, [curve[t] for t in tenors])
    p_now = (1 + y_now) ** -maturity
    p_later = (1 + y_later) ** -(maturity - horizon)
    total = p_later / p_now - 1
    return {"yield_now": y_now, "yield_at_horizon": y_later, "total_return": total,
            "carry": (1 + y_now) ** horizon - 1, "roll_down": total - ((1 + y_now) ** horizon - 1)}


def liability_driven_hedge_ratio(asset_dv01: float, liability_dv01: float) -> dict[str, float]:
    """Interest rate hedge ratio of an LDI programme."""
    ensure_positive(liability_dv01, "liability_dv01")
    ratio = asset_dv01 / liability_dv01
    return {"hedge_ratio": ratio, "unhedged_dv01": liability_dv01 - asset_dv01,
            "status": "over-hedged" if ratio > 1.05 else "under-hedged" if ratio < 0.95 else "matched"}


def funded_status(assets: float, liability_cash_flows: ArrayLike, discount_rate: float) -> dict[str, float]:
    """Pension funded status from projected benefit payments."""
    cfs = as_array(liability_cash_flows, "liability_cash_flows")
    pv = float(np.sum(cfs / (1 + discount_rate) ** np.arange(1, len(cfs) + 1)))
    times = np.arange(1, len(cfs) + 1)
    disc = cfs / (1 + discount_rate) ** times
    duration = float(np.sum(times * disc) / disc.sum()) if disc.sum() else 0.0
    return {"liability_pv": pv, "funded_ratio": assets / pv, "surplus": assets - pv,
            "liability_duration": duration / (1 + discount_rate)}


# =============================================================================
# SECTION 76. FACTOR INVESTING RESEARCH
# =============================================================================


def cross_sectional_zscore(frame: pd.DataFrame, winsor: float = 0.025) -> pd.DataFrame:
    """Winsorised z-scores of each row (date) across assets (columns)."""
    lo = frame.quantile(winsor, axis=1)
    hi = frame.quantile(1 - winsor, axis=1)
    clipped = frame.clip(lower=lo, upper=hi, axis=0)
    mean = clipped.mean(axis=1)
    std = clipped.std(axis=1).replace(0, np.nan)
    return clipped.sub(mean, axis=0).div(std, axis=0)


def momentum_factor(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """12-1 style momentum signal."""
    return prices.shift(skip) / prices.shift(lookback) - 1


def low_volatility_factor(prices: pd.DataFrame, window: int = 126) -> pd.DataFrame:
    """Negative trailing volatility (higher = less volatile)."""
    return -prices.pct_change().rolling(window).std()


def short_term_reversal_factor(prices: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Negative one-month return."""
    return -(prices / prices.shift(window) - 1)


def information_coefficient(signal: pd.DataFrame, forward_returns: pd.DataFrame, method: str = "spearman") -> pd.Series:
    """Per-date rank (or Pearson) correlation between signal and forward returns."""
    common = signal.index.intersection(forward_returns.index)
    out = {}
    for d in common:
        s = signal.loc[d]
        r = forward_returns.loc[d]
        mask = s.notna() & r.notna()
        if mask.sum() >= 3:
            out[d] = float(s[mask].corr(r[mask], method=method))
    return pd.Series(out, dtype=float)


def ic_summary(ic: pd.Series) -> dict[str, float]:
    """Mean IC, IC volatility, ICIR and t-statistic."""
    v = ic.dropna()
    require(len(v) >= 3, "not enough IC observations")
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    return {"mean_ic": mean, "ic_std": sd, "icir": safe_divide(mean, sd), "t_stat": safe_divide(mean, sd / math.sqrt(len(v))),
            "hit_rate": float((v > 0).mean()), "observations": int(len(v))}


def forward_returns(prices: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Forward simple returns aligned to the signal date."""
    return prices.shift(-horizon) / prices - 1


def quantile_returns(signal: pd.DataFrame, fwd: pd.DataFrame, quantiles: int = 5) -> pd.DataFrame:
    """Average forward return by signal quantile for each date (rows) and quantile (cols)."""
    rows = {}
    for d in signal.index.intersection(fwd.index):
        s, r = signal.loc[d], fwd.loc[d]
        mask = s.notna() & r.notna()
        if mask.sum() < quantiles:
            continue
        labels = pd.qcut(s[mask].rank(method="first"), quantiles, labels=False) + 1
        rows[d] = r[mask].groupby(labels).mean()
    return pd.DataFrame(rows).T.sort_index()


def factor_report(signal: pd.DataFrame, prices: pd.DataFrame, horizon: int = 21, quantiles: int = 5) -> dict[str, Any]:
    """Alphalens-style tear sheet: IC statistics, quantile spread and turnover."""
    fwd = forward_returns(prices, horizon)
    ic = information_coefficient(signal, fwd)
    q = quantile_returns(signal, fwd, quantiles)
    spread = (q[quantiles] - q[1]) if not q.empty else pd.Series(dtype=float)
    ranks = signal.rank(axis=1, pct=True)
    top = ranks >= 1 - 1 / quantiles
    turnover = float((top != top.shift(1)).sum(axis=1).iloc[1:].mean() / max(top.sum(axis=1).mean(), 1))
    monotonic = bool(np.all(np.diff(q.mean().to_numpy()) > 0)) if not q.empty else False
    return {"ic": ic_summary(ic) if len(ic.dropna()) >= 3 else None,
            "quantile_mean_returns": q.mean().to_dict() if not q.empty else {},
            "long_short_spread": float(spread.mean()) if len(spread) else float("nan"),
            "spread_t_stat": float(spread.mean() / (spread.std(ddof=1) / math.sqrt(len(spread)))) if len(spread) > 2 else float("nan"),
            "monotonic": monotonic, "top_quantile_turnover": turnover, "horizon": horizon}


def ic_decay(signal: pd.DataFrame, prices: pd.DataFrame, horizons: Sequence[int] = (1, 5, 10, 21, 63)) -> dict[int, float]:
    """Mean IC as the forecast horizon lengthens (signal half-life)."""
    out = {}
    for h in horizons:
        ic = information_coefficient(signal, forward_returns(prices, h)).dropna()
        out[h] = float(ic.mean()) if len(ic) else float("nan")
    return out


def combine_factors(signals: Mapping[str, pd.DataFrame], weights: Optional[Mapping[str, float]] = None) -> pd.DataFrame:
    """Weighted sum of cross-sectionally standardised factor signals."""
    require(bool(signals), "no signals supplied")
    w = weights or {k: 1.0 for k in signals}
    total = None
    for name, sig in signals.items():
        z = cross_sectional_zscore(sig) * w.get(name, 0.0)
        total = z if total is None else total.add(z, fill_value=0.0)
    return total / sum(abs(v) for v in w.values())


def factor_portfolio_returns(signal: pd.DataFrame, prices: pd.DataFrame, *, quantile: float = 0.2,
                             rebalance: int = 21, long_short: bool = True) -> pd.Series:
    """Daily returns of a periodically rebalanced quantile factor portfolio."""
    rets = prices.pct_change()
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    current = pd.Series(0.0, index=prices.columns)
    for i, d in enumerate(prices.index):
        if i % rebalance == 0:
            s = signal.loc[d].dropna() if d in signal.index else pd.Series(dtype=float)
            current = pd.Series(0.0, index=prices.columns)
            if len(s) >= 5:
                k = max(1, int(len(s) * quantile))
                ordered = s.sort_values()
                current[ordered.index[-k:]] = (0.5 if long_short else 1.0) / k
                if long_short:
                    current[ordered.index[:k]] = -0.5 / k
        weights.loc[d] = current
    return (weights.shift(1) * rets).sum(axis=1).iloc[1:]


def fama_macbeth(returns: pd.DataFrame, exposures: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Fama-MacBeth two-pass regression of returns on characteristics.

    For each date the cross-section of next-period returns is regressed on
    current exposures; the time-series of slopes gives premia and t-stats.
    """
    names = list(exposures)
    slopes = []
    dates = returns.index[:-1]
    for i, d in enumerate(dates):
        nxt = returns.index[i + 1]
        y = returns.loc[nxt]
        x = pd.DataFrame({n: exposures[n].loc[d] if d in exposures[n].index else np.nan for n in names})
        mask = y.notna() & x.notna().all(axis=1)
        if mask.sum() <= len(names) + 2:
            continue
        reg = ols(y[mask].to_numpy(), x[mask].to_numpy(), names=names, keep_residuals=False)
        slopes.append([reg.coefficients[n] for n in names])
    require(len(slopes) >= 3, "not enough cross-sections for Fama-MacBeth")
    arr = np.array(slopes)
    mean = arr.mean(axis=0)
    se = arr.std(axis=0, ddof=1) / math.sqrt(len(arr))
    return {"premia": dict(zip(names, mean.tolist())), "t_stats": dict(zip(names, (mean / se).tolist())),
            "periods": len(arr)}


# =============================================================================
# SECTION 77. MACHINE LEARNING FORECASTING
# =============================================================================


def build_features(ohlcv: Union[pd.DataFrame, Mapping[str, ArrayLike]], *, lags: Sequence[int] = (1, 2, 3, 5, 10),
                   windows: Sequence[int] = (5, 10, 21, 63)) -> pd.DataFrame:
    """Engineer price/volume features using only information available at each date."""
    f = ohlc_frame(ohlcv)
    c = f["close"].astype(float)
    r = c.pct_change()
    feats = pd.DataFrame(index=f.index)
    for lag in lags:
        feats[f"ret_lag_{lag}"] = r.shift(lag - 1)
    for w in windows:
        feats[f"ret_{w}d"] = c / c.shift(w) - 1
        feats[f"vol_{w}d"] = r.rolling(w).std()
        feats[f"zscore_{w}d"] = (c - c.rolling(w).mean()) / c.rolling(w).std()
    feats["rsi_14"] = rsi(c.to_numpy()) / 100
    m = macd(c.to_numpy())
    feats["macd_hist"] = m["histogram"] / c.to_numpy()
    bb = bollinger_bands(c.to_numpy())
    feats["bb_pct_b"] = bb["percent_b"]
    feats["atr_pct"] = atr(f["high"], f["low"], f["close"]) / c.to_numpy()
    feats["hl_range"] = (f["high"] - f["low"]) / c
    if f["volume"].sum() > 0:
        v = f["volume"].astype(float)
        feats["rel_volume"] = v / v.rolling(21).mean()
        feats["volume_trend"] = v.rolling(5).mean() / v.rolling(21).mean()
    feats["day_of_week"] = [d.weekday() if hasattr(d, "weekday") else 0 for d in f.index]
    return feats.replace([np.inf, -np.inf], np.nan)


def make_target(close: Union[pd.Series, ArrayLike], horizon: int = 5, kind: str = "direction") -> pd.Series:
    """Forward target: ``direction`` (1 if up), ``return`` or ``volatility``."""
    c = close if isinstance(close, pd.Series) else pd.Series(as_array(close, "close"))
    fwd = c.shift(-horizon) / c - 1
    if kind == "direction":
        return (fwd > 0).astype(float).where(fwd.notna())
    if kind == "return":
        return fwd
    if kind == "volatility":
        return c.pct_change().rolling(horizon).std().shift(-horizon)
    raise ValidationError(f"unknown target kind '{kind}'")


def purged_walk_forward_splits(n: int, n_splits: int = 5, *, embargo: int = 5, min_train: Optional[int] = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits with an embargo gap to prevent label leakage."""
    ensure_int(n_splits, "n_splits", minimum=2)
    test_size = n // (n_splits + 1)
    require(test_size >= 5, "not enough samples for the requested splits")
    start_train = min_train or test_size
    splits = []
    for k in range(n_splits):
        test_start = start_train + k * test_size
        test_end = min(test_start + test_size, n)
        train_end = max(test_start - embargo, 1)
        if test_start >= n:
            break
        splits.append((np.arange(0, train_end), np.arange(test_start, test_end)))
    return splits


@dataclass
class MLForecastResult(ResultBase):
    model: str
    task: str
    folds: int
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    feature_importance: dict[str, float]
    latest_prediction: float
    latest_probability: Optional[float]
    predictions: list[float]


def _make_model(name: str, task: str, seed: int = 0) -> Any:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "random_forest":
        return (RandomForestClassifier if task == "classification" else RandomForestRegressor)(
            n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=seed, n_jobs=1)
    if name == "gradient_boosting":
        return (GradientBoostingClassifier if task == "classification" else GradientBoostingRegressor)(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed)
    if name == "linear":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000) if task == "classification"
                             else Ridge(alpha=10.0))
    raise ValidationError(f"unknown model '{name}'", details={"allowed": ["random_forest", "gradient_boosting", "linear"]})


def ml_forecast(ohlcv: Union[pd.DataFrame, Mapping[str, ArrayLike]], *, horizon: int = 5, model: str = "random_forest",
                task: str = "classification", n_splits: int = 5, embargo: Optional[int] = None,
                seed: int = 0) -> MLForecastResult:
    """Walk-forward ML forecast of direction (classification) or forward return (regression).

    Out-of-sample metrics are compared with a naive baseline (majority class
    or zero return) so that apparent skill can be judged honestly.
    """
    require(task in {"classification", "regression"}, "task must be classification or regression")
    f = ohlc_frame(ohlcv)
    feats = build_features(f)
    target = make_target(f["close"].astype(float), horizon, "direction" if task == "classification" else "return")
    data = feats.join(target.rename("target")).dropna()
    require(len(data) >= 150, "at least 150 complete rows are needed for ML forecasting")
    x = data.drop(columns="target").to_numpy()
    y = data["target"].to_numpy()
    preds = np.full(len(y), np.nan)
    probs = np.full(len(y), np.nan)
    importances = np.zeros(x.shape[1])
    splits = purged_walk_forward_splits(len(y), n_splits, embargo=embargo if embargo is not None else horizon)
    for train_idx, test_idx in splits:
        mdl = _make_model(model, task, seed)
        if task == "classification" and len(np.unique(y[train_idx])) < 2:
            continue
        mdl.fit(x[train_idx], y[train_idx])
        preds[test_idx] = mdl.predict(x[test_idx])
        if task == "classification" and hasattr(mdl, "predict_proba"):
            probs[test_idx] = mdl.predict_proba(x[test_idx])[:, 1]
        est = mdl.steps[-1][1] if hasattr(mdl, "steps") else mdl
        if hasattr(est, "feature_importances_"):
            importances += est.feature_importances_
        elif hasattr(est, "coef_"):
            importances += np.abs(np.ravel(est.coef_))
    mask = np.isfinite(preds)
    require(mask.sum() > 10, "walk-forward produced too few predictions")
    yt, yp = y[mask], preds[mask]
    if task == "classification":
        majority = float(np.round(y[: np.argmax(mask)].mean())) if np.argmax(mask) > 0 else 1.0
        tp = float(np.sum((yp == 1) & (yt == 1)))
        fp = float(np.sum((yp == 1) & (yt == 0)))
        fn = float(np.sum((yp == 0) & (yt == 1)))
        metrics = {"accuracy": float((yp == yt).mean()), "precision": safe_divide(tp, tp + fp, 0.0),
                   "recall": safe_divide(tp, tp + fn, 0.0)}
        pm = probs[mask]
        if np.isfinite(pm).all() and len(np.unique(yt)) == 2:
            from sklearn.metrics import roc_auc_score

            metrics["roc_auc"] = float(roc_auc_score(yt, pm))
        baseline = {"accuracy": float((yt == majority).mean())}
    else:
        metrics = forecast_accuracy(yt, yp)
        metrics["information_coefficient"] = float(sstats.spearmanr(yt, yp)[0])
        baseline = forecast_accuracy(yt, np.zeros_like(yt))
    names = list(data.drop(columns="target").columns)
    total_imp = importances.sum() or 1.0
    ranked = dict(sorted(zip(names, (importances / total_imp).tolist()), key=lambda kv: -kv[1])[:15])
    final = _make_model(model, task, seed)
    final.fit(x, y)
    latest_x = feats.dropna().iloc[[-1]].to_numpy()
    latest_pred = float(final.predict(latest_x)[0])
    latest_prob = float(final.predict_proba(latest_x)[0, 1]) if task == "classification" and hasattr(final, "predict_proba") else None
    return MLForecastResult(model=model, task=task, folds=len(splits), metrics=metrics, baseline_metrics=baseline,
                            feature_importance=ranked, latest_prediction=latest_pred, latest_probability=latest_prob,
                            predictions=[float(p) for p in preds[mask][-50:]])


def cluster_assets(returns: pd.DataFrame, n_clusters: int = 4, seed: int = 0) -> dict[str, Any]:
    """K-means clustering of assets on return correlations (via PCA embedding)."""
    from sklearn.cluster import KMeans

    x = as_matrix(returns, "returns", min_rows=10)
    require(x.shape[1] >= n_clusters, "need at least as many assets as clusters")
    corr = np.corrcoef(x, rowvar=False)
    vals, vecs = np.linalg.eigh(corr)
    k = min(5, x.shape[1])
    embed = vecs[:, -k:] * np.sqrt(np.maximum(vals[-k:], 0))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(embed)
    names = list(returns.columns) if isinstance(returns, pd.DataFrame) else [f"asset_{i}" for i in range(x.shape[1])]
    clusters: dict[int, list[str]] = defaultdict(list)
    for name, lab in zip(names, km.labels_):
        clusters[int(lab)].append(str(name))
    return {"clusters": dict(clusters), "labels": dict(zip(map(str, names), km.labels_.tolist())),
            "inertia": float(km.inertia_)}


def regime_classifier_features(returns: ArrayLike, window: int = 21) -> pd.DataFrame:
    """Rolling features used to classify market regimes."""
    r = pd.Series(as_array(returns, "returns", min_length=window * 2))
    return pd.DataFrame({"mean": r.rolling(window).mean(), "vol": r.rolling(window).std(),
                         "skew": r.rolling(window).skew(), "drawdown": (1 + r).cumprod() / (1 + r).cumprod().cummax() - 1}).dropna()


# =============================================================================
# SECTION 78. WEALTH AND FINANCIAL PLANNING
# =============================================================================


@dataclass
class FinancialGoal(ResultBase):
    name: str
    target_amount: float
    years: float
    current_savings: float = 0.0
    priority: int = 1
    inflation_adjusted: bool = True


def required_monthly_saving(goal: FinancialGoal, expected_return: float, inflation: float = 0.025) -> dict[str, float]:
    """Monthly contribution needed to reach a goal (in today's money if inflation adjusted)."""
    ensure_positive(goal.years, "years")
    target = goal.target_amount * ((1 + inflation) ** goal.years if goal.inflation_adjusted else 1.0)
    n = int(round(goal.years * 12))
    r = (1 + expected_return) ** (1 / 12) - 1
    fv_current = goal.current_savings * (1 + r) ** n
    gap = max(target - fv_current, 0.0)
    payment = gap / fv_annuity(1.0, r, n) if n > 0 else gap
    return {"nominal_target": target, "future_value_of_savings": fv_current, "monthly_saving": payment,
            "total_contributions": payment * n, "growth_share": 1 - safe_divide(payment * n + goal.current_savings, target, 1.0)}


def goal_success_probability(goal: FinancialGoal, monthly_saving: float, expected_return: float, volatility: float,
                             inflation: float = 0.025, simulations: int = 5_000, seed: Optional[int] = None) -> dict[str, float]:
    """Monte Carlo probability of reaching a goal with monthly contributions."""
    rng = np.random.default_rng(seed)
    n = int(round(goal.years * 12))
    mu = math.log1p(expected_return) / 12 - 0.5 * (volatility**2) / 12
    sd = volatility / math.sqrt(12)
    balance = np.full(simulations, goal.current_savings, dtype=float)
    for _ in range(n):
        balance = balance * np.exp(mu + sd * rng.standard_normal(simulations)) + monthly_saving
    target = goal.target_amount * ((1 + inflation) ** goal.years if goal.inflation_adjusted else 1.0)
    return {"success_probability": float((balance >= target).mean()), "median_outcome": float(np.median(balance)),
            "p10_outcome": float(np.quantile(balance, 0.1)), "target": target}


def prioritize_goals(goals: Sequence[FinancialGoal], monthly_budget: float, expected_return: float) -> list[dict[str, Any]]:
    """Fund goals in priority order from a monthly savings budget."""
    remaining = monthly_budget
    plan = []
    for g in sorted(goals, key=lambda g: (g.priority, g.years)):
        need = required_monthly_saving(g, expected_return)["monthly_saving"]
        allocated = min(need, remaining)
        remaining -= allocated
        plan.append({"goal": g.name, "required": need, "allocated": allocated,
                     "funded_share": safe_divide(allocated, need, 1.0)})
    return plan


def safe_withdrawal_rate(portfolio_value: float, years: int, expected_return: float, volatility: float,
                         inflation: float = 0.025, target_success: float = 0.9, simulations: int = 3_000,
                         seed: Optional[int] = 0) -> dict[str, float]:
    """Highest inflation-adjusted withdrawal rate meeting a success probability."""
    rng = np.random.default_rng(seed)
    log_mu = math.log1p(expected_return) - 0.5 * volatility**2
    shocks = np.exp(log_mu + volatility * rng.standard_normal((simulations, years)))

    def success(rate: float) -> float:
        bal = np.full(simulations, portfolio_value, dtype=float)
        alive = np.ones(simulations, dtype=bool)
        for y in range(years):
            bal = bal - portfolio_value * rate * (1 + inflation) ** y
            alive &= bal > 0
            bal = np.maximum(bal, 0) * shocks[:, y]
        return float(alive.mean())

    lo, hi = 0.0, 0.2
    for _ in range(30):
        mid = (lo + hi) / 2
        if success(mid) >= target_success:
            lo = mid
        else:
            hi = mid
    return {"safe_withdrawal_rate": lo, "annual_income": lo * portfolio_value, "success_probability": success(lo)}


def mortgage_affordability(annual_income: float, monthly_debts: float, rate: float, years: int = 30, *,
                           down_payment: float = 0.0, front_end_ratio: float = 0.28, back_end_ratio: float = 0.36,
                           property_tax_rate: float = 0.012, insurance_rate: float = 0.004) -> dict[str, float]:
    """Maximum home price under front-end and back-end debt-to-income limits."""
    monthly_income = annual_income / 12
    max_housing = min(front_end_ratio * monthly_income, back_end_ratio * monthly_income - monthly_debts)
    require(max_housing > 0, "existing debts already exceed the back-end ratio")
    r = rate / 12
    n = years * 12
    # Solve price: P&I(price - down) + (tax+ins)*price/12 = max_housing
    pi_factor = r / (1 - (1 + r) ** -n) if r > 0 else 1 / n
    escrow = (property_tax_rate + insurance_rate) / 12
    price = (max_housing + down_payment * pi_factor) / (pi_factor + escrow)
    loan = max(price - down_payment, 0.0)
    return {"max_home_price": price, "loan_amount": loan, "monthly_payment": max_housing,
            "principal_and_interest": loan * pi_factor, "escrow": price * escrow,
            "loan_to_value": safe_divide(loan, price)}


def refinance_breakeven(balance: float, current_rate: float, new_rate: float, remaining_years: int,
                        closing_costs: float) -> dict[str, float]:
    """Months to recover refinancing costs from lower payments."""
    n = remaining_years * 12
    old = annuity_payment(balance, current_rate / 12, n)
    new = annuity_payment(balance + 0.0, new_rate / 12, n)
    saving = old - new
    return {"current_payment": old, "new_payment": new, "monthly_saving": saving,
            "breakeven_months": closing_costs / saving if saving > 0 else float("inf"),
            "lifetime_saving": saving * n - closing_costs}


def progressive_tax(income: float, brackets: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Tax under progressive brackets given as (upper_limit, rate); last limit may be inf."""
    tax = 0.0
    lower = 0.0
    detail = []
    for upper, rate in brackets:
        taxable = max(0.0, min(income, upper) - lower)
        tax += taxable * rate
        if taxable > 0:
            detail.append({"band": f"{lower:,.0f}-{upper:,.0f}" if math.isfinite(upper) else f"{lower:,.0f}+",
                           "rate": rate, "tax": taxable * rate})
        lower = upper
        if income <= upper:
            break
    marginal = next((r for u, r in brackets if income <= u), brackets[-1][1])
    return {"tax": tax, "effective_rate": safe_divide(tax, income, 0.0), "marginal_rate": marginal, "bands": detail}


def after_tax_return(pre_tax_return: float, tax_rate: float, *, tax_drag_on: str = "all") -> float:
    """Approximate after-tax return for a given tax treatment."""
    require(tax_drag_on in {"all", "none"}, "tax_drag_on must be all or none")
    return pre_tax_return * (1 - tax_rate) if tax_drag_on == "all" else pre_tax_return


def net_worth_statement(assets: Mapping[str, float], liabilities: Mapping[str, float]) -> dict[str, Any]:
    """Personal balance sheet with liquidity and leverage ratios."""
    total_a = float(sum(assets.values()))
    total_l = float(sum(liabilities.values()))
    liquid = sum(v for k, v in assets.items() if any(w in k.lower() for w in ("cash", "checking", "savings", "money market")))
    return {"total_assets": total_a, "total_liabilities": total_l, "net_worth": total_a - total_l,
            "debt_to_assets": safe_divide(total_l, total_a, 0.0), "liquid_assets": liquid,
            "largest_asset": max(assets, key=assets.get) if assets else None}


def emergency_fund_status(liquid_savings: float, monthly_expenses: float, target_months: float = 6.0) -> dict[str, float]:
    ensure_positive(monthly_expenses, "monthly_expenses")
    months = liquid_savings / monthly_expenses
    return {"months_covered": months, "target_months": target_months,
            "shortfall": max(0.0, (target_months - months) * monthly_expenses)}


def debt_payoff_plan(debts: Sequence[Mapping[str, float]], monthly_budget: float, method: str = "avalanche",
                     max_months: int = 600) -> dict[str, Any]:
    """Simulate avalanche (highest rate first) or snowball (smallest balance first) payoff."""
    require(method in {"avalanche", "snowball"}, "method must be avalanche or snowball")
    book = [{"name": d.get("name", f"debt{i}"), "balance": float(d["balance"]), "rate": float(d["rate"]),
             "minimum": float(d.get("minimum", 0.0))} for i, d in enumerate(debts)]
    require(monthly_budget >= sum(d["minimum"] for d in book), "budget does not cover minimum payments")
    month = 0
    interest_paid = 0.0
    payoff_order = []
    while any(d["balance"] > 0.005 for d in book) and month < max_months:
        month += 1
        for d in book:
            if d["balance"] > 0:
                i = d["balance"] * d["rate"] / 12
                d["balance"] += i
                interest_paid += i
        budget = monthly_budget
        for d in book:
            pay = min(d["minimum"], d["balance"])
            d["balance"] -= pay
            budget -= pay
        active = [d for d in book if d["balance"] > 0.005]
        active.sort(key=(lambda d: -d["rate"]) if method == "avalanche" else (lambda d: d["balance"]))
        for d in active:
            if budget <= 0:
                break
            pay = min(budget, d["balance"])
            d["balance"] -= pay
            budget -= pay
        for d in book:
            if d["balance"] <= 0.005 and d["name"] not in payoff_order:
                payoff_order.append(d["name"])
    return {"months_to_debt_free": month, "total_interest": interest_paid, "payoff_order": payoff_order,
            "method": method, "completed": all(d["balance"] <= 0.005 for d in book)}


# =============================================================================
# SECTION 79. PRIVATE EQUITY, LBO AND VENTURE VALUATION
# =============================================================================


@dataclass
class LBOAssumptions(ResultBase):
    entry_ebitda: float
    entry_multiple: float
    exit_multiple: float
    holding_years: int
    ebitda_growth: float
    senior_debt_multiple: float = 4.0
    subordinated_debt_multiple: float = 1.0
    senior_rate: float = 0.07
    subordinated_rate: float = 0.11
    tax_rate: float = 0.25
    capex_pct_ebitda: float = 0.2
    nwc_pct_ebitda: float = 0.05
    da_pct_ebitda: float = 0.15
    transaction_fees_pct: float = 0.02
    cash_sweep: float = 1.0
    management_rollover: float = 0.0


@dataclass
class LBOResult(ResultBase):
    entry_enterprise_value: float
    equity_invested: float
    debt_schedule: list[dict[str, float]]
    exit_enterprise_value: float
    exit_net_debt: float
    exit_equity_value: float
    moic: float
    irr: float
    value_creation: dict[str, float]


def lbo_model(a: LBOAssumptions) -> LBOResult:
    """Simplified leveraged buyout with cash sweep of senior debt.

    Value creation is split into EBITDA growth, multiple expansion and
    deleveraging so investment committees can see what drives returns.
    """
    ensure_positive(a.entry_ebitda, "entry_ebitda")
    ensure_int(a.holding_years, "holding_years", minimum=1)
    ev = a.entry_ebitda * a.entry_multiple
    fees = ev * a.transaction_fees_pct
    senior = a.entry_ebitda * a.senior_debt_multiple
    sub = a.entry_ebitda * a.subordinated_debt_multiple
    equity = ev + fees - senior - sub
    require(equity > 0, "debt exceeds the purchase price")
    ebitda = a.entry_ebitda
    prev_nwc = ebitda * a.nwc_pct_ebitda
    schedule = []
    cash = 0.0
    for year in range(1, a.holding_years + 1):
        ebitda *= 1 + a.ebitda_growth
        da = ebitda * a.da_pct_ebitda
        interest = senior * a.senior_rate + sub * a.subordinated_rate
        taxes = max(ebitda - da - interest, 0.0) * a.tax_rate
        nwc = ebitda * a.nwc_pct_ebitda
        fcf = ebitda - interest - taxes - ebitda * a.capex_pct_ebitda - (nwc - prev_nwc)
        prev_nwc = nwc
        repay = min(senior, max(fcf, 0.0) * a.cash_sweep)
        senior -= repay
        cash += fcf - repay
        schedule.append({"year": year, "ebitda": ebitda, "interest": interest, "taxes": taxes, "free_cash_flow": fcf,
                         "senior_repaid": repay, "senior_debt": senior, "subordinated_debt": sub, "cash": cash,
                         "leverage": (senior + sub - cash) / ebitda})
    exit_ev = ebitda * a.exit_multiple
    net_debt = senior + sub - cash
    exit_equity = exit_ev - net_debt
    moic = exit_equity / equity
    irr_val = moic ** (1 / a.holding_years) - 1 if moic > 0 else -1.0
    growth_part = (ebitda - a.entry_ebitda) * a.entry_multiple
    multiple_part = (a.exit_multiple - a.entry_multiple) * ebitda
    debt_part = (a.entry_ebitda * (a.senior_debt_multiple + a.subordinated_debt_multiple)) - net_debt
    total_gain = exit_equity - equity
    return LBOResult(entry_enterprise_value=ev, equity_invested=equity, debt_schedule=schedule,
                     exit_enterprise_value=exit_ev, exit_net_debt=net_debt, exit_equity_value=exit_equity, moic=moic,
                     irr=irr_val, value_creation={"ebitda_growth": growth_part, "multiple_expansion": multiple_part,
                                                  "deleveraging": debt_part, "fees_and_other": total_gain - growth_part
                                                  - multiple_part - debt_part, "total": total_gain})


def lbo_sensitivity(a: LBOAssumptions, exit_multiples: Sequence[float], growth_rates: Sequence[float]) -> pd.DataFrame:
    """IRR grid across exit multiples (rows) and EBITDA growth (columns)."""
    data = {g: {m: lbo_model(dataclasses.replace(a, exit_multiple=m, ebitda_growth=g)).irr for m in exit_multiples}
            for g in growth_rates}
    frame = pd.DataFrame(data)
    frame.index.name, frame.columns.name = "exit_multiple", "ebitda_growth"
    return frame


def fund_performance_metrics(contributions: ArrayLike, distributions: ArrayLike, nav: float,
                             dates: Optional[Sequence[Union[str, _dt.date]]] = None) -> dict[str, float]:
    """Private fund TVPI, DPI, RVPI and IRR (cash flows per period, nav at the end)."""
    c = np.abs(as_array(contributions, "contributions"))
    d = as_array(distributions, "distributions")
    ensure_same_length(c, d, names=["contributions", "distributions"])
    paid_in = float(c.sum())
    require(paid_in > 0, "no capital has been called")
    flows = d - c
    flows = flows.copy()
    flows[-1] += nav
    if dates is not None:
        fund_irr = xirr(flows, dates)
    else:
        fund_irr = irr(flows)
    return {"paid_in": paid_in, "distributed": float(d.sum()), "nav": nav, "dpi": float(d.sum()) / paid_in,
            "rvpi": nav / paid_in, "tvpi": (float(d.sum()) + nav) / paid_in, "irr": fund_irr}


def kaplan_schoar_pme(fund_contributions: ArrayLike, fund_distributions: ArrayLike, nav: float,
                      index_levels: ArrayLike) -> float:
    """Kaplan-Schoar public market equivalent (>1 means the fund beat the index)."""
    c = np.abs(as_array(fund_contributions, "contributions"))
    d = as_array(fund_distributions, "distributions")
    idx = as_array(index_levels, "index_levels")
    ensure_same_length(c, d, idx, names=["contributions", "distributions", "index"])
    growth = idx[-1] / idx
    return float((np.sum(d * growth) + nav) / np.sum(c * growth))


def waterfall_distribution(proceeds: float, contributed: float, *, hurdle: float = 0.08, years: float = 5.0,
                           carry: float = 0.2, catch_up: float = 1.0) -> dict[str, float]:
    """European waterfall: return of capital, preferred return, GP catch-up and carried interest split."""
    remaining = proceeds
    lp = gp = 0.0
    roc = min(remaining, contributed)
    lp += roc
    remaining -= roc
    pref_amount = contributed * ((1 + hurdle) ** years - 1)
    pref = min(remaining, pref_amount)
    lp += pref
    remaining -= pref
    target_gp = pref * carry / (1 - carry)
    cu = min(remaining, target_gp / catch_up if catch_up > 0 else 0.0)
    gp += cu * catch_up
    lp += cu * (1 - catch_up)
    remaining -= cu
    gp += remaining * carry
    lp += remaining * (1 - carry)
    return {"lp_total": lp, "gp_total": gp, "gp_share_of_profit": safe_divide(gp, proceeds - contributed, 0.0),
            "lp_multiple": safe_divide(lp, contributed, 0.0)}


def venture_capital_method(exit_value: float, target_multiple: float, investment: float,
                           dilution_per_round: Sequence[float] = ()) -> dict[str, float]:
    """VC method: post-money = exit value / target multiple, adjusted for future dilution."""
    ensure_positive(target_multiple, "target_multiple")
    retention = math.prod(1 - d for d in dilution_per_round) if dilution_per_round else 1.0
    post_money = exit_value / target_multiple
    ownership_needed = investment / post_money / retention
    require(ownership_needed < 1, "investment cannot buy enough ownership at this valuation")
    adjusted_post = investment / ownership_needed
    return {"post_money": adjusted_post, "pre_money": adjusted_post - investment,
            "ownership_at_close": ownership_needed, "ownership_at_exit": ownership_needed * retention,
            "retention_ratio": retention}


def cap_table_round(cap_table: Mapping[str, float], new_investor: str, investment: float, pre_money: float,
                    option_pool_top_up: float = 0.0) -> dict[str, Any]:
    """Pro forma cap table after a priced round (option pool created pre-money)."""
    shares_pre = float(sum(cap_table.values()))
    require(shares_pre > 0 and pre_money > 0, "cap table and pre-money valuation must be positive")
    price_per_share_naive = pre_money / shares_pre
    pool_shares = 0.0
    if option_pool_top_up > 0:
        # Pool target is a share of the post-money fully diluted capitalisation.
        post_money = pre_money + investment
        total_post = shares_pre / (1 - option_pool_top_up - investment / post_money)
        pool_shares = option_pool_top_up * total_post
    price = pre_money / (shares_pre + pool_shares)
    new_shares = investment / price
    table = dict(cap_table)
    if pool_shares:
        table["option_pool"] = table.get("option_pool", 0.0) + pool_shares
    table[new_investor] = table.get(new_investor, 0.0) + new_shares
    total = sum(table.values())
    return {"price_per_share": price, "naive_price_per_share": price_per_share_naive, "new_shares": new_shares,
            "ownership": {k: v / total for k, v in table.items()}, "shares": table,
            "post_money": price * total}


def saas_metrics(mrr: ArrayLike, new_customers: ArrayLike, churned_customers: ArrayLike, customers: ArrayLike,
                 sales_marketing_spend: ArrayLike, gross_margin: float = 0.75) -> dict[str, float]:
    """Unit economics for subscription businesses (monthly series)."""
    m = as_array(mrr, "mrr", min_length=2)
    new = as_array(new_customers, "new_customers")
    churn = as_array(churned_customers, "churned_customers")
    cust = as_array(customers, "customers")
    sm = as_array(sales_marketing_spend, "sales_marketing_spend")
    monthly_churn = float(np.mean(churn[1:] / np.maximum(cust[:-1], 1)))
    arpa = float(m[-1] / max(cust[-1], 1))
    cac = float(sm.sum() / max(new.sum(), 1))
    lifetime = 1 / monthly_churn if monthly_churn > 0 else float("inf")
    ltv = arpa * gross_margin * lifetime
    growth = float(m[-1] / m[-13] - 1) if len(m) >= 13 else float((m[-1] / m[0]) ** (12 / (len(m) - 1)) - 1)
    return {"arr": float(m[-1] * 12), "arpa": arpa, "monthly_churn": monthly_churn, "cac": cac, "ltv": ltv,
            "ltv_to_cac": safe_divide(ltv, cac), "cac_payback_months": safe_divide(cac, arpa * gross_margin),
            "annual_growth": growth, "rule_of_40": growth * 100 + 0.0}


# =============================================================================
# SECTION 80. REAL ESTATE ANALYTICS
# =============================================================================


@dataclass
class PropertyAssumptions(ResultBase):
    purchase_price: float
    gross_rent: float
    vacancy_rate: float = 0.05
    operating_expense_ratio: float = 0.35
    rent_growth: float = 0.025
    expense_growth: float = 0.025
    exit_cap_rate: float = 0.06
    holding_years: int = 10
    loan_to_value: float = 0.65
    interest_rate: float = 0.06
    amortization_years: int = 30
    closing_costs_pct: float = 0.02
    selling_costs_pct: float = 0.03
    capex_reserve_pct: float = 0.02


def net_operating_income(gross_rent: float, vacancy_rate: float, operating_expense_ratio: float,
                         other_income: float = 0.0) -> dict[str, float]:
    egi = gross_rent * (1 - vacancy_rate) + other_income
    opex = egi * operating_expense_ratio
    return {"effective_gross_income": egi, "operating_expenses": opex, "noi": egi - opex}


def cap_rate_valuation(noi: float, cap_rate: float) -> float:
    ensure_positive(cap_rate, "cap_rate")
    return noi / cap_rate


def property_investment_analysis(a: PropertyAssumptions) -> dict[str, Any]:
    """Levered and unlevered returns of a property investment with annual projections."""
    loan = a.purchase_price * a.loan_to_value
    equity = a.purchase_price * (1 - a.loan_to_value) + a.purchase_price * a.closing_costs_pct
    debt_service = annuity_payment(loan, a.interest_rate, a.amortization_years) if loan > 0 else 0.0
    balance = loan
    rent = a.gross_rent
    rows = []
    unlevered = [-(a.purchase_price * (1 + a.closing_costs_pct))]
    levered = [-equity]
    noi_first = None
    for year in range(1, a.holding_years + 1):
        if year > 1:
            rent *= 1 + a.rent_growth
        n = net_operating_income(rent, a.vacancy_rate, a.operating_expense_ratio)
        noi = n["noi"]
        noi_first = noi_first if noi_first is not None else noi
        reserve = n["effective_gross_income"] * a.capex_reserve_pct
        interest = balance * a.interest_rate
        principal = min(debt_service - interest, balance) if loan > 0 else 0.0
        balance -= principal
        cfads = noi - reserve
        cash_flow = cfads - debt_service
        rows.append({"year": year, "noi": noi, "debt_service": debt_service, "cash_flow": cash_flow,
                     "dscr": safe_divide(noi, debt_service, float("inf")), "loan_balance": balance})
        unlevered.append(cfads)
        levered.append(cash_flow)
    exit_noi = rows[-1]["noi"] * (1 + a.rent_growth)
    sale = exit_noi / a.exit_cap_rate
    net_sale = sale * (1 - a.selling_costs_pct)
    unlevered[-1] += net_sale
    levered[-1] += net_sale - balance
    return {
        "going_in_cap_rate": noi_first / a.purchase_price,
        "cash_on_cash_year1": rows[0]["cash_flow"] / equity,
        "minimum_dscr": min(r["dscr"] for r in rows),
        "unlevered_irr": irr(unlevered),
        "levered_irr": irr(levered),
        "equity_multiple": sum(levered[1:]) / equity,
        "sale_price": sale,
        "equity_invested": equity,
        "projections": rows,
    }


def debt_yield(noi: float, loan_amount: float) -> float:
    return safe_divide(noi, loan_amount)


def max_loan_by_constraints(noi: float, value: float, rate: float, years: int = 30, *, max_ltv: float = 0.75,
                            min_dscr: float = 1.25, min_debt_yield: float = 0.08) -> dict[str, float]:
    """Largest loan satisfying LTV, DSCR and debt yield tests."""
    by_ltv = value * max_ltv
    pmt_factor = annuity_payment(1.0, rate, years)
    by_dscr = noi / min_dscr / pmt_factor
    by_dy = noi / min_debt_yield
    loan = min(by_ltv, by_dscr, by_dy)
    binding = min((("ltv", by_ltv), ("dscr", by_dscr), ("debt_yield", by_dy)), key=lambda kv: kv[1])[0]
    return {"max_loan": loan, "binding_constraint": binding, "by_ltv": by_ltv, "by_dscr": by_dscr, "by_debt_yield": by_dy}


def rent_vs_buy(home_price: float, monthly_rent: float, years: int, *, down_payment_pct: float = 0.2,
                mortgage_rate: float = 0.065, appreciation: float = 0.03, rent_growth: float = 0.03,
                investment_return: float = 0.06, ownership_cost_pct: float = 0.02, selling_cost_pct: float = 0.06) -> dict[str, float]:
    """Compare net worth after renting (investing the difference) versus buying."""
    down = home_price * down_payment_pct
    loan = home_price - down
    pmt = annuity_payment(loan, mortgage_rate / 12, 360)
    balance = loan
    renter_portfolio = down
    rent = monthly_rent
    mr = (1 + investment_return) ** (1 / 12) - 1
    for month in range(1, years * 12 + 1):
        interest = balance * mortgage_rate / 12
        balance -= pmt - interest
        owner_cost = pmt + home_price * (1 + appreciation) ** (month / 12) * ownership_cost_pct / 12
        renter_portfolio = renter_portfolio * (1 + mr) + (owner_cost - rent)
        if month % 12 == 0:
            rent *= 1 + rent_growth
    home_value = home_price * (1 + appreciation) ** years
    owner_equity = home_value * (1 - selling_cost_pct) - balance
    return {"owner_net_worth": owner_equity, "renter_net_worth": renter_portfolio,
            "advantage": "buy" if owner_equity > renter_portfolio else "rent",
            "difference": owner_equity - renter_portfolio}


# =============================================================================
# SECTION 81. BANKING AND FINANCIAL INSTITUTION METRICS
# =============================================================================


def net_interest_margin(interest_income: float, interest_expense: float, average_earning_assets: float) -> float:
    ensure_positive(average_earning_assets, "average_earning_assets")
    return (interest_income - interest_expense) / average_earning_assets


def efficiency_ratio_bank(noninterest_expense: float, net_interest_income: float, noninterest_income: float) -> float:
    """Cost-to-income ratio (lower is better)."""
    return safe_divide(noninterest_expense, net_interest_income + noninterest_income)


def capital_ratios(cet1: float, additional_tier1: float, tier2: float, risk_weighted_assets: float,
                   total_exposure: float) -> dict[str, Any]:
    """Basel III capital and leverage ratios with minimum requirement checks."""
    ensure_positive(risk_weighted_assets, "risk_weighted_assets")
    cet1_r = cet1 / risk_weighted_assets
    t1_r = (cet1 + additional_tier1) / risk_weighted_assets
    total_r = (cet1 + additional_tier1 + tier2) / risk_weighted_assets
    lev = (cet1 + additional_tier1) / total_exposure
    return {"cet1_ratio": cet1_r, "tier1_ratio": t1_r, "total_capital_ratio": total_r, "leverage_ratio": lev,
            "meets_minimums": cet1_r >= 0.07 and t1_r >= 0.085 and total_r >= 0.105 and lev >= 0.03,
            "cet1_buffer": cet1_r - 0.07}


def risk_weighted_assets(exposures: Mapping[str, float], weights: Optional[Mapping[str, float]] = None) -> float:
    """Standardised approach RWA from exposure classes."""
    default = {"sovereign": 0.0, "bank": 0.2, "mortgage": 0.35, "retail": 0.75, "corporate": 1.0,
               "past_due": 1.5, "equity": 2.5}
    w = {**default, **(weights or {})}
    unknown = set(exposures) - set(w)
    require(not unknown, "unknown exposure classes", classes=sorted(unknown))
    return float(sum(v * w[k] for k, v in exposures.items()))


def liquidity_coverage_ratio(hqla_level1: float, hqla_level2a: float, hqla_level2b: float,
                             net_outflows_30d: float) -> dict[str, float]:
    """LCR with level 2 haircuts and caps."""
    l2a = hqla_level2a * 0.85
    l2b = hqla_level2b * 0.5
    l2b = min(l2b, 15 / 85 * (hqla_level1 + l2a + l2b))
    l2 = min(l2a + l2b, 40 / 60 * hqla_level1)
    hqla = hqla_level1 + l2
    ensure_positive(net_outflows_30d, "net_outflows_30d")
    return {"hqla": hqla, "lcr": hqla / net_outflows_30d, "compliant": hqla / net_outflows_30d >= 1.0}


def loan_book_quality(gross_loans: float, nonperforming: float, allowance: float, net_charge_offs: float,
                      average_loans: float) -> dict[str, float]:
    return {"npl_ratio": safe_divide(nonperforming, gross_loans), "coverage_ratio": safe_divide(allowance, nonperforming),
            "allowance_to_loans": safe_divide(allowance, gross_loans),
            "net_charge_off_rate": safe_divide(net_charge_offs, average_loans)}


def repricing_gap_analysis(assets_by_bucket: Mapping[str, float], liabilities_by_bucket: Mapping[str, float],
                           rate_shock: float = 0.01, bucket_midpoints: Optional[Mapping[str, float]] = None) -> dict[str, Any]:
    """Interest rate repricing gap and earnings-at-risk over one year."""
    buckets = list(dict.fromkeys(list(assets_by_bucket) + list(liabilities_by_bucket)))
    mids = bucket_midpoints or {}
    rows = []
    cumulative = 0.0
    nii_change = 0.0
    for b in buckets:
        gap = assets_by_bucket.get(b, 0.0) - liabilities_by_bucket.get(b, 0.0)
        cumulative += gap
        mid = mids.get(b)
        if mid is not None and mid < 1.0:
            nii_change += gap * rate_shock * (1 - mid)
        rows.append({"bucket": b, "gap": gap, "cumulative_gap": cumulative})
    return {"buckets": rows, "one_year_nii_change": nii_change}


def camels_style_score(capital_ratio: float, npl_ratio: float, efficiency: float, roa: float,
                       lcr: float, rate_sensitivity: float) -> dict[str, Any]:
    """Indicative 1 (strong) to 5 (weak) composite in the spirit of supervisory ratings."""
    def band(value: float, cuts: Sequence[float], higher_better: bool) -> int:
        for i, c in enumerate(cuts, start=1):
            if (value >= c) if higher_better else (value <= c):
                return i
        return 5

    scores = {"capital": band(capital_ratio, [0.14, 0.12, 0.10, 0.08], True),
              "asset_quality": band(npl_ratio, [0.01, 0.02, 0.04, 0.07], False),
              "management_efficiency": band(efficiency, [0.5, 0.6, 0.7, 0.8], False),
              "earnings": band(roa, [0.013, 0.01, 0.006, 0.002], True),
              "liquidity": band(lcr, [1.5, 1.25, 1.1, 1.0], True),
              "sensitivity": band(abs(rate_sensitivity), [0.02, 0.05, 0.1, 0.15], False)}
    composite = round(float(np.mean(list(scores.values()))))
    return {"components": scores, "composite": composite}


# =============================================================================
# SECTION 82. ESG AND CLIMATE ANALYTICS
# =============================================================================


ESG_PILLAR_WEIGHTS: dict[str, dict[str, float]] = {
    # sector -> pillar weights (environmental, social, governance)
    "Energy": {"E": 0.5, "S": 0.25, "G": 0.25},
    "Utilities": {"E": 0.5, "S": 0.2, "G": 0.3},
    "Materials": {"E": 0.45, "S": 0.25, "G": 0.3},
    "Industrials": {"E": 0.35, "S": 0.35, "G": 0.3},
    "Financials": {"E": 0.15, "S": 0.4, "G": 0.45},
    "Technology": {"E": 0.2, "S": 0.4, "G": 0.4},
    "Health Care": {"E": 0.15, "S": 0.5, "G": 0.35},
    "default": {"E": 0.33, "S": 0.33, "G": 0.34},
}


@dataclass
class ESGScore(ResultBase):
    company: str
    sector: str
    environmental: float
    social: float
    governance: float
    composite: float
    rating: str
    controversy_penalty: float
    flags: list[str]


def esg_score(company: str, sector: str, metrics: Mapping[str, float], *, controversies: int = 0) -> ESGScore:
    """Rule-based ESG score (0-100) from normalised indicator inputs.

    Expected inputs (0-1 unless noted): renewable_share, emissions_intensity
    (tCO2e per $m revenue), water_intensity_score, employee_turnover,
    safety_incident_rate (per 200k hours), board_independence,
    female_board_share, ceo_pay_ratio (multiple), audit_independence.
    """
    flags: list[str] = []
    em = metrics.get("emissions_intensity")
    e_parts = [100 * metrics.get("renewable_share", 0.3)]
    if em is not None:
        e_parts.append(100 * math.exp(-em / 250))
        if em > 500:
            flags.append("high carbon intensity")
    if "water_intensity_score" in metrics:
        e_parts.append(100 * metrics["water_intensity_score"])
    s_parts = [100 * (1 - clamp(metrics.get("employee_turnover", 0.15) / 0.4, 0, 1))]
    if "safety_incident_rate" in metrics:
        s_parts.append(100 * math.exp(-metrics["safety_incident_rate"] / 2))
        if metrics["safety_incident_rate"] > 3:
            flags.append("elevated workplace incident rate")
    if "female_board_share" in metrics:
        s_parts.append(100 * clamp(metrics["female_board_share"] / 0.4, 0, 1))
    g_parts = [100 * metrics.get("board_independence", 0.6)]
    if "ceo_pay_ratio" in metrics:
        g_parts.append(100 * math.exp(-metrics["ceo_pay_ratio"] / 300))
        if metrics["ceo_pay_ratio"] > 400:
            flags.append("very high CEO pay ratio")
    if "audit_independence" in metrics:
        g_parts.append(100 * metrics["audit_independence"])
    e, s, g = (float(np.mean(p)) for p in (e_parts, s_parts, g_parts))
    w = ESG_PILLAR_WEIGHTS.get(sector, ESG_PILLAR_WEIGHTS["default"])
    penalty = min(controversies * 5.0, 30.0)
    if controversies:
        flags.append(f"{controversies} controversy event(s)")
    composite = clamp(w["E"] * e + w["S"] * s + w["G"] * g - penalty, 0, 100)
    rating = next(r for cut, r in ((85, "AAA"), (71, "AA"), (57, "A"), (43, "BBB"), (29, "BB"), (14, "B"), (-1, "CCC"))
                  if composite >= cut)
    return ESGScore(company, sector, e, s, g, composite, rating, penalty, flags)


def portfolio_carbon_metrics(weights: Mapping[str, float], emissions: Mapping[str, float], revenues: Mapping[str, float],
                             enterprise_values: Mapping[str, float], portfolio_value: float) -> dict[str, float]:
    """TCFD metrics: weighted average carbon intensity, financed emissions and carbon footprint."""
    waci = sum(w * safe_divide(emissions[k], revenues[k] / 1e6, 0.0) for k, w in weights.items())
    financed = sum(w * portfolio_value / enterprise_values[k] * emissions[k] for k, w in weights.items())
    return {"weighted_average_carbon_intensity": waci, "financed_emissions": financed,
            "carbon_footprint_per_million": financed / (portfolio_value / 1e6)}


def portfolio_esg_profile(weights: Mapping[str, float], scores: Mapping[str, ESGScore]) -> dict[str, Any]:
    """Weighted ESG pillar scores and coverage of a portfolio."""
    covered = {k: w for k, w in weights.items() if k in scores}
    cov_w = sum(covered.values())
    require(cov_w > 0, "no holdings have ESG scores")
    agg = {p: sum(w * getattr(scores[k], p) for k, w in covered.items()) / cov_w
           for p in ("environmental", "social", "governance", "composite")}
    laggards = sorted(covered, key=lambda k: scores[k].composite)[:5]
    return {**agg, "coverage": cov_w / sum(weights.values()), "laggards": laggards,
            "flags": {k: scores[k].flags for k in covered if scores[k].flags}}


def esg_tilted_weights(weights: Mapping[str, float], scores: Mapping[str, float], tilt: float = 0.5,
                       exclude_below: Optional[float] = None) -> dict[str, float]:
    """Tilt weights towards higher ESG scores (and optionally exclude laggards)."""
    w = {k: v for k, v in weights.items() if exclude_below is None or scores.get(k, 0) >= exclude_below}
    require(bool(w), "every holding was excluded")
    z = zscore(np.array([scores.get(k, np.mean(list(scores.values()))) for k in w])) if len(w) > 1 else np.zeros(len(w))
    raw = np.array(list(w.values())) * np.exp(tilt * z)
    raw /= raw.sum()
    return dict(zip(w, raw.tolist()))


def carbon_budget_alignment(current_emissions: float, base_year_emissions: float, years_since_base: int,
                            annual_reduction_target: float = 0.042) -> dict[str, Any]:
    """Compare emissions with a linear science-based reduction pathway."""
    pathway = base_year_emissions * (1 - annual_reduction_target * years_since_base)
    gap = current_emissions / max(pathway, EPSILON) - 1
    return {"pathway_emissions": pathway, "gap": gap,
            "status": "aligned" if gap <= 0 else "within 10%" if gap <= 0.1 else "misaligned"}


def carbon_price_impact(emissions: float, ebitda: float, carbon_price: float, pass_through: float = 0.0) -> dict[str, float]:
    """EBITDA impact of a carbon price with partial cost pass-through."""
    cost = emissions * carbon_price * (1 - pass_through)
    return {"carbon_cost": cost, "ebitda_after": ebitda - cost, "ebitda_impact_pct": safe_divide(-cost, ebitda)}


# =============================================================================
# SECTION 83. CORPORATE FINANCE DECISIONS
# =============================================================================


def lease_vs_buy(asset_cost: float, lease_payment: float, years: int, pre_tax_cost_of_debt: float, tax_rate: float,
                 *, depreciation_years: Optional[int] = None, salvage_value: float = 0.0,
                 lease_in_advance: bool = True) -> dict[str, float]:
    """Net advantage to leasing using the after-tax cost of debt as the discount rate."""
    r = pre_tax_cost_of_debt * (1 - tax_rate)
    dep_years = depreciation_years or years
    dep = asset_cost / dep_years
    pv_buy = asset_cost
    for t in range(1, years + 1):
        pv_buy -= (dep * tax_rate if t <= dep_years else 0.0) / (1 + r) ** t
    pv_buy -= salvage_value * (1 - tax_rate) / (1 + r) ** years
    pv_lease = sum(lease_payment * (1 - tax_rate) / (1 + r) ** (t - 1 if lease_in_advance else t)
                   for t in range(1, years + 1))
    return {"pv_cost_buy": pv_buy, "pv_cost_lease": pv_lease, "net_advantage_to_leasing": pv_buy - pv_lease,
            "decision": "lease" if pv_lease < pv_buy else "buy", "discount_rate": r}


def real_option_expand(underlying_value: float, expansion_cost: float, years: float, volatility: float,
                       risk_free: float) -> dict[str, float]:
    """Option to expand valued as a call (Black-Scholes)."""
    value = black_scholes_price(underlying_value, expansion_cost, years, risk_free, volatility, OptionType.CALL)
    return {"option_value": value, "static_npv": max(underlying_value - expansion_cost, 0.0),
            "flexibility_value": value - max(underlying_value - expansion_cost * math.exp(-risk_free * years), 0.0)}


def real_option_abandon(project_value: float, salvage_value: float, years: float, volatility: float,
                        risk_free: float, steps: int = 200) -> dict[str, float]:
    """Option to abandon valued as an American put on project value (binomial)."""
    value = binomial_tree_price(project_value, salvage_value, years, risk_free, volatility, steps,
                                OptionType.PUT, american=True)
    return {"option_value": value, "expanded_npv_uplift": value}


def real_option_delay(project_value: float, investment: float, years: float, volatility: float, risk_free: float,
                      dividend_yield: float = 0.0, steps: int = 200) -> dict[str, Any]:
    """Option to delay: American call where cash flows lost while waiting act as a dividend yield."""
    value = binomial_tree_price(project_value, investment, years, risk_free, volatility, steps, OptionType.CALL,
                                american=True, dividend=dividend_yield)
    npv_now = project_value - investment
    return {"option_value": value, "invest_now_npv": npv_now,
            "recommendation": "wait" if value > max(npv_now, 0) + 1e-9 else "invest now" if npv_now > 0 else "do not invest"}


def modigliani_miller(unlevered_value: float, debt: float, tax_rate: float, *, cost_of_distress: float = 0.0) -> dict[str, float]:
    """Trade-off theory firm value: V_L = V_U + tD - PV(distress)."""
    vl = unlevered_value + tax_rate * debt - cost_of_distress
    return {"levered_value": vl, "tax_shield_value": tax_rate * debt, "equity_value": vl - debt}


def levered_cost_of_equity_mm(unlevered_cost: float, cost_of_debt: float, debt_to_equity: float, tax_rate: float) -> float:
    """MM proposition II with taxes."""
    return unlevered_cost + (unlevered_cost - cost_of_debt) * (1 - tax_rate) * debt_to_equity


def working_capital_optimization(revenue: float, cogs: float, dso: float, dio: float, dpo: float,
                                 target_dso: float, target_dio: float, target_dpo: float, cost_of_capital: float) -> dict[str, float]:
    """Cash released and annual financing saving from working capital targets."""
    def nwc(s: float, i: float, p: float) -> float:
        return revenue * s / 365 + cogs * i / 365 - cogs * p / 365

    current = nwc(dso, dio, dpo)
    target = nwc(target_dso, target_dio, target_dpo)
    released = current - target
    return {"current_nwc": current, "target_nwc": target, "cash_released": released,
            "annual_financing_saving": released * cost_of_capital,
            "ccc_current": dso + dio - dpo, "ccc_target": target_dso + target_dio - target_dpo}


def economic_order_quantity(annual_demand: float, order_cost: float, holding_cost_per_unit: float) -> dict[str, float]:
    """EOQ with resulting order frequency and total inventory cost."""
    ensure_positive(holding_cost_per_unit, "holding_cost_per_unit")
    q = math.sqrt(2 * annual_demand * order_cost / holding_cost_per_unit)
    return {"eoq": q, "orders_per_year": annual_demand / q,
            "total_cost": annual_demand / q * order_cost + q / 2 * holding_cost_per_unit}


def trade_credit_cost(discount_pct: float, discount_days: int, net_days: int) -> dict[str, float]:
    """Effective annual cost of forgoing an early-payment discount (e.g. 2/10 net 30)."""
    require(net_days > discount_days, "net days must exceed discount days")
    periods = 365 / (net_days - discount_days)
    nominal = discount_pct / (1 - discount_pct) * periods
    effective = (1 + discount_pct / (1 - discount_pct)) ** periods - 1
    return {"nominal_annual_cost": nominal, "effective_annual_cost": effective}


def breakeven_analysis(fixed_costs: float, price: float, variable_cost: float, target_profit: float = 0.0) -> dict[str, float]:
    """Breakeven units/revenue, contribution margin and operating leverage at target."""
    cm = price - variable_cost
    require(cm > 0, "price must exceed variable cost")
    units = (fixed_costs + target_profit) / cm
    q = units if units > 0 else 1.0
    dol = q * cm / (q * cm - fixed_costs) if q * cm != fixed_costs else float("inf")
    return {"breakeven_units": fixed_costs / cm, "target_units": units, "breakeven_revenue": fixed_costs / cm * price,
            "contribution_margin": cm, "contribution_margin_ratio": cm / price, "degree_of_operating_leverage": dol}


def leverage_degrees(sales: float, variable_costs: float, fixed_costs: float, interest: float) -> dict[str, float]:
    """Degrees of operating, financial and combined leverage."""
    contribution = sales - variable_costs
    ebit = contribution - fixed_costs
    ebt = ebit - interest
    dol = safe_divide(contribution, ebit)
    dfl = safe_divide(ebit, ebt)
    return {"dol": dol, "dfl": dfl, "dcl": dol * dfl, "ebit": ebit}


def dividend_policy_analysis(net_income: float, capex_needs: float, target_debt_ratio: float, shares: float) -> dict[str, float]:
    """Residual dividend policy: pay out what equity-financed investment leaves over."""
    equity_needed = capex_needs * (1 - target_debt_ratio)
    residual = max(net_income - equity_needed, 0.0)
    return {"equity_financed_capex": equity_needed, "residual_dividend": residual,
            "dividend_per_share": residual / shares if shares else 0.0, "payout_ratio": safe_divide(residual, net_income, 0.0)}


def share_buyback_impact(net_income: float, shares: float, price: float, buyback_amount: float,
                         cash_yield: float, tax_rate: float, debt_funded: bool = False, debt_rate: float = 0.06) -> dict[str, float]:
    """EPS effect of a share repurchase funded by cash or new debt."""
    repurchased = buyback_amount / price
    cost = buyback_amount * (debt_rate if debt_funded else cash_yield) * (1 - tax_rate)
    new_eps = (net_income - cost) / (shares - repurchased)
    return {"shares_repurchased": repurchased, "eps_before": net_income / shares, "eps_after": new_eps,
            "eps_accretion": new_eps / (net_income / shares) - 1,
            "breakeven_pe": price / (cost / repurchased) if cost > 0 else float("inf")}


# =============================================================================
# SECTION 84. EXECUTION ANALYTICS
# =============================================================================


def twap_schedule(quantity: float, slices: int) -> list[float]:
    """Equal-sized child orders that sum exactly to the parent quantity."""
    ensure_int(slices, "slices", minimum=1)
    base = quantity / slices
    return [base] * slices


def vwap_schedule(quantity: float, volume_profile: ArrayLike) -> list[float]:
    """Child orders proportional to an intraday volume profile."""
    prof = as_array(volume_profile, "volume_profile")
    require(bool(np.all(prof >= 0)) and prof.sum() > 0, "volume profile must be non-negative with positive total")
    return (quantity * prof / prof.sum()).tolist()


def almgren_chriss_schedule(quantity: float, periods: int, volatility: float, eta: float, risk_aversion: float,
                            gamma: float = 0.0) -> dict[str, Any]:
    """Almgren-Chriss optimal liquidation trajectory (discrete, linear impact)."""
    ensure_int(periods, "periods", minimum=1)
    ensure_positive(eta, "eta")
    tau = 1.0
    eta_tilde = eta - 0.5 * gamma * tau
    kappa_sq = risk_aversion * volatility**2 / eta_tilde
    kappa = math.acosh(0.5 * kappa_sq * tau**2 + 1) / tau if kappa_sq > 0 else 0.0
    times = np.arange(periods + 1)
    if kappa == 0:
        holdings = quantity * (1 - times / periods)
    else:
        holdings = quantity * np.sinh(kappa * (periods - times) * tau) / math.sinh(kappa * periods * tau)
    trades = -np.diff(holdings)
    expected_cost = 0.5 * gamma * quantity**2 + eta_tilde / tau * float(np.sum(trades**2))
    variance = volatility**2 * tau * float(np.sum(holdings[1:] ** 2))
    return {"holdings": holdings.tolist(), "trades": trades.tolist(), "expected_cost": expected_cost,
            "cost_variance": variance, "kappa": kappa}


def implementation_shortfall(decision_price: float, executions: Sequence[tuple[float, float]], side: str = "buy",
                             final_price: Optional[float] = None, intended_quantity: Optional[float] = None,
                             commissions: float = 0.0) -> dict[str, float]:
    """Perold implementation shortfall split into execution, opportunity and fee costs (in bps)."""
    require(side in {"buy", "sell"}, "side must be buy or sell")
    sign = 1 if side == "buy" else -1
    filled = sum(q for q, _ in executions)
    require(filled > 0, "no executions")
    avg = sum(q * p for q, p in executions) / filled
    intended = intended_quantity or filled
    exec_cost = sign * (avg - decision_price) * filled
    unfilled = intended - filled
    opp = sign * ((final_price or avg) - decision_price) * unfilled if unfilled > 0 else 0.0
    notional = decision_price * intended
    total = exec_cost + opp + commissions
    return {"average_price": avg, "fill_rate": filled / intended, "execution_cost_bps": exec_cost / notional * 1e4,
            "opportunity_cost_bps": opp / notional * 1e4, "fees_bps": commissions / notional * 1e4,
            "total_shortfall_bps": total / notional * 1e4}


def vwap_slippage(executions: Sequence[tuple[float, float]], market_vwap: float, side: str = "buy") -> float:
    """Execution price versus market VWAP in basis points (positive = cost)."""
    filled = sum(q for q, _ in executions)
    avg = sum(q * p for q, p in executions) / filled
    sign = 1 if side == "buy" else -1
    return sign * (avg / market_vwap - 1) * 1e4


def participation_rate_duration(quantity: float, adv: float, participation: float = 0.1) -> dict[str, float]:
    """Trading time needed at a target participation rate."""
    days = days_to_liquidate(quantity, adv, participation)
    return {"days": days, "hours": days * 6.5, "share_of_adv": quantity / adv}


def pre_trade_cost_estimate(quantity: float, price: float, adv: float, daily_volatility: float, spread_bps: float,
                            participation: float = 0.1, impact_coefficient: float = 0.1) -> dict[str, float]:
    """Pre-trade estimate: half spread plus square-root impact plus timing risk."""
    notional = quantity * price
    half_spread = spread_bps / 2
    impact = market_impact_cost(notional, adv * price, daily_volatility, impact_coefficient)["impact_pct"] * 1e4
    duration = days_to_liquidate(quantity, adv, participation)
    timing_risk = daily_volatility * math.sqrt(max(duration, 1 / 6.5) / 3) * 1e4
    return {"spread_cost_bps": half_spread, "impact_cost_bps": impact, "timing_risk_bps": timing_risk,
            "expected_cost_bps": half_spread + impact, "expected_cost": notional * (half_spread + impact) / 1e4,
            "duration_days": duration}


# =============================================================================
# SECTION 85. CORPORATE ACTIONS AND PRICE ADJUSTMENT
# =============================================================================


class CorporateActionType(str, enum.Enum):
    SPLIT = "split"
    CASH_DIVIDEND = "cash_dividend"
    STOCK_DIVIDEND = "stock_dividend"
    SPIN_OFF = "spin_off"
    RIGHTS_ISSUE = "rights_issue"
    SYMBOL_CHANGE = "symbol_change"


@dataclass
class CorporateAction(ResultBase):
    symbol: str
    action: CorporateActionType
    ex_date: str
    ratio: float = 1.0          # split ratio (2 for 2-for-1) or stock dividend rate
    amount: float = 0.0         # cash dividend per share or spun-off value per share
    subscription_price: float = 0.0
    rights_per_share: float = 0.0
    new_symbol: Optional[str] = None


def adjustment_factor(action: CorporateAction, close_before_ex: float) -> float:
    """Multiplicative factor applied to prices before the ex-date (CRSP style)."""
    a = CorporateActionType(action.action)
    ensure_positive(close_before_ex, "close_before_ex")
    if a is CorporateActionType.SPLIT:
        ensure_positive(action.ratio, "ratio")
        return 1.0 / action.ratio
    if a is CorporateActionType.STOCK_DIVIDEND:
        return 1.0 / (1.0 + action.ratio)
    if a in (CorporateActionType.CASH_DIVIDEND, CorporateActionType.SPIN_OFF):
        require(action.amount < close_before_ex, "distribution exceeds the share price")
        return (close_before_ex - action.amount) / close_before_ex
    if a is CorporateActionType.RIGHTS_ISSUE:
        n = action.rights_per_share
        terp = (close_before_ex + n * action.subscription_price) / (1 + n)
        return terp / close_before_ex
    return 1.0


def adjust_prices(prices: pd.DataFrame, actions: Sequence[CorporateAction], *, adjust_volume: bool = True) -> pd.DataFrame:
    """Back-adjust an OHLCV frame for splits and distributions."""
    f = ohlc_frame(prices).copy()
    require(isinstance(f.index, pd.DatetimeIndex), "prices need a DatetimeIndex")
    for act in sorted(actions, key=lambda a: a.ex_date, reverse=True):
        ex = pd.Timestamp(parse_date(act.ex_date))
        before = f.index < ex
        if not before.any():
            continue
        prev_close = float(f.loc[before, "close"].iloc[-1])
        factor = adjustment_factor(act, prev_close)
        f.loc[before, ["open", "high", "low", "close"]] *= factor
        if adjust_volume and CorporateActionType(act.action) in (CorporateActionType.SPLIT, CorporateActionType.STOCK_DIVIDEND):
            f.loc[before, "volume"] /= factor
    return f


def apply_split_to_holding(holding: Holding, ratio: float) -> Holding:
    """Holding after a split: quantity scales up, price and cost basis down."""
    ensure_positive(ratio, "ratio")
    return dataclasses.replace(holding, quantity=holding.quantity * ratio, price=holding.price / ratio,
                               cost_basis=holding.cost_basis / ratio if holding.cost_basis is not None else None)


def dividend_income_projection(holdings: Sequence[Holding], dividends_per_share: Mapping[str, float],
                               growth: Mapping[str, float], years: int = 5) -> dict[str, Any]:
    """Projected annual dividend income and yield on cost."""
    rows = []
    for y in range(1, years + 1):
        total = 0.0
        for h in holdings:
            dps = dividends_per_share.get(h.symbol, 0.0) * (1 + growth.get(h.symbol, 0.0)) ** (y - 1)
            total += dps * h.quantity
        rows.append({"year": y, "income": total})
    cost = sum((h.cost_basis or h.price) * h.quantity for h in holdings)
    return {"projection": rows, "current_yield_on_cost": safe_divide(rows[0]["income"], cost, 0.0),
            "current_yield": safe_divide(rows[0]["income"], sum(h.market_value for h in holdings), 0.0)}


def dividend_calendar(actions: Sequence[CorporateAction], holdings: Mapping[str, float], start: str, end: str) -> list[dict[str, Any]]:
    """Upcoming cash dividends for held symbols within a date window."""
    s, e = parse_date(start), parse_date(end)
    out = []
    for a in actions:
        if CorporateActionType(a.action) is not CorporateActionType.CASH_DIVIDEND:
            continue
        d = parse_date(a.ex_date)
        if s <= d <= e and a.symbol in holdings:
            out.append({"symbol": a.symbol, "ex_date": a.ex_date, "per_share": a.amount,
                        "expected_income": a.amount * holdings[a.symbol]})
    return sorted(out, key=lambda r: r["ex_date"])


# =============================================================================
# SECTION 86. FINANCIAL PLANNING AND ANALYSIS
# =============================================================================


@dataclass
class VarianceLine(ResultBase):
    line_item: str
    budget: float
    actual: float
    variance: float
    variance_pct: float
    favourable: bool
    material: bool


def budget_variance(budget: Mapping[str, float], actual: Mapping[str, float], *, revenue_items: Iterable[str] = ("revenue",),
                    materiality_pct: float = 0.05, materiality_abs: float = 0.0) -> list[VarianceLine]:
    """Budget vs actual with favourability (revenue up is good, cost up is bad)."""
    rev = set(revenue_items)
    rows = []
    for item in sorted(set(budget) | set(actual)):
        b, a = float(budget.get(item, 0.0)), float(actual.get(item, 0.0))
        var = a - b
        fav = var >= 0 if item in rev else var <= 0
        pct = safe_divide(var, abs(b), 0.0)
        material = abs(pct) >= materiality_pct and abs(var) >= materiality_abs
        rows.append(VarianceLine(item, b, a, var, pct, fav, material))
    return sorted(rows, key=lambda r: -abs(r.variance))


def price_volume_mix(budget_price: float, budget_volume: float, actual_price: float, actual_volume: float) -> dict[str, float]:
    """Decompose a revenue variance into price and volume effects."""
    price_effect = (actual_price - budget_price) * actual_volume
    volume_effect = (actual_volume - budget_volume) * budget_price
    return {"price_effect": price_effect, "volume_effect": volume_effect,
            "total_variance": actual_price * actual_volume - budget_price * budget_volume}


def multi_product_mix_variance(budget: Mapping[str, tuple[float, float]], actual: Mapping[str, tuple[float, float]]) -> dict[str, Any]:
    """Price, mix and quantity variances across products given (price, volume) pairs."""
    products = sorted(set(budget) | set(actual))
    bt_vol = sum(budget.get(p, (0, 0))[1] for p in products)
    at_vol = sum(actual.get(p, (0, 0))[1] for p in products)
    rows = {}
    totals = {"price": 0.0, "mix": 0.0, "quantity": 0.0}
    for p in products:
        bp, bv = budget.get(p, (0.0, 0.0))
        ap, av = actual.get(p, (0.0, 0.0))
        b_mix = bv / bt_vol if bt_vol else 0.0
        a_mix = av / at_vol if at_vol else 0.0
        price = (ap - bp) * av
        mix = (a_mix - b_mix) * at_vol * bp
        qty = (at_vol - bt_vol) * b_mix * bp
        rows[p] = {"price": price, "mix": mix, "quantity": qty}
        totals["price"] += price
        totals["mix"] += mix
        totals["quantity"] += qty
    totals["total"] = sum(totals.values())
    return {"by_product": rows, "totals": totals}


def rolling_forecast(actuals: ArrayLike, horizon: int = 12, *, method: str = "holt", season_length: int = 12) -> dict[str, Any]:
    """Rolling forecast extending actuals with an exponential smoothing model."""
    x = as_array(actuals, "actuals", min_length=6)
    if method == "holt_winters" and len(x) >= 2 * season_length:
        fit = optimize_smoothing(x, "holt_winters", season_length)
        fc = holt_winters_additive(x, season_length, fit["alpha"], fit["beta"], fit["gamma"], horizon)["forecast"]
    elif method == "holt":
        fit = optimize_smoothing(x, "holt")
        fc = holt_linear(x, fit["alpha"], fit["beta"], horizon)["forecast"]
    else:
        fit = optimize_smoothing(x, "ses")
        fc = [fit["forecast"][0]] * horizon
    resid_sd = float(np.std(x[1:] - np.asarray(fit["fitted"])[:-1] if method == "ses" else x - np.asarray(fit["fitted"])[: len(x)], ddof=1))
    return {"forecast": fc, "lower_80": [v - 1.28 * resid_sd for v in fc], "upper_80": [v + 1.28 * resid_sd for v in fc],
            "method": method}


def driver_based_budget(drivers: Mapping[str, float], periods: int = 12) -> list[dict[str, float]]:
    """Monthly P&L budget from unit economics drivers.

    Drivers: start_customers, monthly_growth, churn, price, cogs_pct, fixed_costs,
    marketing_pct, hires_per_month, cost_per_hire.
    """
    d = {"monthly_growth": 0.03, "churn": 0.02, "cogs_pct": 0.3, "fixed_costs": 50_000.0, "marketing_pct": 0.1,
         "hires_per_month": 0.0, "cost_per_hire": 8_000.0, **drivers}
    require("start_customers" in d and "price" in d, "start_customers and price drivers are required")
    customers = float(d["start_customers"])
    headcount_cost = 0.0
    rows = []
    for m in range(1, periods + 1):
        customers = customers * (1 + d["monthly_growth"] - d["churn"])
        revenue = customers * d["price"]
        cogs = revenue * d["cogs_pct"]
        marketing = revenue * d["marketing_pct"]
        headcount_cost += d["hires_per_month"] * d["cost_per_hire"]
        opex = d["fixed_costs"] + marketing + headcount_cost
        ebitda = revenue - cogs - opex
        rows.append({"month": m, "customers": customers, "revenue": revenue, "cogs": cogs, "opex": opex, "ebitda": ebitda})
    return rows


def cash_runway_forecast(cash: float, monthly_ebitda: Sequence[float], capex: float = 0.0) -> dict[str, Any]:
    """Months until cash runs out given a monthly EBITDA path."""
    balance = cash
    for i, e in enumerate(monthly_ebitda, start=1):
        balance += e - capex
        if balance < 0:
            return {"runway_months": i, "ending_cash": balance, "runs_out": True}
    return {"runway_months": None, "ending_cash": balance, "runs_out": False}


def kpi_dashboard(actual: Mapping[str, float], target: Mapping[str, float], prior: Optional[Mapping[str, float]] = None,
                  lower_is_better: Iterable[str] = ()) -> list[dict[str, Any]]:
    """KPI status versus target with RAG colouring and period-over-period change."""
    lib = set(lower_is_better)
    out = []
    for k, a in actual.items():
        t = target.get(k)
        status = "n/a"
        attainment = None
        if t:
            attainment = (t / a if k in lib else a / t) if a else 0.0
            status = "green" if attainment >= 1 else "amber" if attainment >= 0.9 else "red"
        out.append({"kpi": k, "actual": a, "target": t, "attainment": attainment, "status": status,
                    "change": pct_change(a, prior[k]) if prior and k in prior else None})
    return out


# =============================================================================
# SECTION 87. MULTI-CURRENCY VALUATION
# =============================================================================


class FXRateBook:
    """Holds spot rates and converts amounts between currencies via a pivot currency."""

    def __init__(self, pivot: str = "USD") -> None:
        self.pivot = pivot.upper()
        self._to_pivot: dict[str, float] = {self.pivot: 1.0}
        self.as_of: Optional[str] = None

    def set_rate(self, pair: str, rate: float) -> None:
        """Register a quote such as ``EURUSD = 1.09`` (base priced in quote)."""
        ensure_positive(rate, "rate")
        base, quote = parse_currency_pair(pair)
        if quote == self.pivot:
            self._to_pivot[base] = rate
        elif base == self.pivot:
            self._to_pivot[quote] = 1.0 / rate
        elif quote in self._to_pivot:
            self._to_pivot[base] = rate * self._to_pivot[quote]
        elif base in self._to_pivot:
            self._to_pivot[quote] = self._to_pivot[base] / rate
        else:
            raise ValidationError(f"cannot link {pair} to pivot {self.pivot}; add a rate involving a known currency")

    def rate(self, from_ccy: str, to_ccy: str) -> float:
        f, t = from_ccy.upper(), to_ccy.upper()
        if f == t:
            return 1.0
        for c in (f, t):
            if c not in self._to_pivot:
                raise NotFoundError(f"no FX rate available for {c}")
        return self._to_pivot[f] / self._to_pivot[t]

    def convert(self, amount: float, from_ccy: str, to_ccy: str) -> float:
        return amount * self.rate(from_ccy, to_ccy)

    @property
    def currencies(self) -> list[str]:
        return sorted(self._to_pivot)

    @classmethod
    def from_provider(cls, provider: MarketDataProvider, pairs: Sequence[str] = ("EURUSD", "GBPUSD", "USDJPY")) -> "FXRateBook":
        book = cls("USD")
        for p in pairs:
            book.set_rate(p, float(provider.get_history(p)["close"].iloc[-1]))
        return book


def multi_currency_valuation(portfolio: Portfolio, fx: FXRateBook, base_currency: Optional[str] = None) -> dict[str, Any]:
    """Value holdings quoted in different currencies in one base currency."""
    base = (base_currency or portfolio.base_currency).upper()
    rows = []
    total = fx.convert(portfolio.cash, portfolio.base_currency, base)
    by_ccy: dict[str, float] = defaultdict(float)
    by_ccy[portfolio.base_currency] += total
    for h in portfolio.holdings:
        value_base = fx.convert(h.market_value, h.currency, base)
        total += value_base
        by_ccy[h.currency] += value_base
        rows.append({"symbol": h.symbol, "currency": h.currency, "local_value": h.market_value,
                     "fx_rate": fx.rate(h.currency, base), "base_value": value_base})
    return {"base_currency": base, "total_value": total, "positions": rows,
            "currency_weights": {k: v / total for k, v in by_ccy.items()} if total else {}}


def fx_translation_pnl(local_value_start: float, local_value_end: float, fx_start: float, fx_end: float) -> dict[str, float]:
    """Split base-currency P&L into local asset and FX translation components."""
    base_start = local_value_start * fx_start
    base_end = local_value_end * fx_end
    local = (local_value_end - local_value_start) * fx_start
    fx_effect = local_value_end * (fx_end - fx_start)
    return {"total_pnl": base_end - base_start, "local_pnl": local, "fx_pnl": fx_effect}


# =============================================================================
# SECTION 88. WATCHLISTS AND ALERT RULES
# =============================================================================


class AlertOperator(str, enum.Enum):
    GT = ">"
    GE = ">="
    LT = "<"
    LE = "<="
    CROSSES_ABOVE = "crosses_above"
    CROSSES_BELOW = "crosses_below"
    PCT_CHANGE_ABOVE = "pct_change_above"
    PCT_CHANGE_BELOW = "pct_change_below"


ALERT_METRICS = ("price", "change_1d", "rsi_14", "volatility_30d", "volume_ratio", "distance_from_high",
                 "sma_50", "sma_200", "drawdown")


@dataclass
class AlertRule(ResultBase):
    rule_id: str
    owner_id: str
    symbol: str
    metric: str
    operator: AlertOperator
    threshold: float
    reference_metric: Optional[str] = None
    cooldown_minutes: int = 240
    active: bool = True
    note: str = ""
    last_triggered: Optional[str] = None

    def describe(self) -> str:
        target = self.reference_metric or f"{self.threshold:g}"
        return f"{self.symbol} {self.metric.replace('_', ' ')} {AlertOperator(self.operator).value.replace('_', ' ')} {target}"


def metric_snapshot(ohlcv: pd.DataFrame) -> dict[str, list[float]]:
    """Last two values of every alertable metric (for crossing detection)."""
    f = ohlc_frame(ohlcv)
    c = f["close"].to_numpy(float)
    require(len(c) >= 30, "at least 30 bars are needed to evaluate alerts")
    r = simple_returns(c)
    vol = rolling_volatility(r, 21)
    rel = relative_volume(f["volume"].to_numpy(float)) if f["volume"].sum() > 0 else np.full(len(c), np.nan)
    hi = pd.Series(c).rolling(252, min_periods=1).max().to_numpy()
    s50, s200 = sma(c, min(50, len(c))), sma(c, min(200, len(c)))
    rs = rsi(c)
    dd = c / np.maximum.accumulate(c) - 1

    def last2(arr: np.ndarray) -> list[float]:
        return [float(arr[-2]), float(arr[-1])]

    chg = np.concatenate([[np.nan], r])
    return {"price": last2(c), "change_1d": last2(chg), "rsi_14": last2(rs), "volatility_30d": last2(np.concatenate([[np.nan], vol])),
            "volume_ratio": last2(rel), "distance_from_high": last2(c / hi - 1), "sma_50": last2(s50), "sma_200": last2(s200),
            "drawdown": last2(dd)}


def evaluate_rule(rule: AlertRule, snapshot: Mapping[str, list[float]]) -> tuple[bool, float]:
    """Return (triggered, current value) for a rule against a metric snapshot."""
    require(rule.metric in snapshot, f"unknown alert metric '{rule.metric}'")
    prev, curr = snapshot[rule.metric]
    if rule.reference_metric:
        require(rule.reference_metric in snapshot, f"unknown reference metric '{rule.reference_metric}'")
        ref_prev, ref_curr = snapshot[rule.reference_metric]
    else:
        ref_prev = ref_curr = rule.threshold
    op = AlertOperator(rule.operator)
    if not math.isfinite(curr):
        return False, curr
    checks = {
        AlertOperator.GT: lambda: curr > ref_curr,
        AlertOperator.GE: lambda: curr >= ref_curr,
        AlertOperator.LT: lambda: curr < ref_curr,
        AlertOperator.LE: lambda: curr <= ref_curr,
        AlertOperator.CROSSES_ABOVE: lambda: math.isfinite(prev) and prev <= ref_prev and curr > ref_curr,
        AlertOperator.CROSSES_BELOW: lambda: math.isfinite(prev) and prev >= ref_prev and curr < ref_curr,
        AlertOperator.PCT_CHANGE_ABOVE: lambda: math.isfinite(prev) and prev != 0 and curr / prev - 1 > rule.threshold,
        AlertOperator.PCT_CHANGE_BELOW: lambda: math.isfinite(prev) and prev != 0 and curr / prev - 1 < rule.threshold,
    }
    return bool(checks[op]()), curr


class AlertEngine:
    """Stores user alert rules and evaluates them against market data."""

    def __init__(self, provider: Optional[MarketDataProvider] = None,
                 notifier: Optional[NotificationService] = None) -> None:
        self.provider = provider or get_market_data_provider()
        self.notifier = notifier
        self._rules: dict[str, AlertRule] = {}

    def add_rule(self, owner_id: str, symbol: str, metric: str, operator: Union[AlertOperator, str], threshold: float = 0.0,
                 *, reference_metric: Optional[str] = None, note: str = "", cooldown_minutes: int = 240) -> AlertRule:
        require(metric in ALERT_METRICS, f"unknown metric '{metric}'", allowed=list(ALERT_METRICS))
        if reference_metric is not None:
            require(reference_metric in ALERT_METRICS, f"unknown reference metric '{reference_metric}'")
        owner_rules = [r for r in self._rules.values() if r.owner_id == owner_id]
        require(len(owner_rules) < 200, "alert rule limit reached (200 per user)")
        rule = AlertRule(str(uuid.uuid4()), owner_id, symbol.upper(), metric, AlertOperator(operator), float(threshold),
                         reference_metric, cooldown_minutes, True, note[:280])
        self._rules[rule.rule_id] = rule
        return rule

    def remove_rule(self, rule_id: str, owner_id: str) -> None:
        rule = self._rules.get(rule_id)
        if rule is None or rule.owner_id != owner_id:
            raise NotFoundError("alert rule not found")
        del self._rules[rule_id]

    def rules(self, owner_id: Optional[str] = None) -> list[AlertRule]:
        return [r for r in self._rules.values() if owner_id is None or r.owner_id == owner_id]

    def run(self, now: Optional[_dt.datetime] = None) -> list[dict[str, Any]]:
        ts = now or _dt.datetime.now(_dt.timezone.utc)
        fired = []
        snapshots: dict[str, dict[str, list[float]]] = {}
        for rule in self._rules.values():
            if not rule.active:
                continue
            if rule.last_triggered:
                last = _dt.datetime.fromisoformat(rule.last_triggered)
                if ts - last < _dt.timedelta(minutes=rule.cooldown_minutes):
                    continue
            if rule.symbol not in snapshots:
                try:
                    snapshots[rule.symbol] = metric_snapshot(self.provider.get_history(rule.symbol))
                except (NotFoundError, InsufficientDataError, ValidationError) as exc:
                    logger.debug("alert data unavailable for %s: %s", rule.symbol, exc)
                    continue
            triggered, value = evaluate_rule(rule, snapshots[rule.symbol])
            if triggered:
                rule.last_triggered = ts.isoformat()
                event = {"rule_id": rule.rule_id, "owner_id": rule.owner_id, "symbol": rule.symbol,
                         "description": rule.describe(), "value": value, "triggered_at": rule.last_triggered}
                fired.append(event)
                if self.notifier:
                    self.notifier.notify(rule.owner_id, f"Alert: {rule.symbol}", f"{rule.describe()} (now {value:,.4g})",
                                         category="alerts", priority=NotificationPriority.HIGH, data=event)
        return fired


@dataclass
class Watchlist(ResultBase):
    watchlist_id: str
    owner_id: str
    name: str
    symbols: list[str]
    created_at: str

    def add(self, symbol: str) -> None:
        s = symbol.upper()
        require(re.fullmatch(r"[A-Z0-9.\-^=]{1,15}", s) is not None, f"invalid symbol '{symbol}'")
        if s not in self.symbols:
            require(len(self.symbols) < 500, "watchlist is full (500 symbols)")
            self.symbols.append(s)

    def remove(self, symbol: str) -> None:
        self.symbols = [x for x in self.symbols if x != symbol.upper()]


def watchlist_overview(watchlist: Watchlist, provider: Optional[MarketDataProvider] = None) -> list[dict[str, Any]]:
    """Quote, momentum and technical summary for every symbol on a watchlist."""
    prov = provider or get_market_data_provider()
    rows = []
    for sym in watchlist.symbols:
        try:
            hist = prov.get_history(sym)
            snap = analyze_equity(sym, hist)
            rows.append({"symbol": sym, "price": snap.last_price, "change_1d": snap.change_1d,
                         "change_1m": snap.change_1m, "rsi_14": snap.rsi_14, "trend": snap.trend,
                         "volatility_30d": snap.volatility_30d, "signals": snap.signals[:3]})
        except (NotFoundError, InsufficientDataError, ValidationError) as exc:
            rows.append({"symbol": sym, "error": str(exc)})
    return rows


# =============================================================================
# SECTION 89. DATA IMPORT, EXPORT AND SCHEMA VALIDATION
# =============================================================================


@dataclass
class FieldSpec:
    name: str
    kind: type
    required: bool = True
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Optional[Sequence[Any]] = None
    pattern: Optional[str] = None


def validate_record(record: Mapping[str, Any], schema: Sequence[FieldSpec]) -> list[str]:
    """Validate one mapping against a light schema; returns error messages."""
    errors = []
    for spec in schema:
        if spec.name not in record or record[spec.name] in (None, ""):
            if spec.required:
                errors.append(f"{spec.name}: required")
            continue
        value = record[spec.name]
        try:
            if spec.kind is float:
                value = _coerce_amount(value)
            elif spec.kind is int:
                value = int(value)
            elif spec.kind is str:
                value = str(value)
        except (ValueError, ValidationError):
            errors.append(f"{spec.name}: expected {spec.kind.__name__}")
            continue
        if spec.minimum is not None and value < spec.minimum:
            errors.append(f"{spec.name}: below minimum {spec.minimum}")
        if spec.maximum is not None and value > spec.maximum:
            errors.append(f"{spec.name}: above maximum {spec.maximum}")
        if spec.choices is not None and value not in spec.choices:
            errors.append(f"{spec.name}: must be one of {list(spec.choices)}")
        if spec.pattern is not None and not re.fullmatch(spec.pattern, str(value)):
            errors.append(f"{spec.name}: invalid format")
    return errors


HOLDING_SCHEMA: list[FieldSpec] = [
    FieldSpec("symbol", str, pattern=r"[A-Za-z0-9.\-^=]{1,15}"),
    FieldSpec("quantity", float),
    FieldSpec("price", float, minimum=0.0),
    FieldSpec("asset_class", str, required=False,
              choices=("equity", "fixed_income", "commodity", "crypto", "fx", "real_assets", "cash", "credit")),
    FieldSpec("sector", str, required=False),
    FieldSpec("country", str, required=False, pattern=r"[A-Za-z]{2,3}"),
    FieldSpec("currency", str, required=False, pattern=r"[A-Za-z]{3}"),
    FieldSpec("cost_basis", float, required=False, minimum=0.0),
]


def parse_csv_text(text: str, *, max_rows: int = 100_000) -> list[dict[str, str]]:
    """Parse CSV text (from an upload) into dict rows with normalised headers."""
    import csv
    import io

    require(bool(text and text.strip()), "CSV is empty")
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    require(reader.fieldnames is not None, "CSV has no header row")
    rows = []
    for i, row in enumerate(reader):
        if i >= max_rows:
            raise ValidationError(f"CSV exceeds {max_rows} rows")
        rows.append({re.sub(r"\s+", "_", (k or "").strip().lower()): (v or "").strip() for k, v in row.items()})
    return rows


def import_holdings_csv(text: str, portfolio_name: str = "Imported") -> dict[str, Any]:
    """Build a portfolio from a holdings CSV, reporting row-level errors."""
    rows = parse_csv_text(text)
    portfolio = Portfolio(portfolio_name)
    errors = []
    for i, row in enumerate(rows, start=2):
        if row.get("symbol", "").upper() == "CASH":
            portfolio.cash += _coerce_amount(row.get("quantity") or row.get("value") or 0)
            continue
        problems = validate_record(row, HOLDING_SCHEMA)
        if problems:
            errors.append({"line": i, "errors": problems})
            continue
        portfolio.add(Holding(symbol=row["symbol"].upper(), quantity=_coerce_amount(row["quantity"]),
                              price=_coerce_amount(row["price"]), asset_class=row.get("asset_class") or "equity",
                              sector=row.get("sector") or "unclassified", country=(row.get("country") or "US").upper(),
                              currency=(row.get("currency") or "USD").upper(),
                              cost_basis=_coerce_amount(row["cost_basis"]) if row.get("cost_basis") else None))
    return {"portfolio": portfolio, "imported": len(portfolio.holdings), "errors": errors, "rows": len(rows)}


def import_statements_csv(text: str, ticker: str, name: str = "") -> CompanyFinancials:
    """Import statements from a long CSV with columns period, statement, item, value."""
    rows = parse_csv_text(text)
    require(bool(rows) and {"period", "statement", "item", "value"} <= set(rows[0]),
            "CSV must have period, statement, item and value columns")
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: {"income": {}, "balance": {}, "cash_flow": {}})
    prices: dict[str, float] = {}
    for r in rows:
        stmt = r["statement"].lower().replace(" ", "_")
        stmt = {"is": "income", "income_statement": "income", "bs": "balance", "balance_sheet": "balance",
                "cf": "cash_flow", "cashflow": "cash_flow", "cash_flow_statement": "cash_flow"}.get(stmt, stmt)
        if stmt == "market" and r["item"].lower() in {"share_price", "price"}:
            prices[r["period"]] = _coerce_amount(r["value"])
            continue
        require(stmt in {"income", "balance", "cash_flow"}, f"unknown statement '{r['statement']}'")
        grouped[r["period"]][stmt][r["item"]] = r["value"]
    payload = {"ticker": ticker, "name": name, "periods": [
        {"period": p, **stmts, "share_price": prices.get(p, 0.0)} for p, stmts in grouped.items()]}
    return CompanyFinancials.from_dict(payload)


def export_holdings_csv(portfolio: Portfolio) -> str:
    """Export holdings (and cash) as CSV."""
    rows = [{"symbol": h.symbol, "quantity": h.quantity, "price": h.price, "market_value": h.market_value,
             "asset_class": h.asset_class, "sector": h.sector, "country": h.country, "currency": h.currency,
             "cost_basis": h.cost_basis} for h in portfolio.holdings]
    rows.append({"symbol": "CASH", "quantity": portfolio.cash, "price": 1.0, "market_value": portfolio.cash})
    return rows_to_csv(rows)


def returns_from_csv(text: str, date_column: str = "date") -> pd.DataFrame:
    """Parse a wide CSV of prices (date + one column per asset) into a returns frame."""
    rows = parse_csv_text(text)
    frame = pd.DataFrame(rows)
    require(date_column in frame.columns, f"missing '{date_column}' column")
    frame.index = pd.to_datetime(frame.pop(date_column))
    frame = frame.apply(pd.to_numeric, errors="coerce").sort_index().dropna(how="all")
    return frame.pct_change().iloc[1:].dropna(how="any")


# =============================================================================
# SECTION 90. COPULAS AND DEPENDENCE
# =============================================================================


def pseudo_observations(data: Any) -> np.ndarray:
    """Rank-transform each column to (0, 1) uniforms."""
    x = as_matrix(data, "data", min_rows=5)
    return np.column_stack([sstats.rankdata(x[:, j]) / (len(x) + 1) for j in range(x.shape[1])])


def fit_gaussian_copula(data: Any) -> dict[str, Any]:
    """Gaussian copula correlation from normal scores."""
    u = pseudo_observations(data)
    z = sstats.norm.ppf(u)
    corr = np.corrcoef(z, rowvar=False)
    return {"family": "gaussian", "correlation": np.atleast_2d(corr).tolist()}


def fit_student_t_copula(data: Any, dof_grid: Sequence[float] = (2.5, 3, 4, 5, 7, 10, 15, 30)) -> dict[str, Any]:
    """t copula: correlation via Kendall's tau, degrees of freedom by profile likelihood."""
    x = as_matrix(data, "data", min_rows=20)
    p = x.shape[1]
    tau = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            tau[i, j] = tau[j, i] = sstats.kendalltau(x[:, i], x[:, j])[0]
    rho = nearest_psd(np.sin(np.pi * tau / 2))
    d = np.sqrt(np.diag(rho))
    rho = rho / np.outer(d, d)
    u = pseudo_observations(x)
    best = (None, -np.inf)
    inv = np.linalg.inv(rho)
    logdet = np.linalg.slogdet(rho)[1]
    for nu in dof_grid:
        t = sstats.t.ppf(u, nu)
        quad = np.einsum("ij,jk,ik->i", t, inv, t)
        ll_joint = (math.lgamma((nu + p) / 2) - math.lgamma(nu / 2) - p / 2 * math.log(nu * math.pi) - 0.5 * logdet
                    - (nu + p) / 2 * np.log1p(quad / nu))
        ll_marg = sstats.t.logpdf(t, nu).sum(axis=1)
        ll = float(np.sum(ll_joint - ll_marg))
        if ll > best[1]:
            best = (nu, ll)
    return {"family": "student_t", "correlation": rho.tolist(), "dof": best[0], "log_likelihood": best[1]}


def simulate_copula(params: Mapping[str, Any], n: int, seed: Optional[int] = None) -> np.ndarray:
    """Draw uniforms from a fitted Gaussian or t copula."""
    rng = np.random.default_rng(seed)
    corr = np.asarray(params["correlation"], dtype=float)
    chol = np.linalg.cholesky(nearest_psd(corr) + 1e-12 * np.eye(len(corr)))
    z = rng.standard_normal((n, len(corr))) @ chol.T
    if params["family"] == "gaussian":
        return sstats.norm.cdf(z)
    nu = float(params["dof"])
    w = np.sqrt(nu / rng.chisquare(nu, n))
    return sstats.t.cdf(z * w[:, None], nu)


def tail_dependence(data: Any, quantile: float = 0.05) -> dict[str, float]:
    """Empirical lower and upper tail dependence coefficients for two series."""
    u = pseudo_observations(data)
    require(u.shape[1] == 2, "tail dependence needs exactly two series")
    lower = float(np.mean((u[:, 0] <= quantile) & (u[:, 1] <= quantile)) / quantile)
    upper = float(np.mean((u[:, 0] >= 1 - quantile) & (u[:, 1] >= 1 - quantile)) / quantile)
    return {"lower": lower, "upper": upper, "asymmetry": lower - upper}


def t_copula_tail_dependence(rho: float, dof: float) -> float:
    """Theoretical tail dependence coefficient of a bivariate t copula."""
    return float(2 * sstats.t.cdf(-math.sqrt((dof + 1) * (1 - rho) / (1 + rho)), dof + 1))


def copula_portfolio_var(returns: Any, weights: ArrayLike, *, family: str = "student_t", confidence: float = 0.99,
                         simulations: int = 20_000, seed: Optional[int] = None) -> dict[str, float]:
    """Portfolio VaR from a copula with empirical marginals (captures joint tail risk)."""
    x = as_matrix(returns, "returns", min_rows=50)
    w = as_array(weights, "weights")
    require(len(w) == x.shape[1], "weights must match the number of assets")
    params = fit_student_t_copula(x) if family == "student_t" else fit_gaussian_copula(x)
    u = simulate_copula(params, simulations, seed)
    sims = np.column_stack([np.quantile(x[:, j], u[:, j]) for j in range(x.shape[1])])
    port = sims @ w
    q = float(np.quantile(port, 1 - confidence))
    return {"var": -q, "expected_shortfall": -float(port[port <= q].mean()), "family": family,
            "dof": params.get("dof")}


# =============================================================================
# SECTION 91. VOLATILITY SURFACE
# =============================================================================


@dataclass
class OptionQuote(ResultBase):
    strike: float
    expiry_years: float
    price: float
    option_type: OptionType = OptionType.CALL
    bid: Optional[float] = None
    ask: Optional[float] = None


def implied_vol_surface(quotes: Sequence[OptionQuote], spot: float, rate: float, dividend: float = 0.0) -> pd.DataFrame:
    """Implied volatility for every quote (rows: expiry, strike) skipping unsolvable prices."""
    rows = []
    for q in quotes:
        price = q.price if q.bid is None or q.ask is None else (q.bid + q.ask) / 2
        try:
            iv = implied_volatility(price, spot, q.strike, q.expiry_years, rate, q.option_type, dividend)
        except (ValidationError, ConvergenceError):
            continue
        fwd = spot * math.exp((rate - dividend) * q.expiry_years)
        rows.append({"expiry": q.expiry_years, "strike": q.strike, "moneyness": math.log(q.strike / fwd),
                     "implied_vol": iv, "total_variance": iv**2 * q.expiry_years})
    require(bool(rows), "no quote produced an implied volatility")
    return pd.DataFrame(rows).sort_values(["expiry", "strike"]).reset_index(drop=True)


def svi_total_variance(k: ArrayLike, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """Raw SVI parameterisation of total implied variance w(k)."""
    kk = as_array(k, "k")
    return a + b * (rho * (kk - m) + np.sqrt((kk - m) ** 2 + sigma**2))


def fit_svi_slice(log_moneyness: ArrayLike, total_variance: ArrayLike) -> dict[str, float]:
    """Fit one expiry slice of the SVI smile by bounded least squares."""
    k = as_array(log_moneyness, "log_moneyness", min_length=5)
    w = as_array(total_variance, "total_variance", min_length=5)

    def loss(p: np.ndarray) -> float:
        a, b, rho, m, sig = p
        fit = svi_total_variance(k, a, b, rho, m, sig)
        penalty = 1e3 * max(0.0, -(a + b * sig * math.sqrt(1 - rho**2)))  # keep minimum variance positive
        return float(np.sum((fit - w) ** 2)) + penalty

    x0 = [max(w.min() * 0.5, 1e-4), 0.1, -0.3, 0.0, 0.1]
    bounds = [(-1.0, 1.0), (1e-6, 5.0), (-0.999, 0.999), (-2.0, 2.0), (1e-4, 3.0)]
    res = sopt.minimize(loss, x0, bounds=bounds, method="L-BFGS-B")
    a, b, rho, m, sig = res.x
    rmse = math.sqrt(float(np.mean((svi_total_variance(k, *res.x) - w) ** 2)))
    return {"a": float(a), "b": float(b), "rho": float(rho), "m": float(m), "sigma": float(sig), "rmse": rmse,
            "butterfly_arbitrage_free_wing": bool(b * (1 + abs(rho)) <= 4)}


def smile_metrics(surface: pd.DataFrame, expiry: float) -> dict[str, float]:
    """ATM vol, 25-delta style skew proxy and convexity from one expiry slice."""
    sl = surface[np.isclose(surface["expiry"], expiry)].sort_values("moneyness")
    require(len(sl) >= 3, "need at least three strikes for smile metrics")
    k = sl["moneyness"].to_numpy()
    v = sl["implied_vol"].to_numpy()
    coeffs = np.polyfit(k, v, 2)
    atm = float(np.polyval(coeffs, 0.0))
    return {"atm_vol": atm, "skew": float(coeffs[1]), "convexity": float(2 * coeffs[0]),
            "put_wing_vol": float(np.polyval(coeffs, -0.1)), "call_wing_vol": float(np.polyval(coeffs, 0.1)),
            "risk_reversal_10": float(np.polyval(coeffs, 0.1) - np.polyval(coeffs, -0.1))}


def interpolate_surface(surface: pd.DataFrame, expiry: float, moneyness: float) -> float:
    """Implied vol at (expiry, log-moneyness): linear in total variance across expiries."""
    expiries = sorted(surface["expiry"].unique())
    def vol_at(t: float) -> float:
        sl = surface[np.isclose(surface["expiry"], t)].sort_values("moneyness")
        return linear_interpolate(moneyness, sl["moneyness"].tolist(), sl["implied_vol"].tolist())
    if expiry <= expiries[0]:
        return vol_at(expiries[0])
    if expiry >= expiries[-1]:
        return vol_at(expiries[-1])
    idx = bisect.bisect_left(expiries, expiry)
    t0, t1 = expiries[idx - 1], expiries[idx]
    w0, w1 = vol_at(t0) ** 2 * t0, vol_at(t1) ** 2 * t1
    w = w0 + (w1 - w0) * (expiry - t0) / (t1 - t0)
    return math.sqrt(max(w, 0) / expiry)


def calendar_arbitrage_check(surface: pd.DataFrame) -> list[dict[str, float]]:
    """Total variance must not decrease with maturity at fixed moneyness."""
    violations = []
    expiries = sorted(surface["expiry"].unique())
    grid = np.linspace(surface["moneyness"].min(), surface["moneyness"].max(), 11)
    for t0, t1 in zip(expiries, expiries[1:]):
        for k in grid:
            w0 = interpolate_surface(surface, t0, k) ** 2 * t0
            w1 = interpolate_surface(surface, t1, k) ** 2 * t1
            if w1 < w0 - 1e-8:
                violations.append({"moneyness": float(k), "expiry_short": t0, "expiry_long": t1, "gap": w0 - w1})
    return violations


def variance_swap_strike(surface: pd.DataFrame, expiry: float, points: int = 101) -> float:
    """Fair variance strike from the smile (log-contract replication approximation)."""
    sl = surface[np.isclose(surface["expiry"], expiry)]
    require(len(sl) >= 3, "need a smile to replicate the variance swap")
    k = np.linspace(sl["moneyness"].min(), sl["moneyness"].max(), points)
    vols = np.array([linear_interpolate(x, sl.sort_values("moneyness")["moneyness"].tolist(),
                                        sl.sort_values("moneyness")["implied_vol"].tolist()) for x in k])
    weights = sstats.norm.pdf(k, 0, max(float(np.median(vols)) * math.sqrt(expiry), 1e-4))
    return float(math.sqrt(np.sum(weights * vols**2) / np.sum(weights)))


# =============================================================================
# SECTION 92. MACROECONOMIC ANALYTICS
# =============================================================================


def yield_curve_signals(yields: Mapping[float, float]) -> dict[str, Any]:
    """Slope, curvature and inversion flags of a sovereign yield curve."""
    tenors = sorted(yields)
    require(len(tenors) >= 3, "need at least three tenors")
    y = lambda t: linear_interpolate(t, tenors, [yields[x] for x in tenors])  # noqa: E731
    slope_10_2 = y(10) - y(2)
    slope_10_3m = y(10) - y(0.25)
    curvature = 2 * y(5) - y(2) - y(10)
    return {"slope_10y_2y": slope_10_2, "slope_10y_3m": slope_10_3m, "curvature": curvature,
            "inverted_10_2": slope_10_2 < 0, "inverted_10_3m": slope_10_3m < 0,
            "shape": "inverted" if slope_10_2 < 0 else "flat" if slope_10_2 < 0.0025 else "normal"}


def recession_probability_from_spread(term_spread: float, intercept: float = -0.5333, slope: float = -0.6330) -> float:
    """12-month recession probability from the 10y-3m spread (probit, NY Fed style coefficients).

    ``term_spread`` is in decimal (0.01 = 100bp); coefficients use percent units.
    """
    return float(sstats.norm.cdf(intercept + slope * term_spread * 100))


def taylor_rule_rate(neutral_real_rate: float, inflation: float, inflation_target: float, output_gap: float,
                     inflation_weight: float = 0.5, output_weight: float = 0.5) -> float:
    """Taylor (1993) policy rate prescription."""
    return neutral_real_rate + inflation + inflation_weight * (inflation - inflation_target) + output_weight * output_gap


def breakeven_inflation(nominal_yield: float, real_yield: float) -> float:
    """Exact breakeven inflation from nominal and inflation-linked yields."""
    return (1 + nominal_yield) / (1 + real_yield) - 1


def okun_output_gap(unemployment: float, natural_rate: float, coefficient: float = 2.0) -> float:
    """Output gap implied by Okun's law."""
    return -coefficient * (unemployment - natural_rate)


def phillips_curve_fit(unemployment: ArrayLike, inflation: ArrayLike) -> dict[str, float]:
    """Linear Phillips curve fit inflation = a + b * unemployment."""
    u = as_array(unemployment, "unemployment", min_length=5)
    p = as_array(inflation, "inflation", min_length=5)
    res = ols(p, u.reshape(-1, 1), names=["unemployment"], keep_residuals=False)
    return {"intercept": res.coefficients["const"], "slope": res.coefficients["unemployment"],
            "r_squared": res.r_squared, "implied_nairu_at_2pct": safe_divide(0.02 - res.coefficients["const"],
                                                                              res.coefficients["unemployment"])}


def leading_indicator_composite(indicators: Mapping[str, ArrayLike], weights: Optional[Mapping[str, float]] = None,
                                smoothing: int = 3) -> dict[str, Any]:
    """Composite leading indicator from standardised, smoothed component series."""
    require(bool(indicators), "no indicators supplied")
    w = weights or {k: 1.0 for k in indicators}
    n = min(len(v) for v in indicators.values())
    comp = np.zeros(n)
    for k, series in indicators.items():
        s = as_array(series, k)[-n:]
        comp += w.get(k, 0.0) * zscore(pd.Series(s).rolling(smoothing, min_periods=1).mean().to_numpy())
    comp /= sum(abs(x) for x in w.values())
    momentum = float(comp[-1] - comp[-min(6, n)])
    phase = ("expansion" if comp[-1] > 0 and momentum > 0 else "slowdown" if comp[-1] > 0
             else "recovery" if momentum > 0 else "contraction")
    return {"composite": comp.tolist(), "latest": float(comp[-1]), "six_period_change": momentum, "phase": phase}


def real_interest_rate(nominal: float, expected_inflation: float) -> float:
    return real_rate(nominal, expected_inflation)


def macro_asset_class_tilts(phase: str) -> dict[str, str]:
    """Stylised asset class tilts by business cycle phase (educational heuristics)."""
    table = {
        "expansion": {"equity": "overweight", "credit": "overweight", "government_bonds": "underweight",
                      "commodities": "neutral", "cash": "underweight"},
        "slowdown": {"equity": "neutral", "credit": "underweight", "government_bonds": "overweight",
                     "commodities": "overweight", "cash": "neutral"},
        "contraction": {"equity": "underweight", "credit": "underweight", "government_bonds": "overweight",
                        "commodities": "underweight", "cash": "overweight"},
        "recovery": {"equity": "overweight", "credit": "overweight", "government_bonds": "neutral",
                     "commodities": "neutral", "cash": "underweight"},
    }
    require(phase in table, f"unknown phase '{phase}'", allowed=sorted(table))
    return table[phase]


# =============================================================================
# SECTION 93. INDEX CONSTRUCTION
# =============================================================================


@dataclass
class IndexConstituent(ResultBase):
    symbol: str
    price: float
    shares_outstanding: float
    free_float: float = 1.0
    sector: str = "unclassified"
    dividend_per_share: float = 0.0

    @property
    def float_market_cap(self) -> float:
        return self.price * self.shares_outstanding * self.free_float


def index_weights(constituents: Sequence[IndexConstituent], method: str = "float_cap", *, cap: Optional[float] = None,
                  max_iterations: int = 100) -> dict[str, float]:
    """Constituent weights: float_cap, equal, price (Dow style) or fundamental-free sqrt cap, with optional capping."""
    require(len(constituents) >= 1, "index has no constituents")
    if method == "float_cap":
        raw = np.array([c.float_market_cap for c in constituents])
    elif method == "equal":
        raw = np.ones(len(constituents))
    elif method == "price":
        raw = np.array([c.price for c in constituents])
    elif method == "sqrt_cap":
        raw = np.sqrt([c.float_market_cap for c in constituents])
    else:
        raise ValidationError(f"unknown weighting method '{method}'")
    w = raw / raw.sum()
    if cap is not None:
        require(cap * len(w) >= 1, "cap too low for the number of constituents")
        for _ in range(max_iterations):
            over = w > cap + 1e-12
            if not over.any():
                break
            excess = float((w[over] - cap).sum())
            w[over] = cap
            under = ~over
            w[under] += excess * w[under] / w[under].sum()
    return {c.symbol: float(x) for c, x in zip(constituents, w)}


class PriceIndex:
    """Divisor-based capitalisation index with continuity through constituent changes."""

    def __init__(self, constituents: Sequence[IndexConstituent], base_value: float = 1000.0) -> None:
        self.constituents = {c.symbol: c for c in constituents}
        self.divisor = self._market_value() / base_value
        self.history: list[float] = [base_value]

    def _market_value(self) -> float:
        return float(sum(c.float_market_cap for c in self.constituents.values()))

    @property
    def level(self) -> float:
        return self._market_value() / self.divisor

    def update_prices(self, prices: Mapping[str, float]) -> float:
        for sym, p in prices.items():
            if sym in self.constituents:
                self.constituents[sym].price = ensure_positive(p, f"price of {sym}")
        self.history.append(self.level)
        return self.level

    def replace(self, remove_symbol: str, new: IndexConstituent) -> None:
        """Swap a constituent while keeping the index level unchanged (divisor adjustment)."""
        require(remove_symbol in self.constituents, f"{remove_symbol} is not in the index")
        before = self.level
        del self.constituents[remove_symbol]
        self.constituents[new.symbol] = new
        self.divisor = self._market_value() / before

    def apply_share_change(self, symbol: str, new_shares: float) -> None:
        before = self.level
        self.constituents[symbol].shares_outstanding = new_shares
        self.divisor = self._market_value() / before


def index_turnover(old_weights: Mapping[str, float], new_weights: Mapping[str, float]) -> float:
    """One-way turnover between two weight sets."""
    keys = set(old_weights) | set(new_weights)
    return 0.5 * sum(abs(new_weights.get(k, 0.0) - old_weights.get(k, 0.0)) for k in keys)


def selection_with_buffer(ranked_symbols: Sequence[str], current: Iterable[str], size: int, buffer: int = 5) -> list[str]:
    """Index selection with a buffer zone: incumbents survive if ranked within size + buffer."""
    incumbents = set(current)
    keep = [s for s in ranked_symbols[: size + buffer] if s in incumbents][:size]
    for s in ranked_symbols:
        if len(keep) >= size:
            break
        if s not in keep:
            keep.append(s)
    return sorted(keep, key=ranked_symbols.index)


def total_return_index_level(price_returns: ArrayLike, dividend_yields: ArrayLike, base: float = 100.0,
                             withholding_tax: float = 0.0) -> np.ndarray:
    """Gross or net total return index from price returns and periodic dividend yields."""
    r = as_array(price_returns, "price_returns")
    d = as_array(dividend_yields, "dividend_yields")
    ensure_same_length(r, d, names=["price_returns", "dividend_yields"])
    return base * np.concatenate([[1.0], np.cumprod(1 + r + d * (1 - withholding_tax))])


# =============================================================================
# SECTION 94. SCREENING ENGINE
# =============================================================================


@dataclass
class ScreenCriterion(ResultBase):
    field: str
    operator: str  # one of > >= < <= == != between in top_pct bottom_pct
    value: Any
    weight: float = 1.0


_SCREEN_OPS = {">", ">=", "<", "<=", "==", "!=", "between", "in", "top_pct", "bottom_pct"}


def _criterion_mask(frame: pd.DataFrame, c: ScreenCriterion) -> pd.Series:
    require(c.operator in _SCREEN_OPS, f"unknown screen operator '{c.operator}'", allowed=sorted(_SCREEN_OPS))
    require(c.field in frame.columns, f"unknown screen field '{c.field}'", available=sorted(frame.columns))
    col = frame[c.field]
    if c.operator == "between":
        lo, hi = c.value
        return col.between(lo, hi)
    if c.operator == "in":
        return col.isin(list(c.value))
    if c.operator in {"top_pct", "bottom_pct"}:
        pct = col.rank(pct=True)
        return pct >= 1 - c.value if c.operator == "top_pct" else pct <= c.value
    ops = {">": col.gt, ">=": col.ge, "<": col.lt, "<=": col.le, "==": col.eq, "!=": col.ne}
    return ops[c.operator](c.value)


def run_screen(universe: pd.DataFrame, criteria: Sequence[ScreenCriterion], *, rank_by: Optional[Sequence[tuple[str, bool]]] = None,
               limit: int = 50) -> pd.DataFrame:
    """Filter a universe (rows = securities) by criteria and rank survivors by a composite score.

    ``rank_by`` holds (field, higher_is_better) pairs combined with equal weights
    using percentile ranks.
    """
    require(isinstance(universe, pd.DataFrame) and not universe.empty, "universe must be a non-empty DataFrame")
    mask = pd.Series(True, index=universe.index)
    for crit in criteria:
        mask &= _criterion_mask(universe, crit).fillna(False)
    result = universe[mask].copy()
    if rank_by and not result.empty:
        score = pd.Series(0.0, index=result.index)
        for field_name, hib in rank_by:
            require(field_name in result.columns, f"unknown ranking field '{field_name}'")
            r = result[field_name].rank(pct=True)
            score += r if hib else 1 - r
        result["score"] = score / len(rank_by) * 100
        result = result.sort_values("score", ascending=False)
    return result.head(limit)


PRESET_SCREENS: dict[str, dict[str, Any]] = {
    "quality_value": {"criteria": [ScreenCriterion("roe", ">", 0.15), ScreenCriterion("debt_to_equity", "<", 1.0),
                                   ScreenCriterion("pe_ratio", "between", (0, 20))],
                      "rank_by": [("roe", True), ("pe_ratio", False), ("fcf_yield", True)]},
    "momentum": {"criteria": [ScreenCriterion("change_3m", ">", 0.0), ScreenCriterion("rsi_14", "<", 75)],
                 "rank_by": [("change_3m", True), ("change_1m", True)]},
    "dividend": {"criteria": [ScreenCriterion("dividend_yield", ">", 0.025), ScreenCriterion("payout_ratio", "<", 0.75)],
                 "rank_by": [("dividend_yield", True), ("payout_ratio", False)]},
    "low_volatility": {"criteria": [ScreenCriterion("volatility_1y", "bottom_pct", 0.3)],
                       "rank_by": [("volatility_1y", False), ("sharpe_1y", True)]},
    "oversold": {"criteria": [ScreenCriterion("rsi_14", "<", 30)], "rank_by": [("rsi_14", False)]},
}


def market_screen_universe(symbols: Sequence[str], provider: Optional[MarketDataProvider] = None) -> pd.DataFrame:
    """Build a technical screening universe from market data."""
    prov = provider or get_market_data_provider()
    rows = []
    for s in symbols:
        try:
            hist = prov.get_history(s)
            snap = analyze_equity(s, hist)
            r = simple_returns(hist["close"].to_numpy(float))[-252:]
            rows.append({"symbol": s.upper(), "price": snap.last_price, "change_1m": snap.change_1m,
                         "change_3m": snap.change_3m, "rsi_14": snap.rsi_14, "volatility_1y": snap.volatility_1y,
                         "distance_from_high": snap.distance_from_high, "sharpe_1y": sharpe_ratio(r),
                         "trend": snap.trend})
        except (NotFoundError, InsufficientDataError, ValidationError):
            continue
    return pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame()


def run_preset_screen(name: str, universe: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    require(name in PRESET_SCREENS, f"unknown preset '{name}'", available=sorted(PRESET_SCREENS))
    preset = PRESET_SCREENS[name]
    usable = [c for c in preset["criteria"] if c.field in universe.columns]
    ranks = [(f, h) for f, h in preset["rank_by"] if f in universe.columns]
    return run_screen(universe, usable, rank_by=ranks or None, limit=limit)


# =============================================================================
# SECTION 95. TAX-LOSS HARVESTING
# =============================================================================


@dataclass
class TaxLot(ResultBase):
    symbol: str
    quantity: float
    cost_per_share: float
    acquired: str

    def holding_days(self, as_of: Union[str, _dt.date]) -> int:
        return (parse_date(as_of) - parse_date(self.acquired)).days


def harvest_candidates(lots: Sequence[TaxLot], prices: Mapping[str, float], as_of: str, *,
                       min_loss: float = 100.0, min_loss_pct: float = 0.05, short_term_rate: float = 0.37,
                       long_term_rate: float = 0.20, recent_purchases: Optional[Mapping[str, str]] = None,
                       wash_sale_days: int = 30) -> list[dict[str, Any]]:
    """Lots with unrealised losses worth harvesting, flagging wash-sale conflicts."""
    out = []
    for lot in lots:
        price = prices.get(lot.symbol)
        if price is None:
            continue
        loss = (price - lot.cost_per_share) * lot.quantity
        loss_pct = price / lot.cost_per_share - 1
        if loss >= -min_loss or loss_pct > -min_loss_pct:
            continue
        days = lot.holding_days(as_of)
        term = "long" if days > 365 else "short"
        rate = long_term_rate if term == "long" else short_term_rate
        wash = False
        if recent_purchases and lot.symbol in recent_purchases:
            wash = abs((parse_date(as_of) - parse_date(recent_purchases[lot.symbol])).days) <= wash_sale_days
        out.append({"symbol": lot.symbol, "acquired": lot.acquired, "quantity": lot.quantity, "loss": loss,
                    "loss_pct": loss_pct, "term": term, "tax_benefit": -loss * rate, "wash_sale_risk": wash})
    return sorted(out, key=lambda r: -r["tax_benefit"])


REPLACEMENT_SECURITIES: dict[str, list[str]] = {
    "SPY": ["IVV", "VOO", "SPLG"], "QQQ": ["QQQM", "VGT"], "IWM": ["VTWO", "SCHA"], "TLT": ["VGLT", "SPTL"],
    "GLD": ["IAU", "GLDM"], "AAPL": ["XLK"], "MSFT": ["XLK"], "NVDA": ["SMH", "SOXX"], "JPM": ["XLF"], "XOM": ["XLE"],
}


def harvest_plan(lots: Sequence[TaxLot], prices: Mapping[str, float], as_of: str, *, realized_gains_ytd: float = 0.0,
                 max_harvest: Optional[float] = None, **kwargs: Any) -> dict[str, Any]:
    """Choose lots to sell to offset gains (and up to 3,000 of ordinary income) avoiding wash sales."""
    cands = [c for c in harvest_candidates(lots, prices, as_of, **kwargs) if not c["wash_sale_risk"]]
    target = (max_harvest if max_harvest is not None else realized_gains_ytd + 3_000.0)
    chosen, harvested = [], 0.0
    for c in cands:
        if harvested >= target:
            break
        chosen.append({**c, "replacement": REPLACEMENT_SECURITIES.get(c["symbol"], [])[:2]})
        harvested += -c["loss"]
    return {"lots_to_sell": chosen, "losses_harvested": harvested,
            "estimated_tax_saving": sum(c["tax_benefit"] for c in chosen),
            "offset_gains": min(harvested, realized_gains_ytd),
            "ordinary_income_offset": min(max(harvested - realized_gains_ytd, 0.0), 3_000.0),
            "carryforward": max(harvested - realized_gains_ytd - 3_000.0, 0.0)}


def capital_gains_summary(realized: Sequence[Mapping[str, Any]], short_term_rate: float = 0.37,
                          long_term_rate: float = 0.20) -> dict[str, float]:
    """Net short- and long-term gains with offsetting rules and estimated tax."""
    st = sum(r["gain"] for r in realized if r.get("term") == "short")
    lt = sum(r["gain"] for r in realized if r.get("term") == "long")
    if st < 0 < lt:
        lt, st = lt + st, 0.0
        if lt < 0:
            st, lt = lt, 0.0
    elif lt < 0 < st:
        st, lt = st + lt, 0.0
        if st < 0:
            lt, st = st, 0.0
    tax = max(st, 0) * short_term_rate + max(lt, 0) * long_term_rate
    net = st + lt
    return {"net_short_term": st, "net_long_term": lt, "net_gain": net, "estimated_tax": tax,
            "deductible_loss": min(-net, 3_000.0) if net < 0 else 0.0}


# =============================================================================
# SECTION 96. ECONOMIC SCENARIO GENERATOR
# =============================================================================


@dataclass
class ESGParameters(ResultBase):
    """Parameters of a joint rates / inflation / equity / credit scenario generator."""

    r0: float = 0.04
    rate_mean_reversion: float = 0.15
    rate_long_run: float = 0.035
    rate_volatility: float = 0.01
    inflation0: float = 0.03
    inflation_mean_reversion: float = 0.3
    inflation_long_run: float = 0.025
    inflation_volatility: float = 0.008
    equity_risk_premium: float = 0.05
    equity_volatility: float = 0.17
    credit_spread0: float = 0.015
    credit_spread_volatility: float = 0.25
    corr_rate_inflation: float = 0.5
    corr_equity_rate: float = -0.2
    corr_equity_spread: float = -0.6


def economic_scenarios(params: Optional[ESGParameters] = None, years: int = 10, steps_per_year: int = 12,
                       scenarios: int = 1_000, seed: Optional[int] = None) -> dict[str, np.ndarray]:
    """Simulate correlated short rates (Vasicek), inflation (OU), equity (GBM) and credit spreads (lognormal)."""
    p = params or ESGParameters()
    rng = np.random.default_rng(seed)
    n = years * steps_per_year
    dt = 1 / steps_per_year
    corr = np.array([[1.0, p.corr_rate_inflation, p.corr_equity_rate, 0.0],
                     [p.corr_rate_inflation, 1.0, 0.0, 0.0],
                     [p.corr_equity_rate, 0.0, 1.0, p.corr_equity_spread],
                     [0.0, 0.0, p.corr_equity_spread, 1.0]])
    chol = np.linalg.cholesky(nearest_psd(corr))
    rates = np.empty((scenarios, n + 1))
    infl = np.empty((scenarios, n + 1))
    equity = np.empty((scenarios, n + 1))
    spread = np.empty((scenarios, n + 1))
    rates[:, 0], infl[:, 0], equity[:, 0], spread[:, 0] = p.r0, p.inflation0, 100.0, p.credit_spread0
    for t in range(n):
        z = rng.standard_normal((scenarios, 4)) @ chol.T
        r = rates[:, t]
        rates[:, t + 1] = r + p.rate_mean_reversion * (p.rate_long_run - r) * dt + p.rate_volatility * math.sqrt(dt) * z[:, 0]
        i = infl[:, t]
        infl[:, t + 1] = i + p.inflation_mean_reversion * (p.inflation_long_run - i) * dt + p.inflation_volatility * math.sqrt(dt) * z[:, 1]
        mu = r + p.equity_risk_premium
        equity[:, t + 1] = equity[:, t] * np.exp((mu - 0.5 * p.equity_volatility**2) * dt + p.equity_volatility * math.sqrt(dt) * z[:, 2])
        spread[:, t + 1] = spread[:, t] * np.exp(-0.5 * p.credit_spread_volatility**2 * dt + p.credit_spread_volatility * math.sqrt(dt) * z[:, 3])
    return {"short_rate": rates, "inflation": infl, "equity_index": equity, "credit_spread": spread,
            "times": np.arange(n + 1) * dt}


def summarize_scenarios(sims: Mapping[str, np.ndarray], percentiles: Sequence[int] = (5, 25, 50, 75, 95)) -> dict[str, Any]:
    """Percentile fan charts and terminal statistics for each simulated variable."""
    out: dict[str, Any] = {}
    for key, arr in sims.items():
        if key == "times":
            continue
        out[key] = {"fan": {f"p{q}": np.percentile(arr, q, axis=0)[:: max(1, arr.shape[1] // 40)].tolist() for q in percentiles},
                    "terminal_mean": float(arr[:, -1].mean()), "terminal_std": float(arr[:, -1].std(ddof=1))}
    eq = sims["equity_index"]
    years = float(sims["times"][-1])
    out["equity_annualized_return_median"] = float(np.median((eq[:, -1] / eq[:, 0]) ** (1 / years) - 1))
    out["probability_negative_rates"] = float((sims["short_rate"][:, -1] < 0).mean())
    return out


def asset_returns_from_scenarios(sims: Mapping[str, np.ndarray], bond_duration: float = 7.0,
                                 credit_duration: float = 5.0) -> dict[str, np.ndarray]:
    """Per-period returns of equities, government bonds, corporate bonds and cash per scenario."""
    dt = float(sims["times"][1] - sims["times"][0])
    r = sims["short_rate"]
    s = sims["credit_spread"]
    eq = sims["equity_index"][:, 1:] / sims["equity_index"][:, :-1] - 1
    gov = r[:, :-1] * dt - bond_duration * np.diff(r, axis=1)
    corp = (r[:, :-1] + s[:, :-1]) * dt - credit_duration * (np.diff(r, axis=1) + np.diff(s, axis=1)) - 0.4 * 0.02 * dt
    cash = r[:, :-1] * dt
    return {"equity": eq, "government_bonds": gov, "corporate_bonds": corp, "cash": cash}


def scenario_portfolio_outcomes(weights: Mapping[str, float], asset_returns: Mapping[str, np.ndarray],
                                inflation: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Distribution of portfolio outcomes (nominal and real) across economic scenarios."""
    keys = list(weights)
    require(all(k in asset_returns for k in keys), "weights reference unknown asset classes")
    w = np.array([weights[k] for k in keys])
    stacked = np.stack([asset_returns[k] for k in keys], axis=-1)
    port = stacked @ w
    wealth = np.cumprod(1 + port, axis=1)
    terminal = wealth[:, -1]
    out = {"median_terminal_wealth": float(np.median(terminal)), "p05_terminal_wealth": float(np.quantile(terminal, 0.05)),
           "p95_terminal_wealth": float(np.quantile(terminal, 0.95)), "probability_of_loss": float((terminal < 1).mean()),
           "median_max_drawdown": float(np.median((wealth / np.maximum.accumulate(wealth, axis=1) - 1).min(axis=1)))}
    if inflation is not None:
        # Inflation is an annualised rate sampled each step; convert with the step count per year.
        steps_per_year = port.shape[1] / max(1, (inflation.shape[1] - 1)) * 12
        price_level = np.cumprod(1 + inflation[:, :-1] / steps_per_year, axis=1)[:, -1]
        real = terminal / price_level
        out["median_real_terminal_wealth"] = float(np.median(real))
        out["probability_real_loss"] = float((real < 1).mean())
    return out


# =============================================================================
# SECTION 97. OPTION STRATEGY ANALYTICS
# =============================================================================


@dataclass
class OptionLeg(ResultBase):
    option_type: str  # call, put or stock
    strike: float
    quantity: float
    expiry_years: float
    volatility: float = 0.2
    premium: Optional[float] = None


def strategy_legs(name: str, spot: float, expiry: float, vol: float, width: float = 0.05) -> list[OptionLeg]:
    """Standard strategy templates around the current spot."""
    k = spot
    w = spot * width
    templates: dict[str, list[OptionLeg]] = {
        "long_call": [OptionLeg("call", k, 1, expiry, vol)],
        "long_put": [OptionLeg("put", k, 1, expiry, vol)],
        "covered_call": [OptionLeg("stock", 0, 1, expiry, vol), OptionLeg("call", k + w, -1, expiry, vol)],
        "protective_put": [OptionLeg("stock", 0, 1, expiry, vol), OptionLeg("put", k - w, 1, expiry, vol)],
        "bull_call_spread": [OptionLeg("call", k, 1, expiry, vol), OptionLeg("call", k + w, -1, expiry, vol)],
        "bear_put_spread": [OptionLeg("put", k, 1, expiry, vol), OptionLeg("put", k - w, -1, expiry, vol)],
        "long_straddle": [OptionLeg("call", k, 1, expiry, vol), OptionLeg("put", k, 1, expiry, vol)],
        "long_strangle": [OptionLeg("call", k + w, 1, expiry, vol), OptionLeg("put", k - w, 1, expiry, vol)],
        "iron_condor": [OptionLeg("put", k - 2 * w, 1, expiry, vol), OptionLeg("put", k - w, -1, expiry, vol),
                        OptionLeg("call", k + w, -1, expiry, vol), OptionLeg("call", k + 2 * w, 1, expiry, vol)],
        "butterfly": [OptionLeg("call", k - w, 1, expiry, vol), OptionLeg("call", k, -2, expiry, vol),
                      OptionLeg("call", k + w, 1, expiry, vol)],
        "collar": [OptionLeg("stock", 0, 1, expiry, vol), OptionLeg("put", k - w, 1, expiry, vol),
                   OptionLeg("call", k + w, -1, expiry, vol)],
    }
    require(name in templates, f"unknown strategy '{name}'", available=sorted(templates))
    return templates[name]


def analyze_option_strategy(legs: Sequence[OptionLeg], spot: float, rate: float = 0.04, *, dividend: float = 0.0,
                            points: int = 121) -> dict[str, Any]:
    """Cost, Greeks, payoff profile, breakevens and probability of profit at expiry (lognormal)."""
    total_cost = 0.0
    greeks = defaultdict(float)
    priced = []
    for leg in legs:
        if leg.option_type == "stock":
            premium = spot
            total_cost += leg.quantity * spot
            greeks["delta"] += leg.quantity
            priced.append({**leg.to_dict(), "premium": spot})
            continue
        g = black_scholes_greeks(spot, leg.strike, leg.expiry_years, rate, leg.volatility, leg.option_type, dividend)
        premium = leg.premium if leg.premium is not None else g.price
        total_cost += leg.quantity * premium
        for name in ("delta", "gamma", "vega", "theta"):
            greeks[name] += leg.quantity * getattr(g, name)
        priced.append({**leg.to_dict(), "premium": premium})
    grid = np.linspace(spot * 0.5, spot * 1.5, points)
    legs_for_payoff = [{"type": "stock" if l["option_type"] == "stock" else l["option_type"], "strike": l["strike"],
                        "quantity": l["quantity"], "premium": l["premium"]} for l in priced]
    payoff = option_strategy_payoff(legs_for_payoff, grid)
    expiry = max(l.expiry_years for l in legs)
    vol = float(np.mean([l.volatility for l in legs]))
    mu = math.log(spot) + (rate - dividend - 0.5 * vol**2) * expiry
    sd = vol * math.sqrt(expiry)
    pnl = np.asarray(payoff["payoff"])
    density = sstats.norm.pdf(np.log(grid), mu, sd) / grid
    density /= np.trapezoid(density, grid)
    pop = float(np.trapezoid(np.where(pnl > 0, density, 0.0), grid))
    expected = float(np.trapezoid(pnl * density, grid))
    return {"legs": priced, "net_debit": total_cost, "greeks": dict(greeks), "max_profit": payoff["max_profit"],
            "max_loss": payoff["max_loss"], "breakevens": payoff["breakevens"], "probability_of_profit": pop,
            "expected_pnl_lognormal": expected, "payoff_curve": {"spot": grid.tolist(), "pnl": pnl.tolist()}}


def volatility_cone_option_signal(implied_vol: float, realized_vols: ArrayLike) -> dict[str, Any]:
    """Compare implied vol with the history of realised vol (rich / cheap options)."""
    rv = as_array(realized_vols, "realized_vols", min_length=10)
    pct = float((rv < implied_vol).mean() * 100)
    return {"implied_vol": implied_vol, "realized_median": float(np.median(rv)), "implied_percentile": pct,
            "signal": "options rich (consider selling premium)" if pct > 80 else
            "options cheap (consider buying premium)" if pct < 20 else "fairly priced"}


# =============================================================================
# SECTION 98. ACTUARIAL AND ANNUITY MATHEMATICS
# =============================================================================


def gompertz_makeham_qx(age: int, a: float = 0.0002, b: float = 0.00003, c: float = 1.1) -> float:
    """One-year death probability from a Gompertz-Makeham force of mortality."""
    mu_integral = a + b * c**age * (c - 1) / math.log(c)
    return float(1 - math.exp(-mu_integral))


def life_table(start_age: int = 0, max_age: int = 120, qx_func: Optional[Callable[[int], float]] = None,
               radix: float = 100_000.0) -> pd.DataFrame:
    """Period life table with lx, dx, qx, px, Lx, Tx and ex columns."""
    qf = qx_func or gompertz_makeham_qx
    ages = list(range(start_age, max_age + 1))
    lx, rows = radix, []
    for age in ages:
        q = 1.0 if age == max_age else clamp(qf(age), 0.0, 1.0)
        d = lx * q
        rows.append({"age": age, "lx": lx, "qx": q, "px": 1 - q, "dx": d, "Lx": lx - d / 2})
        lx -= d
    table = pd.DataFrame(rows).set_index("age")
    table["Tx"] = table["Lx"][::-1].cumsum()[::-1]
    table["ex"] = table["Tx"] / table["lx"]
    return table


def survival_curve(table: pd.DataFrame, age: int, years: int) -> np.ndarray:
    """Probabilities of surviving 0..years from ``age``."""
    require(age in table.index, f"age {age} not in life table")
    l0 = table.loc[age, "lx"]
    return np.array([table["lx"].get(age + t, 0.0) / l0 for t in range(years + 1)])


def life_annuity_value(table: pd.DataFrame, age: int, rate: float, payment: float = 1.0, *, due: bool = False,
                       deferral: int = 0, term: Optional[int] = None) -> float:
    """Actuarial present value of a (deferred, temporary) life annuity."""
    max_years = int(table.index.max() - age)
    n = min(term, max_years) if term else max_years
    surv = survival_curve(table, age, deferral + n + 1)
    start = deferral if due else deferral + 1
    times = np.arange(start, start + n)
    return float(payment * np.sum(surv[times] / (1 + rate) ** times))


def whole_life_insurance_value(table: pd.DataFrame, age: int, rate: float, benefit: float = 1.0) -> float:
    """APV of a whole life policy paying at the end of the year of death."""
    max_years = int(table.index.max() - age)
    surv = survival_curve(table, age, max_years + 1)
    deaths = surv[:-1] - surv[1:]
    v = (1 + rate) ** -np.arange(1, len(deaths) + 1)
    return float(benefit * np.sum(deaths * v))


def term_insurance_value(table: pd.DataFrame, age: int, rate: float, years: int, benefit: float = 1.0) -> float:
    surv = survival_curve(table, age, years)
    deaths = surv[:-1] - surv[1:]
    return float(benefit * np.sum(deaths * (1 + rate) ** -np.arange(1, years + 1)))


def level_premium(table: pd.DataFrame, age: int, rate: float, benefit: float, years: Optional[int] = None) -> dict[str, float]:
    """Net level annual premium via the equivalence principle."""
    if years is None:
        apv_benefit = whole_life_insurance_value(table, age, rate, benefit)
        annuity = life_annuity_value(table, age, rate, 1.0, due=True)
    else:
        apv_benefit = term_insurance_value(table, age, rate, years, benefit)
        annuity = life_annuity_value(table, age, rate, 1.0, due=True, term=years)
    return {"apv_benefit": apv_benefit, "annuity_due_factor": annuity, "net_premium": apv_benefit / annuity}


def pension_annuity_income(balance: float, table: pd.DataFrame, age: int, rate: float, *,
                           indexation: float = 0.0, loading: float = 0.03) -> dict[str, float]:
    """Annual lifetime income a lump sum buys (with insurer expense loading)."""
    eff_rate = (1 + rate) / (1 + indexation) - 1
    factor = life_annuity_value(table, age, eff_rate, 1.0, due=True)
    income = balance / (factor * (1 + loading))
    return {"annuity_factor": factor, "annual_income": income, "payout_rate": income / balance,
            "life_expectancy": float(table.loc[age, "ex"])}


# =============================================================================
# SECTION 99. WHAT-IF ANALYSIS AND PRE-TRADE COMPLIANCE
# =============================================================================


@dataclass
class ProposedTrade(ResultBase):
    symbol: str
    quantity: float
    price: float
    asset_class: str = "equity"
    sector: str = "unclassified"
    country: str = "US"
    currency: str = "USD"


@dataclass
class ComplianceRule(ResultBase):
    name: str
    kind: str  # max_position, max_sector, restricted, min_cash, max_holdings, max_asset_class
    limit: float = 0.0
    target: Optional[str] = None
    symbols: list[str] = field(default_factory=list)
    hard: bool = True


DEFAULT_COMPLIANCE_RULES: list[ComplianceRule] = [
    ComplianceRule("Single issuer limit", "max_position", 0.10),
    ComplianceRule("Sector concentration", "max_sector", 0.35),
    ComplianceRule("Minimum cash buffer", "min_cash", 0.01, hard=False),
    ComplianceRule("Crypto allocation cap", "max_asset_class", 0.05, target="crypto"),
]


def apply_trades(portfolio: Portfolio, trades: Sequence[ProposedTrade]) -> Portfolio:
    """Return a copy of the portfolio after executing the proposed trades at their prices."""
    clone = Portfolio(portfolio.name, [dataclasses.replace(h) for h in portfolio.holdings], portfolio.cash,
                      portfolio.base_currency)
    for t in trades:
        try:
            h = clone.get(t.symbol)
            h.quantity += t.quantity
            h.price = t.price
        except NotFoundError:
            clone.holdings.append(Holding(t.symbol, t.quantity, t.price, t.asset_class, t.sector, t.country, t.currency,
                                          cost_basis=t.price))
        clone.cash -= t.quantity * t.price
    clone.holdings = [h for h in clone.holdings if abs(h.quantity) > 1e-12]
    return clone


def check_compliance(portfolio: Portfolio, rules: Sequence[ComplianceRule] = tuple(DEFAULT_COMPLIANCE_RULES)) -> list[dict[str, Any]]:
    """Evaluate compliance rules; returns violations with severity."""
    nav = portfolio.total_value
    require(nav > 0, "portfolio NAV must be positive")
    violations = []
    weights = {h.symbol: h.market_value / nav for h in portfolio.holdings}
    for rule in rules:
        if rule.kind == "max_position":
            for sym, w in weights.items():
                if abs(w) > rule.limit:
                    violations.append({"rule": rule.name, "subject": sym, "value": w, "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "max_sector":
            for sec, w in portfolio.group_weights("sector").items():
                w_nav = w * portfolio.invested_value / nav
                if abs(w_nav) > rule.limit:
                    violations.append({"rule": rule.name, "subject": sec, "value": w_nav, "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "max_asset_class":
            w = sum(v for h, v in zip(portfolio.holdings, weights.values()) if h.asset_class == rule.target)
            if w > rule.limit:
                violations.append({"rule": rule.name, "subject": rule.target, "value": w, "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "restricted":
            for sym in rule.symbols:
                if sym.upper() in weights:
                    violations.append({"rule": rule.name, "subject": sym.upper(), "value": weights[sym.upper()],
                                       "limit": 0.0, "hard": rule.hard})
        elif rule.kind == "min_cash":
            if portfolio.cash / nav < rule.limit:
                violations.append({"rule": rule.name, "subject": "cash", "value": portfolio.cash / nav,
                                   "limit": rule.limit, "hard": rule.hard})
        elif rule.kind == "max_holdings":
            if len(portfolio.holdings) > rule.limit:
                violations.append({"rule": rule.name, "subject": "holdings", "value": len(portfolio.holdings),
                                   "limit": rule.limit, "hard": rule.hard})
        else:
            raise ValidationError(f"unknown compliance rule kind '{rule.kind}'")
    return violations


def what_if_analysis(portfolio: Portfolio, trades: Sequence[ProposedTrade], asset_returns: pd.DataFrame, *,
                     rules: Sequence[ComplianceRule] = tuple(DEFAULT_COMPLIANCE_RULES)) -> dict[str, Any]:
    """Compare risk and compliance before and after proposed trades."""
    after = apply_trades(portfolio, trades)

    def stats(p: Portfolio) -> dict[str, float]:
        syms = [s for s in p.symbols if s in asset_returns.columns]
        require(bool(syms), "no return history for the portfolio holdings")
        rets = asset_returns[syms].dropna()
        w = np.array([p.get(s).market_value for s in syms]) / p.total_value
        port = rets.to_numpy() @ w
        cov = np.atleast_2d(np.cov(rets.to_numpy(), rowvar=False)) * TRADING_DAYS_PER_YEAR
        return {"volatility": portfolio_volatility(w, cov), "var_99": historical_var(port, 0.99).var,
                "hhi": herfindahl_index(w) if np.any(w) else 0.0, "cash_share": p.cash / p.total_value}

    before_stats, after_stats = stats(portfolio), stats(after)
    viol_after = check_compliance(after, rules)
    return {"before": before_stats, "after": after_stats,
            "change": {k: after_stats[k] - before_stats[k] for k in before_stats},
            "violations_before": check_compliance(portfolio, rules), "violations_after": viol_after,
            "approved": not any(v["hard"] for v in viol_after), "trade_value": sum(abs(t.quantity * t.price) for t in trades)}


# =============================================================================
# SECTION 100. DASHBOARD AGGREGATION SERVICES
# =============================================================================


def market_overview(provider: Optional[MarketDataProvider] = None,
                    symbols: Sequence[str] = ("SPY", "QQQ", "TLT", "GLD", "USO", "BTC-USD", "EURUSD")) -> dict[str, Any]:
    """Cross-asset snapshot used by the home dashboard."""
    prov = provider or get_market_data_provider()
    tiles, closes = [], {}
    for s in symbols:
        try:
            h = prov.get_history(s)
        except (NotFoundError, ValidationError):
            continue
        c = h["close"].to_numpy(float)
        closes[s] = c
        tiles.append({"symbol": s, "price": float(c[-1]), "change_1d": float(c[-1] / c[-2] - 1),
                      "change_1m": _period_change(c, 21), "change_ytd": _period_change(c, min(252, len(c) - 1)),
                      "volatility_30d": float(log_returns(c)[-21:].std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)),
                      "sparkline": c[-60:].round(4).tolist()})
    vol_dash = cross_asset_volatility_dashboard({k: v for k, v in closes.items() if len(v) >= 60})
    stress = float(np.mean([r["ratio"] for r in vol_dash])) if vol_dash else float("nan")
    return {"tiles": tiles, "volatility": vol_dash, "average_vol_ratio": stress,
            "risk_mood": "risk-off" if stress > 1.25 else "risk-on" if stress < 0.85 else "neutral"}


def portfolio_dashboard(portfolio: Portfolio, provider: Optional[MarketDataProvider] = None,
                        benchmark: str = "SPY") -> dict[str, Any]:
    """Everything the portfolio dashboard renders: value, allocation, performance, risk."""
    prov = provider or get_market_data_provider()
    closes = prov.get_closes(portfolio.symbols + ([benchmark] if benchmark not in portfolio.symbols else []))
    latest = closes.iloc[-1]
    portfolio.update_prices({s: float(latest[s]) for s in portfolio.symbols if s in latest})
    rets = closes.pct_change().dropna()
    w = portfolio.weight_vector(portfolio.symbols) * portfolio.invested_value / portfolio.total_value
    port_ret = rets[portfolio.symbols].to_numpy() @ w
    bench = rets[benchmark].to_numpy()
    perf = performance_report(port_ret, benchmark_returns=bench)
    equity_curve = (np.cumprod(1 + port_ret) * portfolio.total_value / np.prod(1 + port_ret)).tolist()
    risk = build_risk_report(portfolio, rets[portfolio.symbols])
    return {
        "summary": portfolio.summary(),
        "allocation": {"by_symbol": portfolio.weights(include_cash=True), "by_sector": portfolio.group_weights("sector"),
                       "by_asset_class": portfolio.group_weights("asset_class")},
        "performance": perf,
        "equity_curve": {"dates": [str(d.date()) for d in rets.index], "values": equity_curve},
        "benchmark_curve": (np.cumprod(1 + bench) * 100).tolist(),
        "risk": risk_dashboard_payload(risk),
    }


def admin_dashboard(audit: AuditTrail, users: Sequence[Mapping[str, Any]], jobs: JobRegistry) -> dict[str, Any]:
    """Platform administration overview."""
    by_role = Counter(u.get("role", "viewer") for u in users)
    active = sum(1 for u in users if u.get("is_active", True))
    job_list = jobs.list()
    return {"users": {"total": len(users), "active": active, "by_role": dict(by_role)},
            "audit": audit.summary(), "audit_chain": audit.verify(),
            "jobs": {"total": len(job_list), "by_status": dict(Counter(j["status"] for j in job_list))}}


# =============================================================================
# SECTION 101. ENTERPRISE DOMAIN SERVICES
# =============================================================================


def slugify(text: str, max_length: int = 60) -> str:
    """URL-safe slug for organisation and report names."""
    s = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return s[:max_length] or "item"


def validate_email(email: str) -> str:
    """Normalise and validate an email address (pragmatic RFC 5322 subset)."""
    e = (email or "").strip().lower()
    require(len(e) <= 254 and re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", e) is not None,
            "invalid email address")
    return e


@dataclass
class OrganizationRecord(ResultBase):
    organization_id: str
    name: str
    slug: str
    plan: str = "professional"
    seats: int = 25
    created_at: str = ""
    settings: dict[str, Any] = field(default_factory=dict)


@dataclass
class UserRecord(ResultBase):
    user_id: str
    email: str
    full_name: str
    organization_id: Optional[str]
    role: Role
    is_active: bool = True
    title: str = ""
    preferences: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def principal(self) -> Principal:
        return Principal(self.user_id, self.organization_id, [self.role], is_active=self.is_active)


@dataclass
class SavedAnalysis(ResultBase):
    analysis_id: str
    owner_id: str
    organization_id: Optional[str]
    kind: str
    title: str
    parameters: dict[str, Any]
    result: Any
    tags: list[str]
    shared: bool
    created_at: str
    version: int = 1


ANALYSIS_KINDS = frozenset({"ratios", "dcf", "ddm", "comparables", "monte_carlo", "optimization", "frontier", "var",
                            "stress_test", "backtest", "garch", "arima", "regression", "technical", "research_report",
                            "query", "lbo", "screen", "custom"})

PLAN_LIMITS: dict[str, dict[str, int]] = {
    "starter": {"seats": 5, "portfolios": 10, "saved_analyses": 200, "simulation_paths": 20_000},
    "professional": {"seats": 25, "portfolios": 100, "saved_analyses": 5_000, "simulation_paths": 100_000},
    "enterprise": {"seats": 10_000, "portfolios": 100_000, "saved_analyses": 1_000_000, "simulation_paths": 1_000_000},
}


class EnterpriseDirectory:
    """In-memory organisation, user and saved-analysis service.

    The HTTP layer persists the same entities with SQLAlchemy; this service
    holds the business rules (seat limits, role assignment, sharing) so they
    can be tested and reused without a database.
    """

    def __init__(self, audit: Optional[AuditTrail] = None) -> None:
        self.organizations: dict[str, OrganizationRecord] = {}
        self.users: dict[str, UserRecord] = {}
        self.analyses: dict[str, SavedAnalysis] = {}
        self.audit = audit or AuditTrail()

    @staticmethod
    def _now() -> str:
        return _dt.datetime.now(_dt.timezone.utc).isoformat()

    def create_organization(self, name: str, plan: str = "professional", actor: Optional[Principal] = None) -> OrganizationRecord:
        require(2 <= len(name.strip()) <= 120, "organization name must be 2-120 characters")
        require(plan in PLAN_LIMITS, f"unknown plan '{plan}'", allowed=sorted(PLAN_LIMITS))
        slug = slugify(name)
        require(all(o.slug != slug for o in self.organizations.values()), "an organization with this name exists")
        org = OrganizationRecord(str(uuid.uuid4()), name.strip(), slug, plan, PLAN_LIMITS[plan]["seats"], self._now())
        self.organizations[org.organization_id] = org
        self.audit.record("organization.create", "organization", actor_id=actor.user_id if actor else None,
                          organization_id=org.organization_id, resource_id=org.organization_id)
        return org

    def seats_used(self, organization_id: str) -> int:
        return sum(1 for u in self.users.values() if u.organization_id == organization_id and u.is_active)

    def create_user(self, email: str, full_name: str, organization_id: Optional[str], role: Union[Role, str] = Role.ANALYST,
                    actor: Optional[Principal] = None) -> UserRecord:
        e = validate_email(email)
        require(all(u.email != e for u in self.users.values()), "email is already registered")
        require(1 <= len(full_name.strip()) <= 120, "full name must be 1-120 characters")
        r = Role(role)
        if organization_id is not None:
            org = self.organizations.get(organization_id)
            if org is None:
                raise NotFoundError("organization not found")
            require(self.seats_used(organization_id) < org.seats, "organization has no free seats")
        if actor is not None:
            authorize(actor, Permission.MANAGE_USERS, resource_org_id=organization_id)
            if not can_assign_role(actor, r):
                raise PermissionDenied(f"cannot assign role '{r.value}'")
        user = UserRecord(str(uuid.uuid4()), e, full_name.strip(), organization_id, r, created_at=self._now())
        self.users[user.user_id] = user
        self.audit.record("user.create", "user", actor_id=actor.user_id if actor else None,
                          organization_id=organization_id, resource_id=user.user_id, details={"role": r.value})
        return user

    def change_role(self, actor: Principal, user_id: str, role: Union[Role, str]) -> UserRecord:
        user = self.get_user(user_id)
        authorize(actor, Permission.MANAGE_USERS, resource_org_id=user.organization_id)
        r = Role(role)
        if not can_assign_role(actor, r) or (ROLE_HIERARCHY[user.role] >= ROLE_HIERARCHY[actor.highest_role]
                                             and Role.SUPER_ADMIN not in actor.roles):
            self.audit.record("user.role_change", "user", actor_id=actor.user_id, resource_id=user_id, outcome="denied")
            raise PermissionDenied("insufficient privileges to change this role")
        old = user.role
        user.role = r
        self.audit.record("user.role_change", "user", actor_id=actor.user_id, organization_id=user.organization_id,
                          resource_id=user_id, details={"from": old.value, "to": r.value})
        return user

    def deactivate_user(self, actor: Principal, user_id: str) -> UserRecord:
        user = self.get_user(user_id)
        authorize(actor, Permission.MANAGE_USERS, resource_org_id=user.organization_id)
        require(user.user_id != actor.user_id, "you cannot deactivate yourself")
        user.is_active = False
        self.audit.record("user.deactivate", "user", actor_id=actor.user_id, resource_id=user_id)
        return user

    def get_user(self, user_id: str) -> UserRecord:
        if user_id not in self.users:
            raise NotFoundError("user not found")
        return self.users[user_id]

    def update_profile(self, actor: Principal, user_id: str, **fields: Any) -> UserRecord:
        user = self.get_user(user_id)
        if actor.user_id != user_id:
            authorize(actor, Permission.MANAGE_USERS, resource_org_id=user.organization_id)
        allowed = {"full_name", "title", "preferences"}
        unknown = set(fields) - allowed
        require(not unknown, "only full_name, title and preferences can be updated", fields=sorted(unknown))
        for k, v in fields.items():
            setattr(user, k, v)
        self.audit.record("user.update_profile", "user", actor_id=actor.user_id, resource_id=user_id,
                          details={"fields": sorted(fields)})
        return user

    def save_analysis(self, actor: Principal, kind: str, title: str, parameters: Mapping[str, Any], result: Any,
                      *, tags: Sequence[str] = (), shared: bool = False) -> SavedAnalysis:
        authorize(actor, Permission.SAVE_ANALYSES)
        require(kind in ANALYSIS_KINDS, f"unknown analysis kind '{kind}'", allowed=sorted(ANALYSIS_KINDS))
        require(1 <= len(title.strip()) <= 200, "title must be 1-200 characters")
        org = self.organizations.get(actor.organization_id or "")
        limit = PLAN_LIMITS[org.plan]["saved_analyses"] if org else PLAN_LIMITS["starter"]["saved_analyses"]
        owned = sum(1 for a in self.analyses.values() if a.owner_id == actor.user_id)
        require(owned < limit, "saved analysis limit reached for your plan")
        item = SavedAnalysis(str(uuid.uuid4()), actor.user_id, actor.organization_id, kind, title.strip(),
                             dict(parameters), to_jsonable(result), [t.lower()[:30] for t in tags][:10], shared, self._now())
        self.analyses[item.analysis_id] = item
        self.audit.record("analysis.save", "analysis", actor_id=actor.user_id, organization_id=actor.organization_id,
                          resource_id=item.analysis_id, details={"kind": kind})
        return item

    def visible_analyses(self, actor: Principal, *, kind: Optional[str] = None, tag: Optional[str] = None) -> list[SavedAnalysis]:
        out = []
        for a in self.analyses.values():
            mine = a.owner_id == actor.user_id
            shared = a.shared and a.organization_id == actor.organization_id
            if not (mine or shared):
                continue
            if kind and a.kind != kind:
                continue
            if tag and tag.lower() not in a.tags:
                continue
            out.append(a)
        return sorted(out, key=lambda a: a.created_at, reverse=True)

    def delete_analysis(self, actor: Principal, analysis_id: str) -> None:
        item = self.analyses.get(analysis_id)
        if item is None:
            raise NotFoundError("analysis not found")
        if item.owner_id != actor.user_id:
            authorize(actor, Permission.MANAGE_ORGANIZATION, resource_org_id=item.organization_id)
        del self.analyses[analysis_id]
        self.audit.record("analysis.delete", "analysis", actor_id=actor.user_id, resource_id=analysis_id)

    def organization_report(self, organization_id: str) -> dict[str, Any]:
        org = self.organizations.get(organization_id)
        if org is None:
            raise NotFoundError("organization not found")
        members = [u for u in self.users.values() if u.organization_id == organization_id]
        analyses = [a for a in self.analyses.values() if a.organization_id == organization_id]
        return {"organization": org.to_dict(), "seats_used": self.seats_used(organization_id), "seats": org.seats,
                "members_by_role": dict(Counter(u.role.value for u in members)),
                "analyses_by_kind": dict(Counter(a.kind for a in analyses)), "analyses": len(analyses)}


# =============================================================================
# SECTION 102. REFERENCE VALIDATION HARNESS
# =============================================================================


@dataclass
class ReferenceCheck(ResultBase):
    name: str
    computed: float
    expected: float
    tolerance: float
    passed: bool
    source: str


def _check(name: str, computed: float, expected: float, tol: float, source: str) -> ReferenceCheck:
    return ReferenceCheck(name, float(computed), float(expected), tol,
                          bool(math.isfinite(computed) and abs(computed - expected) <= tol), source)


def run_reference_checks() -> dict[str, Any]:
    """Validate core algorithms against independently known textbook results.

    Each expected value is a closed-form or published reference figure, so a
    failure signals a regression in the engine.  Exposed through the health
    API so deployments can prove numerical correctness at start-up.
    """
    checks = [
        _check("Black-Scholes call (S=K=100, T=1, r=5%, vol=20%)", black_scholes_price(100, 100, 1, 0.05, 0.2),
               10.450583572185565, 1e-9, "Hull, Options Futures and Other Derivatives"),
        _check("Black-Scholes put via parity", black_scholes_price(100, 100, 1, 0.05, 0.2, OptionType.PUT),
               10.450583572185565 - 100 + 100 * math.exp(-0.05), 1e-9, "put-call parity"),
        _check("Bond price 5% coupon, 6% YTM, 10y semiannual", bond_price(1000, 0.05, 0.06, 10, 2), 925.6126, 1e-3,
               "closed-form annuity plus principal"),
        _check("Annuity payment 200k, 0.5%/month, 360 months", annuity_payment(200_000, 0.005, 360), 1199.1010503, 1e-6,
               "standard mortgage formula"),
        _check("IRR of [-1000, 300, 400, 500]", irr([-1000, 300, 400, 500]), 0.0889633947, 1e-8, "polynomial root"),
        _check("NPV at 10% of [-1000, 300, 400, 500]", npv(0.10, [-1000, 300, 400, 500]), -21.036814425244, 1e-8,
               "direct discounting"),
        _check("Gordon growth D0=2, r=10%, g=5%", gordon_growth_value(2, 0.10, 0.05), 42.0, 1e-12, "D0(1+g)/(r-g)"),
        _check("H-model D0=2, r=10%, gS=15%, gL=5%, H=2.5", h_model_value(2, 0.10, 0.15, 0.05, 2.5), 52.0, 1e-12,
               "Fuller-Hsia"),
        _check("Normal 99% one-day VaR, sigma=1%", parametric_var(mean=0, std=0.01, confidence=0.99).var,
               0.0232634787, 1e-9, "z(0.99) x sigma"),
        _check("Normal 99% expected shortfall, sigma=1%", parametric_var(mean=0, std=0.01, confidence=0.99).expected_shortfall,
               0.0266521422, 1e-9, "phi(z)/alpha x sigma"),
        _check("CAGR 100 to 121 over 2 years", cagr(100, 121, 2), 0.10, 1e-12, "geometric growth"),
        _check("Merton asset value (E=3, vol=80%, D=10, r=5%)",
               merton_distance_to_default(3, 0.8, 10, 0.05)["asset_value"], 12.40, 0.01, "Hull example 24.3"),
        _check("Macaulay duration 5% coupon, 6% YTM, 10y", macaulay_duration(1000, 0.05, 0.06, 10, 2), 7.895, 1e-3,
               "weighted average time of cash flows"),
        _check("Treasury stock method diluted shares", treasury_stock_method(100, 50, [(10, 30), (5, 60)])["diluted_shares"],
               104.0, 1e-12, "10 options at 30 with price 50 -> 4 net new shares"),
        _check("Progressive tax on 100k", progressive_tax(100_000, [(11_000, 0.10), (44_725, 0.12), (95_375, 0.22),
                                                                    (float("inf"), 0.24)])["tax"], 17_400.0, 1e-6,
               "bracket arithmetic"),
    ]
    gmv = global_minimum_variance_closed_form(np.array([[0.04, 0.0], [0.0, 0.01]]))
    checks.append(_check("GMV weight of the low-variance asset (independent assets)", gmv[1], 0.8, 1e-12,
                         "inverse-variance weights for uncorrelated assets"))
    rp = risk_parity_portfolio(np.array([[0.04, 0.0], [0.0, 0.01]]))
    checks.append(_check("Risk parity weight (uncorrelated 20%/10% vol assets)", rp.weights["asset_2"], 2 / 3, 1e-6,
                         "inverse-volatility for uncorrelated assets"))
    passed = sum(c.passed for c in checks)
    return {"passed": passed, "total": len(checks), "all_passed": passed == len(checks), "checks": checks}


# =============================================================================
# SECTION 103. MARKET SENTIMENT INDICATORS
# =============================================================================


def put_call_ratio_signal(put_volume: ArrayLike, call_volume: ArrayLike, window: int = 10) -> dict[str, Any]:
    """Smoothed put/call ratio with contrarian interpretation."""
    p = as_array(put_volume, "put_volume", min_length=window)
    c = as_array(call_volume, "call_volume", min_length=window)
    ensure_same_length(p, c, names=["put_volume", "call_volume"])
    ratio = p / np.maximum(c, 1.0)
    smooth = pd.Series(ratio).rolling(window).mean().to_numpy()
    z = float(zscore(ratio[-252:])[-1]) if len(ratio) >= 20 else 0.0
    signal = "contrarian bullish (extreme fear)" if z > 1.5 else "contrarian bearish (complacency)" if z < -1.5 else "neutral"
    return {"latest": float(ratio[-1]), "smoothed": float(smooth[-1]), "zscore": z, "signal": signal}


def fear_greed_index(components: Mapping[str, float]) -> dict[str, Any]:
    """Composite 0-100 sentiment index from components already scaled to 0-100.

    Typical components: momentum (price vs 125d MA), strength (new highs vs
    lows), breadth, put_call, volatility (inverted), safe_haven_demand,
    junk_bond_demand.
    """
    require(bool(components), "no sentiment components supplied")
    for k, v in components.items():
        ensure_in_range(v, 0, 100, k)
    value = float(np.mean(list(components.values())))
    label = ("extreme fear" if value < 25 else "fear" if value < 45 else "neutral" if value <= 55
             else "greed" if value <= 75 else "extreme greed")
    return {"index": value, "label": label, "components": dict(components),
            "most_fearful": min(components, key=components.get), "most_greedy": max(components, key=components.get)}


def sentiment_components_from_prices(index_close: ArrayLike, safe_haven_close: Optional[ArrayLike] = None,
                                     universe_closes: Optional[pd.DataFrame] = None) -> dict[str, float]:
    """Derive fear/greed components from market prices (0 = fear, 100 = greed)."""
    c = as_array(index_close, "index_close", min_length=130)
    ma = sma(c, 125)[-1]
    mom = clamp(50 + (c[-1] / ma - 1) * 500, 0, 100)
    r = log_returns(c)
    vol_ratio = r[-21:].std() / r[-252:].std() if len(r) >= 252 else 1.0
    vol_score = clamp(100 - (vol_ratio - 0.5) * 100, 0, 100)
    out = {"momentum": float(mom), "volatility": float(vol_score)}
    if safe_haven_close is not None:
        s = as_array(safe_haven_close, "safe_haven_close", min_length=21)
        diff = (c[-1] / c[-21] - 1) - (s[-1] / s[-21] - 1)
        out["safe_haven_demand"] = float(clamp(50 + diff * 500, 0, 100))
    if universe_closes is not None and len(universe_closes) > 60:
        br = market_breadth(universe_closes)
        out["breadth"] = float(br["pct_above_ma"] * 100)
        out["strength"] = float(clamp(50 + (br["pct_new_highs"] - br["pct_new_lows"]) * 250, 0, 100))
    return out


def fund_flow_momentum(flows: ArrayLike, assets_under_management: ArrayLike, window: int = 4) -> dict[str, float]:
    """Flow as a share of AUM and its recent trend."""
    f = as_array(flows, "flows", min_length=window)
    a = as_array(assets_under_management, "assets_under_management", min_length=window)
    ensure_same_length(f, a, names=["flows", "aum"])
    pct = f / np.maximum(a, EPSILON)
    return {"latest_flow_pct": float(pct[-1]), "rolling_flow_pct": float(pct[-window:].sum()),
            "zscore": float(zscore(pct)[-1]) if len(pct) > 3 else 0.0}


def short_interest_metrics(short_interest: float, float_shares: float, average_daily_volume: float) -> dict[str, Any]:
    """Short interest ratio, days to cover and squeeze risk label."""
    pct_float = short_interest / float_shares
    days = short_interest / max(average_daily_volume, 1.0)
    risk = "high" if pct_float > 0.2 and days > 5 else "elevated" if pct_float > 0.1 else "low"
    return {"short_pct_float": pct_float, "days_to_cover": days, "squeeze_risk": risk}


def news_sentiment_index(headlines: Sequence[str], decay: float = 0.9) -> dict[str, Any]:
    """Exponentially weighted sentiment of a chronological list of headlines."""
    require(bool(headlines), "no headlines supplied")
    scores = [lexicon_sentiment(h).score for h in headlines]
    weights = np.array([decay ** (len(scores) - 1 - i) for i in range(len(scores))])
    idx = float(np.dot(scores, weights) / weights.sum())
    return {"index": idx, "label": "positive" if idx > 0.15 else "negative" if idx < -0.15 else "neutral",
            "positive_share": float(np.mean([s > 0 for s in scores])), "headline_count": len(scores),
            "most_negative": headlines[int(np.argmin(scores))], "most_positive": headlines[int(np.argmax(scores))]}


# =============================================================================
# SECTION 104. HEDGING AND OVERLAY STRATEGIES
# =============================================================================


def beta_hedge(portfolio_value: float, portfolio_beta: float, hedge_instrument_price: float,
               hedge_beta: float = 1.0, target_beta: float = 0.0, contract_multiplier: float = 1.0) -> dict[str, float]:
    """Units of a hedge instrument needed to reach a target beta."""
    ensure_positive(hedge_instrument_price, "hedge_instrument_price")
    notional = (target_beta - portfolio_beta) * portfolio_value / hedge_beta
    units = notional / (hedge_instrument_price * contract_multiplier)
    return {"hedge_notional": notional, "units": units, "rounded_units": float(round(units)),
            "residual_beta": portfolio_beta + round(units) * hedge_instrument_price * contract_multiplier * hedge_beta / portfolio_value}


def protective_put_cost(portfolio_value: float, index_level: float, moneyness: float, expiry_years: float,
                        volatility: float, rate: float = 0.04, dividend: float = 0.015,
                        portfolio_beta: float = 1.0) -> dict[str, float]:
    """Cost and protection level of an index put overlay sized by beta."""
    strike = index_level * moneyness
    put = black_scholes_price(index_level, strike, expiry_years, rate, volatility, OptionType.PUT, dividend)
    contracts_notional = portfolio_value * portfolio_beta
    units = contracts_notional / index_level
    cost = units * put
    return {"strike": strike, "put_price": put, "units": units, "total_cost": cost,
            "cost_pct": cost / portfolio_value, "annualized_cost_pct": cost / portfolio_value / expiry_years,
            "max_loss_before_protection": 1 - moneyness}


def zero_cost_collar(index_level: float, put_moneyness: float, expiry_years: float, volatility: float,
                     rate: float = 0.04, dividend: float = 0.015, skew: float = 0.0) -> dict[str, float]:
    """Call strike that finances a protective put (optionally with vol skew per unit moneyness)."""
    k_put = index_level * put_moneyness
    put_vol = volatility + skew * (1 - put_moneyness)
    put = black_scholes_price(index_level, k_put, expiry_years, rate, put_vol, OptionType.PUT, dividend)

    def gap(call_m: float) -> float:
        call_vol = max(volatility - skew * (call_m - 1), 0.01)
        return black_scholes_price(index_level, index_level * call_m, expiry_years, rate, call_vol, OptionType.CALL, dividend) - put

    call_m = float(sopt.brentq(gap, 1.0, 3.0))
    return {"put_strike": k_put, "call_strike": index_level * call_m, "put_premium": put,
            "upside_cap": call_m - 1, "downside_floor": put_moneyness - 1}


def currency_overlay(exposures: Mapping[str, float], hedge_ratios: Mapping[str, float], forward_points_bp: Mapping[str, float]) -> dict[str, Any]:
    """Forward hedge notionals and annual carry cost of a currency overlay."""
    rows = []
    total_cost = 0.0
    for ccy, exposure in exposures.items():
        ratio = clamp(hedge_ratios.get(ccy, 0.0), 0.0, 1.5)
        notional = exposure * ratio
        cost = notional * forward_points_bp.get(ccy, 0.0) / 1e4
        total_cost += cost
        rows.append({"currency": ccy, "exposure": exposure, "hedge_ratio": ratio, "forward_notional": -notional,
                     "annual_carry": cost})
    gross = sum(abs(e) for e in exposures.values())
    return {"hedges": rows, "total_annual_carry": total_cost, "carry_pct_of_exposure": safe_divide(total_cost, gross, 0.0)}


def tail_hedge_backtest(portfolio_returns: ArrayLike, hedge_payoffs: ArrayLike, hedge_cost_per_period: float) -> dict[str, float]:
    """Effect of a tail hedge on return, volatility and drawdown."""
    r = as_array(portfolio_returns, "portfolio_returns", min_length=20)
    h = as_array(hedge_payoffs, "hedge_payoffs")
    ensure_same_length(r, h, names=["returns", "hedge_payoffs"])
    hedged = r + h - hedge_cost_per_period
    return {"unhedged_return": annualized_return(r), "hedged_return": annualized_return(hedged),
            "unhedged_max_drawdown": max_drawdown(r)["max_drawdown"], "hedged_max_drawdown": max_drawdown(hedged)["max_drawdown"],
            "unhedged_vol": annualized_volatility(r), "hedged_vol": annualized_volatility(hedged),
            "worst_period_improvement": float(hedged.min() - r.min())}


def duration_overlay(portfolio_value: float, current_duration: float, target_duration: float,
                     futures_dv01: float) -> dict[str, float]:
    """Treasury futures contracts needed to move portfolio duration."""
    ensure_positive(futures_dv01, "futures_dv01")
    dv01_gap = (target_duration - current_duration) * portfolio_value * 1e-4
    contracts = dv01_gap / futures_dv01
    return {"dv01_change": dv01_gap, "contracts": contracts, "rounded_contracts": float(round(contracts))}


# =============================================================================
# SECTION 105. STATISTICAL ARBITRAGE RESEARCH
# =============================================================================


def distance_method_pairs(prices: pd.DataFrame, formation: int = 252, top_n: int = 10) -> list[dict[str, Any]]:
    """Gatev et al. distance method: pairs with the smallest normalised price distance."""
    require(len(prices) >= formation, "not enough history for the formation period")
    norm = prices.iloc[-formation:] / prices.iloc[-formation]
    cols = list(norm.columns)
    rows = []
    for a, b in itertools.combinations(cols, 2):
        ssd = float(((norm[a] - norm[b]) ** 2).sum())
        rows.append({"pair": (a, b), "ssd": ssd, "spread_std": float((norm[a] - norm[b]).std())})
    return sorted(rows, key=lambda r: r["ssd"])[:top_n]


def cointegration_screen(prices: pd.DataFrame, alpha: float = 0.05, max_pairs: int = 20,
                         min_half_life: float = 2.0, max_half_life: float = 120.0) -> list[dict[str, Any]]:
    """Engle-Granger screen across all pairs with half-life filtering and Holm correction."""
    logp = np.log(prices.dropna())
    cols = list(logp.columns)
    found = []
    for a, b in itertools.combinations(cols, 2):
        try:
            res = cointegration_test(logp[a].to_numpy(), logp[b].to_numpy(), alpha)
        except (ValidationError, InsufficientDataError):
            continue
        found.append({"pair": (a, b), "p_value": res["test"].p_value, "hedge_ratio": res["hedge_ratio"],
                      "half_life": res["half_life"], "spread_zscore": res["spread_zscore"]})
    if not found:
        return []
    adj = multiple_testing_adjust([f["p_value"] for f in found], "holm")
    for f, p in zip(found, adj):
        f["adjusted_p_value"] = p
    keep = [f for f in found if f["adjusted_p_value"] < alpha and math.isfinite(f["half_life"])
            and min_half_life <= f["half_life"] <= max_half_life]
    return sorted(keep, key=lambda f: f["adjusted_p_value"])[:max_pairs]


def spread_trading_signals(spread: ArrayLike, window: int = 60, entry: float = 2.0, exit_: float = 0.5,
                           stop: float = 4.0) -> dict[str, Any]:
    """Position path for a mean-reverting spread with entry, exit and stop-loss z-scores."""
    s = pd.Series(as_array(spread, "spread", min_length=window + 5))
    z = ((s - s.rolling(window).mean()) / s.rolling(window).std()).to_numpy()
    pos = np.zeros(len(s))
    state = 0
    trades = 0
    for i, zi in enumerate(z):
        if not math.isfinite(zi):
            continue
        if state == 0:
            if zi > entry:
                state, trades = -1, trades + 1
            elif zi < -entry:
                state, trades = 1, trades + 1
        elif abs(zi) > stop or (state == 1 and zi > -exit_) or (state == -1 and zi < exit_):
            state = 0
        pos[i] = state
    pnl = pos[:-1] * np.diff(s.to_numpy())
    return {"positions": pos.tolist(), "zscores": z.tolist(), "trades": trades, "total_pnl": float(pnl.sum()),
            "hit_rate": float((pnl[pnl != 0] > 0).mean()) if (pnl != 0).any() else 0.0}


def kalman_hedge_ratio(y: ArrayLike, x: ArrayLike, delta: float = 1e-4, observation_var: float = 1e-3) -> dict[str, np.ndarray]:
    """Time-varying hedge ratio and intercept via a Kalman filter (random walk coefficients)."""
    yv, xv = as_array(y, "y", min_length=10), as_array(x, "x", min_length=10)
    ensure_same_length(yv, xv, names=["y", "x"])
    n = len(yv)
    theta = np.zeros(2)
    p = np.eye(2)
    q = delta / (1 - delta) * np.eye(2)
    betas, alphas, errors = np.empty(n), np.empty(n), np.empty(n)
    for t in range(n):
        h = np.array([xv[t], 1.0])
        p = p + q
        e = yv[t] - h @ theta
        s = h @ p @ h + observation_var
        k = p @ h / s
        theta = theta + k * e
        p = p - np.outer(k, h) @ p
        betas[t], alphas[t], errors[t] = theta[0], theta[1], e
    return {"beta": betas, "alpha": alphas, "forecast_error": errors}


# =============================================================================
# SECTION 106. CHANGEPOINT AND OUTLIER DETECTION IN TIME SERIES
# =============================================================================


def cusum_changepoints(values: ArrayLike, threshold: float = 5.0, drift: float = 0.5) -> list[dict[str, Any]]:
    """Two-sided standardised CUSUM change detection."""
    x = zscore(as_array(values, "values", min_length=10))
    pos = neg = 0.0
    events = []
    for i, v in enumerate(x):
        pos = max(0.0, pos + v - drift)
        neg = min(0.0, neg + v + drift)
        if pos > threshold:
            events.append({"index": i, "direction": "up"})
            pos = 0.0
        elif neg < -threshold:
            events.append({"index": i, "direction": "down"})
            neg = 0.0
    return events


def binary_segmentation(values: ArrayLike, max_changepoints: int = 5, min_size: int = 10, penalty: Optional[float] = None) -> list[int]:
    """Mean-shift changepoints by recursive binary segmentation with a BIC-style penalty."""
    x = as_array(values, "values", min_length=2 * min_size)
    pen = penalty if penalty is not None else 2 * math.log(len(x)) * float(np.var(x))

    def cost(seg: np.ndarray) -> float:
        return float(np.sum((seg - seg.mean()) ** 2))

    segments = [(0, len(x))]
    cps: list[int] = []
    while len(cps) < max_changepoints:
        best = None
        for start, end in segments:
            if end - start < 2 * min_size:
                continue
            base = cost(x[start:end])
            for k in range(start + min_size, end - min_size + 1):
                gain = base - cost(x[start:k]) - cost(x[k:end])
                if best is None or gain > best[0]:
                    best = (gain, k, start, end)
        if best is None or best[0] < pen:
            break
        _, k, start, end = best
        cps.append(k)
        segments.remove((start, end))
        segments += [(start, k), (k, end)]
    return sorted(cps)


def hampel_filter(values: ArrayLike, window: int = 7, n_sigmas: float = 3.0) -> dict[str, Any]:
    """Hampel identifier: replace points far from the rolling median."""
    x = as_array(values, "values", min_length=2 * window + 1)
    s = pd.Series(x)
    med = s.rolling(2 * window + 1, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(2 * window + 1, center=True, min_periods=1).median() * 1.4826
    outliers = (s - med).abs() > n_sigmas * mad.replace(0, np.nan)
    cleaned = s.where(~outliers.fillna(False), med)
    return {"cleaned": cleaned.tolist(), "outlier_indices": [int(i) for i in np.where(outliers.fillna(False))[0]]}


def volatility_breaks(returns: ArrayLike, min_size: int = 30) -> list[dict[str, Any]]:
    """Changepoints in volatility via segmentation of log squared returns."""
    r = as_array(returns, "returns", min_length=3 * min_size)
    signal = np.log(r**2 + 1e-12)
    cps = binary_segmentation(signal, max_changepoints=4, min_size=min_size)
    bounds = [0] + cps + [len(r)]
    out = []
    for a, b in zip(bounds, bounds[1:]):
        out.append({"start": a, "end": b, "volatility": float(r[a:b].std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))})
    return out


# =============================================================================
# SECTION 107. EARNINGS CALL ANALYSIS
# =============================================================================

HEDGING_PHRASES: tuple[str, ...] = (
    "we believe", "we think", "it's possible", "it is possible", "somewhat", "to some extent", "kind of", "sort of",
    "we hope", "potentially", "at this point", "too early to tell", "remains to be seen", "we'll see", "we will see",
    "difficult to predict", "hard to say", "not in a position", "we don't provide", "we do not provide",
)

DEFLECTION_PHRASES: tuple[str, ...] = (
    "we don't comment", "we do not comment", "won't comment", "not going to comment", "as we said", "as i said",
    "i'd refer you", "i would refer you", "we'll come back", "take that offline", "not disclose",
)


@dataclass
class TranscriptSegment(ResultBase):
    speaker: str
    role: str
    section: str
    text: str


def parse_transcript(text: str, executives: Optional[Sequence[str]] = None) -> list[TranscriptSegment]:
    """Split an earnings call transcript into speaker turns and sections.

    Speaker lines look like ``Name - Title:`` or ``Name:``.  The section
    switches to Q&A once an operator line mentions questions.
    """
    require(bool(text and text.strip()), "transcript is empty")
    execs = {e.lower() for e in (executives or [])}
    pattern = re.compile(r"^\s*([A-Z][A-Za-z.'\- ]{1,60}?)(?:\s*[-,]\s*([A-Za-z&,.' ]{2,80}))?\s*:\s*(.*)$")
    segments: list[TranscriptSegment] = []
    section = "prepared_remarks"
    current: Optional[dict[str, Any]] = None
    for line in text.splitlines():
        m = pattern.match(line)
        if m and len(m.group(1).split()) <= 5:
            if current and current["text"].strip():
                segments.append(TranscriptSegment(**current))
            name = m.group(1).strip()
            title = (m.group(2) or "").strip()
            lowered = name.lower()
            if lowered == "operator":
                role = "operator"
                if re.search(r"question", m.group(3), re.I):
                    section = "qa"
            elif lowered in execs or re.search(r"chief|ceo|cfo|president|officer|head of|investor relations", title, re.I):
                role = "executive"
            else:
                role = "analyst" if section == "qa" else "executive"
            current = {"speaker": name, "role": role, "section": section, "text": m.group(3)}
        elif current is not None:
            current["text"] += " " + line.strip()
    if current and current["text"].strip():
        segments.append(TranscriptSegment(**current))
    return segments


def _phrase_rate(text: str, phrases: Sequence[str]) -> float:
    lowered = text.lower()
    words = max(len(tokenize(text)), 1)
    return sum(lowered.count(p) for p in phrases) / words * 1000


def analyze_earnings_call(text: str, executives: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Tone, hedging, deflection and topic analysis of an earnings call."""
    segs = parse_transcript(text, executives)
    require(bool(segs), "no speaker turns were found in the transcript")
    prepared = " ".join(s.text for s in segs if s.section == "prepared_remarks" and s.role == "executive")
    qa_exec = " ".join(s.text for s in segs if s.section == "qa" and s.role == "executive")
    analyst = " ".join(s.text for s in segs if s.role == "analyst")
    tone_prepared = lexicon_sentiment(prepared) if prepared else None
    tone_qa = lexicon_sentiment(qa_exec) if qa_exec else None
    speakers = Counter(s.speaker for s in segs)
    by_speaker = {}
    for name in speakers:
        joined = " ".join(s.text for s in segs if s.speaker == name)
        by_speaker[name] = {"turns": speakers[name], "words": len(tokenize(joined)),
                            "sentiment": lexicon_sentiment(joined).score,
                            "role": next(s.role for s in segs if s.speaker == name)}
    topics = keyword_frequencies(analyst, 10) if analyst else []
    tone_gap = (tone_prepared.score - tone_qa.score) if tone_prepared and tone_qa else None
    flags = []
    if tone_gap is not None and tone_gap > 0.3:
        flags.append("management sounds notably less positive in Q&A than in prepared remarks")
    if qa_exec and _phrase_rate(qa_exec, HEDGING_PHRASES) > 8:
        flags.append("high use of hedging language in answers")
    if qa_exec and _phrase_rate(qa_exec, DEFLECTION_PHRASES) > 2:
        flags.append("answers frequently deflect analyst questions")
    return {
        "segments": len(segs),
        "prepared_tone": tone_prepared.score if tone_prepared else None,
        "qa_tone": tone_qa.score if tone_qa else None,
        "tone_gap": tone_gap,
        "hedging_per_1000_words": _phrase_rate(qa_exec or prepared, HEDGING_PHRASES),
        "deflection_per_1000_words": _phrase_rate(qa_exec, DEFLECTION_PHRASES) if qa_exec else 0.0,
        "analyst_questions": sum(1 for s in segs if s.role == "analyst"),
        "analyst_focus_topics": topics,
        "guidance": guidance_extraction(prepared + " " + qa_exec),
        "speakers": by_speaker,
        "flags": flags,
    }


def guidance_change(previous: Sequence[Mapping[str, Any]], current: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare guidance ranges between two calls (raised / lowered / maintained)."""
    prev = {g["metric"]: g for g in previous}
    out = []
    for g in current:
        p = prev.get(g["metric"])
        if not p:
            out.append({"metric": g["metric"], "status": "new", "midpoint": g["midpoint"]})
            continue
        change = g["midpoint"] / p["midpoint"] - 1 if p["midpoint"] else float("nan")
        status = "raised" if change > 0.005 else "lowered" if change < -0.005 else "maintained"
        out.append({"metric": g["metric"], "status": status, "previous_midpoint": p["midpoint"],
                    "midpoint": g["midpoint"], "change": change,
                    "range_width_change": (g["high"] - g["low"]) - (p["high"] - p["low"])})
    return out


# =============================================================================
# SECTION 108. THREE-STATEMENT FORECASTING
# =============================================================================


@dataclass
class ForecastPolicy(ResultBase):
    revenue_growth: list[float]
    gross_margin: Optional[float] = None
    sga_pct: Optional[float] = None
    rd_pct: Optional[float] = None
    da_pct_ppe: Optional[float] = None
    capex_pct_revenue: Optional[float] = None
    tax_rate: Optional[float] = None
    dso: Optional[float] = None
    dio: Optional[float] = None
    dpo: Optional[float] = None
    interest_rate: Optional[float] = None
    cash_yield: float = 0.02
    payout_ratio: Optional[float] = None
    debt_repayment: float = 0.0
    minimum_cash_pct_revenue: float = 0.05


def _historical_policy(company: CompanyFinancials, policy: ForecastPolicy) -> ForecastPolicy:
    """Fill unspecified forecast drivers with averages of the historical periods."""
    ps = company.periods
    def avg(f: Callable[[FinancialPeriod], float], default: float) -> float:
        vals = [f(p) for p in ps]
        vals = [v for v in vals if math.isfinite(v)]
        return float(np.mean(vals)) if vals else default
    return dataclasses.replace(
        policy,
        gross_margin=policy.gross_margin if policy.gross_margin is not None else avg(lambda p: safe_divide(p.income.gross_profit, p.income.revenue), 0.4),
        sga_pct=policy.sga_pct if policy.sga_pct is not None else avg(lambda p: safe_divide(p.income.selling_general_admin, p.income.revenue), 0.15),
        rd_pct=policy.rd_pct if policy.rd_pct is not None else avg(lambda p: safe_divide(p.income.research_development, p.income.revenue), 0.0),
        da_pct_ppe=policy.da_pct_ppe if policy.da_pct_ppe is not None else avg(lambda p: safe_divide(p.income.depreciation_amortization, p.balance.ppe_net), 0.1),
        capex_pct_revenue=policy.capex_pct_revenue if policy.capex_pct_revenue is not None else avg(lambda p: safe_divide(abs(p.cash_flow.capital_expenditure), p.income.revenue), 0.05),
        tax_rate=policy.tax_rate if policy.tax_rate is not None else clamp(avg(lambda p: p.income.effective_tax_rate, 0.25), 0.0, 0.4),
        dso=policy.dso if policy.dso is not None else avg(lambda p: safe_divide(p.balance.receivables * 365, p.income.revenue), 45),
        dio=policy.dio if policy.dio is not None else avg(lambda p: safe_divide(p.balance.inventory * 365, p.income.cost_of_revenue), 60),
        dpo=policy.dpo if policy.dpo is not None else avg(lambda p: safe_divide(p.balance.accounts_payable * 365, p.income.cost_of_revenue), 40),
        interest_rate=policy.interest_rate if policy.interest_rate is not None else avg(lambda p: safe_divide(p.income.interest_expense, p.balance.total_debt), 0.05),
        payout_ratio=policy.payout_ratio if policy.payout_ratio is not None else clamp(avg(lambda p: safe_divide(abs(p.cash_flow.dividends_paid), p.income.net_income), 0.0), 0.0, 1.0),
    )


def forecast_three_statements(company: CompanyFinancials, policy: ForecastPolicy) -> list[FinancialPeriod]:
    """Project linked income statement, balance sheet and cash flow statement.

    Cash is the balancing item; if it falls below the minimum a revolver is
    drawn (added to short-term debt).  Interest uses opening balances to
    avoid circular references.  Every projected balance sheet balances.
    """
    require(len(company.periods) >= 1, "company has no historical periods")
    p = _historical_policy(company, policy)
    last = company.latest
    bal = dataclasses.replace(last.balance)
    # Force the opening balance sheet to balance by absorbing any gap in other assets.
    ok, gap = bal.balance_check(0.0)
    if abs(gap) > 1e-6:
        bal.other_noncurrent_assets -= gap
    revenue = last.income.revenue
    shares = last.income.shares_diluted or last.income.shares_basic or 1.0
    out: list[FinancialPeriod] = []
    for t, g in enumerate(p.revenue_growth, start=1):
        revenue *= 1 + g
        cogs = revenue * (1 - p.gross_margin)
        sga = revenue * p.sga_pct
        rd = revenue * p.rd_pct
        dep = bal.ppe_net * p.da_pct_ppe
        interest = bal.total_debt * p.interest_rate
        interest_income = bal.cash * p.cash_yield
        ebt = revenue - cogs - sga - rd - dep - interest + interest_income
        tax = max(ebt, 0.0) * p.tax_rate
        ni = ebt - tax
        inc = IncomeStatement(period=f"F{t}", revenue=revenue, cost_of_revenue=cogs, selling_general_admin=sga,
                              research_development=rd, depreciation_amortization=dep, interest_expense=interest,
                              interest_income=interest_income, income_tax=tax, shares_basic=shares, shares_diluted=shares)
        receivables = revenue * p.dso / 365
        inventory = cogs * p.dio / 365
        payables = cogs * p.dpo / 365
        delta_wc = (receivables - bal.receivables) + (inventory - bal.inventory) - (payables - bal.accounts_payable)
        capex = revenue * p.capex_pct_revenue
        dividends = max(ni, 0.0) * p.payout_ratio
        repay = min(p.debt_repayment, bal.long_term_debt)
        cfo = ni + dep - delta_wc
        cash = bal.cash + cfo - capex - dividends - repay
        st_debt = bal.short_term_debt
        min_cash = revenue * p.minimum_cash_pct_revenue
        draw = 0.0
        if cash < min_cash:
            draw = min_cash - cash
            cash = min_cash
            st_debt += draw
        elif st_debt > 0:
            pay = min(st_debt, cash - min_cash)
            st_debt -= pay
            cash -= pay
            draw = -pay
        new_bal = dataclasses.replace(bal, period=f"F{t}", cash=cash, receivables=receivables, inventory=inventory,
                                      ppe_net=bal.ppe_net + capex - dep, accounts_payable=payables,
                                      short_term_debt=st_debt, long_term_debt=bal.long_term_debt - repay,
                                      common_equity=bal.common_equity + ni - dividends)
        cf = CashFlowStatement(period=f"F{t}", net_income=ni, depreciation_amortization=dep,
                               change_in_working_capital=-delta_wc, capital_expenditure=capex,
                               debt_issued=max(draw, 0.0), debt_repaid=repay + max(-draw, 0.0), dividends_paid=dividends)
        out.append(FinancialPeriod(f"F{t}", inc, new_bal, cf))
        bal = new_bal
    return out


def forecast_summary(company: CompanyFinancials, forecast: Sequence[FinancialPeriod]) -> pd.DataFrame:
    """Key lines and ratios for historical plus forecast periods."""
    rows = []
    for p in list(company.periods) + list(forecast):
        rows.append({"period": p.period, "revenue": p.income.revenue, "ebit": p.income.operating_income,
                     "net_income": p.income.net_income, "eps": p.income.eps_diluted,
                     "free_cash_flow": p.cash_flow.free_cash_flow, "cash": p.balance.cash, "total_debt": p.balance.total_debt,
                     "equity": p.balance.common_equity,
                     "balance_gap": p.balance.total_assets - p.balance.total_liabilities - p.balance.total_equity,
                     "net_debt_to_ebitda": safe_divide(p.balance.net_debt, p.income.ebitda)})
    return pd.DataFrame(rows).set_index("period")


# =============================================================================
# SECTION 109. DIVIDEND AND INCOME ANALYTICS
# =============================================================================


def dividend_growth_profile(dividends_per_share: ArrayLike) -> dict[str, Any]:
    """Growth streaks, CAGR and consistency of an annual dividend history (oldest first)."""
    d = as_array(dividends_per_share, "dividends_per_share", min_length=2)
    growth = d[1:] / np.where(d[:-1] == 0, np.nan, d[:-1]) - 1
    streak = 0
    for g in growth[::-1]:
        if math.isfinite(g) and g > 0:
            streak += 1
        else:
            break
    cuts = int(np.sum(np.nan_to_num(growth) < -0.001))
    years = len(d) - 1
    try:
        dgr = cagr(d[0], d[-1], years) if d[0] > 0 and d[-1] > 0 else float("nan")
    except ValidationError:
        dgr = float("nan")
    status = ("dividend king" if streak >= 50 else "dividend aristocrat" if streak >= 25 else
              "dividend achiever" if streak >= 10 else "grower" if streak >= 3 else "inconsistent")
    return {"growth_streak": streak, "cuts": cuts, "cagr": dgr, "latest_growth": float(growth[-1]),
            "status": status, "growth_volatility": float(np.nanstd(growth, ddof=1)) if len(growth) > 1 else 0.0}


def chowder_number(dividend_yield: float, dividend_growth_5y: float) -> dict[str, Any]:
    """Yield plus 5-year dividend growth (in percentage points) with a rule-of-thumb verdict."""
    value = (dividend_yield + dividend_growth_5y) * 100
    threshold = 12 if dividend_yield >= 0.03 else 15
    return {"chowder": value, "threshold": threshold, "passes": value >= threshold}


def yield_trap_screen(dividend_yield: float, payout_ratio: float, fcf_payout: float, net_debt_to_ebitda: float,
                      eps_growth: float, price_change_1y: float) -> dict[str, Any]:
    """Score the risk that a high yield is unsustainable."""
    flags = []
    if dividend_yield > 0.07:
        flags.append("yield above 7%")
    if payout_ratio > 0.9:
        flags.append("earnings payout above 90%")
    if fcf_payout > 1.0:
        flags.append("dividend exceeds free cash flow")
    if net_debt_to_ebitda > 3.5:
        flags.append("high leverage")
    if eps_growth < -0.1:
        flags.append("earnings declining")
    if price_change_1y < -0.3:
        flags.append("share price down more than 30%")
    risk = "high" if len(flags) >= 3 else "moderate" if len(flags) >= 1 else "low"
    return {"risk": risk, "flags": flags}


def income_portfolio_plan(target_income: float, candidates: Sequence[Mapping[str, Any]], budget: float,
                          max_weight: float = 0.15) -> dict[str, Any]:
    """Allocate a budget to income securities maximising yield subject to a quality floor and weight cap.

    Each candidate: symbol, yield, safety_score (0-100).  Uses an LP that
    maximises yield with an average safety of at least 60.
    """
    n = len(candidates)
    require(n >= 1, "no candidates supplied")
    y = np.array([c["yield"] for c in candidates], dtype=float)
    safety = np.array([c.get("safety_score", 60) for c in candidates], dtype=float)
    res = sopt.linprog(-y, A_ub=[-(safety - 60)], b_ub=[0.0], A_eq=[np.ones(n)], b_eq=[1.0],
                       bounds=[(0, max_weight)] * n, method="highs")
    if not res.success:
        raise OptimizationError(f"income allocation infeasible: {res.message}")
    w = res.x
    income = float(budget * (w @ y))
    return {"weights": {c["symbol"]: float(wi) for c, wi in zip(candidates, w) if wi > 1e-6},
            "portfolio_yield": float(w @ y), "annual_income": income, "meets_target": income >= target_income,
            "required_budget_for_target": target_income / float(w @ y) if w @ y > 0 else float("inf"),
            "average_safety": float(w @ safety)}


# =============================================================================
# SECTION 110. MODEL PORTFOLIO MANAGEMENT
# =============================================================================


@dataclass
class ModelPortfolio(ResultBase):
    model_id: str
    name: str
    targets: dict[str, float]
    tolerance_bands: dict[str, float] = field(default_factory=dict)
    default_band: float = 0.03
    description: str = ""
    version: int = 1

    def validate(self) -> None:
        total = sum(self.targets.values())
        require(abs(total - 1.0) <= 1e-6, "model targets must sum to 1", total=total)
        require(all(v >= 0 for v in self.targets.values()), "model targets must be non-negative")

    def band(self, symbol: str) -> float:
        return self.tolerance_bands.get(symbol, self.default_band)


MODEL_LIBRARY: dict[str, ModelPortfolio] = {
    "income_conservative": ModelPortfolio("income_conservative", "Conservative Income",
                                          {"IEF": 0.35, "LQD": 0.25, "SPY": 0.20, "GLD": 0.05, "TLT": 0.15},
                                          description="Capital preservation with modest equity exposure."),
    "balanced_60_40": ModelPortfolio("balanced_60_40", "Balanced 60/40", {"SPY": 0.45, "QQQ": 0.15, "IEF": 0.25, "LQD": 0.15},
                                     description="Classic balanced allocation."),
    "growth": ModelPortfolio("growth", "Growth", {"SPY": 0.45, "QQQ": 0.30, "LQD": 0.10, "GLD": 0.05, "IEF": 0.10},
                             description="Equity-heavy long-horizon allocation."),
    "all_weather": ModelPortfolio("all_weather", "All Weather Style", {"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075,
                                                                       "USO": 0.075},
                                  description="Risk-balanced across growth and inflation regimes."),
}


def drift_report(portfolio: Portfolio, model: ModelPortfolio) -> dict[str, Any]:
    """Current versus model weights with band breaches."""
    model.validate()
    weights = portfolio.weights(include_cash=True)
    rows = []
    for sym in sorted(set(weights) | set(model.targets)):
        if sym == "CASH" and sym not in model.targets:
            continue
        cur, tgt = weights.get(sym, 0.0), model.targets.get(sym, 0.0)
        rows.append({"symbol": sym, "current": cur, "target": tgt, "drift": cur - tgt,
                     "breach": abs(cur - tgt) > model.band(sym)})
    return {"model": model.name, "rows": rows, "breaches": sum(r["breach"] for r in rows),
            "tracking_distance": float(math.sqrt(sum(r["drift"] ** 2 for r in rows))),
            "cash_drag": weights.get("CASH", 0.0) - model.targets.get("CASH", 0.0)}


def model_backtest(model: ModelPortfolio, provider: Optional[MarketDataProvider] = None,
                   rebalance: str = "threshold") -> dict[str, Any]:
    """Historical simulation of a model portfolio with a rebalancing policy."""
    model.validate()
    prov = provider or get_market_data_provider()
    closes = prov.get_closes(list(model.targets))
    rets = closes.pct_change().dropna()
    w = np.array([model.targets[c] for c in closes.columns])
    sim = simulate_rebalancing_policy(rets, w, policy="threshold" if rebalance == "threshold" else "calendar",
                                      band=model.default_band)
    daily = np.diff(sim["path"]) / np.array(sim["path"][:-1])
    return {"model": model.name, "performance": performance_report(daily), "rebalances": sim["rebalances"],
            "turnover": sim["turnover"]}


def bulk_rebalance(accounts: Sequence[Portfolio], model: ModelPortfolio, *, min_trade_value: float = 50.0) -> dict[str, Any]:
    """Generate rebalancing orders for many accounts following one model."""
    model.validate()
    orders = {}
    summary = Counter()
    for acct in accounts:
        rep = drift_report(acct, model)
        if not rep["breaches"]:
            summary["within_band"] += 1
            continue
        missing = [s for s in model.targets if s not in acct.symbols]
        if missing:
            summary["needs_new_positions"] += 1
        targets = {s: model.targets[s] for s in model.targets if s in acct.symbols}
        orders[acct.name] = rebalance_orders(acct, targets, min_trade_value=min_trade_value)
        summary["rebalanced"] += 1
    return {"orders": orders, "summary": dict(summary)}


# =============================================================================
# SECTION 111. CALCULATION LINEAGE
# =============================================================================


@dataclass
class CalculationRecord(ResultBase):
    record_id: str
    function: str
    inputs_hash: str
    output_hash: str
    started_at: str
    duration_ms: float
    engine_version: str
    inputs_preview: dict[str, Any]
    parent_id: Optional[str] = None


class LineageTracker:
    """Records which function produced which result from which inputs.

    Hashes make every stored analysis reproducible: re-running the function
    with the same inputs must produce the same output hash.
    """

    ENGINE_VERSION = "1.0.0"

    def __init__(self, max_records: int = 10_000) -> None:
        self.records: deque[CalculationRecord] = deque(maxlen=max_records)
        self._lock = threading.Lock()

    @staticmethod
    def _hash(obj: Any) -> str:
        try:
            payload = json.dumps(to_jsonable(obj), sort_keys=True, default=str)
        except (TypeError, ValueError):
            payload = repr(obj)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    @staticmethod
    def _preview(kwargs: Mapping[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in list(kwargs.items())[:12]:
            if isinstance(v, (int, float, str, bool)) or v is None:
                out[k] = v
            elif isinstance(v, (list, tuple, np.ndarray, pd.Series)):
                out[k] = f"<{type(v).__name__} len={len(v)}>"
            else:
                out[k] = f"<{type(v).__name__}>"
        return out

    def track(self, func: Callable[..., Any], *args: Any, parent_id: Optional[str] = None, **kwargs: Any) -> tuple[Any, CalculationRecord]:
        started = _dt.datetime.now(_dt.timezone.utc).isoformat()
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        rec = CalculationRecord(str(uuid.uuid4()), getattr(func, "__qualname__", str(func)),
                                self._hash({"args": args, "kwargs": kwargs}), self._hash(result), started,
                                (time.perf_counter() - t0) * 1000, self.ENGINE_VERSION,
                                self._preview({**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}), parent_id)
        with self._lock:
            self.records.append(rec)
        return result, rec

    def verify(self, record: CalculationRecord, func: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        """Re-run a calculation and confirm it reproduces the recorded output."""
        if self._hash({"args": args, "kwargs": kwargs}) != record.inputs_hash:
            return False
        return self._hash(func(*args, **kwargs)) == record.output_hash

    def history(self, function: Optional[str] = None, limit: int = 100) -> list[CalculationRecord]:
        items = [r for r in reversed(self.records) if function is None or r.function == function]
        return items[:limit]

    def statistics(self) -> dict[str, Any]:
        by_fn: dict[str, list[float]] = defaultdict(list)
        for r in self.records:
            by_fn[r.function].append(r.duration_ms)
        return {fn: {"calls": len(v), "mean_ms": float(np.mean(v)), "p95_ms": float(np.percentile(v, 95))}
                for fn, v in by_fn.items()}


# =============================================================================
# SECTION 112. LOCALISATION AND FORMATTING
# =============================================================================


CURRENCY_FORMATS: dict[str, dict[str, Any]] = {
    "USD": {"symbol": "$", "decimals": 2, "prefix": True},
    "EUR": {"symbol": "€", "decimals": 2, "prefix": False},
    "GBP": {"symbol": "£", "decimals": 2, "prefix": True},
    "JPY": {"symbol": "¥", "decimals": 0, "prefix": True},
    "CHF": {"symbol": "CHF", "decimals": 2, "prefix": True},
    "KES": {"symbol": "KSh", "decimals": 2, "prefix": True},
    "INR": {"symbol": "₹", "decimals": 2, "prefix": True},
    "BTC": {"symbol": "₿", "decimals": 8, "prefix": True},
}

LOCALE_SEPARATORS: dict[str, tuple[str, str]] = {
    "en": (",", "."), "en-US": (",", "."), "en-GB": (",", "."), "de": (".", ","), "fr": (" ", ","),
    "es": (".", ","), "it": (".", ","), "ja": (",", "."), "sw": (",", "."), "en-IN": (",", "."),
}


def format_number(value: float, decimals: int = 2, locale: str = "en") -> str:
    """Format a number with locale thousands and decimal separators (Indian grouping for en-IN)."""
    if value is None or not math.isfinite(value):
        return "n/a"
    thousands, decimal = LOCALE_SEPARATORS.get(locale, LOCALE_SEPARATORS["en"])
    sign = "-" if value < 0 else ""
    text = f"{abs(value):.{decimals}f}"
    whole, _, frac = text.partition(".")
    if locale == "en-IN" and len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = thousands.join(groups + [tail])
    else:
        whole = f"{int(whole):,}".replace(",", thousands)
    return sign + whole + (decimal + frac if frac else "")


def format_currency(value: float, currency: str = "USD", locale: str = "en", *, compact: bool = False) -> str:
    """Locale-aware currency formatting with optional compact (K/M/B) notation."""
    spec = CURRENCY_FORMATS.get(currency.upper(), {"symbol": currency.upper() + " ", "decimals": 2, "prefix": True})
    if value is None or not math.isfinite(value):
        return "n/a"
    if compact and abs(value) >= 1_000:
        for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(value) >= threshold:
                body = format_number(value / threshold, 2, locale) + suffix
                break
    else:
        body = format_number(value, spec["decimals"], locale)
    neg = body.startswith("-")
    body = body.lstrip("-")
    out = f"{spec['symbol']}{body}" if spec["prefix"] else f"{body} {spec['symbol']}"
    return ("-" if neg else "") + out


def format_percent(value: float, decimals: int = 2, locale: str = "en", *, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    text = format_number(value * 100, decimals, locale)
    if signed and value > 0:
        text = "+" + text
    return text + (" %" if locale in {"fr", "de"} else "%")


def format_basis_points(value: float) -> str:
    return f"{value * 1e4:+.1f} bp"


def parse_localized_number(text: str, locale: str = "en") -> float:
    """Parse '1.234,56' (de) or '1,234.56' (en) style numbers."""
    thousands, decimal = LOCALE_SEPARATORS.get(locale, LOCALE_SEPARATORS["en"])
    cleaned = re.sub(r"[^\d\-" + re.escape(thousands + decimal) + "]", "", text.strip())
    cleaned = cleaned.replace(thousands, "").replace(decimal, ".")
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValidationError(f"cannot parse number '{text}'") from exc


def humanize_duration(seconds: float) -> str:
    """'3d 4h', '12m 5s' style durations."""
    s = int(abs(seconds))
    parts = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        if s >= size or (unit == "s" and not parts):
            parts.append(f"{s // size}{unit}")
            s %= size
        if len(parts) == 2:
            break
    return " ".join(parts)


# =============================================================================
# SECTION 113. REPORT SCHEDULING
# =============================================================================


def _parse_cron_field(field_text: str, low: int, high: int) -> set[int]:
    values: set[int] = set()
    for part in field_text.split(","):
        step = 1
        if "/" in part:
            part, step_text = part.split("/")
            step = int(step_text)
            require(step > 0, "cron step must be positive")
        if part in ("*", ""):
            start, end = low, high
        elif "-" in part:
            a, b = part.split("-")
            start, end = int(a), int(b)
        else:
            start = end = int(part)
        require(low <= start <= end <= high, f"cron value out of range [{low}, {high}]")
        values.update(range(start, end + 1, step))
    return values


@dataclass
class CronSchedule:
    """Five-field cron expression (minute hour day-of-month month day-of-week)."""

    expression: str

    def __post_init__(self) -> None:
        parts = self.expression.split()
        require(len(parts) == 5, "cron expressions need five fields")
        self.minutes = _parse_cron_field(parts[0], 0, 59)
        self.hours = _parse_cron_field(parts[1], 0, 23)
        self.days = _parse_cron_field(parts[2], 1, 31)
        self.months = _parse_cron_field(parts[3], 1, 12)
        self.weekdays = {d % 7 for d in _parse_cron_field(parts[4], 0, 7)}
        self._dom_any = parts[2] == "*"
        self._dow_any = parts[4] == "*"

    def matches(self, t: _dt.datetime) -> bool:
        cron_dow = (t.weekday() + 1) % 7  # cron: 0 = Sunday
        if self._dom_any and self._dow_any:
            day_ok = True
        elif self._dom_any:
            day_ok = cron_dow in self.weekdays
        elif self._dow_any:
            day_ok = t.day in self.days
        else:
            day_ok = t.day in self.days or cron_dow in self.weekdays
        return t.minute in self.minutes and t.hour in self.hours and t.month in self.months and day_ok

    def next_run(self, after: _dt.datetime, max_minutes: int = 366 * 24 * 60) -> _dt.datetime:
        t = (after + _dt.timedelta(minutes=1)).replace(second=0, microsecond=0)
        for _ in range(max_minutes):
            if t.month not in self.months:
                t = (t.replace(day=1, hour=0, minute=0) + _dt.timedelta(days=32)).replace(day=1)
                continue
            if self.matches(t):
                return t
            if t.hour not in self.hours:
                t = t.replace(minute=0) + _dt.timedelta(hours=1)
                continue
            t += _dt.timedelta(minutes=1)
        raise ValidationError("no run time found within a year")

    def upcoming(self, after: _dt.datetime, count: int = 5) -> list[_dt.datetime]:
        out, t = [], after
        for _ in range(count):
            t = self.next_run(t)
            out.append(t)
        return out


SCHEDULE_PRESETS: dict[str, str] = {
    "daily_close": "15 21 * * 1-5",
    "weekly_monday": "0 7 * * 1",
    "month_end": "0 22 28-31 * *",
    "quarterly": "0 6 1 1,4,7,10 *",
    "hourly_market": "0 14-21 * * 1-5",
}


@dataclass
class ScheduledReport(ResultBase):
    schedule_id: str
    owner_id: str
    report_type: str
    cron: str
    parameters: dict[str, Any]
    recipients: list[str]
    format: ReportFormat = ReportFormat.MARKDOWN
    active: bool = True
    last_run: Optional[str] = None


class ReportScheduler:
    """Determines which scheduled reports are due and runs them through callbacks."""

    def __init__(self) -> None:
        self.schedules: dict[str, ScheduledReport] = {}

    def add(self, owner_id: str, report_type: str, cron: str, parameters: Mapping[str, Any], recipients: Sequence[str],
            fmt: Union[ReportFormat, str] = ReportFormat.MARKDOWN) -> ScheduledReport:
        expr = SCHEDULE_PRESETS.get(cron, cron)
        CronSchedule(expr)
        for r in recipients:
            validate_email(r)
        item = ScheduledReport(str(uuid.uuid4()), owner_id, report_type, expr, dict(parameters), list(recipients),
                               ReportFormat(fmt))
        self.schedules[item.schedule_id] = item
        return item

    def due(self, now: _dt.datetime) -> list[ScheduledReport]:
        out = []
        for s in self.schedules.values():
            if not s.active:
                continue
            cron = CronSchedule(s.cron)
            last = _dt.datetime.fromisoformat(s.last_run) if s.last_run else now - _dt.timedelta(days=1)
            if cron.next_run(last) <= now:
                out.append(s)
        return out

    def run_due(self, now: _dt.datetime, runner: Callable[[ScheduledReport], Any]) -> list[dict[str, Any]]:
        results = []
        for s in self.due(now):
            try:
                output = runner(s)
                status = "ok"
            except Exception as exc:  # noqa: BLE001 - recorded per schedule
                output, status = str(exc), "error"
            s.last_run = now.isoformat()
            results.append({"schedule_id": s.schedule_id, "status": status, "output": output})
        return results


# =============================================================================
# SECTION 114. BOND RELATIVE VALUE
# =============================================================================


@dataclass
class BondQuote(ResultBase):
    identifier: str
    issuer: str
    coupon_rate: float
    years_to_maturity: float
    price: float
    rating: str = "BBB"
    frequency: int = 2

    @property
    def ytm(self) -> float:
        return bond_ytm(self.price, 100.0, self.coupon_rate, self.years_to_maturity, self.frequency)


def spread_to_curve(bond: BondQuote, curve: Mapping[float, float]) -> float:
    """Yield spread of a bond over an interpolated benchmark curve."""
    tenors = sorted(curve)
    bench = linear_interpolate(bond.years_to_maturity, tenors, [curve[t] for t in tenors])
    return bond.ytm - bench


def fit_spread_curve(bonds: Sequence[BondQuote], curve: Mapping[float, float]) -> dict[str, Any]:
    """Fit spread = a + b*ln(maturity) across an issuer's or rating's bonds; flag rich/cheap residuals."""
    require(len(bonds) >= 3, "need at least three bonds to fit a spread curve")
    m = np.array([b.years_to_maturity for b in bonds])
    s = np.array([spread_to_curve(b, curve) for b in bonds])
    coef = np.polyfit(np.log(m), s, 1)
    fitted = np.polyval(coef, np.log(m))
    resid = s - fitted
    sd = float(resid.std(ddof=1)) if len(resid) > 2 else float("nan")
    rows = []
    for b, spread, fit, r in zip(bonds, s, fitted, resid):
        z = r / sd if sd and sd > 0 else 0.0
        rows.append({"identifier": b.identifier, "maturity": b.years_to_maturity, "spread_bp": spread * 1e4,
                     "fitted_bp": fit * 1e4, "residual_bp": r * 1e4, "zscore": z,
                     "signal": "cheap" if z > 1 else "rich" if z < -1 else "fair"})
    return {"slope_per_log_year_bp": coef[0] * 1e4, "intercept_bp": coef[1] * 1e4, "bonds": rows}


def rating_spread_matrix(bonds: Sequence[BondQuote], curve: Mapping[float, float],
                         buckets: Sequence[tuple[float, float]] = ((0, 3), (3, 7), (7, 12), (12, 40))) -> pd.DataFrame:
    """Median spread (bp) by rating and maturity bucket."""
    rows = []
    for b in bonds:
        for lo, hi in buckets:
            if lo <= b.years_to_maturity < hi:
                rows.append({"rating": b.rating, "bucket": f"{lo}-{hi}y", "spread_bp": spread_to_curve(b, curve) * 1e4})
    require(bool(rows), "no bonds fell into the maturity buckets")
    return pd.DataFrame(rows).pivot_table(index="rating", columns="bucket", values="spread_bp", aggfunc="median")


def breakeven_spread_widening(bond: BondQuote, horizon_years: float = 1.0) -> float:
    """Spread widening (bp) that wipes out one horizon of carry."""
    dur = modified_duration(100.0, bond.coupon_rate, bond.ytm, bond.years_to_maturity, bond.frequency)
    return bond.ytm * horizon_years / max(dur - horizon_years, 1e-6) * 1e4


def switch_analysis(sell: BondQuote, buy: BondQuote, curve: Mapping[float, float]) -> dict[str, float]:
    """Yield pickup, duration change and spread comparison of a bond swap."""
    ds = modified_duration(100.0, sell.coupon_rate, sell.ytm, sell.years_to_maturity, sell.frequency)
    db = modified_duration(100.0, buy.coupon_rate, buy.ytm, buy.years_to_maturity, buy.frequency)
    return {"yield_pickup_bp": (buy.ytm - sell.ytm) * 1e4, "duration_change": db - ds,
            "spread_pickup_bp": (spread_to_curve(buy, curve) - spread_to_curve(sell, curve)) * 1e4,
            "pickup_per_duration_bp": (buy.ytm - sell.ytm) * 1e4 / max(abs(db - ds), 0.25)}


# =============================================================================
# SECTION 115. SECTOR REFERENCE DATA AND PEER STATISTICS
# =============================================================================


# Indicative median ratios by sector used when no peer set is available.
SECTOR_BENCHMARKS: dict[str, dict[str, float]] = {
    "Technology": {"gross_margin": 0.58, "operating_margin": 0.22, "net_margin": 0.17, "roe": 0.22, "current_ratio": 2.2,
                   "debt_to_equity": 0.45, "pe_ratio": 27.0, "ev_to_ebitda": 18.0, "revenue_growth": 0.10},
    "Health Care": {"gross_margin": 0.62, "operating_margin": 0.16, "net_margin": 0.11, "roe": 0.16, "current_ratio": 1.8,
                    "debt_to_equity": 0.65, "pe_ratio": 22.0, "ev_to_ebitda": 14.0, "revenue_growth": 0.06},
    "Financials": {"net_margin": 0.20, "roe": 0.11, "debt_to_equity": 2.5, "pe_ratio": 12.5, "pb_ratio": 1.3,
                   "revenue_growth": 0.05},
    "Consumer Staples": {"gross_margin": 0.36, "operating_margin": 0.13, "net_margin": 0.08, "roe": 0.20, "current_ratio": 1.0,
                         "debt_to_equity": 1.0, "pe_ratio": 21.0, "ev_to_ebitda": 14.0, "revenue_growth": 0.04},
    "Consumer Discretionary": {"gross_margin": 0.38, "operating_margin": 0.10, "net_margin": 0.06, "roe": 0.18,
                               "current_ratio": 1.4, "debt_to_equity": 1.1, "pe_ratio": 20.0, "ev_to_ebitda": 12.0,
                               "revenue_growth": 0.06},
    "Energy": {"gross_margin": 0.30, "operating_margin": 0.12, "net_margin": 0.08, "roe": 0.14, "current_ratio": 1.3,
               "debt_to_equity": 0.5, "pe_ratio": 11.0, "ev_to_ebitda": 6.0, "revenue_growth": 0.03},
    "Industrials": {"gross_margin": 0.30, "operating_margin": 0.12, "net_margin": 0.08, "roe": 0.17, "current_ratio": 1.4,
                    "debt_to_equity": 0.9, "pe_ratio": 19.0, "ev_to_ebitda": 12.5, "revenue_growth": 0.05},
    "Utilities": {"gross_margin": 0.40, "operating_margin": 0.20, "net_margin": 0.11, "roe": 0.10, "current_ratio": 0.8,
                  "debt_to_equity": 1.6, "pe_ratio": 17.0, "ev_to_ebitda": 11.0, "revenue_growth": 0.03},
    "Materials": {"gross_margin": 0.28, "operating_margin": 0.13, "net_margin": 0.08, "roe": 0.13, "current_ratio": 1.7,
                  "debt_to_equity": 0.6, "pe_ratio": 16.0, "ev_to_ebitda": 9.0, "revenue_growth": 0.04},
    "Real Estate": {"operating_margin": 0.30, "net_margin": 0.20, "roe": 0.07, "debt_to_equity": 1.2, "pe_ratio": 30.0,
                    "ev_to_ebitda": 18.0, "revenue_growth": 0.05},
    "Communication Services": {"gross_margin": 0.55, "operating_margin": 0.20, "net_margin": 0.13, "roe": 0.15,
                               "current_ratio": 1.3, "debt_to_equity": 0.8, "pe_ratio": 18.0, "ev_to_ebitda": 10.0,
                               "revenue_growth": 0.06},
}


def sector_relative_ratios(ratios: Mapping[str, float], sector: str) -> list[dict[str, Any]]:
    """Company ratios relative to indicative sector medians."""
    bench = SECTOR_BENCHMARKS.get(sector)
    require(bench is not None, f"no benchmarks for sector '{sector}'", available=sorted(SECTOR_BENCHMARKS))
    hib = {m: h for dim in COMPARISON_DIMENSIONS.values() for m, h in dim}
    rows = []
    for k, ref in bench.items():
        v = ratios.get(k)
        if v is None or not math.isfinite(v):
            continue
        rel = v / ref - 1 if ref else float("nan")
        better = (v >= ref) if hib.get(k, True) else (v <= ref)
        rows.append({"ratio": k, "company": v, "sector_median": ref, "relative": rel,
                     "assessment": "above sector" if better else "below sector"})
    return rows


def peer_statistics(values: Mapping[str, float]) -> dict[str, Any]:
    """Distribution summary of one metric across a peer group (with outlier-robust stats)."""
    arr = np.array([v for v in values.values() if v is not None and math.isfinite(v)], dtype=float)
    require(len(arr) >= 3, "need at least three peer values")
    med = float(np.median(arr))
    return {"count": int(len(arr)), "mean": float(arr.mean()), "median": med, "trimmed_mean": float(sstats.trim_mean(arr, 0.1)),
            "std": float(arr.std(ddof=1)), "mad": float(np.median(np.abs(arr - med))),
            "q1": float(np.quantile(arr, 0.25)), "q3": float(np.quantile(arr, 0.75)),
            "best": max(values, key=lambda k: values[k] if math.isfinite(values[k]) else -np.inf),
            "worst": min(values, key=lambda k: values[k] if math.isfinite(values[k]) else np.inf)}


# =============================================================================
# SECTION 116. ADVANCED PORTFOLIO OPTIMISATION
# =============================================================================


def tracking_error_minimization(asset_returns: Any, benchmark_returns: ArrayLike, *, max_assets: Optional[int] = None,
                                names: Optional[Sequence[str]] = None, max_weight: float = 1.0) -> dict[str, Any]:
    """Index replication: minimise tracking error to a benchmark (optional cardinality by greedy pruning)."""
    x = as_matrix(asset_returns, "asset_returns", min_rows=20)
    b = as_array(benchmark_returns, "benchmark_returns")
    require(len(b) == x.shape[0], "benchmark must align with asset returns")
    n = x.shape[1]
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(n)]
    active = list(range(n))

    def solve(idx: list[int]) -> np.ndarray:
        sub = x[:, idx]
        k = len(idx)
        res = sopt.minimize(lambda w: float(np.var(sub @ w - b, ddof=1)), np.full(k, 1 / k), method="SLSQP",
                            bounds=[(0, max_weight)] * k, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                            options={"ftol": 1e-14, "maxiter": 1000})
        return res.x

    w = solve(active)
    while max_assets is not None and len(active) > max_assets:
        drop = int(np.argmin(w))
        active.pop(drop)
        w = solve(active)
    full = np.zeros(n)
    full[active] = w
    te = float(np.std(x @ full - b, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    return {"weights": {labels[i]: float(full[i]) for i in range(n) if full[i] > 1e-6}, "tracking_error": te,
            "holdings": len(active), "r_squared": float(np.corrcoef(x @ full, b)[0, 1] ** 2)}


def turnover_constrained_rebalance(current: ArrayLike, expected_returns: ArrayLike, cov: Any, *, max_turnover: float = 0.2,
                                   risk_aversion: float = 3.0, cost_bps: float = 10.0) -> dict[str, Any]:
    """Mean-variance step from current weights with a turnover budget and linear costs."""
    w0 = ensure_weights(current)
    cons = OptimizationConstraints(max_turnover=max_turnover, current_weights=w0.tolist())
    res = mean_variance_optimize(expected_returns, cov, risk_aversion=risk_aversion, constraints=cons,
                                 transaction_cost=cost_bps / 1e4)
    w1 = np.array(list(res.weights.values()))
    return {"result": res, "turnover": float(np.abs(w1 - w0).sum()),
            "estimated_cost": float(np.abs(w1 - w0).sum() * cost_bps / 1e4)}


def multi_period_glide_optimization(expected_returns: ArrayLike, cov: Any, horizons: Sequence[int],
                                    risk_aversion_start: float = 2.0, risk_aversion_end: float = 8.0) -> list[dict[str, Any]]:
    """Sequence of optimal portfolios as risk aversion rises towards a target date."""
    out = []
    n = len(horizons)
    for i, h in enumerate(horizons):
        lam = risk_aversion_start + (risk_aversion_end - risk_aversion_start) * (i / max(n - 1, 1))
        r = mean_variance_optimize(expected_returns, cov, risk_aversion=lam)
        out.append({"years_to_target": h, "risk_aversion": lam, "weights": r.weights, "volatility": r.volatility,
                    "expected_return": r.expected_return})
    return out


def risk_budget_allocation(cov: Any, budgets: Mapping[str, float], names: Sequence[str]) -> OptimizationResult:
    """Risk budgeting with named budgets (e.g. 50% equity risk, 30% rates, 20% commodities)."""
    b = np.array([budgets.get(n, 0.0) for n in names], dtype=float)
    require(bool(np.all(b > 0)), "every asset needs a positive risk budget")
    return risk_parity_portfolio(cov, risk_budget=b, names=names)


def portfolio_tilts_from_signals(base_weights: Mapping[str, float], signals: Mapping[str, float], *,
                                 max_tilt: float = 0.05, scale: float = 0.02) -> dict[str, float]:
    """Tactical tilts: shift weight towards positive z-score signals within limits, re-normalised."""
    w = dict(base_weights)
    for k, z in signals.items():
        if k in w:
            w[k] = max(0.0, w[k] + clamp(z * scale, -max_tilt, max_tilt))
    total = sum(w.values())
    require(total > 0, "tilted weights sum to zero")
    return {k: v / total for k, v in w.items()}


def cardinality_heuristic(expected_returns: ArrayLike, cov: Any, k: int, *, names: Optional[Sequence[str]] = None,
                          risk_free: float = DEFAULT_RISK_FREE_RATE) -> OptimizationResult:
    """Maximum-Sharpe portfolio restricted to at most k assets (greedy backward elimination)."""
    mu = as_array(expected_returns, "expected_returns")
    c = as_matrix(cov, "cov", square=True)
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(len(mu))]
    keep = list(range(len(mu)))
    while len(keep) > k:
        best_sr, drop = -np.inf, None
        for j in keep:
            trial = [i for i in keep if i != j]
            try:
                r = maximum_sharpe_portfolio(mu[trial], c[np.ix_(trial, trial)], risk_free=risk_free)
            except (ValidationError, OptimizationError):
                continue
            if r.sharpe_ratio > best_sr:
                best_sr, drop = r.sharpe_ratio, j
        require(drop is not None, "no feasible subset found")
        keep.remove(drop)
    res = maximum_sharpe_portfolio(mu[keep], c[np.ix_(keep, keep)], names=[labels[i] for i in keep], risk_free=risk_free)
    res.method = f"max_sharpe_cardinality_{k}"
    return res


# =============================================================================
# SECTION 117. DATA QUALITY MONITORING
# =============================================================================


@dataclass
class DataQualityIssue(ResultBase):
    dataset: str
    check: str
    severity: str
    message: str
    affected: int


def stale_data_check(frame: pd.DataFrame, as_of: Union[str, _dt.date], max_age_days: int = 3, dataset: str = "prices") -> list[DataQualityIssue]:
    """Flag datasets whose last observation is older than allowed (business days)."""
    require(isinstance(frame.index, pd.DatetimeIndex) and len(frame) > 0, "frame needs a non-empty DatetimeIndex")
    last = frame.index[-1].date()
    age = business_days_between(last, parse_date(as_of))
    if age > max_age_days:
        return [DataQualityIssue(dataset, "staleness", "high" if age > 2 * max_age_days else "medium",
                                 f"last observation {last} is {age} business days old", age)]
    return []


def cross_source_reconciliation(primary: pd.Series, secondary: pd.Series, tolerance: float = 0.005,
                                dataset: str = "prices") -> list[DataQualityIssue]:
    """Compare two vendors' series and flag dates that disagree beyond a tolerance."""
    joined = pd.concat([primary.rename("a"), secondary.rename("b")], axis=1).dropna()
    diff = (joined["a"] / joined["b"] - 1).abs()
    bad = diff[diff > tolerance]
    missing = len(primary.index.symmetric_difference(secondary.index))
    issues = []
    if len(bad):
        issues.append(DataQualityIssue(dataset, "reconciliation", "high" if diff.max() > 5 * tolerance else "medium",
                                       f"{len(bad)} observations differ by more than {tolerance:.2%} (max {diff.max():.2%})",
                                       int(len(bad))))
    if missing:
        issues.append(DataQualityIssue(dataset, "coverage", "low", f"{missing} dates present in only one source", missing))
    return issues


def statement_quality_checks(company: CompanyFinancials) -> list[DataQualityIssue]:
    """Accounting identity and plausibility checks on uploaded statements."""
    issues = []
    for p in company.periods:
        for w in validate_statements(p):
            issues.append(DataQualityIssue(company.ticker, "statement_integrity", "medium", f"{p.period}: {w}", 1))
        if p.income.shares_basic <= 0:
            issues.append(DataQualityIssue(company.ticker, "missing_shares", "low", f"{p.period}: share count missing", 1))
    periods = [p.period for p in company.periods]
    if len(set(periods)) != len(periods):
        issues.append(DataQualityIssue(company.ticker, "duplicates", "high", "duplicate reporting periods", len(periods) - len(set(periods))))
    return issues


def data_quality_report(issues: Sequence[DataQualityIssue]) -> dict[str, Any]:
    """Aggregate issues into a score and severity counts."""
    weights = {"high": 15, "medium": 5, "low": 1}
    counts = Counter(i.severity for i in issues)
    score = max(0, 100 - sum(weights.get(i.severity, 1) for i in issues))
    return {"score": score, "issues": len(issues), "by_severity": dict(counts),
            "status": "healthy" if score >= 90 else "degraded" if score >= 60 else "poor",
            "details": [i.to_dict() for i in issues]}


# =============================================================================
# SECTION 118. EXOTIC OPTIONS
# =============================================================================


def digital_option_price(spot: float, strike: float, t: float, rate: float, vol: float,
                         option_type: Union[OptionType, str] = OptionType.CALL, payout: float = 1.0,
                         dividend: float = 0.0) -> float:
    """Cash-or-nothing digital option (closed form)."""
    _, d2 = _d1_d2(spot, strike, t, rate, vol, dividend)
    kind = OptionType(option_type)
    prob = sstats.norm.cdf(d2) if kind is OptionType.CALL else sstats.norm.cdf(-d2)
    return float(payout * math.exp(-rate * t) * prob)


def barrier_option_price(spot: float, strike: float, barrier: float, t: float, rate: float, vol: float, *,
                         kind: str = "down-and-out", option_type: Union[OptionType, str] = OptionType.CALL,
                         dividend: float = 0.0, rebate: float = 0.0) -> float:
    """Continuously monitored single-barrier options (Reiner-Rubinstein formulas, zero rebate by default)."""
    ensure_positive(barrier, "barrier")
    require(kind in {"down-and-out", "down-and-in", "up-and-out", "up-and-in"}, "unknown barrier type")
    cp = OptionType(option_type)
    phi = 1 if cp is OptionType.CALL else -1
    eta = 1 if kind.startswith("down") else -1
    if (eta == 1 and spot <= barrier) or (eta == -1 and spot >= barrier):
        knocked_in = kind.endswith("in")
        vanilla = black_scholes_price(spot, strike, t, rate, vol, cp, dividend)
        return vanilla if knocked_in else rebate * math.exp(-rate * t)
    s, k, h, r, q, v = spot, strike, barrier, rate, dividend, vol
    mu = (r - q - 0.5 * v**2) / v**2
    sqt = v * math.sqrt(t)
    x1 = math.log(s / k) / sqt + (1 + mu) * sqt
    x2 = math.log(s / h) / sqt + (1 + mu) * sqt
    y1 = math.log(h**2 / (s * k)) / sqt + (1 + mu) * sqt
    y2 = math.log(h / s) / sqt + (1 + mu) * sqt
    N = sstats.norm.cdf
    A = phi * s * math.exp(-q * t) * N(phi * x1) - phi * k * math.exp(-r * t) * N(phi * x1 - phi * sqt)
    B = phi * s * math.exp(-q * t) * N(phi * x2) - phi * k * math.exp(-r * t) * N(phi * x2 - phi * sqt)
    C = (phi * s * math.exp(-q * t) * (h / s) ** (2 * (mu + 1)) * N(eta * y1)
         - phi * k * math.exp(-r * t) * (h / s) ** (2 * mu) * N(eta * y1 - eta * sqt))
    D = (phi * s * math.exp(-q * t) * (h / s) ** (2 * (mu + 1)) * N(eta * y2)
         - phi * k * math.exp(-r * t) * (h / s) ** (2 * mu) * N(eta * y2 - eta * sqt))
    vanilla = black_scholes_price(spot, strike, t, rate, vol, cp, dividend)
    if cp is OptionType.CALL:
        if kind == "down-and-in":
            price = C if k >= h else A - B + D
        elif kind == "up-and-in":
            price = A if k >= h else B - C + D
        elif kind == "down-and-out":
            price = A - C if k >= h else B - D
        else:
            price = 0.0 if k >= h else A - B + C - D
    else:
        if kind == "down-and-in":
            price = B - C + D if k >= h else A
        elif kind == "up-and-in":
            price = A - B + D if k >= h else C
        elif kind == "down-and-out":
            price = A - B + C - D if k >= h else 0.0
        else:
            price = B - D if k >= h else A - C
    return float(max(min(price, vanilla), 0.0))


def barrier_option_mc(spot: float, strike: float, barrier: float, t: float, rate: float, vol: float, *,
                      kind: str = "down-and-out", option_type: Union[OptionType, str] = OptionType.CALL,
                      steps: int = 252, paths: int = 50_000, seed: Optional[int] = None) -> dict[str, float]:
    """Monte Carlo barrier option with Brownian-bridge crossing correction."""
    cp = OptionType(option_type)
    rng = np.random.default_rng(seed)
    dt = t / steps
    s = np.full(paths, float(spot))
    alive = np.ones(paths, dtype=bool) if kind.endswith("out") else np.zeros(paths, dtype=bool)
    hit = np.zeros(paths, dtype=bool)
    down = kind.startswith("down")
    for _ in range(steps):
        s_next = s * np.exp((rate - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * rng.standard_normal(paths))
        if down:
            crossed = (s_next <= barrier) | (np.exp(-2 * np.log(np.maximum(s, barrier) / barrier) *
                                                    np.log(np.maximum(s_next, barrier) / barrier) / (vol**2 * dt)) > rng.random(paths))
        else:
            crossed = (s_next >= barrier) | (np.exp(-2 * np.log(barrier / np.minimum(s, barrier)) *
                                                    np.log(barrier / np.minimum(s_next, barrier)) / (vol**2 * dt)) > rng.random(paths))
        hit |= crossed
        s = s_next
    payoff = np.maximum(s - strike, 0) if cp is OptionType.CALL else np.maximum(strike - s, 0)
    payoff = payoff * (~hit if kind.endswith("out") else hit)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths)),
            "knock_probability": float(hit.mean())}


def lookback_option_mc(spot: float, t: float, rate: float, vol: float, *, floating: bool = True,
                       option_type: Union[OptionType, str] = OptionType.CALL, strike: Optional[float] = None,
                       steps: int = 252, paths: int = 30_000, seed: Optional[int] = None) -> dict[str, float]:
    """Lookback option by simulation (floating or fixed strike)."""
    cp = OptionType(option_type)
    p = simulate_gbm(spot, rate, vol, t, steps, paths, seed=seed)
    if floating:
        payoff = p[:, -1] - p.min(axis=1) if cp is OptionType.CALL else p.max(axis=1) - p[:, -1]
    else:
        require(strike is not None, "fixed-strike lookbacks need a strike")
        payoff = np.maximum(p.max(axis=1) - strike, 0) if cp is OptionType.CALL else np.maximum(strike - p.min(axis=1), 0)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths))}


def basket_option_mc(spots: ArrayLike, weights: ArrayLike, strike: float, t: float, rate: float, cov: Any, *,
                     option_type: Union[OptionType, str] = OptionType.CALL, paths: int = 50_000,
                     seed: Optional[int] = None) -> dict[str, float]:
    """European option on a weighted basket of correlated assets."""
    s0 = as_array(spots, "spots")
    w = as_array(weights, "weights")
    c = nearest_psd(as_matrix(cov, "cov", square=True))
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(c + 1e-14 * np.eye(len(s0)))
    z = rng.standard_normal((paths, len(s0))) @ chol.T
    st = s0 * np.exp((rate - 0.5 * np.diag(c)) * t + math.sqrt(t) * z)
    basket = st @ w
    payoff = np.maximum(basket - strike, 0) if OptionType(option_type) is OptionType.CALL else np.maximum(strike - basket, 0)
    disc = math.exp(-rate * t) * payoff
    return {"price": float(disc.mean()), "standard_error": float(disc.std(ddof=1) / math.sqrt(paths))}


# =============================================================================
# SECTION 119. ACCOUNTING SCHEDULES
# =============================================================================


def depreciation_schedule(cost: float, salvage: float, life_years: int, method: str = "straight_line",
                          *, units: Optional[Sequence[float]] = None, total_units: Optional[float] = None) -> list[dict[str, float]]:
    """Straight-line, double-declining (switching to SL), sum-of-years-digits or units-of-production."""
    ensure_positive(cost, "cost")
    ensure_int(life_years, "life_years", minimum=1)
    require(0 <= salvage < cost, "salvage must be below cost")
    base = cost - salvage
    rows = []
    book = cost
    syd = life_years * (life_years + 1) / 2
    for year in range(1, life_years + 1):
        if method == "straight_line":
            dep = base / life_years
        elif method == "double_declining":
            ddb = book * 2 / life_years
            sl = (book - salvage) / (life_years - year + 1)
            dep = max(ddb, sl)
            dep = min(dep, book - salvage)
        elif method == "sum_of_years":
            dep = base * (life_years - year + 1) / syd
        elif method == "units_of_production":
            require(units is not None and total_units, "units and total_units are required")
            dep = base * units[year - 1] / total_units
        else:
            raise ValidationError(f"unknown depreciation method '{method}'")
        book -= dep
        rows.append({"year": year, "depreciation": dep, "accumulated": cost - book, "book_value": book})
    return rows


def inventory_costing(purchases: Sequence[tuple[float, float]], units_sold: float, method: str = "fifo") -> dict[str, float]:
    """Cost of goods sold and ending inventory under FIFO, LIFO or weighted average.

    ``purchases`` are (units, unit_cost) in chronological order.
    """
    total_units = sum(u for u, _ in purchases)
    require(0 <= units_sold <= total_units, "cannot sell more units than purchased")
    total_cost = sum(u * c for u, c in purchases)
    if method == "weighted_average":
        avg = total_cost / total_units
        cogs = units_sold * avg
    elif method in {"fifo", "lifo"}:
        layers = list(purchases) if method == "fifo" else list(reversed(purchases))
        remaining, cogs = units_sold, 0.0
        for u, c in layers:
            take = min(u, remaining)
            cogs += take * c
            remaining -= take
            if remaining <= 0:
                break
    else:
        raise ValidationError(f"unknown inventory method '{method}'")
    return {"cogs": cogs, "ending_inventory": total_cost - cogs, "units_remaining": total_units - units_sold,
            "average_unit_cost_sold": cogs / units_sold if units_sold else 0.0}


def lease_liability_schedule(payment: float, rate: float, years: int, *, in_advance: bool = False) -> dict[str, Any]:
    """IFRS 16 / ASC 842 style lease liability and right-of-use asset amortisation."""
    pv = pv_annuity(payment, rate, years, due=in_advance)
    liability = pv
    rou = pv
    rows = []
    for year in range(1, years + 1):
        if in_advance:
            liability -= payment
            interest = liability * rate
            liability += interest
        else:
            interest = liability * rate
            liability = liability + interest - payment
        amort = pv / years
        rou -= amort
        rows.append({"year": year, "interest": interest, "payment": payment, "closing_liability": max(liability, 0.0),
                     "rou_amortization": amort, "rou_asset": max(rou, 0.0), "total_expense": interest + amort})
    return {"initial_liability": pv, "schedule": rows}


def revenue_recognition_schedule(contract_value: float, start: Union[str, _dt.date], months: int,
                                 milestones: Optional[Sequence[tuple[int, float]]] = None) -> list[dict[str, Any]]:
    """Ratable (straight-line) or milestone-based revenue recognition with deferred revenue balance."""
    ensure_int(months, "months", minimum=1)
    d0 = parse_date(start)
    recognized = 0.0
    rows = []
    for m in range(months):
        if milestones:
            amount = sum(contract_value * share for month, share in milestones if month == m + 1)
        else:
            amount = contract_value / months
        recognized += amount
        rows.append({"month": add_months(d0, m).isoformat(), "revenue": amount, "cumulative": recognized,
                     "deferred_revenue": contract_value - recognized})
    return rows


def effective_interest_amortization(face: float, coupon_rate: float, price: float, years: int,
                                    frequency: int = 1) -> list[dict[str, float]]:
    """Amortised cost schedule of a bond bought at a premium or discount."""
    y = bond_ytm(price, face, coupon_rate, years, frequency) / frequency
    carrying = price
    rows = []
    for period in range(1, years * frequency + 1):
        interest_income = carrying * y
        coupon = face * coupon_rate / frequency
        carrying += interest_income - coupon
        rows.append({"period": period, "interest_income": interest_income, "coupon": coupon,
                     "amortization": interest_income - coupon, "carrying_value": carrying})
    return rows


# =============================================================================
# SECTION 120. DECENTRALISED FINANCE ANALYTICS
# =============================================================================


def impermanent_loss(price_ratio_change: float) -> float:
    """Impermanent loss of a 50/50 constant-product LP position versus holding (negative = loss)."""
    ensure_positive(price_ratio_change, "price_ratio_change")
    r = price_ratio_change
    return 2 * math.sqrt(r) / (1 + r) - 1


def constant_product_swap(reserve_in: float, reserve_out: float, amount_in: float, fee: float = 0.003) -> dict[str, float]:
    """Output amount and price impact for an x*y=k automated market maker."""
    ensure_positive(reserve_in, "reserve_in")
    ensure_positive(reserve_out, "reserve_out")
    ensure_positive(amount_in, "amount_in")
    effective_in = amount_in * (1 - fee)
    out = reserve_out * effective_in / (reserve_in + effective_in)
    spot = reserve_out / reserve_in
    exec_price = out / amount_in
    return {"amount_out": out, "spot_price": spot, "execution_price": exec_price,
            "price_impact": 1 - exec_price / spot, "fee_paid": amount_in * fee}


def lp_position_value(initial_value: float, price_ratio_change: float, fee_apr: float, days: float) -> dict[str, float]:
    """LP value including fee income versus simply holding the two assets."""
    hold = initial_value * (1 + price_ratio_change) / 2
    il = impermanent_loss(price_ratio_change)
    lp_no_fees = hold * (1 + il)
    fees = lp_no_fees * fee_apr * days / 365
    return {"hold_value": hold, "lp_value": lp_no_fees + fees, "impermanent_loss": il, "fee_income": fees,
            "net_vs_hold": (lp_no_fees + fees) / hold - 1}


def staking_yield(nominal_apr: float, compounding_per_year: int = 365, inflation_rate: float = 0.0,
                  commission: float = 0.0) -> dict[str, float]:
    """Effective staking APY net of validator commission and token inflation dilution."""
    net_apr = nominal_apr * (1 - commission)
    apy = (1 + net_apr / compounding_per_year) ** compounding_per_year - 1
    return {"apy": apy, "real_yield": (1 + apy) / (1 + inflation_rate) - 1}


def liquidation_price(collateral_amount: float, debt_value: float, liquidation_threshold: float) -> float:
    """Collateral price at which a lending position becomes liquidatable."""
    ensure_positive(collateral_amount, "collateral_amount")
    ensure_in_range(liquidation_threshold, 0.01, 1.0, "liquidation_threshold")
    return debt_value / (collateral_amount * liquidation_threshold)


def health_factor(collateral_value: float, debt_value: float, liquidation_threshold: float) -> dict[str, Any]:
    hf = safe_divide(collateral_value * liquidation_threshold, debt_value, float("inf"))
    return {"health_factor": hf, "status": "liquidatable" if hf < 1 else "at risk" if hf < 1.2 else "healthy"}


# =============================================================================
# SECTION 121. STATE-SPACE MODELS AND BAYESIAN ESTIMATION
# =============================================================================


def local_level_kalman(values: ArrayLike, *, q: Optional[float] = None, r: Optional[float] = None) -> dict[str, Any]:
    """Local level model y_t = mu_t + e_t, mu_t = mu_{t-1} + w_t with MLE noise variances when not given."""
    y = as_array(values, "values", min_length=10)

    def filt(qv: float, rv: float) -> tuple[np.ndarray, np.ndarray, float]:
        n = len(y)
        mu = np.empty(n)
        p = np.empty(n)
        m, pv = y[0], rv * 10
        ll = 0.0
        for t in range(n):
            pv = pv + qv
            f = pv + rv
            e = y[t] - m
            ll += -0.5 * (math.log(2 * math.pi * f) + e**2 / f)
            k = pv / f
            m = m + k * e
            pv = (1 - k) * pv
            mu[t], p[t] = m, pv
        return mu, p, ll

    if q is None or r is None:
        var = float(np.var(np.diff(y)))
        res = sopt.minimize(lambda x: -filt(math.exp(x[0]), math.exp(x[1]))[2], [math.log(var / 2 + 1e-12)] * 2,
                            method="Nelder-Mead")
        q, r = math.exp(res.x[0]), math.exp(res.x[1])
    mu, p, ll = filt(q, r)
    return {"level": mu.tolist(), "variance": p.tolist(), "q": q, "r": r, "signal_to_noise": q / r,
            "log_likelihood": ll, "forecast": float(mu[-1]), "forecast_std": float(math.sqrt(p[-1] + q + r))}


def bayesian_mean_return(returns: ArrayLike, prior_mean: float = 0.0, prior_std: float = 0.01,
                         periods: Union[int, str] = "daily") -> dict[str, float]:
    """Normal-normal conjugate update of the mean return (known variance = sample variance)."""
    r = as_array(returns, "returns", min_length=5)
    n = len(r)
    s2 = float(r.var(ddof=1))
    prior_prec = 1 / prior_std**2
    data_prec = n / s2
    post_var = 1 / (prior_prec + data_prec)
    post_mean = post_var * (prior_prec * prior_mean + data_prec * float(r.mean()))
    k = periods_per_year(periods)
    return {"posterior_mean": post_mean, "posterior_std": math.sqrt(post_var),
            "annualized_posterior_mean": post_mean * k, "shrinkage_to_prior": prior_prec / (prior_prec + data_prec),
            "probability_positive": float(sstats.norm.sf(0, post_mean, math.sqrt(post_var)))}


def bayesian_sharpe_probability(returns: ArrayLike, threshold_annual: float = 0.0, periods: Union[int, str] = "daily",
                                draws: int = 20_000, seed: Optional[int] = None) -> dict[str, float]:
    """Posterior probability that the annualised Sharpe ratio exceeds a threshold (Jeffreys prior)."""
    r = as_array(returns, "returns", min_length=10)
    n = len(r)
    rng = np.random.default_rng(seed)
    s2 = float(r.var(ddof=1))
    sigma2 = (n - 1) * s2 / rng.chisquare(n - 1, draws)
    mu = rng.normal(float(r.mean()), np.sqrt(sigma2 / n))
    k = periods_per_year(periods)
    sr = mu / np.sqrt(sigma2) * math.sqrt(k)
    return {"posterior_median_sharpe": float(np.median(sr)), "probability_above_threshold": float((sr > threshold_annual).mean()),
            "credible_interval_95": [float(np.quantile(sr, 0.025)), float(np.quantile(sr, 0.975))]}


def beta_binomial_hit_rate(wins: int, trials: int, prior_alpha: float = 1.0, prior_beta: float = 1.0) -> dict[str, float]:
    """Posterior of a strategy's hit rate under a Beta prior."""
    ensure_int(wins, "wins", minimum=0)
    ensure_int(trials, "trials", minimum=wins)
    a, b = prior_alpha + wins, prior_beta + trials - wins
    return {"posterior_mean": a / (a + b), "ci_low": float(sstats.beta.ppf(0.025, a, b)),
            "ci_high": float(sstats.beta.ppf(0.975, a, b)), "probability_above_half": float(sstats.beta.sf(0.5, a, b))}


# =============================================================================
# SECTION 122. TREASURY AND CASH MANAGEMENT
# =============================================================================


def direct_cash_forecast(opening_cash: float, receipts: Mapping[str, Sequence[float]], disbursements: Mapping[str, Sequence[float]],
                         *, minimum_balance: float = 0.0, credit_line: float = 0.0) -> dict[str, Any]:
    """Period-by-period cash forecast from categorised receipts and payments with credit line usage."""
    periods = max([len(v) for v in list(receipts.values()) + list(disbursements.values())] or [0])
    require(periods > 0, "no cash flows supplied")
    cash = opening_cash
    drawn = 0.0
    rows = []
    for t in range(periods):
        inflow = sum(v[t] for v in receipts.values() if t < len(v))
        outflow = sum(v[t] for v in disbursements.values() if t < len(v))
        cash += inflow - outflow
        draw = 0.0
        if cash < minimum_balance:
            draw = min(minimum_balance - cash, credit_line - drawn)
            drawn += draw
            cash += draw
        elif drawn > 0 and cash > minimum_balance:
            repay = min(drawn, cash - minimum_balance)
            drawn -= repay
            cash -= repay
            draw = -repay
        rows.append({"period": t + 1, "inflows": inflow, "outflows": outflow, "net": inflow - outflow,
                     "credit_draw": draw, "credit_balance": drawn, "closing_cash": cash,
                     "shortfall": max(minimum_balance - cash, 0.0)})
    return {"periods": rows, "peak_credit_usage": max(r["credit_balance"] for r in rows),
            "funding_gap": max(r["shortfall"] for r in rows), "ending_cash": cash}


def multilateral_netting(payables: Sequence[tuple[str, str, float]]) -> dict[str, Any]:
    """Net intercompany payables (payer, payee, amount) into minimal settlement flows."""
    net: dict[str, float] = defaultdict(float)
    gross = 0.0
    for payer, payee, amt in payables:
        require(amt >= 0, "amounts must be non-negative")
        net[payer] -= amt
        net[payee] += amt
        gross += amt
    debtors = sorted([(e, -v) for e, v in net.items() if v < -1e-9], key=lambda x: -x[1])
    creditors = sorted([(e, v) for e, v in net.items() if v > 1e-9], key=lambda x: -x[1])
    settlements = []
    i = j = 0
    debtors = [list(d) for d in debtors]
    creditors = [list(c) for c in creditors]
    while i < len(debtors) and j < len(creditors):
        amt = min(debtors[i][1], creditors[j][1])
        settlements.append({"from": debtors[i][0], "to": creditors[j][0], "amount": amt})
        debtors[i][1] -= amt
        creditors[j][1] -= amt
        if debtors[i][1] <= 1e-9:
            i += 1
        if creditors[j][1] <= 1e-9:
            j += 1
    settled = sum(s["amount"] for s in settlements)
    return {"net_positions": dict(net), "settlements": settlements, "gross_flows": gross, "net_flows": settled,
            "reduction": 1 - safe_divide(settled, gross, 1.0)}


def short_term_investment_ladder(cash: float, needs: Mapping[int, float], yields: Mapping[int, float]) -> dict[str, Any]:
    """Allocate surplus cash to maturities (days) that match known outflows, rest to the longest tenor."""
    tenors = sorted(yields)
    remaining = cash
    allocations = []
    for day in sorted(needs):
        tenor = max([t for t in tenors if t <= day] or [tenors[0]])
        amt = min(needs[day], remaining)
        if amt <= 0:
            continue
        allocations.append({"tenor_days": tenor, "amount": amt, "yield": yields[tenor], "for_need_on_day": day})
        remaining -= amt
    if remaining > 0:
        allocations.append({"tenor_days": tenors[-1], "amount": remaining, "yield": yields[tenors[-1]], "for_need_on_day": None})
    income = sum(a["amount"] * a["yield"] * a["tenor_days"] / 360 for a in allocations)
    return {"allocations": allocations, "expected_interest": income,
            "weighted_yield": safe_divide(sum(a["amount"] * a["yield"] for a in allocations), cash, 0.0)}


def cash_conversion_metrics(dso: float, dio: float, dpo: float, daily_revenue: float) -> dict[str, float]:
    ccc = dso + dio - dpo
    return {"cash_conversion_cycle": ccc, "working_capital_tied_up": ccc * daily_revenue}


# =============================================================================
# SECTION 123. MANAGER SELECTION AND PERFORMANCE PERSISTENCE
# =============================================================================


def persistence_contingency(period1_returns: Mapping[str, float], period2_returns: Mapping[str, float]) -> dict[str, Any]:
    """Winner/loser contingency table and cross-product ratio test of performance persistence."""
    common = sorted(set(period1_returns) & set(period2_returns))
    require(len(common) >= 8, "need at least eight managers in both periods")
    m1 = np.median([period1_returns[k] for k in common])
    m2 = np.median([period2_returns[k] for k in common])
    ww = wl = lw = ll = 0
    for k in common:
        w1, w2 = period1_returns[k] > m1, period2_returns[k] > m2
        ww += w1 and w2
        wl += w1 and not w2
        lw += (not w1) and w2
        ll += (not w1) and (not w2)
    cpr = safe_divide(ww * ll, wl * lw, float("inf"))
    se = math.sqrt(sum(1 / max(x, 0.5) for x in (ww, wl, lw, ll)))
    z = math.log(cpr) / se if math.isfinite(cpr) and cpr > 0 else float("nan")
    return {"table": {"WW": ww, "WL": wl, "LW": lw, "LL": ll}, "cross_product_ratio": cpr, "z_score": z,
            "persistent": bool(math.isfinite(z) and z > 1.96), "p_value": float(2 * sstats.norm.sf(abs(z))) if math.isfinite(z) else float("nan")}


def style_drift(rolling_exposures: pd.DataFrame, threshold: float = 0.3) -> dict[str, Any]:
    """Detect drift in factor/style exposures across rolling windows."""
    require(len(rolling_exposures) >= 2, "need at least two exposure snapshots")
    first, last = rolling_exposures.iloc[0], rolling_exposures.iloc[-1]
    change = (last - first)
    vol = rolling_exposures.std()
    drifting = [c for c in rolling_exposures.columns if abs(change[c]) > threshold]
    return {"change": change.to_dict(), "exposure_volatility": vol.to_dict(), "drifting_factors": drifting,
            "drift_score": float(np.sqrt((change**2).sum()))}


def manager_scorecard(returns: ArrayLike, benchmark_returns: ArrayLike, *, fees: float = 0.0,
                      periods: Union[int, str] = "monthly") -> dict[str, Any]:
    """Quantitative manager due diligence score (0-100)."""
    r = as_array(returns, "returns", min_length=24)
    b = as_array(benchmark_returns, "benchmark_returns", min_length=24)
    ensure_same_length(r, b, names=["returns", "benchmark"])
    k = periods_per_year(periods)
    net = r - fees / k
    ir = information_ratio(net, b, k)
    cap = capture_ratios(net, b)
    alpha = jensens_alpha(net, b, 0.0, k)
    dd = max_drawdown(net)["max_drawdown"]
    bdd = max_drawdown(b)["max_drawdown"]
    halves = len(net) // 2
    consistency = float(np.mean([np.sum(net[i:i + 12]) > np.sum(b[i:i + 12]) for i in range(0, len(net) - 11)]))
    score = (clamp(ir / 0.75, -1, 1) * 30 + 30 + clamp(alpha["alpha_t_stat"] / 2, -1, 1) * 15
             + clamp((cap["capture_ratio"] - 1) * 2, -1, 1) * 10 + clamp((bdd - dd) * -5 if dd < bdd else 0.1, -1, 1) * 5
             + consistency * 20)
    return {"score": float(clamp(score, 0, 100)), "information_ratio": ir, "alpha": alpha["alpha"],
            "alpha_t_stat": alpha["alpha_t_stat"], "capture": cap, "max_drawdown": dd, "benchmark_max_drawdown": bdd,
            "rolling_12m_win_rate": consistency,
            "first_half_excess": float(np.sum(net[:halves] - b[:halves])), "second_half_excess": float(np.sum(net[halves:] - b[halves:]))}


def fund_overlap(holdings_a: Mapping[str, float], holdings_b: Mapping[str, float]) -> dict[str, Any]:
    """Weight overlap between two funds (sum of minimum weights) and common holdings."""
    common = set(holdings_a) & set(holdings_b)
    overlap = sum(min(holdings_a[k], holdings_b[k]) for k in common)
    return {"overlap": overlap, "common_holdings": len(common),
            "top_common": sorted(common, key=lambda k: -min(holdings_a[k], holdings_b[k]))[:10]}


def fee_drag(initial: float, gross_return: float, expense_ratio: float, years: int) -> dict[str, float]:
    """Wealth lost to fees over a horizon."""
    gross = initial * (1 + gross_return) ** years
    net = initial * (1 + gross_return - expense_ratio) ** years
    return {"gross_ending_value": gross, "net_ending_value": net, "fee_cost": gross - net,
            "fee_share_of_gains": safe_divide(gross - net, gross - initial, 0.0)}


# =============================================================================
# SECTION 124. GIPS-STYLE COMPOSITE REPORTING
# =============================================================================


def composite_return(account_returns: Mapping[str, float], beginning_values: Mapping[str, float],
                     flows: Optional[Mapping[str, float]] = None) -> float:
    """Asset-weighted composite return using beginning value plus weighted flows."""
    flows = flows or {}
    weights = {k: beginning_values[k] + 0.5 * flows.get(k, 0.0) for k in account_returns}
    total = sum(weights.values())
    require(total > 0, "composite has no assets")
    return sum(account_returns[k] * w for k, w in weights.items()) / total


def internal_dispersion(account_returns: Mapping[str, float], beginning_values: Optional[Mapping[str, float]] = None,
                        method: str = "equal_weighted_std") -> float:
    """Dispersion of account returns within a composite (equal or asset-weighted standard deviation, or range)."""
    r = np.array(list(account_returns.values()), dtype=float)
    require(len(r) >= 2, "dispersion needs at least two accounts")
    if method == "equal_weighted_std":
        return float(r.std(ddof=0))
    if method == "asset_weighted_std":
        require(beginning_values is not None, "beginning values are required for asset weighting")
        w = np.array([beginning_values[k] for k in account_returns], dtype=float)
        w /= w.sum()
        mean = float(w @ r)
        return float(math.sqrt(w @ (r - mean) ** 2))
    if method == "high_low":
        return float(r.max() - r.min())
    raise ValidationError(f"unknown dispersion method '{method}'")


def composite_report(monthly_account_returns: Mapping[str, Sequence[float]], monthly_values: Mapping[str, Sequence[float]],
                     benchmark_monthly: Sequence[float]) -> dict[str, Any]:
    """Annual composite statistics: return, benchmark, dispersion, account count and 3-year risk."""
    accounts = list(monthly_account_returns)
    n = min(len(v) for v in monthly_account_returns.values())
    require(n >= 12, "need at least 12 months")
    comp = []
    for t in range(n):
        rets = {a: monthly_account_returns[a][t] for a in accounts}
        vals = {a: monthly_values[a][t] for a in accounts}
        comp.append(composite_return(rets, vals))
    comp_arr = np.array(comp)
    bench = as_array(benchmark_monthly, "benchmark_monthly")[:n]
    years = []
    for y in range(n // 12):
        sl = slice(12 * y, 12 * (y + 1))
        annual_by_account = {a: float(np.prod(1 + np.asarray(monthly_account_returns[a][sl])) - 1) for a in accounts}
        years.append({"year": y + 1, "composite_return": float(np.prod(1 + comp_arr[sl]) - 1),
                      "benchmark_return": float(np.prod(1 + bench[sl]) - 1),
                      "dispersion": internal_dispersion(annual_by_account) if len(accounts) >= 6 else None,
                      "accounts": len(accounts),
                      "composite_assets": float(sum(monthly_values[a][min(12 * (y + 1), n) - 1] for a in accounts))})
    out = {"annual": years}
    if n >= 36:
        out["three_year_std_composite"] = float(comp_arr[-36:].std(ddof=1) * math.sqrt(12))
        out["three_year_std_benchmark"] = float(bench[-36:].std(ddof=1) * math.sqrt(12))
    return out


# =============================================================================
# SECTION 125. VOLATILITY TRADING
# =============================================================================


def gamma_scalping_simulation(spot: float, strike: float, t: float, rate: float, implied_vol: float, realized_vol: float,
                              *, hedges_per_day: int = 1, paths: int = 2_000, seed: Optional[int] = None) -> dict[str, float]:
    """P&L of a delta-hedged long straddle when realised volatility differs from implied."""
    rng = np.random.default_rng(seed)
    steps = max(1, int(round(t * TRADING_DAYS_PER_YEAR * hedges_per_day)))
    dt = t / steps
    pnl = np.zeros(paths)
    s = np.full(paths, float(spot))
    call0 = black_scholes_price(spot, strike, t, rate, implied_vol, OptionType.CALL)
    put0 = black_scholes_price(spot, strike, t, rate, implied_vol, OptionType.PUT)
    cash = -(call0 + put0) * np.ones(paths)
    delta = np.zeros(paths)
    for i in range(steps):
        tau = t - i * dt
        d1 = (np.log(s / strike) + (rate + 0.5 * implied_vol**2) * tau) / (implied_vol * math.sqrt(tau))
        new_delta = -(sstats.norm.cdf(d1) + sstats.norm.cdf(d1) - 1)  # short the straddle delta
        cash -= (new_delta - delta) * s
        delta = new_delta
        cash *= math.exp(rate * dt)
        s = s * np.exp((rate - 0.5 * realized_vol**2) * dt + realized_vol * math.sqrt(dt) * rng.standard_normal(paths))
    payoff = np.abs(s - strike)
    pnl = cash + delta * s + payoff
    return {"mean_pnl": float(pnl.mean()), "pnl_std": float(pnl.std(ddof=1)), "probability_profit": float((pnl > 0).mean()),
            "premium_paid": call0 + put0, "vol_edge": realized_vol - implied_vol}


def variance_swap_pnl(notional_vega: float, strike_vol: float, realized_returns: ArrayLike,
                      periods: Union[int, str] = "daily") -> dict[str, float]:
    """Variance swap payoff with vega notional convention."""
    r = as_array(realized_returns, "realized_returns", min_length=2)
    realized_var = float(np.mean(r**2) * periods_per_year(periods))
    variance_notional = notional_vega / (2 * strike_vol)
    pnl = variance_notional * (realized_var - strike_vol**2)
    return {"realized_vol": math.sqrt(realized_var), "strike_vol": strike_vol, "variance_notional": variance_notional,
            "pnl": pnl}


def volatility_risk_premium(implied_vols: ArrayLike, subsequent_realized_vols: ArrayLike) -> dict[str, float]:
    """Average implied minus subsequently realised volatility."""
    iv = as_array(implied_vols, "implied_vols")
    rv = as_array(subsequent_realized_vols, "subsequent_realized_vols")
    ensure_same_length(iv, rv, names=["implied", "realized"])
    spread = iv - rv
    return {"mean_premium": float(spread.mean()), "median_premium": float(np.median(spread)),
            "positive_share": float((spread > 0).mean()), "t_stat": float(spread.mean() / (spread.std(ddof=1) / math.sqrt(len(spread))))}


# =============================================================================
# SECTION 126. SHORT-RATE MODEL CALIBRATION
# =============================================================================


def vasicek_yield(r0: float, kappa: float, theta: float, sigma: float, t: float) -> float:
    """Continuously compounded zero yield implied by the Vasicek model."""
    return -math.log(vasicek_zero_coupon_price(r0, kappa, theta, sigma, t)) / t


def cir_zero_coupon_price(r0: float, kappa: float, theta: float, sigma: float, t: float) -> float:
    """Closed-form CIR zero-coupon bond price."""
    gamma = math.sqrt(kappa**2 + 2 * sigma**2)
    denom = (gamma + kappa) * (math.exp(gamma * t) - 1) + 2 * gamma
    a = (2 * gamma * math.exp((kappa + gamma) * t / 2) / denom) ** (2 * kappa * theta / sigma**2)
    b = 2 * (math.exp(gamma * t) - 1) / denom
    return a * math.exp(-b * r0)


def calibrate_short_rate_model(maturities: ArrayLike, zero_yields: ArrayLike, model: str = "vasicek") -> dict[str, Any]:
    """Fit Vasicek or CIR parameters to an observed zero curve (least squares on yields)."""
    m = as_array(maturities, "maturities", min_length=4)
    y = as_array(zero_yields, "zero_yields", min_length=4)
    require(model in {"vasicek", "cir"}, "model must be vasicek or cir")

    def model_yield(params: np.ndarray, t: float) -> float:
        r0, kappa, theta, sigma = params
        if model == "vasicek":
            return vasicek_yield(r0, kappa, theta, sigma, t)
        return -math.log(cir_zero_coupon_price(max(r0, 1e-8), kappa, theta, sigma, t)) / t

    def loss(params: np.ndarray) -> float:
        if params[1] <= 0 or params[3] <= 0 or (model == "cir" and params[2] <= 0):
            return 1e6
        try:
            return float(sum((model_yield(params, t) - yy) ** 2 for t, yy in zip(m, y)))
        except (OverflowError, ValueError):
            return 1e6

    x0 = np.array([y[0], 0.3, y[-1], 0.01])
    res = sopt.minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-10, "fatol": 1e-14})
    r0, kappa, theta, sigma = res.x
    fitted = [model_yield(res.x, t) for t in m]
    return {"model": model, "r0": float(r0), "kappa": float(kappa), "theta": float(theta), "sigma": float(sigma),
            "rmse_bp": float(math.sqrt(res.fun / len(m)) * 1e4), "fitted_yields": fitted,
            "feller_satisfied": bool(2 * kappa * theta > sigma**2) if model == "cir" else None}


def hull_white_theta(curve: DiscountCurve, a: float, sigma: float, t: float, h: float = 1e-4) -> float:
    """Hull-White drift term theta(t) fitting the initial forward curve exactly."""
    def inst_fwd(x: float) -> float:
        x = max(x, h)
        return -(math.log(curve.discount(x + h)) - math.log(curve.discount(x - h if x > h else x))) / (2 * h if x > h else h)

    f = inst_fwd(t)
    dfdt = (inst_fwd(t + h) - inst_fwd(max(t - h, h))) / (2 * h)
    return dfdt + a * f + sigma**2 / (2 * a) * (1 - math.exp(-2 * a * t))


def hull_white_zcb_option(curve: DiscountCurve, a: float, sigma: float, option_expiry: float, bond_maturity: float,
                          strike: float, call: bool = True) -> float:
    """European option on a zero-coupon bond under Hull-White (Jamshidian closed form)."""
    p_t = curve.discount(option_expiry)
    p_s = curve.discount(bond_maturity)
    b = (1 - math.exp(-a * (bond_maturity - option_expiry))) / a
    sigma_p = sigma * math.sqrt((1 - math.exp(-2 * a * option_expiry)) / (2 * a)) * b
    h = math.log(p_s / (p_t * strike)) / sigma_p + sigma_p / 2
    if call:
        return p_s * sstats.norm.cdf(h) - strike * p_t * sstats.norm.cdf(h - sigma_p)
    return strike * p_t * sstats.norm.cdf(-h + sigma_p) - p_s * sstats.norm.cdf(-h)


# =============================================================================
# SECTION 127. UTILITY-BASED PORTFOLIO CHOICE
# =============================================================================


def crra_utility(wealth: ArrayLike, gamma: float) -> np.ndarray:
    """Constant relative risk aversion utility."""
    w = as_array(wealth, "wealth")
    require(bool(np.all(w > 0)), "wealth must be positive for CRRA utility")
    return np.log(w) if abs(gamma - 1) < 1e-12 else (w ** (1 - gamma) - 1) / (1 - gamma)


def certainty_equivalent(wealth_outcomes: ArrayLike, gamma: float) -> float:
    """Sure wealth giving the same expected CRRA utility as a distribution of outcomes."""
    w = as_array(wealth_outcomes, "wealth_outcomes")
    eu = float(np.mean(crra_utility(w, gamma)))
    if abs(gamma - 1) < 1e-12:
        return math.exp(eu)
    return (eu * (1 - gamma) + 1) ** (1 / (1 - gamma))


def expected_utility_optimize(scenario_returns: Any, gamma: float = 3.0, *, names: Optional[Sequence[str]] = None,
                              max_weight: float = 1.0) -> dict[str, Any]:
    """Maximise expected CRRA utility over scenarios (captures skew and fat tails, unlike MVO)."""
    r = as_matrix(scenario_returns, "scenario_returns", min_rows=50)
    n = r.shape[1]
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(n)]

    def neg_eu(w: np.ndarray) -> float:
        wealth = 1 + r @ w
        if np.any(wealth <= 0):
            return 1e6
        return -float(np.mean(crra_utility(wealth, gamma)))

    res = sopt.minimize(neg_eu, np.full(n, 1 / n), method="SLSQP", bounds=[(0, max_weight)] * n,
                        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"ftol": 1e-12})
    w = res.x
    wealth = 1 + r @ w
    return {"weights": dict(zip(labels, w.tolist())), "expected_return": float(wealth.mean() - 1),
            "certainty_equivalent_return": certainty_equivalent(wealth, gamma) - 1, "success": bool(res.success)}


def merton_optimal_share(expected_excess_return: float, volatility: float, gamma: float) -> float:
    """Merton's optimal constant risky share (mu - r) / (gamma sigma^2)."""
    ensure_positive(volatility, "volatility")
    ensure_positive(gamma, "gamma")
    return expected_excess_return / (gamma * volatility**2)


def omega_optimize(scenario_returns: Any, threshold: float = 0.0, *, names: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Maximise the Omega ratio over scenarios (long-only, fully invested)."""
    r = as_matrix(scenario_returns, "scenario_returns", min_rows=30)
    n = r.shape[1]
    labels = list(names) if names else [f"asset_{i + 1}" for i in range(n)]

    def neg_omega(w: np.ndarray) -> float:
        p = r @ w
        gains = np.maximum(p - threshold, 0).sum()
        losses = np.maximum(threshold - p, 0).sum()
        return -gains / max(losses, 1e-12)

    res = sopt.minimize(neg_omega, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return {"weights": dict(zip(labels, res.x.tolist())), "omega": float(-res.fun)}


def stochastic_dominance(a: ArrayLike, b: ArrayLike, grid_points: int = 200) -> dict[str, bool]:
    """First and second order stochastic dominance of return distribution a over b."""
    x, y = as_array(a, "a", min_length=10), as_array(b, "b", min_length=10)
    grid = np.linspace(min(x.min(), y.min()), max(x.max(), y.max()), grid_points)
    fa = np.searchsorted(np.sort(x), grid, side="right") / len(x)
    fb = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    first = bool(np.all(fa <= fb + 1e-12) and np.any(fa < fb - 1e-12))
    step = grid[1] - grid[0]
    ia, ib = np.cumsum(fa) * step, np.cumsum(fb) * step
    second = bool(np.all(ia <= ib + 1e-12) and np.any(ia < ib - 1e-12))
    return {"first_order": first, "second_order": second}


# =============================================================================
# SECTION 128. SMALL BUSINESS VALUATION AND MERGER MODELLING
# =============================================================================


def sellers_discretionary_earnings(net_income: float, owner_compensation: float, interest: float, depreciation: float,
                                   one_off_expenses: float = 0.0, non_operating_income: float = 0.0) -> float:
    """SDE: earnings available to one full-time owner-operator."""
    return net_income + owner_compensation + interest + depreciation + one_off_expenses - non_operating_income


def small_business_valuation(sde: float, ebitda: float, revenue: float, *, industry_sde_multiple: float = 2.5,
                             industry_ebitda_multiple: float = 4.5, industry_revenue_multiple: float = 0.6,
                             owner_dependence: float = 0.5, customer_concentration: float = 0.2,
                             growth: float = 0.03) -> dict[str, Any]:
    """Blended multiple valuation with qualitative risk adjustments (0-1 scales)."""
    risk_adj = 1 - 0.25 * clamp(owner_dependence, 0, 1) - 0.3 * clamp(customer_concentration, 0, 1) + clamp(growth, -0.2, 0.3)
    values = {"sde_method": sde * industry_sde_multiple * risk_adj,
              "ebitda_method": ebitda * industry_ebitda_multiple * risk_adj,
              "revenue_method": revenue * industry_revenue_multiple * risk_adj}
    weights = {"sde_method": 0.5, "ebitda_method": 0.35, "revenue_method": 0.15}
    blended = sum(values[k] * weights[k] for k in values)
    return {"values": values, "risk_adjustment": risk_adj, "blended_value": blended,
            "range": [min(values.values()), max(values.values())]}


def merger_synergy_npv(revenue_synergies: Sequence[float], cost_synergies: Sequence[float], integration_costs: Sequence[float],
                       margin_on_revenue_synergies: float, tax_rate: float, discount_rate: float,
                       terminal_growth: float = 0.02) -> dict[str, float]:
    """NPV of synergies net of integration costs, with a terminal value on the final year."""
    n = max(len(revenue_synergies), len(cost_synergies), len(integration_costs))
    pad = lambda s: list(s) + [s[-1] if s else 0.0] * (n - len(s))  # noqa: E731
    rev, cost, integ = pad(revenue_synergies), pad(cost_synergies), pad(integration_costs) if integration_costs else [0.0] * n
    flows = [(rev[t] * margin_on_revenue_synergies + cost[t]) * (1 - tax_rate) - integ[t] * (1 - tax_rate) for t in range(n)]
    pv = sum(f / (1 + discount_rate) ** (t + 1) for t, f in enumerate(flows))
    steady = (rev[-1] * margin_on_revenue_synergies + cost[-1]) * (1 - tax_rate)
    tv = steady * (1 + terminal_growth) / (discount_rate - terminal_growth) / (1 + discount_rate) ** n
    return {"pv_explicit": pv, "pv_terminal": tv, "synergy_npv": pv + tv, "annual_run_rate_after_tax": steady}


def exchange_ratio_analysis(acquirer_price: float, target_price: float, premium: float, acquirer_shares: float,
                            target_shares: float) -> dict[str, float]:
    """All-stock deal exchange ratio and pro forma ownership."""
    ratio = target_price * (1 + premium) / acquirer_price
    new_shares = ratio * target_shares
    return {"exchange_ratio": ratio, "new_shares": new_shares,
            "target_ownership": new_shares / (acquirer_shares + new_shares),
            "deal_value": new_shares * acquirer_price}


def contribution_analysis(acquirer: Mapping[str, float], target: Mapping[str, float]) -> dict[str, float]:
    """Relative contribution of each party to combined revenue, EBITDA, net income, etc."""
    return {k: safe_divide(target[k], acquirer[k] + target[k]) for k in acquirer if k in target}


# =============================================================================
# SECTION 129. RETIREMENT INCOME STRATEGIES
# =============================================================================


def guardrails_withdrawal(portfolio_value: float, initial_rate: float, years: int, expected_return: float,
                          volatility: float, *, inflation: float = 0.025, upper_guard: float = 0.8, lower_guard: float = 1.2,
                          adjustment: float = 0.1, simulations: int = 3_000, seed: Optional[int] = 0) -> dict[str, Any]:
    """Guyton-Klinger style guardrails: cut spending after bad years, raise after good ones."""
    rng = np.random.default_rng(seed)
    log_mu = math.log1p(expected_return) - 0.5 * volatility**2
    shocks = np.exp(log_mu + volatility * rng.standard_normal((simulations, years)))
    bal = np.full(simulations, portfolio_value, dtype=float)
    spend = np.full(simulations, portfolio_value * initial_rate)
    min_spend = spend.copy()
    total_income = np.zeros(simulations)
    depleted = np.zeros(simulations, dtype=bool)
    for y in range(years):
        rate_now = np.divide(spend, bal, out=np.full(simulations, np.inf), where=bal > 0)
        spend = np.where(rate_now > initial_rate * lower_guard, spend * (1 - adjustment), spend)
        spend = np.where(rate_now < initial_rate * upper_guard, spend * (1 + adjustment), spend)
        paid = np.minimum(spend, bal)
        total_income += paid
        bal = (bal - paid) * shocks[:, y]
        depleted |= bal <= 1e-6
        min_spend = np.minimum(min_spend, spend)
        spend *= 1 + inflation
    return {"success_probability": float((~depleted).mean()), "median_lifetime_income": float(np.median(total_income)),
            "median_ending_balance": float(np.median(bal)),
            "p10_minimum_spending": float(np.quantile(min_spend, 0.1))}


def bucket_strategy(portfolio_value: float, annual_spending: float, *, cash_years: int = 2, bond_years: int = 5) -> dict[str, float]:
    """Three-bucket retirement allocation: cash, bonds and growth."""
    cash = min(portfolio_value, annual_spending * cash_years)
    bonds = min(portfolio_value - cash, annual_spending * bond_years)
    growth = portfolio_value - cash - bonds
    return {"cash_bucket": cash, "bond_bucket": bonds, "growth_bucket": growth,
            "years_covered_without_equities": (cash + bonds) / annual_spending if annual_spending else float("inf")}


def social_security_breakeven(benefit_early: float, benefit_late: float, age_early: int, age_late: int) -> float:
    """Age at which delaying benefits pays off (undiscounted)."""
    require(benefit_late > benefit_early and age_late > age_early, "late benefit must be larger and later")
    foregone = benefit_early * 12 * (age_late - age_early)
    return age_late + foregone / ((benefit_late - benefit_early) * 12)


def required_minimum_distribution(balance: float, age: int) -> dict[str, float]:
    """RMD using the IRS Uniform Lifetime Table (2022+) distribution periods for ages 73-100."""
    table = {73: 26.5, 74: 25.5, 75: 24.6, 76: 23.7, 77: 22.9, 78: 22.0, 79: 21.1, 80: 20.2, 81: 19.4, 82: 18.5,
             83: 17.7, 84: 16.8, 85: 16.0, 86: 15.2, 87: 14.4, 88: 13.7, 89: 12.9, 90: 12.2, 91: 11.5, 92: 10.8,
             93: 10.1, 94: 9.5, 95: 8.9, 96: 8.4, 97: 7.8, 98: 7.3, 99: 6.8, 100: 6.4}
    if age < 73:
        return {"rmd": 0.0, "distribution_period": float("nan")}
    period = table.get(min(age, 100), 6.4)
    return {"rmd": balance / period, "distribution_period": period}


# =============================================================================
# SECTION 130. COUNTRY RISK
# =============================================================================


def sovereign_risk_score(debt_to_gdp: float, fiscal_balance: float, current_account: float, fx_reserves_months: float,
                         inflation: float, gdp_growth: float, governance: float) -> dict[str, Any]:
    """0-100 sovereign risk score (higher = riskier) from macro fundamentals (ratios as decimals)."""
    components = {
        "debt": clamp((debt_to_gdp - 0.4) / 0.8, 0, 1) * 25,
        "fiscal": clamp(-fiscal_balance / 0.08, 0, 1) * 15,
        "external": clamp(-current_account / 0.06, 0, 1) * 15,
        "reserves": clamp((6 - fx_reserves_months) / 6, 0, 1) * 10,
        "inflation": clamp((inflation - 0.03) / 0.2, 0, 1) * 15,
        "growth": clamp((0.03 - gdp_growth) / 0.06, 0, 1) * 10,
        "governance": clamp(1 - governance, 0, 1) * 10,
    }
    score = float(sum(components.values()))
    bucket = "low" if score < 25 else "moderate" if score < 45 else "elevated" if score < 65 else "high"
    return {"score": score, "risk": bucket, "components": components}


def country_risk_premium(sovereign_default_spread: float, equity_vol: float, bond_vol: float) -> float:
    """Damodaran-style country risk premium: default spread scaled by relative equity volatility."""
    ensure_positive(bond_vol, "bond_vol")
    return sovereign_default_spread * equity_vol / bond_vol


def lambda_exposure(revenue_share_in_country: float, average_company_share: float) -> float:
    """Company-specific exposure to country risk relative to the average local firm."""
    ensure_positive(average_company_share, "average_company_share")
    return revenue_share_in_country / average_company_share


# =============================================================================
# SECTION 131. COMMENTARY GENERATION
# =============================================================================


def _direction_word(value: float, up: str = "rose", down: str = "fell", flat: str = "was flat") -> str:
    if value > 0.0005:
        return up
    if value < -0.0005:
        return down
    return flat


def portfolio_commentary(portfolio_return: float, benchmark_return: float, top_contributors: Sequence[tuple[str, float]],
                         bottom_contributors: Sequence[tuple[str, float]], period: str = "the month",
                         market_context: Optional[str] = None) -> str:
    """Client-letter style performance commentary built from computed figures."""
    active = portfolio_return - benchmark_return
    parts = [f"Over {period} the portfolio {_direction_word(portfolio_return, 'returned', 'lost', 'was flat at')} "
             f"{abs(portfolio_return):.2%}, {'ahead of' if active >= 0 else 'behind'} the benchmark's "
             f"{benchmark_return:+.2%} by {abs(active) * 1e4:.0f} basis points."]
    if market_context:
        parts.append(market_context.strip().rstrip(".") + ".")
    if top_contributors:
        names = ", ".join(f"{s} ({c * 1e4:+.0f} bp)" for s, c in top_contributors[:3])
        parts.append(f"The largest positive contributions came from {names}.")
    if bottom_contributors:
        names = ", ".join(f"{s} ({c * 1e4:+.0f} bp)" for s, c in bottom_contributors[:3])
        parts.append(f"Detractors included {names}.")
    parts.append("Past performance does not guarantee future results.")
    return " ".join(parts)


def market_commentary(tiles: Sequence[Mapping[str, Any]]) -> str:
    """Short cross-asset market wrap from dashboard tiles."""
    if not tiles:
        return "No market data available."
    best = max(tiles, key=lambda t: t["change_1d"])
    worst = min(tiles, key=lambda t: t["change_1d"])
    eq = next((t for t in tiles if t["symbol"] in ("SPY", "QQQ")), None)
    text = []
    if eq:
        text.append(f"US equities ({eq['symbol']}) {_direction_word(eq['change_1d'])} {abs(eq['change_1d']):.2%} on the day.")
    text.append(f"{best['symbol']} led with {best['change_1d']:+.2%} while {worst['symbol']} lagged at {worst['change_1d']:+.2%}.")
    high_vol = [t["symbol"] for t in tiles if t.get("volatility_30d", 0) > 0.4]
    if high_vol:
        text.append(f"Volatility is elevated in {', '.join(high_vol)}.")
    return " ".join(text)


def risk_commentary(report: RiskReport) -> str:
    """Narrative paragraph for a risk report."""
    lines = list(report.commentary)
    if report.limit_breaches:
        lines.append(f"Action required: {len(report.limit_breaches)} limit breach(es) need review.")
    else:
        lines.append("All monitored risk limits are within tolerance.")
    return " ".join(lines)


# =============================================================================
# SECTION 132. NUMERICAL METHODS
# =============================================================================


def natural_cubic_spline(x: ArrayLike, y: ArrayLike) -> Callable[[ArrayLike], np.ndarray]:
    """Natural cubic spline interpolant (second derivative zero at the ends)."""
    xs = as_array(x, "x", min_length=3)
    ys = as_array(y, "y", min_length=3)
    ensure_same_length(xs, ys, names=["x", "y"])
    require(bool(np.all(np.diff(xs) > 0)), "x must be strictly increasing")
    n = len(xs)
    h = np.diff(xs)
    a = np.zeros((n, n))
    rhs = np.zeros(n)
    a[0, 0] = a[-1, -1] = 1.0
    for i in range(1, n - 1):
        a[i, i - 1] = h[i - 1]
        a[i, i] = 2 * (h[i - 1] + h[i])
        a[i, i + 1] = h[i]
        rhs[i] = 3 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1])
    c = np.linalg.solve(a, rhs)
    b = (ys[1:] - ys[:-1]) / h - h * (2 * c[:-1] + c[1:]) / 3
    d = (c[1:] - c[:-1]) / (3 * h)

    def evaluate(points: ArrayLike) -> np.ndarray:
        p = np.atleast_1d(np.asarray(points, dtype=float))
        idx = np.clip(np.searchsorted(xs, p) - 1, 0, n - 2)
        dx = p - xs[idx]
        return ys[idx] + b[idx] * dx + c[idx] * dx**2 + d[idx] * dx**3

    return evaluate


def simpson_integrate(func: Callable[[float], float], a: float, b: float, n: int = 200) -> float:
    """Composite Simpson's rule (n is rounded up to an even number)."""
    n = n + (n % 2)
    h = (b - a) / n
    total = func(a) + func(b)
    for i in range(1, n):
        total += (4 if i % 2 else 2) * func(a + i * h)
    return total * h / 3


def gauss_legendre_integrate(func: Callable[[np.ndarray], np.ndarray], a: float, b: float, order: int = 32) -> float:
    """Gauss-Legendre quadrature on [a, b] for vectorised integrands."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = 0.5 * (b - a) * nodes + 0.5 * (b + a)
    return float(0.5 * (b - a) * np.sum(weights * func(x)))


def finite_difference_greeks(price_func: Callable[[float, float], float], spot: float, vol: float,
                             ds: Optional[float] = None, dv: float = 1e-4) -> dict[str, float]:
    """Central-difference delta, gamma and vega for any pricer f(spot, vol)."""
    h = ds or spot * 1e-4
    p0 = price_func(spot, vol)
    up, down = price_func(spot + h, vol), price_func(spot - h, vol)
    vup, vdown = price_func(spot, vol + dv), price_func(spot, vol - dv)
    return {"price": p0, "delta": (up - down) / (2 * h), "gamma": (up - 2 * p0 + down) / h**2, "vega": (vup - vdown) / (2 * dv)}


def crank_nicolson_option(spot: float, strike: float, t: float, rate: float, vol: float, *,
                          option_type: Union[OptionType, str] = OptionType.PUT, american: bool = True,
                          s_max_multiple: float = 4.0, space_steps: int = 200, time_steps: int = 200,
                          dividend: float = 0.0) -> float:
    """Crank-Nicolson finite difference solver of the Black-Scholes PDE (American via projected SOR)."""
    kind = OptionType(option_type)
    s_max = spot * s_max_multiple
    m, n = space_steps, time_steps
    ds = s_max / m
    dt = t / n
    s = np.arange(m + 1) * ds
    payoff = np.maximum(s - strike, 0) if kind is OptionType.CALL else np.maximum(strike - s, 0)
    v = payoff.copy()
    j = np.arange(1, m)
    alpha = 0.25 * dt * (vol**2 * j**2 - (rate - dividend) * j)
    beta = -0.5 * dt * (vol**2 * j**2 + rate)
    gamma = 0.25 * dt * (vol**2 * j**2 + (rate - dividend) * j)
    a_mat = np.diag(1 - beta) + np.diag(-alpha[1:], -1) + np.diag(-gamma[:-1], 1)
    b_mat = np.diag(1 + beta) + np.diag(alpha[1:], -1) + np.diag(gamma[:-1], 1)
    lu = sla.lu_factor(a_mat)
    for step in range(n):
        tau = (step + 1) * dt
        rhs = b_mat @ v[1:m]
        if kind is OptionType.CALL:
            upper = s_max - strike * math.exp(-rate * tau)
            lower = 0.0
        else:
            upper = 0.0
            lower = strike * math.exp(-rate * tau) if not american else strike
        rhs[0] += alpha[0] * (v[0] + lower)
        rhs[-1] += gamma[-1] * (v[m] + upper)
        if american:
            x = v[1:m].copy()
            omega = 1.2
            for _ in range(200):
                x_old = x.copy()
                for i in range(len(x)):
                    # Projected SOR: boundary terms are already folded into rhs.
                    left = x[i - 1] if i > 0 else 0.0
                    right = x_old[i + 1] if i < len(x) - 1 else 0.0
                    if i == 0:
                        gs = (rhs[i] + gamma[i] * right) / (1 - beta[i])
                    elif i == len(x) - 1:
                        gs = (rhs[i] + alpha[i] * left) / (1 - beta[i])
                    else:
                        gs = (rhs[i] + alpha[i] * left + gamma[i] * right) / (1 - beta[i])
                    x[i] = max(payoff[i + 1], x_old[i] + omega * (gs - x_old[i]))
                if np.max(np.abs(x - x_old)) < 1e-8:
                    break
            v[1:m] = x
        else:
            v[1:m] = sla.lu_solve(lu, rhs)
        v[0], v[m] = lower, upper
    return float(np.interp(spot, s, v))


def longstaff_schwartz_american(spot: float, strike: float, t: float, rate: float, vol: float, *,
                                option_type: Union[OptionType, str] = OptionType.PUT, steps: int = 50,
                                paths: int = 20_000, seed: Optional[int] = None, degree: int = 3) -> dict[str, float]:
    """Least-squares Monte Carlo (Longstaff-Schwartz) American option price."""
    kind = OptionType(option_type)
    p = simulate_gbm(spot, rate, vol, t, steps, paths, seed=seed, antithetic=True)
    dt = t / steps
    payoff = (lambda s: np.maximum(s - strike, 0)) if kind is OptionType.CALL else (lambda s: np.maximum(strike - s, 0))
    cash = payoff(p[:, -1])
    for i in range(steps - 1, 0, -1):
        cash *= math.exp(-rate * dt)
        exercise = payoff(p[:, i])
        itm = exercise > 0
        if itm.sum() > degree + 1:
            x = p[itm, i] / strike
            basis = np.vander(x, degree + 1)
            coef, *_ = np.linalg.lstsq(basis, cash[itm], rcond=None)
            continuation = basis @ coef
            ex_now = exercise[itm] > continuation
            idx = np.where(itm)[0][ex_now]
            cash[idx] = exercise[itm][ex_now]
    price = float(np.mean(cash * math.exp(-rate * dt)))
    european = black_scholes_price(spot, strike, t, rate, vol, kind)
    return {"price": max(price, float(payoff(np.array([spot]))[0])), "standard_error": float(cash.std(ddof=1) / math.sqrt(paths)),
            "early_exercise_premium": price - european}


# =============================================================================
# SECTION 133. STRUCTURED PRODUCTS
# =============================================================================


def capital_protected_note(notional: float, protection: float, participation: Optional[float], t: float, rate: float,
                           vol: float, *, cap: Optional[float] = None, dividend: float = 0.0, issuer_margin: float = 0.01) -> dict[str, float]:
    """Zero-coupon bond plus call (spread) structure; solves participation when not given."""
    zcb = notional * protection * math.exp(-rate * t)
    budget = notional * (1 - issuer_margin) - zcb
    atm_call = black_scholes_price(1.0, 1.0, t, rate, vol, OptionType.CALL, dividend)
    if cap is not None:
        atm_call -= black_scholes_price(1.0, 1.0 + cap, t, rate, vol, OptionType.CALL, dividend)
    max_participation = budget / (notional * atm_call)
    part = max_participation if participation is None else participation
    fair = zcb + part * notional * atm_call
    return {"zero_coupon_cost": zcb, "option_budget": budget, "participation": part,
            "max_participation": max_participation, "fair_value": fair, "issuer_margin_value": notional - fair}


def reverse_convertible(notional: float, coupon_rate: float, strike_pct: float, t: float, rate: float, vol: float,
                        dividend: float = 0.0) -> dict[str, float]:
    """Bond plus short put: fair coupon versus offered coupon."""
    put = black_scholes_price(1.0, strike_pct, t, rate, vol, OptionType.PUT, dividend) / strike_pct
    bond = notional * math.exp(-rate * t)
    coupon_pv = notional * coupon_rate * t * math.exp(-rate * t)
    fair_coupon = (notional - bond + put * notional) / (notional * t * math.exp(-rate * t))
    return {"put_value": put * notional, "coupon_pv": coupon_pv, "note_value": bond + coupon_pv - put * notional,
            "fair_coupon_rate": fair_coupon, "excess_coupon": coupon_rate - fair_coupon}


def autocallable_mc(spot: float, t_years: int, rate: float, vol: float, coupon: float, *, autocall_barrier: float = 1.0,
                    coupon_barrier: float = 0.7, protection_barrier: float = 0.6, observations_per_year: int = 1,
                    paths: int = 20_000, seed: Optional[int] = None, memory: bool = True) -> dict[str, Any]:
    """Phoenix autocallable valued by Monte Carlo (notional 1)."""
    rng = np.random.default_rng(seed)
    n_obs = t_years * observations_per_year
    dt = 1 / observations_per_year
    z = rng.standard_normal((paths, n_obs))
    levels = np.exp(np.cumsum((rate - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * z, axis=1))
    pv = np.zeros(paths)
    alive = np.ones(paths, dtype=bool)
    missed = np.zeros(paths)
    call_times = np.full(paths, np.nan)
    for k in range(n_obs):
        tk = (k + 1) * dt
        df = math.exp(-rate * tk)
        lvl = levels[:, k]
        pay_coupon = alive & (lvl >= coupon_barrier)
        coupons = coupon * dt * (1 + (missed if memory else 0))
        pv += np.where(pay_coupon, coupons * df, 0.0)
        missed = np.where(pay_coupon, 0, missed + (alive & ~pay_coupon))
        called = alive & (lvl >= autocall_barrier) & (k < n_obs - 1)
        pv += np.where(called, df, 0.0)
        call_times[called] = tk
        alive &= ~called
    final = levels[:, -1]
    df_t = math.exp(-rate * t_years)
    redemption = np.where(final >= protection_barrier, 1.0, final)
    pv += np.where(alive, redemption * df_t, 0.0)
    return {"fair_value": float(pv.mean()), "standard_error": float(pv.std(ddof=1) / math.sqrt(paths)),
            "probability_autocall": float(np.isfinite(call_times).mean()),
            "expected_life_years": float(np.nanmean(np.where(np.isfinite(call_times), call_times, t_years))),
            "probability_capital_loss": float((alive & (final < protection_barrier)).mean())}


# =============================================================================
# SECTION 134. TRANSACTION LEDGER AND P&L
# =============================================================================


class TransactionType(str, enum.Enum):
    BUY = "buy"
    SELL = "sell"
    DIVIDEND = "dividend"
    DEPOSIT = "deposit"
    WITHDRAWAL = "withdrawal"
    FEE = "fee"
    INTEREST = "interest"
    SPLIT = "split"


@dataclass
class Transaction(ResultBase):
    date: str
    type: TransactionType
    symbol: Optional[str] = None
    quantity: float = 0.0
    price: float = 0.0
    amount: float = 0.0
    fees: float = 0.0
    note: str = ""


@dataclass
class LedgerPosition(ResultBase):
    symbol: str
    quantity: float
    cost_basis_total: float
    realized_pnl: float
    dividends: float

    @property
    def average_cost(self) -> float:
        return safe_divide(self.cost_basis_total, self.quantity, 0.0)


class PortfolioLedger:
    """Replays transactions to compute positions, cash, realised P&L (FIFO lots) and income."""

    def __init__(self, base_currency: str = "USD") -> None:
        self.base_currency = base_currency
        self.transactions: list[Transaction] = []

    def add(self, txn: Transaction) -> None:
        t = TransactionType(txn.type)
        parse_date(txn.date)
        if t in (TransactionType.BUY, TransactionType.SELL):
            require(bool(txn.symbol) and txn.quantity > 0 and txn.price > 0, "trades need a symbol, positive quantity and price")
        if t in (TransactionType.DEPOSIT, TransactionType.WITHDRAWAL, TransactionType.FEE, TransactionType.INTEREST):
            require(txn.amount >= 0, "cash transaction amounts must be non-negative")
        if t is TransactionType.SPLIT:
            require(bool(txn.symbol) and txn.quantity > 0, "splits need a symbol and ratio in quantity")
        self.transactions.append(txn)
        self.transactions.sort(key=lambda x: x.date)

    def replay(self, as_of: Optional[str] = None) -> dict[str, Any]:
        cash = 0.0
        lots: dict[str, deque] = defaultdict(deque)
        realized: dict[str, float] = defaultdict(float)
        dividends: dict[str, float] = defaultdict(float)
        fees_total = 0.0
        external_flows = 0.0
        realized_events = []
        for txn in self.transactions:
            if as_of and txn.date > as_of:
                break
            t = TransactionType(txn.type)
            if t is TransactionType.DEPOSIT:
                cash += txn.amount
                external_flows += txn.amount
            elif t is TransactionType.WITHDRAWAL:
                cash -= txn.amount
                external_flows -= txn.amount
            elif t is TransactionType.FEE:
                cash -= txn.amount
                fees_total += txn.amount
            elif t is TransactionType.INTEREST:
                cash += txn.amount
            elif t is TransactionType.DIVIDEND:
                cash += txn.amount
                dividends[txn.symbol or "CASH"] += txn.amount
            elif t is TransactionType.BUY:
                cost = txn.quantity * txn.price + txn.fees
                cash -= cost
                fees_total += txn.fees
                lots[txn.symbol].append([txn.quantity, cost / txn.quantity, txn.date])
            elif t is TransactionType.SELL:
                held = sum(l[0] for l in lots[txn.symbol])
                require(txn.quantity <= held + 1e-9, f"cannot sell {txn.quantity} {txn.symbol}; only {held} held")
                proceeds_per_share = (txn.quantity * txn.price - txn.fees) / txn.quantity
                cash += txn.quantity * txn.price - txn.fees
                fees_total += txn.fees
                remaining = txn.quantity
                while remaining > 1e-12:
                    lot = lots[txn.symbol][0]
                    take = min(lot[0], remaining)
                    gain = take * (proceeds_per_share - lot[1])
                    realized[txn.symbol] += gain
                    days = (parse_date(txn.date) - parse_date(lot[2])).days
                    realized_events.append({"symbol": txn.symbol, "date": txn.date, "quantity": take, "gain": gain,
                                            "term": "long" if days > 365 else "short"})
                    lot[0] -= take
                    remaining -= take
                    if lot[0] <= 1e-12:
                        lots[txn.symbol].popleft()
            elif t is TransactionType.SPLIT:
                for lot in lots[txn.symbol]:
                    lot[0] *= txn.quantity
                    lot[1] /= txn.quantity
        positions = {}
        for sym, ls in lots.items():
            qty = sum(l[0] for l in ls)
            if qty > 1e-12 or realized.get(sym):
                positions[sym] = LedgerPosition(sym, qty, sum(l[0] * l[1] for l in ls), realized.get(sym, 0.0),
                                                dividends.get(sym, 0.0))
        return {"cash": cash, "positions": positions, "realized_pnl": float(sum(realized.values())),
                "dividend_income": float(sum(dividends.values())), "fees": fees_total, "net_contributions": external_flows,
                "realized_events": realized_events}

    def valuation(self, prices: Mapping[str, float], as_of: Optional[str] = None) -> dict[str, Any]:
        state = self.replay(as_of)
        rows = []
        market_value = 0.0
        unrealized = 0.0
        for sym, pos in state["positions"].items():
            if pos.quantity <= 0:
                continue
            price = prices.get(sym)
            require(price is not None, f"no price for {sym}")
            mv = pos.quantity * price
            market_value += mv
            upl = mv - pos.cost_basis_total
            unrealized += upl
            rows.append({"symbol": sym, "quantity": pos.quantity, "average_cost": pos.average_cost, "price": price,
                         "market_value": mv, "unrealized_pnl": upl, "realized_pnl": pos.realized_pnl,
                         "dividends": pos.dividends})
        nav = market_value + state["cash"]
        total_pnl = nav - state["net_contributions"]
        return {"nav": nav, "cash": state["cash"], "market_value": market_value, "unrealized_pnl": unrealized,
                "realized_pnl": state["realized_pnl"], "dividend_income": state["dividend_income"], "fees": state["fees"],
                "total_pnl": total_pnl, "positions": rows,
                "pnl_check": total_pnl - (unrealized + state["realized_pnl"] + state["dividend_income"] - state["fees"]
                                          + sum(t.amount for t in self.transactions if TransactionType(t.type) is TransactionType.INTEREST
                                                and (as_of is None or t.date <= as_of))
                                          + sum(t.fees for t in self.transactions if TransactionType(t.type) in (TransactionType.BUY, TransactionType.SELL)
                                                and (as_of is None or t.date <= as_of)))}

    def to_portfolio(self, prices: Mapping[str, float], name: str = "Ledger portfolio") -> Portfolio:
        state = self.replay()
        holdings = [Holding(sym, p.quantity, prices[sym], cost_basis=p.average_cost)
                    for sym, p in state["positions"].items() if p.quantity > 0 and sym in prices]
        return Portfolio(name, holdings, state["cash"], self.base_currency)


# =============================================================================
# SECTION 135. SUITABILITY AND INVESTOR PROTECTION
# =============================================================================


PRODUCT_RISK_LEVELS: dict[str, int] = {"money_market": 1, "government_bond_fund": 2, "investment_grade_bond_fund": 2,
                                       "balanced_fund": 3, "equity_index_fund": 4, "single_stock": 5, "high_yield_bond_fund": 4,
                                       "emerging_market_fund": 5, "options": 6, "leveraged_etf": 6, "crypto": 7,
                                       "structured_note": 5, "private_equity": 6}

PROFILE_MAX_RISK: dict[str, int] = {"conservative": 2, "moderate": 3, "balanced": 4, "growth": 5, "aggressive": 7}


def suitability_check(profile: str, product_type: str, *, investment_amount: float, liquid_net_worth: float,
                      horizon_years: float, experience_years: float = 0.0) -> dict[str, Any]:
    """Rule-based suitability assessment of a product for a client profile."""
    require(profile in PROFILE_MAX_RISK, f"unknown profile '{profile}'")
    require(product_type in PRODUCT_RISK_LEVELS, f"unknown product type '{product_type}'")
    level = PRODUCT_RISK_LEVELS[product_type]
    issues, warnings = [], []
    if level > PROFILE_MAX_RISK[profile]:
        issues.append(f"product risk level {level} exceeds the {profile} profile maximum of {PROFILE_MAX_RISK[profile]}")
    concentration = safe_divide(investment_amount, liquid_net_worth, 1.0)
    if concentration > 0.25 and level >= 5:
        issues.append(f"investment is {concentration:.0%} of liquid net worth for a high-risk product")
    elif concentration > 0.5:
        warnings.append(f"investment is {concentration:.0%} of liquid net worth")
    if level >= 4 and horizon_years < 3:
        issues.append("horizon under 3 years is too short for this product's volatility")
    if level >= 6 and experience_years < 2:
        issues.append("complex product requires at least 2 years of investing experience")
    return {"suitable": not issues, "issues": issues, "warnings": warnings, "product_risk_level": level,
            "profile_max_risk_level": PROFILE_MAX_RISK[profile]}


def concentration_warning(portfolio: Portfolio, threshold: float = 0.2) -> list[str]:
    """Plain-language warnings when single holdings dominate a client portfolio."""
    out = []
    for sym, w in portfolio.weights(include_cash=True).items():
        if sym != "CASH" and w > threshold:
            out.append(f"{sym} is {w:.0%} of the portfolio; consider whether this concentration is intended.")
    return out


def cost_disclosure(amount: float, years: int, expected_return: float, ongoing_charge: float, entry_fee: float = 0.0,
                    exit_fee: float = 0.0) -> dict[str, float]:
    """MiFID/PRIIPs-style illustration of cumulative costs and reduction in yield."""
    invested = amount * (1 - entry_fee)
    gross = amount * (1 + expected_return) ** years
    net = invested * (1 + expected_return - ongoing_charge) ** years * (1 - exit_fee)
    riy = (gross / amount) ** (1 / years) - (net / amount) ** (1 / years) if years > 0 else 0.0
    return {"gross_value": gross, "net_value": net, "total_costs": gross - net, "reduction_in_yield": riy}


# =============================================================================
# SECTION 136. FUND NAV AND FEE CALCULATIONS
# =============================================================================


@dataclass
class FeeTerms(ResultBase):
    management_fee: float = 0.02
    performance_fee: float = 0.20
    hurdle_rate: float = 0.0
    high_water_mark: bool = True
    crystallization_per_year: int = 1
    periods_per_year: int = 12


def fund_nav_series(gross_returns: ArrayLike, terms: FeeTerms, initial_nav: float = 100.0) -> dict[str, Any]:
    """Net NAV per share with management fees accrued each period and performance fees crystallised.

    The performance fee is charged on gains above the high-water mark (and
    the hurdle) at each crystallisation date.
    """
    r = as_array(gross_returns, "gross_returns", min_length=1)
    k = terms.periods_per_year
    crystallize_every = max(1, k // terms.crystallization_per_year)
    nav = initial_nav
    hwm = initial_nav
    accrued_perf = 0.0
    period_start_nav = initial_nav
    navs, mgmt_total, perf_total = [], 0.0, 0.0
    for i, g in enumerate(r, start=1):
        nav *= 1 + g
        mgmt = nav * terms.management_fee / k
        nav -= mgmt
        mgmt_total += mgmt
        hurdle_nav = (hwm if terms.high_water_mark else period_start_nav) * (1 + terms.hurdle_rate) ** (crystallize_every / k)
        accrued_perf = max(0.0, nav - hurdle_nav) * terms.performance_fee
        if i % crystallize_every == 0:
            nav -= accrued_perf
            perf_total += accrued_perf
            accrued_perf = 0.0
            hwm = max(hwm, nav) if terms.high_water_mark else nav
            period_start_nav = nav
        navs.append(nav - accrued_perf)
    gross_growth = float(np.prod(1 + r))
    return {"nav": navs, "final_nav": navs[-1], "management_fees": mgmt_total, "performance_fees": perf_total,
            "gross_return": gross_growth - 1, "net_return": navs[-1] / initial_nav - 1,
            "fee_drag": gross_growth - navs[-1] / initial_nav, "high_water_mark": hwm}


def equalisation_adjustment(subscription_nav: float, high_water_mark: float, performance_fee: float) -> dict[str, float]:
    """Equalisation credit or depreciation deposit for an investor subscribing mid-period."""
    if subscription_nav > high_water_mark:
        credit = (subscription_nav - high_water_mark) * performance_fee
        return {"equalisation_credit": credit, "depreciation_deposit": 0.0}
    return {"equalisation_credit": 0.0, "depreciation_deposit": 0.0,
            "recovery_needed": high_water_mark / subscription_nav - 1}


def total_expense_ratio(expenses: Mapping[str, float], average_net_assets: float) -> dict[str, Any]:
    ensure_positive(average_net_assets, "average_net_assets")
    ratios = {k: v / average_net_assets for k, v in expenses.items()}
    return {"ter": float(sum(ratios.values())), "components": ratios}


# =============================================================================
# SECTION 137. MARKET MICROSTRUCTURE
# =============================================================================


def order_book_imbalance(bid_sizes: ArrayLike, ask_sizes: ArrayLike, levels: int = 5) -> float:
    """Depth imbalance in [-1, 1] over the top levels (positive = more bids)."""
    b = as_array(bid_sizes, "bid_sizes")[:levels]
    a = as_array(ask_sizes, "ask_sizes")[:levels]
    total = b.sum() + a.sum()
    return float((b.sum() - a.sum()) / total) if total > 0 else 0.0


def microprice(best_bid: float, best_ask: float, bid_size: float, ask_size: float) -> float:
    """Size-weighted mid price that leans towards the thinner side."""
    total = bid_size + ask_size
    require(total > 0, "sizes must be positive")
    return (best_bid * ask_size + best_ask * bid_size) / total


def effective_and_realized_spread(trade_prices: ArrayLike, mids_at_trade: ArrayLike, mids_after: ArrayLike,
                                  sides: ArrayLike) -> dict[str, float]:
    """Effective, realised spread and price impact in bps (side: +1 buy, -1 sell)."""
    p, m0, m1, d = (as_array(x, n) for x, n in ((trade_prices, "trade_prices"), (mids_at_trade, "mids_at_trade"),
                                                 (mids_after, "mids_after"), (sides, "sides")))
    ensure_same_length(p, m0, m1, d, names=["price", "mid", "mid_after", "side"])
    eff = 2 * d * (p - m0) / m0 * 1e4
    real = 2 * d * (p - m1) / m0 * 1e4
    impact = 2 * d * (m1 - m0) / m0 * 1e4
    return {"effective_spread_bps": float(eff.mean()), "realized_spread_bps": float(real.mean()),
            "price_impact_bps": float(impact.mean())}


def kyle_lambda(price_changes: ArrayLike, signed_volume: ArrayLike) -> dict[str, float]:
    """Kyle's lambda: price impact per unit of signed order flow (OLS slope)."""
    dp = as_array(price_changes, "price_changes", min_length=10)
    q = as_array(signed_volume, "signed_volume", min_length=10)
    reg = ols(dp, q.reshape(-1, 1), names=["flow"], keep_residuals=False)
    return {"lambda": reg.coefficients["flow"], "t_stat": reg.t_stats["flow"], "r_squared": reg.r_squared}


def tick_rule_classification(prices: ArrayLike) -> np.ndarray:
    """Lee-Ready style tick test: +1 uptick buy, -1 downtick sell, zero ticks inherit the last sign."""
    p = as_array(prices, "prices", min_length=2)
    signs = np.zeros(len(p))
    last = 0.0
    for i in range(1, len(p)):
        if p[i] > p[i - 1]:
            last = 1.0
        elif p[i] < p[i - 1]:
            last = -1.0
        signs[i] = last
    return signs


def vpin(volumes: ArrayLike, prices: ArrayLike, bucket_volume: float, window: int = 50) -> dict[str, Any]:
    """Volume-synchronised probability of informed trading using bulk volume classification."""
    v = as_array(volumes, "volumes", min_length=10)
    p = as_array(prices, "prices", min_length=10)
    ensure_same_length(v, p, names=["volumes", "prices"])
    dp = np.diff(np.log(p), prepend=np.log(p[0]))
    sd = float(dp[1:].std(ddof=1)) or 1e-9
    buy_frac = sstats.norm.cdf(dp / sd)
    imbalances = []
    acc_v = acc_buy = 0.0
    for vol, bf in zip(v, buy_frac):
        remaining = vol
        while remaining > 0:
            take = min(remaining, bucket_volume - acc_v)
            acc_v += take
            acc_buy += take * bf
            remaining -= take
            if acc_v >= bucket_volume - 1e-9:
                imbalances.append(abs(2 * acc_buy - bucket_volume) / bucket_volume)
                acc_v = acc_buy = 0.0
    require(len(imbalances) >= 2, "not enough volume buckets; lower the bucket size")
    series = pd.Series(imbalances).rolling(min(window, len(imbalances)), min_periods=1).mean()
    return {"vpin": float(series.iloc[-1]), "buckets": len(imbalances), "series": series.tolist()}


def intraday_volume_profile(timestamps: Sequence[Any], volumes: ArrayLike, bins: int = 13) -> dict[str, list[float]]:
    """Average share of daily volume by intraday time bucket (U-shape detection)."""
    ts = pd.to_datetime(list(timestamps))
    v = as_array(volumes, "volumes")
    frame = pd.DataFrame({"t": ts, "v": v})
    frame["minute"] = frame["t"].dt.hour * 60 + frame["t"].dt.minute
    frame["day"] = frame["t"].dt.date
    frame["bucket"] = pd.cut(frame["minute"], bins, labels=False)
    share = frame.groupby(["day", "bucket"])["v"].sum() / frame.groupby("day")["v"].sum()
    prof = share.groupby("bucket").mean()
    return {"bucket": [int(b) for b in prof.index], "share": prof.tolist()}


# =============================================================================
# SECTION 138. COMMODITY HEDGING PROGRAMS
# =============================================================================


def hedge_program_evaluation(exposure_volume: float, spot_prices: ArrayLike, futures_entry_price: float,
                             hedge_ratio: float, *, budget_price: Optional[float] = None) -> dict[str, Any]:
    """Distribution of effective procurement cost with and without a futures hedge."""
    s = as_array(spot_prices, "spot_prices", min_length=10)
    hedged_cost = exposure_volume * ((1 - hedge_ratio) * s + hedge_ratio * futures_entry_price)
    unhedged_cost = exposure_volume * s
    out = {"unhedged_mean": float(unhedged_cost.mean()), "hedged_mean": float(hedged_cost.mean()),
           "unhedged_p95": float(np.quantile(unhedged_cost, 0.95)), "hedged_p95": float(np.quantile(hedged_cost, 0.95)),
           "cost_at_risk_reduction": float(np.quantile(unhedged_cost, 0.95) - np.quantile(hedged_cost, 0.95)),
           "volatility_reduction": float(1 - hedged_cost.std() / max(unhedged_cost.std(), EPSILON))}
    if budget_price is not None:
        budget = exposure_volume * budget_price
        out["probability_over_budget_unhedged"] = float((unhedged_cost > budget).mean())
        out["probability_over_budget_hedged"] = float((hedged_cost > budget).mean())
    return out


def layered_hedge_schedule(total_volume: float, months: int, target_ratios: Sequence[float]) -> list[dict[str, float]]:
    """Rolling layered hedge: increase coverage as delivery approaches (ratios by months ahead)."""
    require(len(target_ratios) >= 1, "need at least one target ratio")
    rows = []
    for m in range(1, months + 1):
        ratio = target_ratios[min(m - 1, len(target_ratios) - 1)]
        rows.append({"months_ahead": m, "target_hedge_ratio": ratio, "hedged_volume": total_volume / months * ratio})
    return rows


def optimal_commodity_hedge_ratio(spot_changes: ArrayLike, futures_changes: ArrayLike) -> dict[str, float]:
    """Minimum variance hedge ratio with the number of contracts helper."""
    return minimum_variance_hedge_ratio(spot_changes, futures_changes)


# =============================================================================
# SECTION 139. CLIMATE SCENARIO ANALYSIS
# =============================================================================


CLIMATE_SCENARIOS: dict[str, dict[str, float]] = {
    # Illustrative sector equity value shocks under stylised transition / physical risk pathways.
    "orderly_transition": {"Energy": -0.15, "Utilities": -0.05, "Materials": -0.08, "Industrials": -0.03,
                           "Technology": 0.02, "Real Estate": -0.02, "Financials": -0.02, "default": 0.0},
    "disorderly_transition": {"Energy": -0.40, "Utilities": -0.15, "Materials": -0.20, "Industrials": -0.10,
                              "Consumer Discretionary": -0.06, "Technology": -0.02, "Financials": -0.08, "default": -0.03},
    "hot_house_world": {"Real Estate": -0.20, "Utilities": -0.10, "Consumer Staples": -0.08, "Financials": -0.07,
                        "Materials": -0.06, "Energy": 0.05, "default": -0.05},
}


def climate_scenario_impact(portfolio: Portfolio, scenario: str, carbon_intensity: Optional[Mapping[str, float]] = None,
                            carbon_price_shock: float = 0.0) -> dict[str, Any]:
    """Portfolio loss under a climate pathway with an optional carbon-intensity based add-on.

    ``carbon_intensity`` (tCO2e per $m value) times the carbon price shock gives an extra
    value haircut for each holding.
    """
    require(scenario in CLIMATE_SCENARIOS, f"unknown scenario '{scenario}'", available=sorted(CLIMATE_SCENARIOS))
    shocks = CLIMATE_SCENARIOS[scenario]
    rows = []
    total = 0.0
    for h in portfolio.holdings:
        base = shocks.get(h.sector, shocks["default"])
        extra = 0.0
        if carbon_intensity and h.symbol in carbon_intensity:
            extra = -carbon_intensity[h.symbol] * carbon_price_shock / 1e6
        shock = max(base + extra, -1.0)
        pnl = h.market_value * shock
        total += pnl
        rows.append({"symbol": h.symbol, "sector": h.sector, "shock": shock, "pnl": pnl})
    return {"scenario": scenario, "pnl": total, "return": total / portfolio.total_value,
            "positions": sorted(rows, key=lambda r: r["pnl"])}


def implied_temperature_rise(portfolio_intensity: float, aligned_intensity: float, *, base_temperature: float = 1.5,
                             sensitivity: float = 0.5) -> float:
    """Simplified implied temperature rise from intensity overshoot versus a 1.5C-aligned benchmark."""
    ensure_positive(aligned_intensity, "aligned_intensity")
    overshoot = portfolio_intensity / aligned_intensity - 1
    return base_temperature + sensitivity * max(overshoot, -0.5) * 2


# =============================================================================
# SECTION 140. REGULATORY FILING TEXT ANALYSIS
# =============================================================================


RISK_TAXONOMY: dict[str, tuple[str, ...]] = {
    "macroeconomic": ("recession", "inflation", "interest rate", "economic conditions", "unemployment", "gdp"),
    "competition": ("competition", "competitors", "competitive", "market share", "pricing pressure"),
    "regulatory": ("regulation", "regulatory", "compliance", "government", "legislation", "antitrust", "sanction"),
    "cybersecurity": ("cyber", "data breach", "security breach", "hacking", "ransomware", "privacy"),
    "supply_chain": ("supply chain", "supplier", "suppliers", "shortage", "logistics", "manufacturing disruption"),
    "liquidity": ("liquidity", "indebtedness", "covenant", "refinance", "credit facility", "borrowing"),
    "litigation": ("litigation", "lawsuit", "legal proceedings", "claims", "settlement"),
    "climate": ("climate", "emissions", "greenhouse", "weather events", "carbon"),
    "talent": ("key personnel", "employees", "talent", "labor", "retain"),
    "technology": ("technology", "obsolete", "innovation", "artificial intelligence", "platform"),
    "geopolitical": ("geopolitical", "war", "conflict", "tariff", "trade policy", "political instability"),
    "currency": ("foreign currency", "exchange rate", "currency fluctuations"),
}


def split_filing_sections(text: str) -> dict[str, str]:
    """Split a 10-K style filing on 'Item N.' headings."""
    pattern = re.compile(r"^\s*item\s+(\d+[a-z]?)\.?\s*(.*)$", re.I | re.M)
    matches = list(pattern.finditer(text))
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        key = f"item_{m.group(1).lower()}"
        sections[key] = (m.group(2) + "\n" + text[m.end():end]).strip()
    if not sections:
        sections["full_text"] = text
    return sections


def classify_risk_factors(text: str) -> dict[str, Any]:
    """Count risk-taxonomy mentions and rank risk categories by emphasis."""
    lowered = text.lower()
    words = max(len(tokenize(text)), 1)
    counts = {cat: sum(lowered.count(term) for term in terms) for cat, terms in RISK_TAXONOMY.items()}
    total = sum(counts.values()) or 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    return {"counts": counts, "share": {k: v / total for k, v in counts.items()},
            "per_10k_words": {k: v / words * 10_000 for k, v in counts.items()},
            "top_risks": [k for k, v in ranked[:3] if v > 0]}


def risk_factor_changes(previous_text: str, current_text: str) -> dict[str, Any]:
    """New, removed and intensified risk categories between two filings."""
    prev = classify_risk_factors(previous_text)["per_10k_words"]
    curr = classify_risk_factors(current_text)["per_10k_words"]
    changes = {k: curr[k] - prev[k] for k in curr}
    prev_sents = set(split_sentences(previous_text))
    new_sentences = [s for s in split_sentences(current_text) if s not in prev_sents and len(s) > 40]
    return {"emphasis_change": dict(sorted(changes.items(), key=lambda kv: -abs(kv[1]))),
            "new_categories": [k for k in curr if curr[k] > 0 and prev[k] == 0],
            "dropped_categories": [k for k in prev if prev[k] > 0 and curr[k] == 0],
            "new_sentences": new_sentences[:20], "similarity": document_similarity(previous_text, current_text)}


def boilerplate_score(text: str, reference_texts: Sequence[str]) -> float:
    """Average similarity to other companies' filings (higher = more boilerplate)."""
    require(bool(reference_texts), "reference texts are required")
    _, mat = tfidf_vectors([text, *reference_texts])
    return float(np.mean(mat[1:] @ mat[0]))


# =============================================================================
# SECTION 141. NETWORK ANALYTICS
# =============================================================================


def minimum_spanning_tree(corr: Any, labels: Sequence[str]) -> list[dict[str, Any]]:
    """Mantegna minimum spanning tree on correlation distances (Kruskal)."""
    c = as_matrix(corr, "correlation", square=True)
    require(len(labels) == c.shape[0], "labels must match the matrix")
    dist = np.sqrt(2 * (1 - np.clip(c, -1, 1)))
    edges = sorted((dist[i, j], i, j) for i in range(len(labels)) for j in range(i + 1, len(labels)))
    parent = list(range(len(labels)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = []
    for d, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree.append({"source": labels[i], "target": labels[j], "distance": float(d), "correlation": float(c[i, j])})
        if len(tree) == len(labels) - 1:
            break
    return tree


def degree_centrality(edges: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Normalised degree centrality of nodes in an edge list."""
    deg: Counter = Counter()
    for e in edges:
        deg[e["source"]] += 1
        deg[e["target"]] += 1
    n = len(deg)
    return {k: v / max(n - 1, 1) for k, v in deg.most_common()}


def eigenvector_centrality(adjacency: Any, labels: Sequence[str], iterations: int = 200) -> dict[str, float]:
    """Power-iteration eigenvector centrality of a weighted adjacency matrix."""
    a = np.abs(as_matrix(adjacency, "adjacency", square=True))
    np.fill_diagonal(a, 0.0)
    x = np.ones(len(labels))
    for _ in range(iterations):
        nxt = a @ x
        norm = np.linalg.norm(nxt)
        if norm == 0:
            break
        nxt /= norm
        if np.allclose(nxt, x, atol=1e-10):
            x = nxt
            break
        x = nxt
    return dict(sorted(zip(labels, (x / x.sum()).tolist()), key=lambda kv: -kv[1]))


def contagion_simulation(exposures: Any, capital: ArrayLike, initial_defaults: Sequence[int], lgd: float = 0.6,
                         labels: Optional[Sequence[str]] = None) -> dict[str, Any]:
    """Eisenberg-Noe style default cascade on an interbank exposure matrix (row i lends to column j)."""
    e = as_matrix(exposures, "exposures", square=True)
    cap = as_array(capital, "capital").copy()
    n = len(cap)
    names = list(labels) if labels else [f"bank_{i}" for i in range(n)]
    defaulted = np.zeros(n, dtype=bool)
    defaulted[list(initial_defaults)] = True
    rounds = [[names[i] for i in initial_defaults]]
    losses = np.zeros(n)
    newly = defaulted.copy()
    while newly.any():
        loss = e[:, newly].sum(axis=1) * lgd
        losses += loss
        cap -= loss
        nxt = (cap <= 0) & ~defaulted
        defaulted |= nxt
        newly = nxt
        if nxt.any():
            rounds.append([names[i] for i in np.where(nxt)[0]])
    return {"defaulted": [names[i] for i in np.where(defaulted)[0]], "rounds": rounds, "losses": dict(zip(names, losses.tolist())),
            "systemic_share_defaulted": float(defaulted.mean())}
