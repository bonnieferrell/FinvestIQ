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
