"""FinvestIQ core API.

The implementation lives in the :mod:`finvestiq.engine` package, split into
domain modules (foundations, statements, valuation, portfolio, risk, market,
assistant, enterprise and so on).  This module re-exports every engine name so
application code can keep importing from one place::

    from finvestiq.core import get_platform, dcf_valuation
"""

from __future__ import annotations

from importlib import import_module

from .engine import MODULES

for _module_name in MODULES:
    _module = import_module(f"finvestiq.engine.{_module_name}")
    globals().update({name: value for name, value in vars(_module).items() if not name.startswith("__")})

del _module, _module_name
