# Architecture

FinvestIQ is a three-tier application: a React single-page app, a FastAPI service with Celery
workers, and PostgreSQL plus Redis for state. Almost all domain logic lives in the engine
package, `backend/finvestiq/engine/`; the HTTP layer, persistence and workers are thin adapters
around it.

```
                 +-----------------------------+
 browser  ---->  |  nginx (frontend container) |  static SPA, proxies /api
                 +--------------+--------------+
                                |
                 +--------------v--------------+        +------------------+
                 |  FastAPI  (finvestiq.main)  | -----> |  PostgreSQL 16   |
                 |  routers: auth, users,      |        |  SQLAlchemy 2    |
                 |  portfolios, analytics,     |        |  Alembic         |
                 |  platform                   |        +------------------+
                 +--------------+--------------+
                                |  get_platform().run(op, payload, principal)
                 +--------------v--------------+        +------------------+
                 |  FinvestIQPlatform facade   | <----> |  Celery worker   |
                 |  (engine/platform.py)       |        |  and beat        |
                 +--------------+--------------+        +--------+---------+
                                |                                |
                 +--------------v--------------+        +--------v---------+
                 |  Engine sections 1-222      |        |  Redis           |
                 +-----------------------------+        +------------------+
```

## The engine (`finvestiq/engine/`)

The engine is organised into 224 numbered sections grouped into 26 domain modules. Each
module depends only on modules listed above it, so the import graph is acyclic, and each
module imports exactly the names it uses from earlier ones. `finvestiq/engine/__init__.py`
lists every section. `finvestiq/core.py` is a small facade that re-exports the whole engine,
so application code imports from one place (`from finvestiq.core import get_platform`).

| Module | Sections | Contents |
| --- | --- | --- |
| `foundations` | 1-3 | Exceptions, validation helpers, numeric utilities, day counts and time value of money. |
| `statements` | 4-9 | Financial statement model, horizontal and vertical analysis, ratios, DuPont, cash flow and earnings quality. |
| `valuation` | 10-18 | Cost of capital, DCF, dividend discount, comparables, enterprise value, FCF, residual income, bonds and options. |
| `statistics` | 19-23 | Returns, descriptive statistics, distributions, hypothesis tests, covariance and volatility estimation. |
| `simulation` | 24-30 | Monte Carlo, stochastic processes, regression, ARIMA, GARCH, smoothing, scenario and sensitivity analysis. |
| `backtesting` | 31-33 | Event-driven backtester, strategy library and walk-forward optimisation. |
| `portfolio` | 34-42 | Portfolio model, optimisation, efficient frontier, Black-Litterman, rebalancing, performance and attribution. |
| `risk` | 43-51 | Value at risk, expected shortfall, VaR backtests, drawdowns, stress, liquidity, market and concentration risk. |
| `market` | 52-60 | Technical indicators, trend and regime detection, cross-asset analysis and market data providers. |
| `assistant` | 61-68 | Financial NLP, metric extraction, summarisation, anomalies, comparisons, queries and research reports. |
| `enterprise` | 69-72 | Access control, audit, notifications, report generation, workflow orchestration and caching. |
| `credit_rates` | 73-77 | Credit risk, interest rate derivatives, fixed income portfolios, factor research and ML forecasting. |
| `wealth_alternatives` | 78-89 | Wealth planning, private equity, real estate, banking, ESG, corporate finance, FP&A and data import. |
| `quant_extensions` | 90-101 | Copulas, volatility surfaces, macro, indices, screening, tax-loss harvesting, scenarios and option strategies. |
| `research_extensions` | 102-117 | Reference validation, sentiment, hedging, stat-arb, changepoints, forecasting, lineage and data quality. |
| `specialised` | 118-133 | Exotic options, accounting schedules, DeFi, state-space models, treasury, manager selection and numerics. |
| `operations` | 134-150 | Ledgers, suitability, fund NAV, microstructure, climate scenarios, advice workflows and custom metrics. |
| `instruments` | 151-172 | Loss reserving, lending, MBS, convertibles, calendars, ratings, credit term structures and position sizing. |
| `infrastructure` | 173-184 | Event bus, configuration, correlation regimes, economic calendar, entropy pooling, margin and basis. |
| `personal_finance` | 185-190 | Budgeting, receivables and ECL, insurance needs, education, estate and household simulation. |
| `corporate_finance` | 191-198 | Subscription cohorts, venture financing, scorecards, journal testing, CVP, inventory, CLV and refinancing. |
| `tax_inclusive_finance` | 199-205 | Tax schedules, activity costing, forecast evaluation, Islamic finance, microfinance and savings groups. |
| `corporate_operations` | 206-217 | Reconciliation, supply chain finance, loss models, fees, payroll, project risk, crop finance and covenants. |
| `niche_analytics` | 218-222 | Gig income, mobile money float, energy appraisal, subscriber survival and extended reference checks. |
| `registry` | 223 | Operation registry: every engine capability exposed as a validated, permissioned operation. |
| `platform` | 224 | FinvestIQPlatform facade: authorisation, rate limiting, caching, lineage, audit and events. |

### Conventions

- **Validation first.** Public functions validate inputs with `require`, `as_array`,
  `ensure_positive`, `ensure_probability` and friends, and raise `ValidationError` with
  structured details. The API maps this to HTTP 422.
- **Typed results.** Results are dataclasses deriving from `ResultBase`, whose `to_dict`
  and the `to_jsonable` serialiser turn NumPy and pandas values into JSON.
- **Determinism.** Every stochastic routine takes a `seed`; the synthetic market data
  provider is deterministic per symbol.
- **Reference checks.** `run_all_reference_checks()` compares 30 results with closed
  forms, statutory tables and textbook examples. `GET /api/v1/health?deep=true` runs them.

### Operation registry (`engine/registry.py`)

Handlers are registered with the `@operation` decorator:

```python
@operation("corporate.cvp", "corporate", required=("price", "variable_cost", "fixed_costs"),
           optional=("volume", "target_profit", "tax_rate"),
           description="Break-even, target volume, margin of safety and operating leverage")
def _op_cvp(p): ...
```

Each spec records its category, required permission, required and optional payload keys,
whether results are cacheable, and whether the job is heavy (heavier rate-limit cost, eligible
for background execution). `validate_payload` rejects missing and unknown keys, so a typo in a
parameter name fails loudly instead of silently using a default.

### Platform facade (`engine/platform.py`)

`FinvestIQPlatform.run(name, payload, principal)` is the single entry point used by the API,
the Celery tasks and the tests. For every call it:

1. checks the operation's feature flag, if any;
2. authorises the principal's roles against the operation's permission (denials are audited);
3. charges a token-bucket rate limiter (heavy operations cost five tokens);
4. validates the payload against the spec;
5. serves cacheable results from a TTL cache keyed by a canonical hash of the payload;
6. runs the handler under the lineage tracker, which records inputs, outputs and timing;
7. appends to the hash-chained audit trail and publishes an `analytics.<category>.completed`
   event on the event bus.

`get_platform()` returns a process-wide instance; `reset_platform()` exists for tests.

## Backend service (`finvestiq/`)

| Module | Responsibility |
| --- | --- |
| `config.py` | Pydantic settings from `FINVESTIQ_*` variables; refuses unsafe production configuration |
| `database.py` | Engine and session factory, `session_scope`, `get_db` dependency |
| `models.py` | Organisations, users, portfolios and holdings, saved analyses, notifications, audit log, alert rules, watchlists, report schedules |
| `security.py` | bcrypt hashing, password policy, JWT access and refresh tokens, account lockout |
| `deps.py` | Current user, principal construction, permission dependencies |
| `api/*.py` | Routers; persistence and HTTP concerns only, analytics delegated to the platform |
| `tasks.py` | Celery app, background operations, alert evaluation and scheduled reports |
| `main.py` | App factory: CORS, request IDs, security headers, timing, error mapping |

### Security model

- Passwords: at least 12 characters with upper and lower case, a digit and a symbol, no
  name or email fragments, no long character runs and no common passwords; bcrypt hashing.
- Tokens: short-lived access JWT plus refresh JWT; the frontend refreshes once on a 401.
- Lockout: five failed logins lock an account for 15 minutes (HTTP 423).
- Roles: `viewer`, `analyst`, `portfolio_manager`, `risk_manager`, `org_admin`,
  `super_admin` over 17 permissions. Organisation data is isolated by `organization_id`.
- Audit: every operation and administrative action is recorded; the audit chain is
  hash-linked so tampering is detectable (`audit_chain_valid` in the health check).
- Headers: `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`,
  `Strict-Transport-Security` and `X-Request-ID` on every response.

## Frontend (`frontend/`)

React 18 with TypeScript, Vite, Tailwind CSS, Recharts and TanStack Query.

- `src/api/client.ts`: fetch wrapper with bearer tokens, a single refresh retry and
  structured errors.
- `src/hooks/queries.ts`: typed query and mutation hooks for every resource.
- `src/pages/`: Markets, Portfolios and portfolio detail, Valuation workbench, Quant lab,
  Optimizer, AI assistant and Admin console.
- `src/components/`: tiles, tables and the chart set (series, fan, allocation, bar, frontier).

## Market data

`MarketDataProvider` defines `get_history` and `get_quote`. Shipped implementations:

- `SyntheticMarketDataProvider`: deterministic offline OHLCV histories, seeded per symbol (default);
- `CSVMarketDataProvider`: loads OHLCV files;
- `InMemoryMarketDataProvider`: frames supplied in code (tests, notebooks).

`CachingMarketDataProvider` wraps any provider. Install a live source with
`set_market_data_provider(MyVendorProvider())` at start-up.

## Background work

Celery uses Redis as broker and result backend. `run_operation` executes heavy operations
off the request path; beat triggers alert evaluation every five minutes and checks report
schedules every minute. With `FINVESTIQ_CELERY_EAGER=true` (development) tasks run in-process.
