# Architecture

FinvestIQ is a three-tier application: a React single-page app, a FastAPI service with Celery
workers, and PostgreSQL plus Redis for state. Almost all domain logic lives in one engine
module, `backend/finvestiq/core.py`; the HTTP layer, persistence and workers are thin adapters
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
                 |  (core.py, section 224)     |        |  and beat        |
                 +--------------+--------------+        +--------+---------+
                                |                                |
                 +--------------v--------------+        +--------v---------+
                 |  Engine sections 1-222      |        |  Redis           |
                 +-----------------------------+        +------------------+
```

## The engine (`core.py`)

The engine is organised into 224 numbered sections. Each section depends only on sections
before it, so the dependency graph is acyclic and the file reads top to bottom. The module
docstring lists every section. Broad groups:

| Sections | Area |
| --- | --- |
| 1-3 | Foundations: exceptions, validation helpers, numeric utilities, time value of money |
| 4-20 | Financial statements, ratios, DuPont, cash flow, earnings quality, cost of capital, DCF, DDM, comparables, bonds, options |
| 21-40 | Returns, statistics, hypothesis tests, covariance estimation, volatility, simulation, regression, ARIMA, GARCH, backtesting |
| 41-55 | Portfolio model, optimisation methods, efficient frontier, Black-Litterman, rebalancing, performance and attribution, VaR, drawdowns, stress tests, liquidity and concentration risk |
| 56-73 | Market data providers, technical indicators, cross-asset analytics, the NLP assistant, enterprise services (RBAC, audit, notifications, reports, jobs) |
| 74-184 | Extended analytics: alternative risk models, fixed income and credit, structured products, factor models, ML forecasting, planning, banking and insurance, scenario engines |
| 185-221 | Planning and corporate finance: budgeting, receivables and ECL, insurance, education, estate, household simulation, subscription cohorts, venture financing, scorecards, journal entry testing, CVP, inventory, CLV, tax schedules, ABC costing, Islamic finance, microfinance, savings groups, reconciliation, loss models, project risk and more |
| 222 | Extended reference checks |
| 223 | Operation registry |
| 224 | Platform facade |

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

### Operation registry (section 223)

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

### Platform facade (section 224)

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
