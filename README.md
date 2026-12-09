# FinvestIQ

**Advanced Financial Intelligence and Quantitative Analytics Platform**

FinvestIQ is a full-stack analytics platform for financial analysts, quantitative researchers,
portfolio managers and risk teams. A single computational engine covers financial statement
analysis, valuation, quantitative research, portfolio construction, risk, market analytics,
an analyst assistant, personal and corporate planning, and the enterprise services around them
(organisations, roles, audit, reports). A FastAPI service exposes it over HTTP, Celery runs
heavy jobs, and a React dashboard puts it in front of users.

[![CI](https://github.com/bonnieferrell/FinvestIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/bonnieferrell/FinvestIQ/actions/workflows/ci.yml)

## What it does

| Module | Highlights |
| --- | --- |
| Financial intelligence | Ratio engine (liquidity, solvency, efficiency, profitability, market), horizontal and vertical analysis, three- and five-step DuPont, FCFF/FCFE, earnings quality (Sloan accruals, Beneish M, Piotroski F, Altman Z), three-statement forecasting, forensic journal entry testing |
| Valuation | Driver-based DCF with sensitivity grids, Gordon / two-stage / H-model DDM, comparables with football field, WACC, LBO, bonds, options and strategies, capital budgeting, Islamic finance instruments, solar and energy appraisal |
| Quantitative research | GBM and correlated Monte Carlo, ARIMA, GARCH-family models, OLS with robust errors, distribution fitting, hypothesis tests, scenario and sensitivity analysis, an event-driven backtester with walk-forward optimisation |
| Portfolio optimisation | Mean-variance, minimum variance, maximum Sharpe, risk parity, HRP, maximum diversification, Black-Litterman, efficient frontier, rebalancing, Brinson attribution, Sharpe / Sortino / Treynor / Jensen's alpha and benchmark comparison |
| Risk management | Historical, parametric, Cornish-Fisher, Monte Carlo and filtered VaR, expected shortfall, Kupiec and Christoffersen backtests, drawdowns, historical and hypothetical stress tests, liquidity and concentration risk, credit scorecards, aggregate loss models |
| Market intelligence | Equities, FX, crypto and commodities; RSI, MACD, Bollinger Bands, moving averages, ATR, stochastics; trend and regime detection; screening and volatility monitoring |
| Analyst assistant | Natural-language questions routed to the engine, earnings report summarisation, metric and guidance extraction, sentiment, company comparison, anomaly detection and automated research reports |
| Planning and corporate finance | Budgeting from bank transactions, insurance and education needs, estate projections, household Monte Carlo, tax schedules, receivables aging and ECL, subscription cohorts, venture rounds and exit waterfalls, inventory, CLV, microfinance, savings groups and more |
| Enterprise | Registration, JWT authentication with refresh and lockout, organisations, six roles over seventeen permissions, portfolios, saved analyses, alerts, watchlists, notifications, scheduled reports, a hash-chained audit trail and an admin dashboard |

The engine registers **121 operations** across ten categories, all callable through
`POST /api/v1/operations/{name}`. Thirty reference checks validate core algorithms against
textbook and statutory values at start-up and through the deep health check.

## Architecture at a glance

```
frontend/ (React, TypeScript, Vite, Tailwind, Recharts, TanStack Query)
        |  /api/v1 (JWT)
backend/finvestiq/main.py  FastAPI app: routers, security headers, error mapping
        |                  api/ auth, users, portfolios, analytics, platform
        |
backend/finvestiq/engine/   The engine: 26 domain modules, 224 numbered sections
        |                  FinvestIQPlatform facade: RBAC, rate limits, cache, audit, lineage
        |
PostgreSQL (SQLAlchemy 2 + Alembic)   Redis   Celery worker and beat
```

See [docs/architecture.md](docs/architecture.md) for the full picture.

## Quick start with Docker

```bash
cp .env.example .env
# set POSTGRES_PASSWORD, the matching password in FINVESTIQ_DATABASE_URL, and FINVESTIQ_SECRET_KEY
docker compose up --build
```

- Dashboard: http://localhost:8080
- API and interactive docs: http://localhost:8000/docs
- Health with reference checks: http://localhost:8000/api/v1/health?deep=true

The stack runs PostgreSQL, Redis, a one-shot migration container, the API, a Celery worker,
Celery beat and the nginx-served frontend.

## Local development

Backend (Python 3.12 or later):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn finvestiq.main:app --reload        # SQLite and eager Celery by default
```

Frontend (Node 20):

```bash
cd frontend
npm install
npm run dev                                 # proxies /api to localhost:8000
```

## Tests

```bash
cd backend && pytest                        # unit, integration, API, database, auth, e2e
cd backend && FINVESTIQ_TEST_DATABASE_URL=postgresql+psycopg://user@localhost/finvestiq_test pytest
cd frontend && npm test && npm run build
```

Financial algorithms are checked against independent references: QuantLib (Black-Scholes,
barrier options), statsmodels (OLS, HC1/HAC errors, logit, ARIMA, Kaplan-Meier, log-rank),
scikit-learn (Ledoit-Wolf, OAS, ROC AUC), the `arch` package (GARCH), closed forms and
published textbook examples.

## Market data

The default provider generates deterministic synthetic OHLCV histories so the platform runs
offline and tests are reproducible. A CSV provider (`CSVMarketDataProvider`) loads your own
price files, and a live feed plugs in by implementing the `MarketDataProvider` interface in
`engine/market.py`; see [docs/architecture.md](docs/architecture.md).

## Documentation

- [Architecture](docs/architecture.md)
- [API reference](docs/api.md)
- [Deployment](docs/deployment.md)
- [Contributing](CONTRIBUTING.md)
- [Changelog](CHANGELOG.md)

## Disclaimer

FinvestIQ is analytical software. Its outputs are research aids, not investment, tax or legal
advice.

## License

MIT, see [LICENSE](LICENSE).
