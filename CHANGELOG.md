# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-09

### Changed

- The engine is now the `finvestiq.engine` package of 26 domain modules instead of one
  1.4 MB file. Each module imports exactly what it uses from the modules before it, and
  `finvestiq.core` re-exports everything, so existing imports keep working.

### Added

- Operations explorer: every engine operation is runnable from the dashboard with a
  generated form, a generic result viewer and the equivalent API call.
- Personal planning workspace: budgeting from bank exports, income tax with editable
  brackets, retirement Monte Carlo, insurance needs and net worth.
- Business finance workspace: break-even, startup runway, priced rounds with exit
  waterfalls, receivables aging with expected credit loss, inventory policy and solar
  appraisal.
- Workspace for watchlists, alerts, notifications and scheduled reports.
- Settings page for profile, preferences and password changes, with live policy checks.
- An end-to-end smoke test that runs all 121 operations, plus reference tests for
  instruments, accounting, DeFi, rates, credit, statistics, macro, banking, actuarial
  and index modules.

### Fixed

- `quant.scenario` returned a server error for misspelled model inputs; it now returns a
  validation error naming them.
- The Hampel filter never flagged outliers inside perfectly flat windows.

## [1.0.0] - 2026-12-08

First public release.

### Added

- **Engine** (`backend/finvestiq/core.py`, 224 sections, about 30,000 lines) with 121
  registered operations across financial, valuation, quant, portfolio, risk, market, AI,
  planning, corporate and system categories.
- **Financial intelligence**: statement data model, ratio engine, horizontal and vertical
  analysis, DuPont, free cash flow modelling, earnings quality scores, three-statement
  forecasting, forensic journal entry testing.
- **Valuation**: DCF with sensitivity grids, dividend discount models, comparables, WACC,
  LBO, bonds, options and strategies, capital budgeting, Islamic finance instruments,
  energy appraisal.
- **Quantitative research**: Monte Carlo and GBM, ARIMA, GARCH, regression, distribution
  fitting, hypothesis tests, scenario and sensitivity analysis, backtesting with walk-forward
  optimisation.
- **Portfolio optimisation**: mean-variance, minimum variance, maximum Sharpe, risk parity,
  HRP, Black-Litterman, efficient frontier, rebalancing, attribution and risk-adjusted
  performance ratios.
- **Risk**: VaR and expected shortfall under five methods with backtests, drawdowns, stress
  testing, liquidity and concentration risk, credit scorecards, aggregate loss models,
  covenant forecasting.
- **Market intelligence**: equities, FX, crypto and commodities with technical indicators,
  trend detection, screening and volatility monitoring.
- **Analyst assistant**: natural-language queries, report summarisation, metric extraction,
  sentiment, company comparison, anomaly detection and research reports.
- **Planning and corporate finance**: budgeting from transactions, insurance, education and
  estate planning, household Monte Carlo, tax schedules, receivables and expected credit
  loss, subscription cohorts, venture rounds and exit waterfalls, inventory, customer
  lifetime value, microfinance and savings groups, bank reconciliation and more.
- **Enterprise**: registration, JWT authentication with refresh and lockout, organisations,
  six roles over 17 permissions, portfolios, saved analyses, alerts, watchlists,
  notifications, scheduled reports, hash-chained audit trail and admin dashboard.
- **API**: FastAPI service with 52 endpoints, strict payload validation, structured errors,
  request IDs and security headers.
- **Frontend**: React, TypeScript, Vite, Tailwind, Recharts and TanStack Query dashboard
  with markets, portfolios, valuation, quant lab, optimizer, assistant and admin pages.
- **Persistence**: SQLAlchemy 2 models and Alembic migrations, verified on PostgreSQL 16.
- **Operations**: Docker images, Compose stack, GitHub Actions CI and release workflows.
- **Verification**: 30 start-up reference checks; tests compare results with QuantLib,
  statsmodels, scikit-learn, the `arch` package and textbook values.

### Security

- Production refuses default or short secrets, SQLite, debug mode and eager Celery.
- Password policy, bcrypt hashing and account lockout after five failed logins.
