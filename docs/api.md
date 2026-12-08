# API reference

Base path: `/api/v1`. Interactive documentation is served at `/docs` (Swagger UI) and
`/redoc`; the OpenAPI schema is at `/api/v1/openapi.json`.

## Authentication

```http
POST /api/v1/auth/register
Content-Type: application/json

{"email": "ana@example.com", "full_name": "Ana Analyst", "password": "Correct-Horse-Battery-9",
 "organization_name": "Acme Capital"}
```

Registration and login both return:

```json
{"access_token": "...", "refresh_token": "...", "token_type": "bearer", "expires_in": 3600}
```

Send `Authorization: Bearer <access_token>` on every other request. When the access token
expires, exchange the refresh token with `POST /auth/refresh {"refresh_token": "..."}`.
Five failed logins lock an account for 15 minutes (`423 Locked`). Registering with an
`organization_name` creates the organisation and makes the user its `org_admin`; without one
the user starts as an `analyst`.

## Errors

Every error has the same shape, with the request ID echoed in the `X-Request-ID` header:

```json
{"code": "validation_error", "message": "unknown parameters for 'corporate.cvp'",
 "details": {"unknown": ["typo"], "allowed": ["fixed_costs", "price", "target_profit", "tax_rate", "variable_cost", "volume"]},
 "request_id": "deb18459-1b6c-44e2-9750-c26b4d290792"}
```

| Status | When |
| --- | --- |
| 401 | Missing, invalid or expired token |
| 403 | The role lacks the permission, or the resource belongs to another organisation |
| 404 | Unknown resource or operation |
| 409 | Duplicate e-mail or organisation name, or a per-user limit (such as alert rules) reached |
| 422 | Invalid payload, insufficient data, or an optimisation that cannot converge |
| 423 | Account locked after repeated failed logins |
| 429 | Rate limit exceeded; `details.retry_after_seconds` says when to retry |

## Endpoints

### Auth and users

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/auth/register` | Create a user (and optionally an organisation) |
| POST | `/auth/login` | Exchange e-mail and password for tokens |
| POST | `/auth/refresh` | Exchange a refresh token for new tokens |
| GET | `/auth/me` | Current user |
| POST | `/auth/change-password` | Change password (policy enforced) |
| PATCH | `/users/me` | Update profile fields |
| GET | `/organizations/me` | Current organisation |
| GET, POST | `/organizations/me/members` | List or add members (`users:manage`) |
| PUT | `/organizations/me/members/{user_id}/role` | Change a member's role |
| DELETE | `/organizations/me/members/{user_id}` | Deactivate a member |
| GET | `/admin/permissions` | Role to permission matrix |
| GET | `/admin/dashboard` | Users, portfolios, platform status and operation metrics |
| GET | `/admin/audit-logs` | Audit events (`audit:view`) |

### Portfolios

| Method | Path | Purpose |
| --- | --- | --- |
| GET, POST | `/portfolios` | List or create portfolios with holdings |
| GET, PATCH, DELETE | `/portfolios/{id}` | Read, update or delete |
| PUT | `/portfolios/{id}/holdings` | Replace all holdings |
| POST | `/portfolios/{id}/import` | Import holdings from CSV |
| GET | `/portfolios/{id}/export` | Export holdings as CSV |
| GET | `/portfolios/{id}/dashboard` | Summary, allocation, performance, equity curve and risk headline |
| GET | `/portfolios/{id}/risk` | Full risk report: VaR by method, contributions, limits |
| GET | `/portfolios/{id}/stress` | Historical and hypothetical stress scenarios |
| GET | `/portfolios/{id}/health` | Health score and improvement tips |

### Analytics

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/operations` | Catalogue of operations with parameters and permissions |
| POST | `/operations/{name}` | Run an operation synchronously |
| POST | `/jobs/{name}` | Submit an operation as a background job (`202 Accepted`) |
| GET | `/jobs/{job_id}` | Job status, progress and result |
| POST, GET | `/analyses` | Save or list analyses |
| GET, DELETE | `/analyses/{id}` | Read or delete a saved analysis |
| POST | `/ai/query` | Natural-language question answered from platform data |
| POST | `/ai/summarize` | Summarise a filing or report |
| GET | `/market/quote/{symbol}` | Latest quote |
| GET | `/market/history/{symbol}` | OHLCV history |
| GET | `/market/overview` | Cross-asset tiles, volatility regimes and commentary |

### Platform

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/notifications` | User notifications |
| POST | `/notifications/read-all` | Mark all as read |
| GET, POST | `/alerts` | List or create price and indicator alert rules |
| POST | `/alerts/evaluate` | Evaluate alert rules now |
| DELETE | `/alerts/{id}` | Delete an alert rule |
| GET, POST | `/watchlists` | List or create watchlists |
| GET | `/watchlists/{id}/overview` | Market view of a watchlist |
| POST | `/reports` | Generate a report as JSON, Markdown, HTML or CSV |
| GET, POST | `/schedules` | List or create scheduled reports |
| GET | `/health` | Liveness; `?deep=true` also runs the 30 reference checks |

## Running operations

```http
POST /api/v1/operations/corporate.cvp
Authorization: Bearer <token>

{"payload": {"price": 50, "variable_cost": 30, "fixed_costs": 100000}}
```

```json
{"operation": "corporate.cvp",
 "result": {"contribution_margin": 20.0, "contribution_margin_ratio": 0.4, "breakeven_units": 5000.0,
            "breakeven_revenue": 250000.0, "target_units": 5000.0, "target_revenue": 250000.0},
 "cached": false, "duration_ms": 0.14, "record_id": "231335e2-..."}
```

Payloads are validated strictly: required keys must be present and unknown keys are rejected.
Many market and portfolio operations accept either explicit data (`values`, `returns`) or a
`symbol` / `symbols` list resolved through the configured market data provider.
`GET /operations` returns each operation's required and optional parameters.

Heavy operations (simulations, CLV fitting, scorecards, schedule risk) cost five rate-limit
tokens and can be submitted to `/jobs/{name}` to run on a Celery worker.

## Operation catalogue


### financial

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `financial.cash_flow` | `analytics:run` | `company` | Free cash flow and cash flow pattern analysis |
| `financial.custom_metric` | `analytics:run` | `company`, `expression` | Evaluate a user-defined metric expression on the latest period |
| `financial.dupont` | `analytics:run` | `company` | Three- and five-step DuPont analysis |
| `financial.earnings_quality` | `analytics:run` | `company` | Sloan accruals, Beneish M-score, Piotroski F-score and Altman Z-score |
| `financial.forecast` | `analytics:run` | `company`, `revenue_growth` | Three-statement forecast with cash as the balancing item |
| `financial.horizontal` | `analytics:run` | `company` | Period-over-period change of every line item |
| `financial.journal_entry_testing` | `analytics:run` | `entries` | Forensic journal entry tests and risk-ranked audit sample |
| `financial.ratios` | `analytics:run` | `company` | Liquidity, solvency, efficiency, profitability and market ratios for the latest period |
| `financial.statement_anomalies` | `analytics:run` | `company` | Red flags across periods |
| `financial.vertical` | `analytics:run` | `company` | Common-size analysis of a statement |

### valuation

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `valuation.bond` | `analytics:run` | `face`, `coupon_rate`, `years` | Bond price or yield with duration, convexity and DV01 |
| `valuation.capital_budgeting` | `analytics:run` | `cash_flows`, `discount_rate` | NPV, IRR, MIRR, payback and profitability index |
| `valuation.comparables` | `analytics:run` | `target`, `peers`, `net_debt`, `shares_outstanding` | Peer multiple valuation with football field |
| `valuation.dcf` | `analytics:run` | `base_revenue`, `revenue_growth`, `ebit_margin`, `tax_rate`, `wacc` | Driver-based FCFF discounted cash flow valuation |
| `valuation.ddm` | `analytics:run` | `dividend`, `required_return` | Gordon, two-stage or H-model dividend discount valuation |
| `valuation.implied_volatility` | `analytics:run` | `price`, `spot`, `strike`, `t`, `rate` | Implied volatility from an option price |
| `valuation.islamic_finance` | `analytics:run` | `instrument` | Murabaha, ijara and sukuk pricing |
| `valuation.lbo` | `analytics:run` | `entry_ebitda`, `entry_multiple`, `exit_multiple`, `holding_years`, `ebitda_growth` | Leveraged buyout returns and value creation bridge |
| `valuation.option` | `analytics:run` | `spot`, `strike`, `t`, `rate`, `vol` | Option price and Greeks |
| `valuation.option_strategy` | `analytics:run` | `strategy`, `spot`, `expiry`, `vol` | Payoff, Greeks and probability of profit of an option strategy |
| `valuation.solar_appraisal` | `analytics:run` | `system_kw`, `cost_per_kw`, `yield_kwh_per_kw`, `tariff` | Payback, NPV, IRR and LCOE of a solar installation |
| `valuation.wacc` | `analytics:run` | `equity_value`, `debt_value`, `risk_free`, `beta`, `market_risk_premium`, `cost_of_debt`, `tax_rate` | CAPM cost of equity and weighted average cost of capital |

### quant

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `quant.arima` | `analytics:run` | none | ARIMA fit and forecast of prices or returns |
| `quant.backtest` | `analytics:run` | `strategy` | Backtest a registered strategy on market data |
| `quant.capm` | `analytics:run` | `symbol` | CAPM beta and alpha versus a benchmark |
| `quant.correlation` | `analytics:run` | none | Correlation matrix and clusters |
| `quant.describe` | `analytics:run` | none | Descriptive statistics of returns |
| `quant.distribution_fit` | `analytics:run` | none | Fit candidate distributions to returns ranked by AIC |
| `quant.garch` | `analytics:run` | none | GARCH-family volatility model and forecast |
| `quant.hypothesis_test` | `analytics:run` | `test`, `a` | Statistical hypothesis tests on return samples |
| `quant.monte_carlo` | `analytics:run` | `s0`, `mu`, `sigma`, `horizon_years` | Geometric Brownian motion simulation |
| `quant.portfolio_monte_carlo` | `analytics:run` | `weights`, `expected_returns`, `cov` | Correlated multi-asset portfolio simulation |
| `quant.regression` | `analytics:run` | `y`, `x` | OLS regression |
| `quant.scenario` | `analytics:run` | `model`, `base_inputs`, `scenarios` | Scenario analysis of a built-in valuation model |
| `quant.volatility` | `analytics:run` | `symbol` | Volatility estimators, cone and regime |
| `quant.walk_forward` | `analytics:run` | `strategy`, `space` | Walk-forward optimisation of a strategy |

### portfolio

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `portfolio.attribution` | `analytics:run` | `portfolio_weights`, `benchmark_weights`, `portfolio_returns`, `benchmark_returns` | Brinson performance attribution |
| `portfolio.black_litterman` | `portfolios:optimize` | `market_weights`, `views` | Black-Litterman posterior returns and weights |
| `portfolio.compare_methods` | `portfolios:optimize` | none | Compare portfolio construction methods side by side |
| `portfolio.dashboard` | `portfolios:view` | `portfolio` | Portfolio dashboard payload |
| `portfolio.frontier` | `portfolios:optimize` | none | Efficient frontier with capital market line |
| `portfolio.health_check` | `portfolios:view` | `portfolio` | Portfolio health score and tips |
| `portfolio.optimize` | `portfolios:optimize` | none | Construct an optimal portfolio (max Sharpe, min variance, risk parity, HRP, ...) |
| `portfolio.performance` | `analytics:run` | none | Risk-adjusted performance report versus a benchmark |
| `portfolio.rebalance` | `portfolios:edit` | `portfolio`, `targets` | Orders to move a portfolio to target weights |

### risk

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `risk.aggregate_loss` | `risk:view` | `frequency`, `frequency_params`, `severity`, `severity_params` | Compound frequency-severity loss distribution (Panjer) |
| `risk.credit` | `risk:view` | `equity_value`, `equity_vol`, `debt_face`, `risk_free` | Merton structural default probability |
| `risk.credit_scorecard` | `risk:view` | `rows`, `target`, `features` | Build a WoE logistic credit scorecard and report its discrimination |
| `risk.drawdowns` | `risk:view` | none | Drawdown statistics and episodes |
| `risk.microfinance_portfolio` | `risk:view` | `loans` | Portfolio at risk for a microfinance loan book |
| `risk.population_stability` | `risk:view` | `expected`, `actual` | Population stability index between two samples |
| `risk.portfolio_report` | `risk:view` | `portfolio` | Aggregated portfolio risk report |
| `risk.stress_test` | `risk:view` | `portfolio` | Historical and hypothetical stress scenarios |
| `risk.var` | `risk:view` | none | VaR and expected shortfall under every method |
| `risk.var_backtest` | `risk:view` | none | Kupiec / Christoffersen VaR model backtest |
| `risk.what_if` | `risk:view` | `portfolio`, `trades` | Pre-trade risk and compliance impact of proposed trades |

### market

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `market.commodity` | `market:view` | `symbol` | Commodity trend, volatility and term structure |
| `market.crypto` | `market:view` | `symbol` | Crypto asset analytics |
| `market.equity_analysis` | `market:view` | `symbol` | Equity snapshot with trend, momentum and signals |
| `market.fx` | `market:view` | `pair` | FX volatility and interest parity forward |
| `market.history` | `market:view` | `symbol` | OHLCV price history |
| `market.indicators` | `market:view` | `symbol` | Technical indicators for a symbol |
| `market.overview` | `market:view` | none | Cross-asset market overview |
| `market.quote` | `market:view` | `symbol` | Latest quote |
| `market.screen` | `market:view` | `symbols` | Screen symbols with presets or custom criteria |
| `market.volatility_monitor` | `market:view` | `symbols` | Volatility alerts across a universe |

### ai

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `ai.anomalies` | `ai:use` | none | Detect anomalies in a numeric series or price history |
| `ai.compare_companies` | `ai:use` | `companies` | Score and rank companies across fundamental dimensions |
| `ai.earnings_call` | `ai:use` | `transcript` | Earnings call tone, hedging and Q&A analysis |
| `ai.explain` | `ai:use` | `term` | Glossary definition |
| `ai.extract_metrics` | `ai:use` | `text` | Extract financial metrics and guidance from text |
| `ai.ml_forecast` | `simulations:run` | `symbol` | Walk-forward machine learning forecast |
| `ai.query` | `ai:use` | `question` | Answer a natural language financial question |
| `ai.research_report` | `reports:generate` | none | Automated market or company research report |
| `ai.sentiment` | `ai:use` | `text` | Finance-lexicon sentiment and readability |
| `ai.summarize_report` | `ai:use` | `text` | Summarise an earnings report and extract metrics |

### planning

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `planning.advice` | `analytics:run` | `client` | Digital advice plan from a client profile |
| `planning.credit_card` | `analytics:run` | `balance`, `apr` | Cost of paying only the minimum on a credit card |
| `planning.debt_consolidation` | `analytics:run` | `debts`, `rate`, `term_months` | Compare separate debts with a consolidation loan |
| `planning.education` | `analytics:run` | `goals` | Education savings plan for one or more children |
| `planning.equity_compensation` | `analytics:run` | `grants`, `share_price` | Vesting and value of RSUs, options and ESPP holdings |
| `planning.estate` | `analytics:run` | `assets`, `years` | Estate projection, estate tax, gifting comparison and liquidity check |
| `planning.fee_impact` | `analytics:run` | `amount`, `years`, `gross_return`, `ongoing_charge` | Long-run cost of fund fees |
| `planning.financial_independence` | `analytics:run` | `annual_expenses` | Financial independence target and years to reach it |
| `planning.gig_earnings` | `analytics:run` | `trips`, `cost_per_km` | Net hourly earnings of ride-hailing or delivery work after commission and vehicle costs |
| `planning.goal` | `analytics:run` | `name`, `target_amount`, `years` | Savings needed for a goal and its success probability |
| `planning.household_simulation` | `simulations:run` | `plan` | Lifetime household cash-flow Monte Carlo with retirement-age sensitivity |
| `planning.income_tax` | `analytics:run` | `gross_income`, `schedule` | Progressive income tax, take-home pay and gross-up |
| `planning.insurance_needs` | `analytics:run` | `profile` | Life, disability and term-length insurance needs for a household |
| `planning.loan` | `analytics:run` | `principal`, `annual_rate`, `years` | Loan amortisation schedule |
| `planning.mortgage_affordability` | `analytics:run` | `annual_income`, `monthly_debts`, `rate` | Maximum affordable home price |
| `planning.net_worth` | `analytics:run` | `assets`, `liabilities` | Personal balance sheet and household ratios |
| `planning.pension_lump_sum` | `analytics:run` | `lump_sum`, `annual_annuity`, `age` | Compare a pension lump-sum offer with the lifetime annuity |
| `planning.refinance` | `analytics:run` | `balance`, `current_rate`, `remaining_months`, `new_rate` | Mortgage or loan refinancing break-even and NPV |
| `planning.retirement` | `analytics:run` | `initial_balance`, `annual_contribution`, `annual_withdrawal`, `years_accumulation`, `years_decumulation` | Retirement Monte Carlo |
| `planning.savings_group` | `analytics:run` | `members`, `contribution` | Rotating savings group (chama / ROSCA) payout rota and member economics |
| `planning.social_security` | `analytics:run` | `full_benefit` | Social Security claiming factors and break-even ages |
| `planning.term_premium` | `analytics:run` | `age`, `face_amount`, `term_years` | Estimated level term life premium |
| `planning.transactions` | `analytics:run` | `transactions` | Categorise bank transactions, find recurring bills and summarise spending |

### corporate

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `corporate.activity_costing` | `analytics:run` | `activity_costs`, `driver_volumes`, `direct_costs`, `revenue` | Activity-based costing and profitability by product or customer |
| `corporate.agent_float` | `analytics:run` | `transactions` | Mobile money agent float and cash requirements, with commission income |
| `corporate.bank_reconciliation` | `analytics:run` | `bank_lines`, `ledger_lines` | Match bank statement lines to the ledger and prepare a reconciliation |
| `corporate.covenant_forecast` | `analytics:run` | `projections`, `covenants` | Probability of breaching leverage and coverage covenants |
| `corporate.customer_lifetime_value` | `analytics:run` | `transactions` | BG/NBD and gamma-gamma customer lifetime value |
| `corporate.cvp` | `analytics:run` | `price`, `variable_cost`, `fixed_costs` | Break-even, target volume, margin of safety and operating leverage |
| `corporate.earned_value` | `analytics:run` | `budget_at_completion`, `planned_value`, `earned_value`, `actual_cost` | Earned value management indices and forecasts |
| `corporate.exit_waterfall` | `analytics:run` | `exit_value`, `classes` | Liquidation preference waterfall across share classes |
| `corporate.factoring` | `analytics:run` | `invoice_amount`, `advance_rate`, `discount_fee_rate`, `days_outstanding` | Cash advanced and effective cost of factoring an invoice |
| `corporate.financing_round` | `analytics:run` | `common_shares`, `pre_money`, `new_money` | Priced round with SAFE and convertible note conversion and option pool top-up |
| `corporate.intermittent_demand` | `analytics:run` | `demand` | Croston forecast and demand pattern classification |
| `corporate.inventory_policy` | `analytics:run` | `annual_demand`, `order_cost`, `holding_cost_per_unit` | Economic order quantity, safety stock and reorder point |
| `corporate.payables_plan` | `analytics:run` | `bills`, `as_of`, `cash_available` | Bill payment plan that captures worthwhile early-payment discounts |
| `corporate.price_elasticity` | `analytics:run` | `prices`, `quantities` | Estimate price elasticity and the profit-maximising price |
| `corporate.project_risk` | `simulations:run` | `tasks` | Monte Carlo schedule and cost risk for a task network |
| `corporate.receivables_aging` | `analytics:run` | `invoices`, `as_of` | Receivables aging, counterparty exposure and expected credit loss |
| `corporate.runway` | `analytics:run` | `cash`, `starting_mrr`, `mrr_growth`, `gross_margin`, `fixed_costs` | Startup cash runway and break-even month |
| `corporate.store_economics` | `analytics:run` | `build_out_cost`, `opening_costs`, `annual_sales`, `gross_margin`, `occupancy_cost`, `labour_cost`, `other_operating_costs` | Four-wall economics, payback and NPV of a new store or franchise unit |
| `corporate.subscriber_survival` | `analytics:run` | `durations`, `churned` | Kaplan-Meier subscriber survival, median lifetime and log-rank comparison |
| `corporate.subscription_metrics` | `analytics:run` | `events` | MRR bridge, cohort retention curve and layer-cake revenue forecast |

### system

| Operation | Permission | Required parameters | Description |
| --- | --- | --- | --- |
| `system.operations` | `market:view` | none | List available analytics operations |
| `system.reference_checks` | `market:view` | none | Validate core algorithms against textbook reference values |
