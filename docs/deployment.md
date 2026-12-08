# Deployment

## Docker Compose (single host)

1. Copy the environment template and fill in secrets:

   ```bash
   cp .env.example .env
   python -c "import secrets; print(secrets.token_urlsafe(48))"   # FINVESTIQ_SECRET_KEY
   ```

   Set `POSTGRES_PASSWORD`, the same password inside `FINVESTIQ_DATABASE_URL`, and
   `FINVESTIQ_CORS_ORIGINS` to the public URL of the dashboard.

2. Build and start:

   ```bash
   docker compose up -d --build
   docker compose ps
   ```

   Start-up order is enforced with health checks: PostgreSQL and Redis become healthy, the
   `migrate` container runs `alembic upgrade head` and exits, then the API, worker, beat and
   frontend start.

3. Verify:

   ```bash
   curl -s http://localhost:8000/api/v1/health?deep=true
   # {"status":"ok", ..., "audit_chain_valid":true, "reference_checks":{"passed":30,"total":30}}
   ```

   The dashboard is on port 8080. Put a TLS-terminating reverse proxy (Caddy, Traefik, a cloud
   load balancer) in front of it in production; the API already sends HSTS.

For development, `docker compose -f docker-compose.yml -f docker-compose.dev.yml up` mounts the
source with live reload and eager Celery.

## Configuration

All settings are environment variables with the `FINVESTIQ_` prefix (see `.env.example` and
`backend/finvestiq/config.py`).

| Variable | Default | Notes |
| --- | --- | --- |
| `ENVIRONMENT` | `development` | `production` enables the safety checks below |
| `SECRET_KEY` | development value | JWT signing key; at least 32 random characters in production |
| `DATABASE_URL` | SQLite file | PostgreSQL (`postgresql+psycopg://...`) required in production |
| `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` | local Redis | |
| `CELERY_EAGER` | `true` | Must be `false` in production |
| `ACCESS_TOKEN_MINUTES` / `REFRESH_TOKEN_DAYS` | 60 / 7 | |
| `CORS_ORIGINS` | Vite and local dev ports | JSON list |
| `RATE_LIMIT_PER_MINUTE` | 240 | Token bucket per user; heavy operations cost 5 |
| `RISK_FREE_RATE` | 0.04 | Default for Sharpe-type metrics |
| `MAX_SIMULATION_PATHS` | 200000 | Upper bound on Monte Carlo requests |

In production the service refuses to start with the default secret, a short secret, SQLite,
debug mode or eager Celery.

## Database migrations

Alembic lives in `backend/alembic`. Typical commands:

```bash
cd backend
alembic upgrade head                              # apply
alembic revision --autogenerate -m "add column"   # after changing models.py
alembic check                                     # fail if models and migrations differ
```

CI applies, checks and downgrades migrations against PostgreSQL 16 on every push. In
development the API creates tables automatically; in production only Alembic changes the
schema.

## Scaling

- **API**: stateless apart from the in-process cache and rate limiter; run several replicas
  behind a load balancer. Each replica keeps its own cache, which is safe because cached
  results are deterministic for a given payload.
- **Workers**: scale the `worker` service horizontally; keep exactly one `beat`.
- **Database**: PostgreSQL with regular backups (`pg_dump`) or a managed service.
- **Redis**: used as Celery broker and result store; enable persistence (the compose file
  uses AOF).

## Backups and audit

Back up the `pgdata` volume or the managed database. The audit log table plus the in-process
hash chain make tampering detectable; the deep health check reports `audit_chain_valid`.

## CI/CD

`.github/workflows/ci.yml` runs on pushes and pull requests:

1. backend lint, migrations and tests on Python 3.12 and 3.13 against PostgreSQL;
2. frontend type check, tests and production build;
3. Docker image builds and compose validation.

`.github/workflows/release.yml` publishes both images to GitHub Container Registry when a
`vX.Y.Z` tag is pushed.
