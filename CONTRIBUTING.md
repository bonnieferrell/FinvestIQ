# Contributing to FinvestIQ

Thanks for helping improve FinvestIQ. This guide covers the workflow and the standards a
change needs to meet before it is merged.

## Getting set up

```bash
git clone https://github.com/bonnieferrell/FinvestIQ.git
cd FinvestIQ/backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cd ../frontend && npm install
```

Run everything the CI runs before opening a pull request:

```bash
cd backend && ruff check finvestiq tests && pytest
cd frontend && npm run lint && npm test && npm run build
```

## Branches and commits

- Branch from `main`: `feat/<topic>`, `fix/<topic>`, `docs/<topic>`.
- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `test:`,
  `refactor:`, `perf:`, `docs:`, `build:`, `ci:`, `security:`, with an optional scope such as
  `feat(risk): ...`.
- Keep commits focused; explain *why* in the body when the change is not obvious.

## Working in the engine (`backend/finvestiq/engine/`)

The engine is a package of domain modules made of numbered sections. To add functionality:

1. Put new code in the module and section it belongs to, or add a new section to the last
   domain module before `registry.py`. A module may only import from modules listed before it
   in `engine.MODULES`; import the names you need explicitly.
2. Validate inputs with the helpers from section 1 (`require`, `as_array`, `ensure_positive`,
   `ensure_probability`, `ensure_same_length`) and raise `ValidationError` for bad input.
3. Return a `ResultBase` dataclass or plain JSON-friendly types; never leak NumPy scalars in
   a way `to_jsonable` cannot convert.
4. Make randomness reproducible with a `seed` argument.
5. Expose it with an `@operation` in the registry: pick a category from
   `OPERATION_CATEGORIES`, the narrowest permission that fits, and list required and optional
   payload keys. Mark long-running work `heavy=True`.
6. Add any new section to the list in `engine/__init__.py`.

## Tests

Every change ships with tests in `backend/tests` (or `frontend/src/test`).

- **Financial calculations must be checked against an independent reference**: a closed
  form, a published textbook example, a statutory table, or a mature library (QuantLib,
  statsmodels, scikit-learn). A test that only re-runs the implementation is not enough.
- Use fixed seeds; avoid tolerances looser than the method requires.
- If a function has a well-known reference value, consider adding it to
  `run_extended_reference_checks()` so deployments verify it at start-up.
- API tests use the `client` fixture; set `FINVESTIQ_TEST_DATABASE_URL` to run them against
  PostgreSQL.

## Database changes

Edit `models.py`, then generate a migration:

```bash
cd backend && alembic revision --autogenerate -m "describe the change"
alembic upgrade head && alembic check
```

Review the generated file by hand; autogenerate misses some changes (renames, server
defaults).

## Frontend

- Data access goes through hooks in `src/hooks/queries.ts`; components do not call `fetch`.
- Keep types for API payloads in `src/api/types.ts` in step with the backend.
- `npm run lint` must pass with `strict` TypeScript.

## Security

Never commit secrets: `.env` is git-ignored and `.env.example` holds placeholders only.
Report vulnerabilities privately to the maintainer rather than in a public issue.

## Pull requests

Describe what changed and why, link related issues, and note any migration or configuration
change. CI must be green before review.
