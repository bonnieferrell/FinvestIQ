"""Shared fixtures: isolated SQLite database, API client and authenticated users."""

from __future__ import annotations

import os
import warnings

import pytest

os.environ.setdefault("FINVESTIQ_DATABASE_URL", "sqlite:///./test_finvestiq.db")
os.environ.setdefault("FINVESTIQ_SECRET_KEY", "test-secret-key-for-unit-tests-only-32b")
warnings.filterwarnings("ignore")

from finvestiq import core, database  # noqa: E402

STRONG_PASSWORD = "Correct-Horse-Battery-9"


@pytest.fixture()
def db_url(tmp_path):
    """A clean database per test: SQLite by default, or the server named by FINVESTIQ_TEST_DATABASE_URL (CI uses PostgreSQL)."""
    url = os.environ.get("FINVESTIQ_TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 'test.db'}"
    database.configure(url)
    if not url.startswith("sqlite"):
        database.Base.metadata.drop_all(database.engine)
    database.init_db()
    yield url


@pytest.fixture()
def client(db_url):
    from fastapi.testclient import TestClient

    from finvestiq.main import create_app

    core.reset_platform()
    with TestClient(create_app()) as c:
        yield c
    core.reset_platform()


def register(client, email: str, org: str | None = None, password: str = STRONG_PASSWORD) -> dict:
    body = {"email": email, "full_name": email.split("@")[0].title(), "password": password}
    if org:
        body["organization_name"] = org
    r = client.post("/api/v1/auth/register", json=body)
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def admin_headers(client):
    return register(client, "admin@acme.io", org="Acme Capital")


@pytest.fixture()
def rng():
    import numpy as np

    return np.random.default_rng(42)
