"""API, authentication and database integration tests."""

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from finvestiq import database, models

from .conftest import STRONG_PASSWORD, register

pytestmark = pytest.mark.integration

API = "/api/v1"


def test_register_login_refresh_and_me(client):
    headers = register(client, "ada@acme.io", org="Acme Capital")
    me = client.get(f"{API}/auth/me", headers=headers).json()
    assert me["role"] == "org_admin" and me["email"] == "ada@acme.io"
    login = client.post(f"{API}/auth/login", json={"email": "ada@acme.io", "password": STRONG_PASSWORD})
    assert login.status_code == 200
    refreshed = client.post(f"{API}/auth/refresh", json={"refresh_token": login.json()["refresh_token"]})
    assert refreshed.status_code == 200
    bad = client.post(f"{API}/auth/refresh", json={"refresh_token": login.json()["access_token"]})
    assert bad.status_code == 401


def test_weak_password_and_duplicate_email(client):
    r = client.post(f"{API}/auth/register", json={"email": "w@x.io", "full_name": "W", "password": "password1234"})
    assert r.status_code == 422
    register(client, "dup@x.io")
    r = client.post(f"{API}/auth/register", json={"email": "dup@x.io", "full_name": "D", "password": STRONG_PASSWORD})
    assert r.status_code == 409


def test_account_lockout_after_failures(client):
    register(client, "lock@x.io")
    for _ in range(5):
        assert client.post(f"{API}/auth/login", json={"email": "lock@x.io", "password": "wrong-password"}).status_code == 401
    r = client.post(f"{API}/auth/login", json={"email": "lock@x.io", "password": STRONG_PASSWORD})
    assert r.status_code == 423


def test_unauthenticated_requests_rejected(client):
    assert client.get(f"{API}/portfolios").status_code == 401
    assert client.get(f"{API}/portfolios", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_security_headers(client):
    r = client.get(f"{API}/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    assert "X-Request-ID" in r.headers


def test_portfolio_crud_and_analytics(client, admin_headers):
    body = {"name": "Core", "cash": 5000, "holdings": [{"symbol": "aapl", "quantity": 10, "price": 150},
                                                       {"symbol": "TLT", "quantity": 20, "price": 95}]}
    created = client.post(f"{API}/portfolios", headers=admin_headers, json=body)
    assert created.status_code == 201
    pid = created.json()["id"]
    assert created.json()["holdings"][0]["symbol"] == "AAPL"
    assert client.post(f"{API}/portfolios", headers=admin_headers, json=body).status_code == 409
    assert client.patch(f"{API}/portfolios/{pid}", headers=admin_headers, json={"cash": 1000}).json()["cash"] == 1000
    risk = client.get(f"{API}/portfolios/{pid}/risk", headers=admin_headers)
    assert risk.status_code == 200 and "report" in risk.json()["result"]
    csv = client.get(f"{API}/portfolios/{pid}/export", headers=admin_headers)
    assert csv.status_code == 200 and "AAPL" in csv.text
    imported = client.post(f"{API}/portfolios/{pid}/import", headers=admin_headers,
                           json={"text": "symbol,quantity,price\nMSFT,5,300\nCASH,200,\n"})
    assert imported.status_code == 200 and imported.json()["holdings"][0]["symbol"] == "MSFT"
    assert client.delete(f"{API}/portfolios/{pid}", headers=admin_headers).status_code == 204


def test_cross_organization_isolation(client):
    a = register(client, "a@one.io", org="One Capital")
    b = register(client, "b@two.io", org="Two Capital")
    pid = client.post(f"{API}/portfolios", headers=a, json={"name": "Private", "holdings": []}).json()["id"]
    assert client.get(f"{API}/portfolios/{pid}", headers=b).status_code == 404
    assert client.get(f"{API}/portfolios", headers=b).json() == []


def test_member_management_and_role_rules(client, admin_headers):
    r = client.post(f"{API}/organizations/me/members", headers=admin_headers,
                    json={"email": "ana@acme.io", "full_name": "Ana", "password": STRONG_PASSWORD, "role": "analyst"})
    assert r.status_code == 201
    analyst_login = client.post(f"{API}/auth/login", json={"email": "ana@acme.io", "password": STRONG_PASSWORD}).json()
    analyst = {"Authorization": f"Bearer {analyst_login['access_token']}"}
    assert client.get(f"{API}/organizations/me/members", headers=analyst).status_code == 403
    escalate = client.post(f"{API}/organizations/me/members", headers=admin_headers,
                           json={"email": "x@acme.io", "full_name": "X", "password": STRONG_PASSWORD, "role": "super_admin"})
    assert escalate.status_code == 403
    assert client.get(f"{API}/admin/dashboard", headers=admin_headers).json()["users"]["total"] == 2


def test_operations_endpoint_and_errors(client, admin_headers):
    ops = client.get(f"{API}/operations", headers=admin_headers).json()
    assert any(o["name"] == "valuation.dcf" for o in ops)
    r = client.post(f"{API}/operations/valuation.dcf", headers=admin_headers,
                    json={"payload": {"base_revenue": 1000, "revenue_growth": [0.1] * 5, "ebit_margin": 0.2,
                                      "tax_rate": 0.25, "wacc": 0.09}})
    assert r.status_code == 200 and r.json()["result"]["result"]["enterprise_value"] > 0
    missing = client.post(f"{API}/operations/valuation.dcf", headers=admin_headers, json={"payload": {}})
    assert missing.status_code == 422 and missing.json()["code"] == "validation_error"
    unknown = client.post(f"{API}/operations/nope.nothing", headers=admin_headers, json={"payload": {}})
    assert unknown.status_code == 404


def test_saved_analyses_and_ai(client, admin_headers):
    r = client.post(f"{API}/analyses", headers=admin_headers,
                    json={"operation": "valuation.capital_budgeting", "kind": "custom", "title": "Project A",
                          "parameters": {"cash_flows": [-100, 60, 60], "discount_rate": 0.1}, "tags": ["Capex"]})
    assert r.status_code == 201
    assert client.get(f"{API}/analyses?tag=capex", headers=admin_headers).json()[0]["title"] == "Project A"
    ans = client.post(f"{API}/ai/query", headers=admin_headers, json={"question": "What is the 95% VaR of SPY?"}).json()
    assert ans["query"]["intent"] == "risk"


def test_alerts_watchlists_and_reports(client, admin_headers):
    assert client.post(f"{API}/alerts", headers=admin_headers,
                       json={"symbol": "SPY", "metric": "price", "operator": ">", "threshold": 1}).status_code == 201
    fired = client.post(f"{API}/alerts/evaluate", headers=admin_headers).json()
    assert len(fired) == 1
    assert client.get(f"{API}/notifications?unread_only=true", headers=admin_headers).json()[0]["category"] == "alerts"
    wl = client.post(f"{API}/watchlists", headers=admin_headers, json={"name": "Tech", "symbols": ["aapl", "MSFT"]}).json()
    assert wl["symbols"] == ["AAPL", "MSFT"]
    report = client.post(f"{API}/reports", headers=admin_headers, json={"report_type": "market", "symbol": "QQQ"})
    assert report.status_code == 200 and report.text.startswith("# QQQ")
    assert client.post(f"{API}/schedules", headers=admin_headers,
                       json={"report_type": "market", "cron": "daily_close", "recipients": ["a@b.io"]}).status_code == 201


def test_database_constraints(db_url):
    with database.session_scope() as db:
        org = models.Organization(name="Org", slug="org")
        db.add(org)
        db.flush()
        user = models.User(email="u@org.io", full_name="U", hashed_password="x", organization_id=org.id)
        db.add(user)
    with pytest.raises(IntegrityError):
        with database.session_scope() as db:
            db.add(models.User(email="u@org.io", full_name="Dup", hashed_password="x"))
    with database.session_scope() as db:
        user = db.scalar(select(models.User).where(models.User.email == "u@org.io"))
        port = models.PortfolioRecord(name="P", owner_id=user.id,
                                      holdings=[models.HoldingRecord(symbol="AAPL", quantity=1, price=1)])
        db.add(port)
    with database.session_scope() as db:
        db.delete(db.scalar(select(models.User).where(models.User.email == "u@org.io")))
    with database.session_scope() as db:
        assert db.scalar(select(models.HoldingRecord)) is None
