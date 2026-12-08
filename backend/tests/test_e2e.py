"""End-to-end workflow: onboarding to research report."""

import pytest

from .conftest import register

pytestmark = pytest.mark.e2e

API = "/api/v1"


def test_full_analyst_workflow(client):
    headers = register(client, "pm@fund.io", org="Northwind Fund")
    overview = client.get(f"{API}/market/overview", headers=headers).json()
    assert overview["tiles"]
    pid = client.post(f"{API}/portfolios", headers=headers, json={
        "name": "Global Balanced", "cash": 10_000, "benchmark": "SPY",
        "holdings": [{"symbol": "SPY", "quantity": 40, "price": 450, "sector": "Index"},
                     {"symbol": "TLT", "quantity": 100, "price": 95, "asset_class": "fixed_income", "sector": "Government"},
                     {"symbol": "GLD", "quantity": 30, "price": 180, "asset_class": "commodity", "sector": "Precious Metals"}]}).json()["id"]
    dash = client.get(f"{API}/portfolios/{pid}/dashboard", headers=headers).json()["result"]
    assert dash["summary"]["holdings"] == 3 and dash["risk"]["headline"]["var_99"] > 0
    opt = client.post(f"{API}/operations/portfolio.optimize", headers=headers,
                      json={"payload": {"symbols": ["SPY", "TLT", "GLD"], "method": "risk_parity"}}).json()["result"]
    weights = opt["result"]["weights"]
    assert abs(sum(weights.values()) - 1) < 1e-6
    stress = client.get(f"{API}/portfolios/{pid}/stress", headers=headers).json()["result"]
    assert stress[0]["return"] < 0
    saved = client.post(f"{API}/analyses", headers=headers, json={
        "operation": "portfolio.optimize", "kind": "optimization", "title": "Risk parity proposal",
        "parameters": {"symbols": ["SPY", "TLT", "GLD"], "method": "risk_parity"}, "shared": True})
    assert saved.status_code == 201
    report = client.post(f"{API}/reports", headers=headers, json={"report_type": "portfolio", "portfolio_id": pid,
                                                                  "format": "html"})
    assert report.status_code == 200 and "<article" in report.text
    health = client.get(f"{API}/health?deep=true").json()
    assert health["status"] == "ok" and health["reference_checks"]["passed"] == health["reference_checks"]["total"]
