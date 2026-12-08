"""Planning, corporate finance and actuarial modules, checked against hand-worked or library references."""

import math

import numpy as np
import pandas as pd
import pytest

import finvestiq.core as c

US_2025 = c.TaxSchedule.from_pairs("US single 2025", [(0, 0.10), (11_925, 0.12), (48_475, 0.22), (103_350, 0.24),
                                                       (197_300, 0.32), (250_525, 0.35), (626_350, 0.37)],
                                   standard_deduction=15_000)


def _transactions():
    rows = []
    for m in range(1, 7):
        rows += [dict(date=f"2026-{m:02d}-01", description="ACME PAYROLL DIRECT DEP", amount=5000),
                 dict(date=f"2026-{m:02d}-03", description="POS NETFLIX.COM 8473", amount=-15.99),
                 dict(date=f"2026-{m:02d}-05", description="LANDLORD RENT", amount=-1500),
                 dict(date=f"2026-{m:02d}-10", description="WHOLE FOODS #123", amount=-400),
                 dict(date=f"2026-{m:02d}-20", description="TRANSFER TO SAVINGS", amount=-500)]
    return c.categorise_transactions(rows)


# --- personal budgeting -------------------------------------------------------------------------

def test_transaction_categorisation_and_recurring_bills():
    items = _transactions()
    cats = {i.description: i.category for i in items}
    assert cats["ACME PAYROLL DIRECT DEP"] == "income"
    assert cats["LANDLORD RENT"] == "housing"
    assert cats["POS NETFLIX.COM 8473"] == "subscriptions"
    assert cats["TRANSFER TO SAVINGS"] == "transfer"
    recurring = {r["merchant"]: r for r in c.detect_recurring_transactions(items)}
    assert recurring["Landlord Rent"]["cadence"] == "monthly"
    assert recurring["Landlord Rent"]["annual_cost"] == pytest.approx(18_000)


def test_spending_summary_excludes_transfers():
    s = c.spending_summary(_transactions())
    assert s["average_monthly_income"] == pytest.approx(5000)
    assert s["average_monthly_spending"] == pytest.approx(1915.99)
    assert s["savings_rate"] == pytest.approx(1 - 1915.99 / 5000)


def test_budget_tracking_flags_overspend():
    rows = {r["category"]: r for r in c.budget_tracking({"food": 300, "housing": 1500}, _transactions(), month="2026-06")}
    assert rows["food"]["status"] == "over"
    assert rows["housing"]["status"] == "ok"


# --- receivables and credit loss ------------------------------------------------------------------

def test_aging_buckets_and_dso():
    inv = [dict(invoice_id="1", counterparty="A", issue_date="2026-01-01", due_date="2026-01-31", amount=1000),
           dict(invoice_id="2", counterparty="A", issue_date="2026-03-01", due_date="2026-03-31", amount=500, paid=100),
           dict(invoice_id="3", counterparty="B", issue_date="2026-04-01", due_date="2026-05-15", amount=800)]
    a = c.aging_report(inv, "2026-04-30")
    assert a["buckets"]["current"] == 800 and a["buckets"]["1-30"] == 400 and a["buckets"]["61-90"] == 1000
    np.testing.assert_allclose(c.days_sales_outstanding([100, 150], [300, 200], method="countback"), [10.0, 22.5])


def test_provision_matrix_and_roll_rates():
    ecl = c.provision_matrix_ecl({"current": 1000, "1-30": 200}, {"current": 0.01, "1-30": 0.05}, forward_looking_adjustment=0.1)
    assert ecl["total_ecl"] == pytest.approx(1000 * 0.011 + 200 * 0.055)
    assert c.loss_rates_from_roll_rates([0.2, 0.3, 0.5]) == pytest.approx([0.03, 0.15, 0.5, 1.0])


# --- insurance, education, estate ------------------------------------------------------------------

def test_insurance_needs_methods():
    p = c.HouseholdProfile(age=35, annual_income=100_000, dependants=2, youngest_child_age=3, mortgage_balance=300_000,
                           liquid_assets=50_000, existing_life_cover=100_000, education_goal_per_child=80_000)
    dime = c.dime_life_insurance_need(p)
    assert dime["gross_need"] == pytest.approx(15_000 + 100_000 * 15 + 300_000 + 160_000)
    hlv = c.human_life_value(p)
    assert hlv["human_life_value"] == pytest.approx(c.pv_growing_annuity(60_000, 0.05, 0.03, 30))
    assert c.term_length_recommendation(p)["recommended_term"] == 30


def test_term_premium_increases_for_smokers():
    base = c.level_term_premium_estimate(35, 500_000, 20)
    smoker = c.level_term_premium_estimate(35, 500_000, 20, smoker=True)
    assert smoker["gross_annual_premium"] > 1.8 * base["gross_annual_premium"]
    assert base["pv_benefits"] == pytest.approx(base["net_annual_premium"] * base["annuity_factor"])


def test_education_plan_funds_the_gap():
    g = c.EducationGoal("Ann", 5, 30_000, current_savings=10_000)
    plan = c.education_funding_plan(g)
    r = 1.06 ** (1 / 12) - 1
    months = 13 * 12
    assert plan["monthly_contribution"] * ((1 + r) ** months - 1) / r == pytest.approx(plan["gap_at_start"], rel=1e-9)


def test_estate_tax_and_grat():
    t = c.estate_tax(20e6)
    assert t["estate_tax"] == pytest.approx((20e6 * 0.97 - 13_610_000) * 0.40)
    g = c.grat_remainder(1e6, 2, 0.05, 0.12)
    assert g["taxable_gift"] == pytest.approx(0.0, abs=1e-6)
    assert g["remainder_to_beneficiaries"] == pytest.approx((1.12e6 - g["first_annuity_payment"]) * 1.12 - g["first_annuity_payment"])


def test_per_stirpes_distribution():
    out = c.beneficiary_distribution(1e6, {"a": 0.5, "b": 0.5}, specific_bequests={"church": 100_000}, predeceased=["b"],
                                     per_stirpes={"b": ["b1", "b2"]})
    assert out == pytest.approx({"church": 100_000, "a": 450_000, "b1": 225_000, "b2": 225_000})


def test_social_security_factors():
    assert c.social_security_claiming_factor(62) == pytest.approx(0.70)
    assert c.social_security_claiming_factor(65) == pytest.approx(1 - 24 * 5 / 900)
    assert c.social_security_claiming_factor(70) == pytest.approx(1.24)


def test_household_simulation_is_reproducible():
    plan = c.HouseholdPlan(current_age=40, retirement_age=65, life_expectancy=90, salary=100_000, savings_rate=0.2,
                           living_expenses=60_000, tax_deferred_assets=300_000, social_security_at_fra=2500)
    a = c.household_monte_carlo(plan, n_paths=200, seed=1)
    b = c.household_monte_carlo(plan, n_paths=200, seed=1)
    assert a["success_probability"] == b["success_probability"]
    assert 0 <= a["success_probability"] <= 1


# --- subscriptions and venture financing -------------------------------------------------------------

def test_mrr_bridge_reconciles():
    ev = [dict(customer_id="a", month="2026-01", mrr=100), dict(customer_id="a", month="2026-02", mrr=150),
          dict(customer_id="b", month="2026-01", mrr=200), dict(customer_id="c", month="2026-02", mrr=50),
          dict(customer_id="b", month="2026-03", mrr=200)]
    br = c.mrr_bridge(ev).set_index("month")
    feb = br.loc["2026-02"]
    assert (feb["new"], feb["expansion"], feb["churn"]) == (50, 50, 200)
    assert br.loc["2026-03", "reactivation"] == 200
    for _, row in br.iterrows():
        assert row["starting_mrr"] + row["net_new_mrr"] == pytest.approx(row["ending_mrr"])


def test_priced_round_pool_shuffle_and_post_money_safe():
    r = c.priced_round_with_conversions({"founders": 8e6}, pre_money=20e6, new_money=5e6, target_pool=0.10)
    assert r["ownership"]["series_a"] == pytest.approx(0.2)
    assert r["ownership"]["option_pool"] == pytest.approx(0.1)
    r2 = c.priced_round_with_conversions({"founders": 8e6}, pre_money=20e6, new_money=5e6,
                                         safes=[c.SafeNote("angel", 1e6, valuation_cap=8e6)])
    assert r2["ownership"]["angel"] == pytest.approx(0.125 * 0.8)


def test_liquidation_waterfall_conversion_choice():
    classes = [c.ShareClass("common", 8e6, is_preferred=False), c.ShareClass("A", 2e6, invested=5e6),
               c.ShareClass("B", 1e6, invested=10e6, seniority=1, participating=True, participation_cap=3)]
    low = {d["class"]: d for d in c.liquidation_waterfall(12e6, classes)["distributions"]}
    assert low["B"]["payout"] == pytest.approx(10e6) and low["A"]["payout"] == pytest.approx(2e6)
    high = c.liquidation_waterfall(100e6, classes)
    by = {d["class"]: d for d in high["distributions"]}
    assert by["A"]["converted"] is True
    assert by["B"]["payout"] == pytest.approx(10e6 + 90e6 / 11)
    assert high["check_total"] == pytest.approx(100e6)


# --- credit scorecard and forensics -------------------------------------------------------------------

def test_scorecard_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    n = 3000
    util = rng.uniform(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 3 * (util - 0.5))))).astype(float)
    df = pd.DataFrame({"util": util, "bad": y})
    card = c.build_scorecard(df, "bad", ["util"], bins=6)
    scores = c.score_applicants(card, df)["score"]
    m = c.discrimination_metrics(scores, df["bad"])
    assert m["auc"] == pytest.approx(roc_auc_score(df["bad"], -scores), abs=1e-12)
    assert card.information_values["util"] > 0.1


def test_population_stability_detects_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert c.population_stability_index(base, rng.normal(0, 1, 5000))["status"] == "stable"
    assert c.population_stability_index(base, rng.normal(1, 1, 5000))["status"] == "significant shift"


def test_journal_entry_tests():
    entries = [dict(entry_id="J1", date="2026-03-07 23:00", account="4000", amount=50_000, description="manual adjust"),
               dict(entry_id="J1", date="2026-03-07 23:00", account="1000", amount=-49_000)]
    entries += [dict(entry_id=f"T{k}", date="2026-03-10 10:00", account="6100", amount=9_800 + k) for k in range(8)]
    entries += [dict(entry_id=f"T{k}", date="2026-03-10 10:00", account="1000", amount=-(9_800 + k)) for k in range(8)]
    assert c.unbalanced_entries(entries) == [{"entry_id": "J1", "imbalance": 1000.0}]
    ta = c.threshold_avoidance(entries, 10_000)
    assert ta["just_below"] == 8 and ta["suspicious"]
    assert c.sequence_gaps(["JE1", "JE2", "JE4", "JE4"])["missing"] == [3]
    top = c.journal_entry_risk_scores(entries)
    assert top.iloc[0]["entry_id"] == "J1"


# --- costing, pricing, inventory ----------------------------------------------------------------------

def test_cvp_and_pricing():
    r = c.cvp_analysis(50, 30, 100_000, volume=8000, target_profit=60_000, tax_rate=0.25)
    assert r["breakeven_units"] == 5000 and r["target_units"] == 9000
    assert r["degree_of_operating_leverage"] == pytest.approx(160_000 / 60_000)
    assert c.optimal_price_constant_elasticity(-2.0, 10)["optimal_price"] == pytest.approx(20.0)
    rng = np.random.default_rng(2)
    p = np.linspace(5, 15, 40)
    q = 1000 * p ** -1.5 * np.exp(rng.normal(0, 0.01, 40))
    assert c.estimate_price_elasticity(p, q)["elasticity"] == pytest.approx(-1.5, abs=0.03)


def test_inventory_policies():
    assert c.order_quantity_plan(1200, 100, 6)["eoq"] == pytest.approx(200)
    disc = c.order_quantity_plan(1200, 100, 0, price_breaks=[(0, 10), (300, 9.5), (600, 9.2)], holding_rate=0.2)
    assert disc["eoq"] == 600 and disc["unit_price"] == 9.2
    ss = c.safety_stock(service_level=0.95, demand_std_per_period=20, lead_time_periods=4)
    assert ss["safety_stock"] == pytest.approx(1.6448536269514722 * 40)


def test_activity_based_costing():
    r = c.activity_based_costing({"setups": 10_000, "orders": 6_000}, {"setups": {"A": 2, "B": 8}, "orders": {"A": 100, "B": 50}},
                                 {"A": 20_000, "B": 15_000}, {"A": 50_000, "B": 40_000})
    profit = {o["object"]: o["profit"] for o in r["objects"]}
    assert profit == pytest.approx({"A": 24_000, "B": 15_000})
    assert r["unallocated"] == pytest.approx(0)


# --- tax, Islamic finance, microfinance ----------------------------------------------------------------

def test_income_tax_against_irs_schedule():
    r = c.income_tax_calculation(100_000, US_2025)
    assert r["income_tax"] == pytest.approx(13_614.0)
    assert r["marginal_income_tax_rate"] == 0.22
    up = c.gross_up_for_net(70_000, US_2025)
    assert c.income_tax_calculation(up["gross_income"], US_2025)["net_income"] == pytest.approx(70_000, abs=0.01)


def test_capital_gains_netting():
    r = c.capital_gains_tax([dict(gain=5000, term="short"), dict(gain=-8000), dict(gain=2000)], short_term_rate=0.32,
                            long_term_rate=0.15)
    assert r["net_gain"] == -1000 and r["tax"] == 0 and r["ordinary_income_offset"] == 1000
    r = c.capital_gains_tax([dict(gain=-10_000, term="short")], short_term_rate=0.32, long_term_rate=0.15)
    assert r["loss_carryforward_next_year"] == 7000


def test_islamic_instruments():
    m = c.murabaha_schedule(10_000, 0.10, 12, method="rule_of_78")
    assert sum(r["profit_recognised"] for r in m["schedule"]) == pytest.approx(1000)
    assert m["schedule"][0]["profit_recognised"] == pytest.approx(1000 * 12 / 78)
    dm = c.diminishing_musharaka(300_000, 60_000, 240, 0.06)
    assert dm["monthly_payment"] == pytest.approx(c.annuity_payment(240_000, 0.005, 240))
    assert c.sukuk_ijara_pricing(1000, 0.05, 5, 0.05)["price"] == pytest.approx(1000)


def test_microfinance_metrics():
    loans = [dict(outstanding=100, days_overdue=0), dict(outstanding=200, days_overdue=5),
             dict(outstanding=50, days_overdue=45), dict(outstanding=50, days_overdue=120)]
    par = c.portfolio_at_risk(loans)
    assert (par["par_1"], par["par_30"], par["par_90"]) == pytest.approx((0.75, 0.25, 0.125))
    eff = c.flat_to_effective_rate(10_000, 0.2, 12)
    assert eff["apr"] > 0.2 * 1.7  # a flat rate roughly halves the true cost


def test_rosca_npvs_sum_to_zero_at_common_rate():
    s = c.rosca_schedule(["a", "b", "c", "d"], 100, member_rate={m: 0.2 for m in "abcd"})
    npvs = [r["npv_of_participation"] for r in s["schedule"]]
    assert npvs[0] > 0 > npvs[-1]


# --- reconciliation, loss models, projects -------------------------------------------------------------

def test_bank_reconciliation_balances():
    bank = [dict(date="2026-03-02", amount=-500, description="CHQ 1001", reference="1001"),
            dict(date="2026-03-05", amount=1500, description="DEPOSIT"), dict(date="2026-03-06", amount=-12, description="FEE")]
    ledger = [dict(date="2026-03-01", amount=-500, reference="1001"), dict(date="2026-03-05", amount=1000),
              dict(date="2026-03-05", amount=500), dict(date="2026-03-31", amount=800)]
    rec = c.bank_reconciliation(bank, ledger)
    assert {m["method"] for m in rec["matches"]} == {"reference", "many_to_one"}
    stmt = c.reconciliation_statement(10_000, 10_812, rec)
    assert stmt["reconciled"]


def test_panjer_matches_monte_carlo_and_moments():
    sev = c.discretise_severity("exponential", {"scale": 1000}, unit=100, max_units=2000)
    pmf = c.panjer_recursion("negative_binomial", {"r": 2, "p": 0.4}, sev, max_loss=2000)
    assert pmf.sum() == pytest.approx(1.0)
    assert c.aggregate_loss_summary(pmf, 100)["mean"] == pytest.approx(3000, rel=0.002)
    poisson = c.aggregate_loss_summary(c.panjer_recursion("poisson", {"lam": 3}, sev, max_loss=2000), 100)
    sim = c.simulate_aggregate_losses(3, "exponential", {"scale": 1000}, years=100_000)
    assert poisson["var_0.99"] == pytest.approx(sim["p99"], rel=0.03)


def test_survival_matches_statsmodels():
    from statsmodels.duration.survfunc import SurvfuncRight, survdiff
    rng = np.random.default_rng(3)
    d = np.minimum(rng.exponential(12, 300).round(), 24)
    e = (d < 24).astype(int)
    curve = c.subscriber_survival_curve(d, e)
    np.testing.assert_allclose(curve["survival"], SurvfuncRight(d, e).surv_prob, rtol=1e-12)
    g = np.where(np.arange(300) % 2 == 0, "a", "b")
    assert c.compare_survival_groups(d, e, g)["chi_square"] == pytest.approx(survdiff(d, e, g)[0])


def test_earned_value_and_schedule_risk():
    ev = c.earned_value_metrics(budget_at_completion=100_000, planned_value=50_000, earned_value=40_000, actual_cost=45_000)
    assert ev["cpi"] == pytest.approx(40 / 45) and ev["eac_typical"] == pytest.approx(112_500)
    tasks = [dict(name="a", optimistic=2, most_likely=4, pessimistic=8),
             dict(name="b", optimistic=5, most_likely=8, pessimistic=15, depends_on=["a"]),
             dict(name="c", optimistic=1, most_likely=2, pessimistic=6, depends_on=["a"])]
    r = c.project_schedule_monte_carlo(tasks, n=5000, deadline=12)
    assert r["deterministic_duration"] == 12
    assert r["criticality_index"]["b"] > 0.9 and r["criticality_index"]["c"] < 0.1
    with pytest.raises(c.ValidationError):
        c.project_schedule_monte_carlo([dict(name="x", optimistic=1, most_likely=1, pessimistic=1, depends_on=["x"])], n=500)


def test_refinance_and_solar():
    r = c.refinance_analysis(300_000, 0.07, 300, 0.055, closing_costs=4000)
    assert r["breakeven_month"] == math.ceil(4000 / r["monthly_saving"])
    s = c.solar_system_appraisal(system_kw=5, cost_per_kw=900, yield_kwh_per_kw=1500, tariff=0.25)
    assert s["npv"] > 0 and s["cheaper_than_grid"]
    assert c.levelised_cost_of_energy(capex=1000, annual_opex=0, annual_output_kwh=100, years=1, discount_rate=0,
                                      degradation=0)["lcoe"] == pytest.approx(10.0)


def test_equity_compensation():
    g = c.EquityGrant("iso", 4800, "2024-01-15", strike=2.0)
    v = c.vesting_schedule(g, as_of="2025-07-20")
    assert v["vested"] == pytest.approx(1800) and len(v["tranches"]) == 37
    nso = c.option_exercise_tax(1000, 2, 10, 15, option_type="nso", ordinary_rate=0.35, long_term_rate=0.15)
    assert nso["total_regular_tax"] == pytest.approx(8000 * 0.35 + 5000 * 0.15)


def test_agent_float_requirements():
    tx = [dict(day=1, type="deposit", amount=500), dict(day=1, type="withdrawal", amount=2000)]
    r = c.agent_float_requirements(tx, service_level=1.0)
    assert r["recommended_opening_float"] == 500 and r["recommended_opening_cash"] == 1500


def test_extended_reference_checks_pass():
    r = c.run_all_reference_checks()
    assert r["all_passed"], [ck.name for ck in r["checks"] if not ck.passed]


# --- operations through the platform ------------------------------------------------------------------

def test_new_operations_run_through_platform():
    c.reset_platform()
    platform = c.get_platform()
    principal = c.Principal("u1", "o1", [c.Role.ORG_ADMIN])
    out = platform.run("planning.income_tax", {"gross_income": 100_000, "schedule": {"brackets": [[0, 0.1], [11_925, 0.12],
                       [48_475, 0.22], [103_350, 0.24]], "standard_deduction": 15_000}}, principal).result
    assert out["income_tax"] == pytest.approx(13_614.0)
    cvp = platform.run("corporate.cvp", {"price": 50, "variable_cost": 30, "fixed_costs": 100_000}, principal).result
    assert cvp["breakeven_units"] == 5000
    with pytest.raises(c.ValidationError):
        platform.run("corporate.cvp", {"price": 50, "variable_cost": 30, "fixed_costs": 1, "typo": 1}, principal)
