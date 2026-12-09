"""Life contingencies under constant mortality (closed forms) and index construction rules."""

import pytest

import finvestiq.core as c

Q, I = 0.02, 0.05
V = 1 / (1 + I)
VP = V * (1 - Q)


@pytest.fixture(scope="module")
def table():
    return c.life_table(start_age=60, qx_func=lambda age: Q)


def test_life_table_columns(table):
    assert table.loc[61, "lx"] == pytest.approx(100_000 * (1 - Q))
    assert c.survival_curve(table, 60, 3) == pytest.approx([1.0, 0.98, 0.98 ** 2, 0.98 ** 3])


def test_temporary_annuities_are_geometric_sums(table):
    immediate = sum(VP ** k for k in range(1, 11))
    due = sum(VP ** k for k in range(0, 10))
    assert c.life_annuity_value(table, 60, I, 1.0, term=10) == pytest.approx(immediate)
    assert c.life_annuity_value(table, 60, I, 1.0, due=True, term=10) == pytest.approx(due)


def test_term_insurance_and_equivalence_principle(table):
    term = sum(V ** (k + 1) * (1 - Q) ** k * Q for k in range(10))
    assert c.term_insurance_value(table, 60, I, 10) == pytest.approx(term)
    premium = c.level_premium(table, 60, I, 1000, 10)
    # With constant mortality the level net premium is the one-year cost of cover, q v B.
    assert premium["net_premium"] == pytest.approx(1000 * Q * V)
    assert premium["net_premium"] * premium["annuity_due_factor"] == pytest.approx(premium["apv_benefit"])


@pytest.fixture()
def constituents():
    return [c.IndexConstituent("A", 10, 100, 1.0), c.IndexConstituent("B", 20, 100, 0.5), c.IndexConstituent("C", 5, 400, 1.0)]


def test_index_weighting_schemes(constituents):
    assert c.index_weights(constituents, "float_cap") == pytest.approx({"A": 0.25, "B": 0.25, "C": 0.5})
    assert c.index_weights(constituents, "equal") == pytest.approx({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    assert c.index_weights(constituents, "price") == pytest.approx({"A": 10 / 35, "B": 20 / 35, "C": 5 / 35})


def test_capped_weights_redistribute_proportionally(constituents):
    capped = c.index_weights(constituents, "float_cap", cap=0.4)
    assert capped == pytest.approx({"A": 0.3, "B": 0.3, "C": 0.4})
    assert sum(capped.values()) == pytest.approx(1.0)


def test_total_return_index_and_selection_buffer():
    assert c.total_return_index_level([0.01, 0.02], [0.0, 0.0]) == pytest.approx([100.0, 101.0, 103.02])
    # Existing members inside rank size + buffer stay; others are replaced by the best ranked names.
    assert c.selection_with_buffer(["A", "B", "C", "D", "E", "F"], ["F", "B"], 3, 2) == ["A", "B", "C"]
    assert c.selection_with_buffer(["A", "B", "C", "D", "E", "F"], ["D", "E"], 3, 2) == ["A", "D", "E"]
