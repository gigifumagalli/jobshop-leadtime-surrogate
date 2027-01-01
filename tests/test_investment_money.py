"""The money formulas and the sample of shops, with numbers that can be checked by hand."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import investment_money as m  # noqa: E402
import investment_search as search  # noqa: E402

TODAY = {"crew_size": 3, "n_testers": 1, "n_machines": 2, "n_testbays": 1}


def test_only_orders_count_that_are_placed_and_that_today_cannot_take():
    extra = m.extra_orders(limit=4.0, limit_today=3.5, growth=[0, 0.1, 0.5])
    assert extra == pytest.approx([0, (3.44 * 1.1 - 3.5) * 365, 0.5 * 365])


def test_yearly_cost():
    assert m.yearly_cost(TODAY) == 0
    assert m.yearly_cost({**TODAY, "crew_size": 4}) == 307_000
    assert m.yearly_cost({**TODAY, "changeover_h": 1.2, "testbay_mttr_h": 6.75}) == pytest.approx(132_000 * m.SPREAD)
    assert sum(m.SPREAD / 1.12**year for year in range(1, 6)) == pytest.approx(1)  # five payments are worth the price


def test_budget_is_measured_against_the_best_cheaper_shop():
    big = {**TODAY, "n_machines": 3}
    alone = m.budget(big, 4.5, [], 3.5, np.array([0.5]))[0]
    against = m.budget(big, 4.5, [({**TODAY, "small_may_pass": 1}, 4.0)], 3.5, np.array([0.5]))[0]
    assert alone == pytest.approx(365 * 4_300 / m.SPREAD)
    assert against == pytest.approx(alone / 2)  # the free rule earns half of it already
    assert m.budget(big, 4.5, [({**TODAY, "small_may_pass": 1}, 4.0)], 3.5, np.array([0.1]))[0] == pytest.approx(0)


def test_hand_calculation_of_today():
    shop = pd.DataFrame([{**TODAY, "changeover_h": 2.0, "testbay_mttr_h": 9.0, "assembly_factor": 1.0, "test_factor": 1.0}])
    full = search.resource_limits(shop).iloc[0]
    assert full["fitters_full"] == pytest.approx(24 * 3 / (1.1 * (0.375 * 8 + 0.375 * 10 + 0.25 * 30)))
    assert full["machines_full"] == pytest.approx(4.48, abs=0.01)
    assert full["stands_full"] == pytest.approx(4.54, abs=0.01)


def test_training_and_test_shops_are_different_and_balanced():
    shops = search.choose_shops()
    assert len(search.all_shops()) == 2592 and shops["grid_id"].is_unique
    assert shops["group"].value_counts().to_dict() == {"training": 300, "test": 60}
    per_kind = shops.groupby(["group", "crew_size", "n_testers", "n_machines", "n_testbays"]).size()
    assert per_kind["training"].between(12, 13).all() and per_kind["test"].between(2, 3).all()


def test_search_proposes_the_cheapest_shop_above_the_line():
    pytest.importorskip("scipy")
    import investment_ml as ml
    shops = pd.DataFrame({"grid_id": [1, 2, 3, 4], "equipment": "machine", "cost": [0, 10, 20, 30]})
    predicted = np.array([3.60, 3.79, 3.90, 4.50])  # +10 % needs 3.784
    found = ml.proposals(shops, predicted, error=0.05).query("growth == 0.1").set_index("margin")["grid_id"]
    assert found.to_dict() == {0: 2, 1: 3, 2: 3}
    checks = pd.DataFrame({"growth": [0.1], "equipment": ["machine"], "limit": [3.95], "cost": [20]})
    near = ml.near_misses(shops, predicted, 0.10, checks).query("growth == 0.1")
    assert near["grid_id"].tolist() == [1]  # cheaper than the confirmed shop and at most 2 errors too low


def test_spreadsheet_finds_its_factor():
    pytest.importorskip("scipy")
    import investment_ml as ml
    shops = search.all_shops().sample(50, random_state=0)
    table = ml.features(shops)
    model = ml.Spreadsheet().fit(table, 0.85 * table["lowest"].to_numpy())
    assert model.numbers_[0] == pytest.approx(0.85)
    assert ml.rmse(model.predict(table), 0.85 * table["lowest"]) == pytest.approx(0, abs=1e-9)


def test_a_lucky_winner_is_replaced_by_the_next_cheapest(monkeypatch):
    pytest.importorskip("scipy")
    import investment_ml as ml
    passed = pd.DataFrame({"grid_id": [1, 2, 3], "growth": 0.1, "equipment": "machine", "cost": [0, 10, 20], "predicted": 3.8, "limit": [3.79, 3.85, 3.9]})
    again = {1: 3.77, 2: 3.84, 3: 3.9}  # the first one fails with new seeds
    monkeypatch.setattr(ml, "simulate", lambda sample, table, seeds: table.assign(limit=table["grid_id"].map(again)))
    final = ml.final_checks(passed, None)
    assert final["grid_id"].tolist() == [1, 2] and final["passes"].tolist() == [False, True]
