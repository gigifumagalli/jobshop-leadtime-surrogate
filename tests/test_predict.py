"""The service must give the answers of the notebook: same models, same formulas, same four rules."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from jobshop_surrogate.features import INPUTS, add_loads, limit_features
from jobshop_surrogate.predict import BUNDLE, EXAMPLE, app, decide, percent
from jobshop_surrogate.train import lead_time_features, outward_range

ROOT = Path(__file__).resolve().parents[1]
DESIGN = pd.read_csv(ROOT / "simulation" / "design" / "design_table.csv").set_index("design_id")[INPUTS]
client = TestClient(app)  # calls the app in-process, no server needed


def ask(**changes) -> dict:
    response = client.post("/predict", json={**EXAMPLE, **changes})
    assert response.status_code == 200, response.text
    return response.json()


def test_normal_shop_gets_a_date():
    answer = ask()
    assert answer["answer"] == "date"
    assert 1 < answer["p90_days"] < 10


def test_rule_1_names_every_input_outside_the_range():
    answer = ask(demand_per_day=4.8, crew_size=9)
    assert answer["answer"] == "no_date" and answer["p90_days"] is None
    assert "demand_per_day = 4.8" in answer["message"] and "crew_size = 9" in answer["message"]


def test_rule_1_gives_the_limit_only_if_nothing_but_the_demand_is_outside():
    assert "can ship about" in ask(demand_per_day=5)["message"]
    assert ask(demand_per_day=5)["limit_per_day"] == ask()["limit_per_day"]  # the limit does not depend on the demand
    assert ask(demand_per_day=5, crew_size=9)["limit_per_day"] is None


def test_round_numbers_at_the_ends_of_the_range_are_accepted():
    assert ask(share_large=0.10)["answer"] == "date"
    assert "outside the range" not in ask(share_large=0.50)["message"]
    assert outward_range(pd.Series([0.1001, 0.4999])) == (0.1, 0.5)
    assert outward_range(pd.Series([53.06, 399.27])) == (53, 400)
    assert outward_range(pd.Series([3, 8])) == (3, 8)  # exact values stay


def test_rule_2_too_full_shows_the_limit():
    answer = ask(demand_per_day=4.5, crew_size=3)
    assert answer["answer"] == "no_date" and answer["estimated_load"] > 0.95
    assert "can ship about" in answer["message"]


def test_all_shops_of_the_design_follow_the_rules_and_the_models():
    # The same answers, calculated for all shops at once instead of one request at a time
    ranges = BUNDLE["input_ranges"]
    in_range = np.logical_and.reduce([DESIGN[name].between(*ranges[name]) for name in INPUTS])
    load = DESIGN["demand_per_day"] / np.exp(BUNDLE["limit_model"].predict(limit_features(DESIGN)))
    fits = in_range & (load <= 0.95) & (add_loads(DESIGN)["load_corrected"] <= BUNDLE["max_calculated_load"])
    expected = pd.Series("no_date", index=DESIGN.index).mask(fits, "date").mask(fits & (load > 0.90), "date_with_warning")
    days = pd.Series(np.exp(BUNDLE["lead_time_model"].predict(lead_time_features(DESIGN[fits]))), index=DESIGN.index[fits])

    answers = {shop: decide(row.to_dict()) for shop, row in DESIGN.iterrows()}
    assert {shop: a.answer for shop, a in answers.items()} == expected.to_dict()
    assert all(answers[shop].p90_days == pytest.approx(value, abs=0.0051) for shop, value in days.items())


def test_rule_3_calculated_load_above_the_training_shops():
    # Estimated load 92%, but calculated load 98%: rules 1 and 2 accept this shop
    answer = ask(demand_per_day=4.1, share_large=0.10, machining_mtbf_h=201, machining_mttr_h=5, testbay_mtbf_h=61,
                 testbay_mttr_h=14, changeover_h=0.6, crew_size=5, testbay_buffer=5)
    assert answer["answer"] == "no_date" and answer["estimated_load"] < 0.95
    assert "a simpler check gives 98.2%" in answer["message"]


@pytest.mark.parametrize("change", [{"crew_size": 5.5}, {"share_large": 1.2}, {"demand_per_day": 0}, {"colour": "red"},
                                    {"crew_size": 10**400}, {"testbay_buffer": 10**309}, {"testbay_buffer": True}])
def test_impossible_input_is_rejected(change):
    assert client.post("/predict", json={**EXAMPLE, **change}).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_not_a_number_is_rejected_and_does_not_crash(value):
    body = json.dumps(EXAMPLE).replace('"demand_per_day": 3.0', f'"demand_per_day": {value}')
    response = TestClient(app, raise_server_exceptions=False).post(
        "/predict", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert "demand_per_day" in response.text


def test_a_load_just_above_a_line_does_not_look_like_the_line():
    assert percent(0.9501) == "95.01%" and percent(0.9004) == "90.04%" and percent(0.673) == "67.3%"


def test_health():
    assert client.get("/health").json()["status"] == "ok"
