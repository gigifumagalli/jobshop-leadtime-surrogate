"""The rule that builds the ladder, tested with invented limits instead of simulations."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("alpyne")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import investment_study as s  # noqa: E402


class Invented:
    """Stands in for Study: the limit is a formula."""

    def __init__(self, formula, large_lose=()):
        self.formula, self.large_lose = formula, large_lose

    def prepare(self, shops, which="choose"):
        pass

    def limits(self, shop, which="choose"):
        return {"limit": self.formula(shop)}

    def gain(self, shop, before, which="choose"):
        lose = any(shop.get(k) != before.get(k) for k in self.large_lose)
        g = (self.formula(shop) - self.formula(before)) * 365
        return {"gain": g, "low": g, "high": g, "limit": self.formula(shop), "large_at_limit": 0.9,
                "large_change": -0.1 if lose else 0.0, "large_change_se": 0.01}


def orders(n):
    return n / 365


def names(steps):
    return [step["chosen"]["changes"] for step in steps]


def test_crossing_between_two_levels():
    assert s.crossing(np.array([0.95, 0.85]), np.array([1.0, 1.1])) == pytest.approx(3.44 * 1.05)
    assert np.isnan(s.crossing(np.array([0.95, 0.92]), np.array([1.0, 1.1])))


def test_hurdles():
    assert s.hurdle(("faster changeovers",)) == 25
    assert s.hurdle(("one more fitter",)) == 71
    assert s.hurdle(("third machine",)) == 25
    assert s.hurdle(("second test stand + technician",)) == 96
    assert s.hurdle(("one more fitter", "third machine")) == 96


def test_changes_that_make_no_sense_are_not_offered():
    assert s.apply(s.START, "one more technician") is None  # one stand, one test at a time
    assert s.apply({**s.START, "small_may_pass": 1}, "small orders may pass") is None
    assert s.apply({**s.START, "crew_size": 6}, "one more fitter") is None
    assert s.apply(s.START, "one more fitter")["crew_size"] == 4


def test_improvements_come_first_and_a_pair_before_hiring():
    def formula(x):
        both = x.get("changeover_h") == 1.2 and x.get("testbay_mttr_h") == 6.75
        return 3.5 + orders(50) * both + orders(100) * (x["crew_size"] - 3)
    assert names(s.build_ladder(Invented(formula), list(s.IMPROVE)))[:2] == [
        ("faster changeovers", "faster test-stand repairs"), ("one more fitter",)]


def test_a_fitter_must_bring_the_cost_of_the_position():
    formula = lambda x: 3.5 + orders(60) * min(x["crew_size"] - 3, 1) + orders(40) * (x["n_machines"] - 2)  # noqa: E731
    assert names(s.build_ladder(Invented(formula), list(s.IMPROVE))) == [("third machine",)]


def test_a_change_that_hurts_large_orders_is_not_taken():
    formula = lambda x: 3.5 + orders(80) * x.get("small_may_pass", 0)  # noqa: E731
    assert names(s.build_ladder(Invented(formula), list(s.IMPROVE))) == [("small orders may pass",)]
    assert names(s.build_ladder(Invented(formula, large_lose=("small_may_pass",)), list(s.IMPROVE))) == []


def test_the_ladder_stops_at_30_percent():
    formula = lambda x: 3.5 + orders(400) * (x["crew_size"] - 3)  # noqa: E731
    assert len(s.build_ladder(Invented(formula), list(s.IMPROVE))) == 1
