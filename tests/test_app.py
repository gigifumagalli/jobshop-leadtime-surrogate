"""The web app must show the answers of the service. The page itself is only tested where Streamlit is installed."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from shop import EXAMPLES, RANGES, decide, demand_curve, improvements  # noqa: E402

rng = np.random.default_rng(7)
WHOLE = ("crew_size", "testbay_buffer")
SHOPS = [{name: int(rng.integers(low, high + 1)) if name in WHOLE else float(rng.uniform(low, high)) for name, (low, high) in RANGES.items()}
         for _ in range(40)]


def test_examples_show_all_kinds_of_shops():
    answers = {name: decide(shop) for name, shop in EXAMPLES.items()}
    assert [a.answer for a in answers.values()] == ["date", "date", "date", "no_date"]
    assert answers["Normal shop"].p90_days == 2.33  # the example of the README


@pytest.mark.parametrize("shop", [*EXAMPLES.values(), *SHOPS])
def test_zones_of_the_curve_agree_with_the_service(shop):
    curve, (low, high) = demand_curve(shop), RANGES["demand_per_day"]
    assert None not in curve["days"]
    for line, before, after in [(curve["warning"], {"date"}, {"date_with_warning"}),
                                (curve["no_date"], {"date", "date_with_warning"}, {"no_date"})]:
        if line is not None and line - 1e-4 > low:
            assert decide(shop | {"demand_per_day": line - 1e-4}).answer in before
        if line is not None and low < line + 1e-4 < high:
            assert decide(shop | {"demand_per_day": line + 1e-4}).answer in after
    if curve["no_date"] is None:
        assert decide(shop | {"demand_per_day": high}).answer != "no_date"


@pytest.mark.parametrize("shop", SHOPS)
def test_improvements_stay_inside_the_range_of_the_model(shop):
    rows = improvements(shop)
    assert len(rows) >= 3
    assert all(row["load"] is not None for row in rows)  # no load is given only for shops outside the range


def test_page_runs_for_every_example_and_without_the_service(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    import shop as calculations

    def offline(*_):
        raise TimeoutError

    monkeypatch.setattr(calculations, "ask_service", offline)
    page = testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    for name, shop in EXAMPLES.items():
        page.button(key=name).click().run()
        assert not page.exception
        days = decide(shop).p90_days
        assert page.metric[0].value == (f"{days:.1f} days" if days else "No promise")
        assert any("not awake" in caption.value for caption in page.caption)

    page.button(key="Normal shop").click().run()
    page.slider[0].set_value(4.2).run()  # the README: 5.88 days, with a warning
    assert page.metric[0].value == "5.9 days"
