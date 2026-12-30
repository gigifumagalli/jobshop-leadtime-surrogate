"""Everything the web app calculates, without anything about how the page looks. The rules and models are the ones of the service."""

import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # the app is not installed as a package on Streamlit's hosting

from jobshop_surrogate.features import add_loads  # noqa: E402
from jobshop_surrogate.predict import BUNDLE, EXAMPLE, MAX_LOAD, WARNING_LOAD, Answer, decide, estimate_limit  # noqa: E402

SERVICE = "https://b3wasnfmkckeiszcfg4hhme4pq0jbhvc.lambda-url.eu-north-1.on.aws"
RANGES = BUNDLE["input_ranges"]

EXAMPLES = {  # "Normal shop" is the example of the README
    "Quiet shop": EXAMPLE | {"demand_per_day": 2.0},
    "Normal shop": EXAMPLE,
    "Busy shop": EXAMPLE | {"demand_per_day": 4.0},
    "Too full": EXAMPLE | {"crew_size": 3},
}


def ask_service(shop: dict, timeout: float) -> tuple[Answer, float]:
    """The answer of the live service on AWS and the seconds it took. Raises OSError if it does not answer in time."""
    request = urllib.request.Request(f"{SERVICE}/predict", json.dumps(shop).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = Answer(**json.load(response))
    return answer, time.perf_counter() - start


def demand_curve(shop: dict) -> dict:
    """Dates for every demand the model knows, and where the warning and the "no date" zone begin (None: never in this range)."""
    low, high = RANGES["demand_per_day"]
    limit = estimate_limit(shop)
    load_of_one_order = add_loads(pd.DataFrame([shop | {"demand_per_day": 1.0}]))["load_corrected"].iloc[0]
    end = min(MAX_LOAD * limit, BUNDLE["max_calculated_load"] / load_of_one_order)  # rules 2 and 3 of the service
    warning = WARNING_LOAD * limit
    last = min(end - 1e-6, high)
    demands = np.linspace(low, last, 30) if last > low else np.array([])
    if low < warning < last:
        demands = np.sort(np.append(demands, warning))
    days = [decide(shop | {"demand_per_day": float(d)}).p90_days for d in demands]
    return {"demand": demands.tolist(), "days": days, "warning": warning if warning < min(end, high) else None,
            "no_date": max(end, low) if end < high else None}


def improvements(shop: dict) -> list[dict]:
    """Four single changes of this shop, each with the new answer. A change outside the range of the model is left out."""
    texts = {"testbay_mttr_h": "Test stand: repair in {new:g} h instead of {old:g} h", "changeover_h": "Changeover in {new:g} h instead of {old:g} h",
             "machining_mttr_h": "Machines: repair in {new:g} h instead of {old:g} h", "crew_size": "One more fitter ({new:g} instead of {old:g})"}
    rows = []
    for name, words in texts.items():
        low, high = RANGES[name]
        new = shop[name] + 1 if name == "crew_size" else max(shop[name] / 2, low)
        if new > high or new == shop[name]:
            continue
        answer = decide(shop | {name: new})
        rows.append({"name": words.format(new=new, old=shop[name]), "days": answer.p90_days, "load": answer.estimated_load})
    return rows
