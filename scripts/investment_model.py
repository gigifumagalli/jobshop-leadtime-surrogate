"""Part 2: run the investment model (or part 1's model) headless and keep the results in memory.

Uses the batch runner of part 1 for starting the models and for recognising a finished run.
"""

import atexit
import importlib.util
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import run_batch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "investment"
# The reference shop: breakdowns, changeover and order types of the README example of part 1, with a team of 4 instead of 6.
# Demand: 85 % of the limit that the model of part 1 estimates for it (4.04 orders a day).
TODAY = {"demand_per_day": 3.44, "share_large": 0.25, "machining_mtbf_h": 220.0, "machining_mttr_h": 7.0,
         "testbay_mtbf_h": 230.0, "testbay_mttr_h": 9.0, "changeover_h": 2.0, "crew_size": 4, "testbay_buffer": 4}


def _load_generator():
    spec = importlib.util.spec_from_file_location("build_alp_investment", ROOT / "investment_study" / "model" / "build_alp_investment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GENERATOR = _load_generator()
VERSION = _GENERATOR.VERSION
TYPES = {name: {"int": int, "double": float}[kind] for name, kind, *_ in _GENERATOR.INPUTS}
_LAST = {}  # model instance -> (inputs, arrival times) of its last run
DEFAULTS = {name: TYPES[name](default) for name, _, default, *_ in _GENERATOR.INPUTS}


def _run(shop: dict, inputs: list, sims: dict) -> dict:
    """One run. `shop` holds the seed and every input that differs from the default."""
    sim = run_batch._sim()
    sims[id(sim)] = sim
    sim.engine_settings.seed = int(shop["seed"])
    unknown = set(shop) - set(TYPES) - {"seed"}
    if unknown or any(shop.get(n, DEFAULTS[n]) != DEFAULTS[n] for n in set(TYPES) - set(inputs)):
        raise ValueError(f"input not known to this model: {shop}")
    config = {n: TYPES[n](shop.get(n, DEFAULTS[n])) for n in inputs}
    for attempt in range(3):
        status, _ = run_batch._reset_and_wait(sim, config)
        # About 1 run in 100,000 carries the new episode number but the orders of the run before (BUG_LOG B20)
        arrivals, before = tuple(status.observation["arrival_h"]), _LAST.get(id(sim))
        _LAST[id(sim)] = (shop, arrivals)
        copy = before is not None and before[0] != shop and before[1] == arrivals
        same_seed = copy and before[0]["seed"] == shop["seed"]  # two shops can really have the same arrivals
        if arrivals and (not copy or (same_seed and attempt > 0)):
            return {k: np.asarray(v, dtype=float) if isinstance(v, list) else v for k, v in status.observation.items()}
        _LAST[id(sim)] = before  # no orders, or still the old result: run it again
    raise RuntimeError(f"three times no orders or the orders of the previous run: {shop}")


def _quit(sim) -> None:
    """Alpyne stops its models one after the other when Python ends, about 5 seconds each. Here: all at the same time."""
    atexit.unregister(sim._quit_app)
    sim._quit_app()


def run_all(model_zip: str, shops: list, days: float, workers: int = 4, part1: bool = False, measure=None) -> list:
    """Results of all runs, in the order of `shops`. part1=True: the model has only the nine inputs of part 1.

    measure: function that turns the output of one run into a few numbers. A complete run is about 70 KB, so large
    batches need it. Without it the complete outputs are returned.
    """
    run_batch.HORIZON_H = days * 24.0
    run_batch._MODEL_ZIP = str(Path(model_zip).expanduser().resolve())
    run_batch._LOG_DIR = Path(tempfile.mkdtemp(prefix="alpyne_logs_"))
    inputs = run_batch.INPUTS if part1 else list(TYPES)
    here, sims, versions = os.getcwd(), {}, set()
    _LAST.clear()

    def one(shop: dict):
        result = _run(shop, inputs, sims)
        versions.add(result.get("model_version"))
        return measure(result) if measure else result

    try:
        os.chdir(run_batch._LOG_DIR)  # Alpyne writes its log files to the current folder
        with ThreadPoolExecutor(max_workers=workers) as pool:  # new threads, so new model instances for every call
            results = list(pool.map(one, shops))
    finally:
        if sims:
            with ThreadPoolExecutor(max_workers=len(sims)) as pool:
                list(pool.map(_quit, sims.values()))
        os.chdir(here)
    if versions != {None if part1 else VERSION}:
        raise SystemExit(f"the exported model has version {versions}, the code expects {VERSION}: export it again")
    return results
