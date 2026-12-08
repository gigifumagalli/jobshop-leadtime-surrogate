"""Verify the exported AnyLogic model before generating data: trace, conservation, Little's law, utilisation, seeds.

Each check is computed from the raw per-order output or from an independent counter, never from the bookkeeping it is
meant to test (a check that is true by construction can never fail). Prints a markdown table; exit code 1 if any
check fails.

Usage: uv run --group sim python scripts/verify_model.py --model "path/to/JobShop.zip"
"""

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HORIZON_H, WARMUP_H = 5040.0, 720.0
DEFAULT = dict(demand_per_day=3.0, share_large=0.3, machining_mtbf_h=200.0, machining_mttr_h=6.0,
               testbay_mtbf_h=200.0, testbay_mttr_h=8.0, changeover_h=2.0, crew_size=5, testbay_buffer=3)
# Nominal process times (mode m of triangular(0.8m, m, 1.5m)) per family A/B/C, as in simulation/README.md
STEPS_H = {"machining": (6, 8, 12), "sub_assembly": (8, 10, 15), "test": (3.5, 4.5, 6.5)}


def _load_design_module():
    spec = importlib.util.spec_from_file_location("generate_design", ROOT / "scripts" / "generate_design.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Model:
    """One headless model instance, reused for every check run."""

    def __init__(self, model_zip: str):
        from alpyne.outputs import TimeUnits
        from alpyne.sim import AnyLogicSim

        self.sim = AnyLogicSim(model_zip, engine_overrides=dict(units=TimeUnits.HOUR, stop_time=HORIZON_H),
                               lock_defaults=dict(timeout=600), log_id="verify")

    def run(self, config: dict, seed: int) -> dict:
        self.sim.engine_settings.seed = seed
        status = self.sim.reset(**config)
        obs = {k: (np.asarray(v, dtype=float) if isinstance(v, list) else v) for k, v in status.observation.items()}
        obs["state"] = status.state.name
        return obs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported RL experiment zip")
    args = parser.parse_args()
    model_zip = str(Path(args.model).resolve())
    os.chdir(tempfile.mkdtemp(prefix="verify_logs_"))  # keep Alpyne's log files out of the repo
    model = Model(model_zip)
    rows = []  # (check, PASS/FAIL/SKIP, measured, criterion)

    def check(name: str, ok: bool | None, measured: str, criterion: str) -> None:
        rows.append((name, "SKIP" if ok is None else ("PASS" if ok else "FAIL"), measured, criterion))

    # 1. Trace: orders far apart, no breakdowns, no changeovers -> lead time = sum of the three process times
    trace_cfg = dict(DEFAULT, demand_per_day=0.05, machining_mtbf_h=1e9, testbay_mtbf_h=1e9, changeover_h=0.0,
                     crew_size=8, testbay_buffer=6)
    t = model.run(trace_cfg, seed=11)
    fam = t["family"].astype(int)
    total_mode = np.array([sum(STEPS_H[s][f] for s in STEPS_H) for f in fam])
    ratio = (t["ship_h"] - t["arrival_h"]) / total_mode
    check("Trace: isolated orders, lead time / sum of process modes", len(ratio) >= 5 and ratio.min() >= 0.8 - 1e-9
          and ratio.max() <= 1.5 + 1e-9, f"{len(ratio)} orders, ratio {ratio.min():.2f} - {ratio.max():.2f}",
          "every ratio within [0.8, 1.5] (triangular bounds)")

    # Base run with the default inputs, used by checks 2-6
    base = model.run(DEFAULT, seed=1)
    arr, shp, fam = base["arrival_h"], base["ship_h"], base["family"]
    open_arr = base["open_arrival_h"]
    check("Run reaches the horizon", base["state"] == "FINISHED", base["state"], "FINISHED")

    # 2. Conservation against the Source's own counter (independent of the model's order bookkeeping)
    if "n_created" in base:
        created = int(base["n_created"])
        check("Conservation: created = shipped + open", created == len(shp) + len(open_arr),
              f"{created} = {len(shp)} + {len(open_arr)}", "exact")
    else:
        check("Conservation: created = shipped + open", None, "export has no n_created", "re-export the model")

    # 3. Arrival rate and family mix within 4 standard deviations of the inputs (Poisson / binomial)
    n_all = len(shp) + len(open_arr)
    expected = DEFAULT["demand_per_day"] * HORIZON_H / 24
    check("Arrival rate matches demand", abs(n_all - expected) <= 4 * np.sqrt(expected),
          f"{n_all} orders (expected {expected:.0f})", "within 4 sd (Poisson)")
    p_c, share_c = DEFAULT["share_large"], np.mean(fam == 2)
    check("Family mix: share of large units", abs(share_c - p_c) <= 4 * np.sqrt(p_c * (1 - p_c) / len(fam)),
          f"{share_c:.3f} (input {p_c})", "within 4 sd (binomial)")

    # 4. Little's law over the post-warm-up window: time-average WIP = arrival rate x mean lead time
    all_arr = np.concatenate([arr, open_arr])
    all_shp = np.concatenate([shp, np.full(len(open_arr), np.inf)])
    grid = np.arange(WARMUP_H, HORIZON_H, 1.0)
    wip = np.array([np.sum((all_arr <= g) & (all_shp > g)) for g in grid])
    keep = arr >= WARMUP_H
    lam_w = keep.sum() / (HORIZON_H - WARMUP_H) * (shp[keep] - arr[keep]).mean()
    check("Little's law", abs(wip.mean() - lam_w) / lam_w < 0.05, f"WIP {wip.mean():.2f} vs lambda*W {lam_w:.2f}",
          "within 5 %")

    # 5. Simulated utilisation vs the back-of-envelope utilisation used to choose the design
    import pandas as pd

    rho = _load_design_module().nominal_utilisation(pd.DataFrame([DEFAULT])).iloc[0]
    for res, sim_key, rho_key in [("machines", "util_machines", "rho_machining"), ("test bay", "util_testbay", "rho_testbay"),
                                  ("crew", "util_crew", "rho_crew")]:
        check(f"Utilisation {res} vs nominal", abs(base[sim_key] - rho[rho_key]) < 0.05,
              f"{base[sim_key]:.3f} vs {rho[rho_key]:.3f}", "within 0.05")

    # 6. Seeds: same seed twice -> identical; another seed -> different
    again, other = model.run(DEFAULT, seed=1), model.run(DEFAULT, seed=2)
    check("Same seed reproduces the run", np.array_equal(again["ship_h"], shp) and np.array_equal(again["arrival_h"], arr),
          "identical" if np.array_equal(again["ship_h"], shp) else "differs", "identical order by order")
    check("Different seed changes the run", not np.array_equal(other["ship_h"][: len(shp)], shp[: len(other["ship_h"])]),
          "differs" if not np.array_equal(other["ship_h"][: len(shp)], shp[: len(other["ship_h"])]) else "identical",
          "differs")

    print("| Check | Result | Measured | Criterion |\n| --- | --- | --- | --- |")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    sys.exit(1 if any(r[1] == "FAIL" for r in rows) else 0)


if __name__ == "__main__":
    main()
