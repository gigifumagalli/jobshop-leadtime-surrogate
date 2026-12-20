"""Load checks for a simulation batch: run after every batch, before any analysis (BUG_LOG rule 9).

Checks the contract in docs/data_contract.md: every planned run present and FINISHED at the horizon, design and seed
as planned, order counts consistent between the two files, no negative lead times, arrival counts plausible for the
demand, no two runs with identical outputs (the symptom of BUG_LOG B8), and optionally bit-identical results against
a reference batch (for example one generated with --workers 1).

Usage:
  uv run python scripts/check_data.py                          # checks data/raw/
  uv run python scripts/check_data.py --reference path/to/other_batch
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN_TABLE = ROOT / "simulation" / "design" / "run_table.csv"
DESIGN_TABLE = ROOT / "simulation" / "design" / "design_table.csv"
HORIZON_H = 5040.0
OUTPUTS = ["n_shipped", "n_open", "util_machines", "util_testbay", "util_crew"]
Z_MAX = 5.0  # arrivals more than 5 sd from demand x horizon: chance about 1 in 1.7 million per run


def load(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = pd.read_csv(folder / "runs.csv").sort_values("run_id").reset_index(drop=True)
    orders = pd.read_csv(folder / "orders.csv.gz")
    return runs, orders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--reference", type=Path, default=None, help="another batch folder to compare against")
    args = parser.parse_args()

    runs, orders = load(args.data)
    plan = pd.read_csv(RUN_TABLE)
    design = pd.read_csv(DESIGN_TABLE)
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, bool(ok), detail))

    missing = set(plan.run_id) - set(runs.run_id)
    check("every planned run present, once", not missing and runs.run_id.is_unique and len(runs) == len(plan),
          f"{len(runs)} rows, {len(missing)} missing")
    check("every run FINISHED at the horizon",
          (runs.state == "FINISHED").all() and np.allclose(runs.model_time_h, HORIZON_H),
          str(runs.state.value_counts().to_dict()))
    merged = runs.merge(plan[["run_id", "design_id", "seed"]], on="run_id", suffixes=("", "_plan"))
    check("design and seed as planned",
          (merged.design_id == merged.design_id_plan).all() and (merged.seed == merged.seed_plan).all(), "")

    per_run = orders.groupby("run_id").agg(n=("arrival_h", "size"), n_open=("ship_h", lambda s: int(s.isna().sum())))
    joined = runs.set_index("run_id")[["n_shipped", "n_open"]].join(per_run.add_suffix("_orders"))
    check("order rows = shipped + open, per run",
          ((joined.n_shipped + joined.n_open) == joined.n_orders).all() and (joined.n_open == joined.n_open_orders).all(),
          f"{len(orders):,} order rows")
    check("no negative lead time", not (orders.ship_h < orders.arrival_h).any(), "")
    check("family missing only for open orders", (orders.family.isna() == orders.ship_h.isna()).all(), "")

    x = runs.merge(design[["design_id", "demand_per_day"]], on="design_id")
    expected = x.demand_per_day * HORIZON_H / 24
    z = (x.n_shipped + x.n_open - expected) / np.sqrt(expected)
    check(f"arrivals within {Z_MAX:.0f} sd of demand x horizon", (z.abs() <= Z_MAX).all(),
          f"max |z| = {z.abs().max():.2f}")
    dups = runs[runs.duplicated(OUTPUTS, keep=False)].run_id.tolist()
    check("no two runs with identical outputs (B8)", not dups, f"{len(dups)} runs: {dups[:10]}")

    if args.reference:
        ref, ref_orders = load(args.reference)
        same = (len(ref) == len(runs)) and np.allclose(ref[OUTPUTS], runs[OUTPUTS], rtol=0, atol=1e-12)
        key = ["run_id", "arrival_h"]
        a = orders.sort_values(key).reset_index(drop=True).fillna(-1)
        b = ref_orders.sort_values(key).reset_index(drop=True).fillna(-1)
        same_orders = a.shape == b.shape and np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=1e-9)
        check(f"identical to reference {args.reference.name}", same and same_orders, "")

    width = max(len(name) for name, _, _ in results)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
    failed = sum(not ok for _, ok, _ in results)
    print(f"{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
