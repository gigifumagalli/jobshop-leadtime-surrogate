"""Part 2, step 2: simulate the 15 options of the investment study with 100 seeds each.

Options: a crew of 4, 5 or 6 x five cases of technical improvements: none, faster changeovers (40 % less time), faster
repairs of the test stand (25 % less time), both, and both with half the time (optimistic). 40 % and 25 % come from
published cases.
Same 10 demand levels and 390 days as in investment_runs.py; its 20 seeds are the first 20 of the 100.

Writes data/investment/option_runs.csv, one row per run: crew_size, improvements, demand_factor, seed_idx and, for the orders
that arrive between day 30 and day 385.5 (each of them can be followed for 4.5 days):
- arrived: number of orders; late: orders that need more than 4.5 days
- late_days: days beyond 4.5, summed over the late orders (an order still open at the end counts until day 390)
and p90_days and shipped_per_day as in investment_runs.py.

Usage:
  uv run --group sim python scripts/investment_options.py --model "path/to/JobShop.zip" --work /tmp/options
"""

import argparse
import itertools
from pathlib import Path

import pandas as pd
from investment_runs import DEMAND_FACTORS, OUT_DIR, RUN_DAYS, TODAY, measure
from load_study import WARMUP_D, simulate

PROMISE_D = 4.5
N_SEEDS = 100
CREWS = [4, 5, 6]
IMPROVEMENTS = {"none": {}, "changeovers": {"changeover_h": 1.2}, "repairs": {"testbay_mttr_h": 6.75},
                "both": {"changeover_h": 1.2, "testbay_mttr_h": 6.75},
                "both_optimistic": {"changeover_h": 1.0, "testbay_mttr_h": 4.5}}


def build_run_table() -> pd.DataFrame:
    """One row per run. design_id = one option at one demand level."""
    rows = []
    for design_id, (crew, case, factor) in enumerate(itertools.product(CREWS, IMPROVEMENTS, DEMAND_FACTORS)):
        shop = {**TODAY, **IMPROVEMENTS[case], "crew_size": crew, "demand_per_day": round(TODAY["demand_per_day"] * factor, 4)}
        rows += [{"design_id": design_id, "improvements": case, "demand_factor": factor, **shop, "seed_idx": k,
                  "seed": 9_000_000 + k} for k in range(N_SEEDS)]
    table = pd.DataFrame(rows)
    table.insert(0, "run_id", range(len(table)))
    return table


def measure_promise(run: pd.DataFrame) -> pd.Series:
    """Orders that keep or miss the promise, and the two measures of step 1."""
    followed = run[run["arrival_d"].between(WARMUP_D, RUN_DAYS - PROMISE_D)]
    days_late = followed["ship_d"].fillna(RUN_DAYS) - followed["arrival_d"] - PROMISE_D
    late = days_late > 0
    promise = pd.Series({"arrived": len(followed), "late": late.sum(), "late_days": days_late[late].sum()})
    return pd.concat([promise, measure(run)[["p90_days", "shipped_per_day"]]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported RL experiment zip")
    parser.add_argument("--work", type=Path, required=True, help="empty folder for the raw output (not committed)")
    parser.add_argument("--workers", type=int, default=4, help="parallel simulations (does not change the results)")
    args = parser.parse_args()

    table = build_run_table()
    orders = simulate("options", table, RUN_DAYS, args.model, args.work, args.workers)
    results = orders.groupby("run_id").apply(measure_promise, include_groups=False).reset_index()
    if len(results) != len(table):
        raise SystemExit(f"{len(table) - len(results)} runs without orders")
    keys = ["run_id", "crew_size", "improvements", "demand_factor", "demand_per_day", "seed_idx"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table[keys].merge(results, on="run_id").round(4).to_csv(OUT_DIR / "option_runs.csv", index=False)
    print(f"{len(results)} runs written to {OUT_DIR / 'option_runs.csv'}")


if __name__ == "__main__":
    main()
