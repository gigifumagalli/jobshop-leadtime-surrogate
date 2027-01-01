"""Part 2, step 1: simulate every combination of improvements of one shop at several demand levels.

Question: this shop should ship 20 % more orders, 9 out of 10 of them within 4.5 days. What has to change?
24 combinations (crew of 4, 5 or 6; changeover, test-stand repair and machine repair as today or in half the time)
x 10 demand levels x 20 seeds. Every combination gets the same 20 seeds. Each run lasts 390 days: 30 days of warm-up
and one year that counts.

Writes data/investment/runs.csv, one row per run: the changed inputs, demand_factor (1.0 = today), seed_idx,
p90_days (orders arriving during the year), p90_days_210 (same calculation as in the training table, run stopped at
day 210) and shipped_per_day. The raw orders stay in --work.

Usage:
  uv run --group sim python scripts/investment_runs.py --model "path/to/JobShop.zip" --work /tmp/investment
"""

import argparse
import itertools
from pathlib import Path

import pandas as pd
from load_study import ROOT, WARMUP_D, p90_kaplan_meier, simulate

OUT_DIR = ROOT / "data" / "investment"
RUN_DAYS = 390
TRAINING_DAYS = 210
N_SEEDS = 20
TODAY = {"demand_per_day": 3.44, "share_large": 0.25, "machining_mtbf_h": 220.0, "machining_mttr_h": 7.0,
         "testbay_mtbf_h": 230.0, "testbay_mttr_h": 9.0, "changeover_h": 2.0, "crew_size": 4, "testbay_buffer": 4}
CHANGES = {"crew_size": [4, 5, 6], "changeover_h": [2.0, 1.0], "testbay_mttr_h": [9.0, 4.5],
           "machining_mttr_h": [7.0, 3.5]}
DEMAND_FACTORS = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30]


def build_run_table() -> pd.DataFrame:
    """One row per run. design_id = one combination at one demand level."""
    rows = []
    levels = itertools.product(itertools.product(*CHANGES.values()), DEMAND_FACTORS)
    for design_id, (values, factor) in enumerate(levels):
        shop = {**TODAY, **dict(zip(CHANGES, values)), "demand_per_day": round(TODAY["demand_per_day"] * factor, 4)}
        rows += [{"design_id": design_id, "demand_factor": factor, **shop, "seed_idx": k, "seed": 9_000_000 + k}
                 for k in range(N_SEEDS)]
    table = pd.DataFrame(rows)
    table.insert(0, "run_id", range(len(table)))
    return table


def measure(run: pd.DataFrame) -> pd.Series:
    """p90 lead time and orders shipped per day of one run."""
    steady = run[run["arrival_d"] >= WARMUP_D]
    # The same run as if it had been stopped at day 210: later arrivals do not exist, later shipments are still open
    short = steady[steady["arrival_d"] < TRAINING_DAYS]
    short_ship = short["ship_d"].where(short["ship_d"] <= TRAINING_DAYS)
    return pd.Series({
        "p90_days": p90_kaplan_meier(steady["arrival_d"], steady["ship_d"], RUN_DAYS),
        "p90_days_210": p90_kaplan_meier(short["arrival_d"], short_ship, TRAINING_DAYS),
        "shipped_per_day": (run["ship_d"] >= WARMUP_D).sum() / (RUN_DAYS - WARMUP_D),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported RL experiment zip")
    parser.add_argument("--work", type=Path, required=True, help="empty folder for the raw output (not committed)")
    parser.add_argument("--workers", type=int, default=4, help="parallel simulations (does not change the results)")
    args = parser.parse_args()

    table = build_run_table()
    orders = simulate("investment", table, RUN_DAYS, args.model, args.work, args.workers)
    results = orders.groupby("run_id").apply(measure, include_groups=False).reset_index()
    if len(results) != len(table):
        raise SystemExit(f"{len(table) - len(results)} runs without orders")
    keys = ["run_id", "demand_factor", "demand_per_day", *CHANGES, "seed_idx"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table[keys].merge(results, on="run_id").round(4).to_csv(OUT_DIR / "runs.csv", index=False)
    print(f"{len(results)} runs written to {OUT_DIR / 'runs.csv'}")


if __name__ == "__main__":
    main()
