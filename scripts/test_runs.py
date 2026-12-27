"""Simulate the test shops with 20 seeds each, so that their average p90 is precise enough to judge a model.

notebooks/02_model_selection.ipynb splits the shops and writes data/processed/shop_split.csv. This script runs every
shop marked "test" or "high demand" in that file with seeds 0-19, same model and same 210 days as the training runs.
Seeds 0-3 are the runs that already exist in data/raw/: the notebook checks that they give the same p90 again.

Writes data/test_runs/test_p90.csv: one row per run (design_id, seed_idx, p90_days). The raw orders stay in --work.

Usage:
  uv run --group sim python scripts/test_runs.py --model "path/to/JobShop.zip" --work /tmp/test_runs
"""

import argparse
from pathlib import Path

import pandas as pd
from generate_design import INPUTS
from load_study import DESIGN_DIR, ROOT, WARMUP_D, p90_kaplan_meier, simulate

SPLIT = ROOT / "data" / "processed" / "shop_split.csv"
OUT_DIR = ROOT / "data" / "test_runs"
N_SEEDS = 20
RUN_DAYS = 210


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported RL experiment zip")
    parser.add_argument("--work", type=Path, required=True, help="empty folder for the raw output (not committed)")
    parser.add_argument("--workers", type=int, default=4, help="parallel simulations (does not change the results)")
    args = parser.parse_args()

    split = pd.read_csv(SPLIT)
    test_ids = split.loc[split["group"] != "training", "design_id"]
    design = pd.read_csv(DESIGN_DIR / "design_table.csv")
    shops = design.loc[design["design_id"].isin(test_ids), ["design_id", *INPUTS]]

    # Same numbering of runs and seeds as in generate_design.py, continued up to 20 seeds
    table = pd.concat([shops.assign(seed_idx=k) for k in range(N_SEEDS)], ignore_index=True)
    table["seed"] = 100_000 * (table["seed_idx"] + 1) + table["design_id"]
    table.insert(0, "run_id", table["seed_idx"] * len(design) + table["design_id"])

    orders = simulate("test", table, RUN_DAYS, args.model, args.work, args.workers)
    steady = orders[orders["arrival_d"] >= WARMUP_D]
    rows = [{"design_id": design_id, "seed_idx": seed_idx,
             "p90_days": p90_kaplan_meier(run["arrival_d"], run["ship_d"], RUN_DAYS)}
            for (design_id, seed_idx), run in steady.groupby(["design_id", "seed_idx"])]
    if len(rows) != len(table):
        raise SystemExit(f"{len(table) - len(rows)} runs without orders after the warm-up")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "test_p90.csv", index=False)
    print(f"{len(shops)} shops x {N_SEEDS} seeds written to {OUT_DIR / 'test_p90.csv'}")


if __name__ == "__main__":
    main()
