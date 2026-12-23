"""Load study: how full can each shop get before its queue grows without end?

The nominal utilisation rho_* in the design table is a hand formula. This script measures the real limit of every
design and checks how the p90 lead time behaves in runs six times longer than the training runs. Two experiments:
1. Flood: every design receives FLOOD_DEMAND orders per day, more than any of them can handle (4 seeds, 390 days).
   Limit of a design = orders shipped per day after the warm-up. Real load = normal demand / limit.
2. Long runs: every design with a load above LONG_MIN_LOAD, by the formula or by the measured limit, runs with its
   normal demand for 1,260 days (4 seeds). The p90 is computed for orders arriving in consecutive 180-day periods.

Writes to data/load_study/ (small tables; the raw orders stay in --work):
- shop_limits.csv: one row per design and seed (design_id, seed_idx, limit_per_day)
- long_runs.csv: one row per run and period (run_id, design_id, seed_idx, from_day, to_day, p90_days, arrived_per_day,
  shipped_per_day)

Usage:
  uv run --group sim python scripts/load_study.py --model "path/to/JobShop.zip" --work /tmp/load_study
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "load_study"
DESIGN_DIR = ROOT / "simulation" / "design"
WARMUP_D = 30  # same cut as in notebooks/01_eda.ipynb, section 2
FLOOD_DEMAND = 10.0  # orders per day; the fastest design ships fewer than 6
FLOOD_SEEDS = 4
FLOOD_DAYS = 390  # 360 days after the warm-up, so that rare breakdowns average out
LONG_MIN_LOAD = 0.75
LONG_DAYS = 1260
PERIOD_D = 180  # same length as the training period (day 30 to 210)


def simulate(name: str, table: pd.DataFrame, days: int, model: str, work: Path, workers: int) -> pd.DataFrame:
    """Run one experiment with run_batch.py and return its orders with their design and seed."""
    work.mkdir(parents=True, exist_ok=True)
    table_path = work / f"{name}_table.csv"
    table.to_csv(table_path, index=False)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_batch.py"), "--model", model, "--run-table",
                    str(table_path), "--horizon-days", str(days), "--workers", str(workers),
                    "--out", str(work / name)], check=True)
    orders = pd.read_csv(work / name / "orders.csv.gz")
    orders = orders.merge(table[["run_id", "design_id", "seed_idx"]], on="run_id")
    orders["arrival_d"], orders["ship_d"] = orders["arrival_h"] / 24, orders["ship_h"] / 24
    return orders


def p90_kaplan_meier(arrival_d: pd.Series, ship_d: pd.Series, end_d: float) -> float:
    """Days within which 90% of the orders ship; orders still open at end_d count as 'longer than observed'."""
    is_open = ship_d.isna()
    days_in_shop = ship_d.fillna(end_d) - arrival_d
    shipped = stats.ecdf(stats.CensoredData.right_censored(days_in_shop, is_open)).cdf
    position = np.searchsorted(shipped.probabilities, 0.9)
    return shipped.quantiles[position] if position < len(shipped.quantiles) else np.inf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported RL experiment zip")
    parser.add_argument("--work", type=Path, required=True, help="folder for the raw simulation output (not committed)")
    parser.add_argument("--workers", type=int, default=4, help="parallel simulations (does not change the results)")
    args = parser.parse_args()
    design = pd.read_csv(DESIGN_DIR / "design_table.csv").set_index("design_id")
    run_table = pd.read_csv(DESIGN_DIR / "run_table.csv")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    flood = run_table[run_table["seed_idx"] < FLOOD_SEEDS].assign(demand_per_day=FLOOD_DEMAND)
    orders = simulate("flood", flood, FLOOD_DAYS, args.model, args.work, args.workers)
    shipped = orders[orders["ship_d"] >= WARMUP_D].groupby(["design_id", "seed_idx"]).size()
    limits = (shipped / (FLOOD_DAYS - WARMUP_D)).rename("limit_per_day").reset_index()
    if len(limits) != len(flood) or limits["limit_per_day"].max() > 0.8 * FLOOD_DEMAND:
        raise SystemExit("flood runs missing, or FLOOD_DEMAND too low to saturate every design")
    limits.round(4).to_csv(OUT_DIR / "shop_limits.csv", index=False)

    real_load = design["demand_per_day"] / limits.groupby("design_id")["limit_per_day"].mean()
    busy = design.index[(design["rho_max"] > LONG_MIN_LOAD) | (real_load > LONG_MIN_LOAD)]
    orders = simulate("long", run_table[run_table["design_id"].isin(busy)], LONG_DAYS, args.model, args.work, args.workers)
    # Orders are followed until day 1,260: no order of the last period (day 930-1110) is cut off too early
    rows = []
    for start in range(WARMUP_D, LONG_DAYS - PERIOD_D + 1, PERIOD_D):
        end = start + PERIOD_D
        arrived = orders[orders["arrival_d"].between(start, end, inclusive="left")]
        shipped = orders[orders["ship_d"].between(start, end, inclusive="left")].groupby("run_id").size()
        for (run_id, design_id, seed_idx), run in arrived.groupby(["run_id", "design_id", "seed_idx"]):
            rows.append({"run_id": run_id, "design_id": design_id, "seed_idx": seed_idx, "from_day": start,
                         "to_day": end, "p90_days": p90_kaplan_meier(run["arrival_d"], run["ship_d"], LONG_DAYS),
                         "arrived_per_day": len(run) / PERIOD_D, "shipped_per_day": shipped.get(run_id, 0) / PERIOD_D})
    pd.DataFrame(rows).round(4).to_csv(OUT_DIR / "long_runs.csv", index=False)
    print(f"{len(busy)} designs with long runs; tables written to {OUT_DIR}")


if __name__ == "__main__":
    main()
