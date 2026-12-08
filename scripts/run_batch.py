"""Run the simulation experiment headless: every row of simulation/design/run_table.csv through the exported AnyLogic model.

Needs the model exported from AnyLogic as a Reinforcement Learning experiment (zip) and the `sim` dependency group
(Alpyne, AnyLogic's Python library). Each worker thread owns one model instance (its own JVM process) and reuses it
for many runs, changing inputs and seed on every reset. Threads, not processes: the simulation runs in the JVMs, and
Python's normal exit shuts every model down (multiprocessing workers skip that cleanup and leave orphaned JVMs).
Results are appended as runs finish, so an interrupted batch resumes.

Writes to --out (default data/raw/):
- runs.csv: one row per run (run_id, design_id, seed, final state, counts, utilisations, wall time)
- orders.csv.gz: one row per order (run_id, family, arrival_h, ship_h; ship_h empty if still in the shop at the end)

Usage:
  uv run --group sim python scripts/run_batch.py --model "path/to/JobShop.zip" --workers 4
  uv run --group sim python scripts/run_batch.py --model ... --first 0 --last 19 --out /tmp/smoke   # smoke test
"""

import argparse
import gzip
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN_TABLE = ROOT / "simulation" / "design" / "run_table.csv"
HORIZON_H = 5040.0  # 210 days; the warm-up cut is chosen later, in the notebook
INPUTS = ["demand_per_day", "share_large", "machining_mtbf_h", "machining_mttr_h", "testbay_mtbf_h",
          "testbay_mttr_h", "changeover_h", "crew_size", "testbay_buffer"]
INT_INPUTS = {"crew_size", "testbay_buffer"}

_local = threading.local()  # one model instance per worker thread
_MODEL_ZIP = ""


def _sim():
    """This thread's model instance, started on first use (one JVM per thread)."""
    if not hasattr(_local, "sim"):
        from alpyne.outputs import TimeUnits
        from alpyne.sim import AnyLogicSim

        _local.sim = AnyLogicSim(_MODEL_ZIP, engine_overrides=dict(units=TimeUnits.HOUR, stop_time=HORIZON_H),
                                 lock_defaults=dict(timeout=600), log_id=f"t{threading.get_ident()}")
    return _local.sim


def _run_one(row: dict) -> tuple[dict, pd.DataFrame]:
    """One simulation run: set seed and inputs, run to the horizon, return run summary + per-order table."""
    sim = _sim()
    sim.engine_settings.seed = int(row["seed"])  # sent to the model with every reset
    config = {k: int(row[k]) if k in INT_INPUTS else float(row[k]) for k in INPUTS}
    t0 = time.perf_counter()
    status = sim.reset(**config)
    wall = time.perf_counter() - t0
    obs = status.observation or {}

    shipped = pd.DataFrame({"family": obs.get("family", []), "arrival_h": obs.get("arrival_h", []),
                            "ship_h": obs.get("ship_h", [])})
    still_open = pd.DataFrame({"arrival_h": obs.get("open_arrival_h", [])})  # family of open orders is not observed
    orders = pd.concat([shipped, still_open], ignore_index=True)
    orders.insert(0, "run_id", int(row["run_id"]))

    summary = {
        "run_id": int(row["run_id"]), "design_id": int(row["design_id"]), "seed_idx": int(row["seed_idx"]),
        "seed": int(row["seed"]), "state": status.state.name, "model_time_h": status.time,
        "n_shipped": len(shipped), "n_open": len(still_open),
        "util_machines": obs.get("util_machines"), "util_testbay": obs.get("util_testbay"),
        "util_crew": obs.get("util_crew"), "wall_s": round(wall, 3), "message": status.message,
    }
    return summary, orders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported RL experiment zip")
    parser.add_argument("--first", type=int, default=0, help="first run_id (inclusive)")
    parser.add_argument("--last", type=int, default=None, help="last run_id (inclusive); default: all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()

    runs = pd.read_csv(RUN_TABLE)
    last = runs["run_id"].max() if args.last is None else args.last
    todo = runs[runs["run_id"].between(args.first, last)]

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path, orders_path = args.out / "runs.csv", args.out / "orders.csv.gz"
    if runs_path.exists():  # resume: skip runs already written
        done = set(pd.read_csv(runs_path)["run_id"])
        todo = todo[~todo["run_id"].isin(done)]
    print(f"{len(todo)} runs to do (run_id {args.first}..{last}), {args.workers} workers")

    global _MODEL_ZIP
    _MODEL_ZIP = str(Path(args.model).resolve())
    runs_path, orders_path = runs_path.resolve(), orders_path.resolve()
    log_dir = args.out.resolve() / "logs"
    log_dir.mkdir(exist_ok=True)
    os.chdir(log_dir)  # Alpyne writes its log files to the current folder
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run_one, row) for row in todo.to_dict("records")]
        for k, fut in enumerate(as_completed(futures), start=1):
            summary, orders = fut.result()
            pd.DataFrame([summary]).to_csv(runs_path, mode="a", header=not runs_path.exists(), index=False)
            # Appending gzip members keeps one valid .gz file (pandas and gzip read multi-member files)
            write_header = not orders_path.exists()
            with gzip.open(orders_path, "at") as f:
                orders.to_csv(f, header=write_header, index=False)
            if summary["state"] != "FINISHED":
                print(f"  run {summary['run_id']}: {summary['state']} {summary['message']}")
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} runs, {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
