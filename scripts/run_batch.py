"""Run the simulation experiment headless: every row of simulation/design/run_table.csv through the exported AnyLogic model.

Needs the model exported from AnyLogic as a Reinforcement Learning experiment (zip) and the `sim` dependency group
(Alpyne, AnyLogic's Python library). Each worker thread owns one model instance (its own JVM process) and reuses it
for many runs, changing inputs and seed on every reset. Threads, not processes: the simulation runs in the JVMs, and
Python's normal exit shuts every model down (multiprocessing workers skip that cleanup and leave orphaned JVMs).
Results are appended as runs finish, so an interrupted batch resumes.

Writes to --out (default data/raw/):
- runs.csv: one row per run (run_id, design_id, seed, final state, counts, utilisations, wall time)
- orders.csv.gz: one row per order (run_id, family, arrival_h, ship_h; ship_h empty if still in the shop at the end)
- manifest.json: provenance (git commit, SHA-256 of generator, .alp, design table and exported zip, tool versions) and
  one entry per batch (run range, start/end, run states). Resuming with a different .alp or design table is refused,
  so one output folder never mixes two model versions.

Usage:
  uv run --group sim python scripts/run_batch.py --model "path/to/JobShop.zip" --workers 4
  uv run --group sim python scripts/run_batch.py --model ... --first 0 --last 19 --out /tmp/smoke   # smoke test
  --run-table and --horizon-days run another experiment on the same model (used by scripts/load_study.py)
"""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN_TABLE = ROOT / "simulation" / "design" / "run_table.csv"
HORIZON_H = 5040.0  # 210 days (--horizon-days changes it); the warm-up cut is chosen later, in the notebook
INPUTS = ["demand_per_day", "share_large", "machining_mtbf_h", "machining_mttr_h", "testbay_mtbf_h",
          "testbay_mttr_h", "changeover_h", "crew_size", "testbay_buffer"]
INT_INPUTS = {"crew_size", "testbay_buffer"}
MODEL_DIR = ROOT / "simulation" / "model"
TRACKED = {"generator": MODEL_DIR / "build_alp.py", "alp_template": MODEL_DIR / "alp_tail_template.xml",
           "alp": MODEL_DIR / "JobShop" / "JobShop.alp", "run_table": RUN_TABLE}
LOCKED = ("alp", "run_table")  # an output folder may only ever hold runs of one model and one design

_local = threading.local()  # one model instance per worker thread
_MODEL_ZIP = ""
_LOG_DIR = Path(".")
# Alpyne changes the process-wide working folder while a model starts, so starts must not overlap between threads
_START_LOCK = threading.Lock()


def _sim():
    """This thread's model instance, started on first use (one JVM per thread)."""
    if not hasattr(_local, "sim"):
        from alpyne.outputs import TimeUnits
        from alpyne.sim import AnyLogicSim

        with _START_LOCK:
            _local.sim = AnyLogicSim(_MODEL_ZIP, engine_overrides=dict(units=TimeUnits.HOUR, stop_time=HORIZON_H),
                                     lock_defaults=dict(timeout=600), log_id=f"t{threading.get_ident()}")
            os.chdir(_LOG_DIR)  # back to the log folder, which outlives every model's temp folder
    return _local.sim


def _try(request):
    """Result of an Alpyne request, or None if the model answered with an HTTP error.

    Asking for the status while a run is still going can fail with "500 Server Error" (BUG_LOG B9). It only means
    "not ready yet": the caller asks again until its deadline.
    """
    from requests.exceptions import HTTPError

    try:
        return request()
    except HTTPError:
        return None


def _reset_and_wait(sim, config: dict, attempts: int = 3, wait_s: float = 120.0):
    """Reset the model and return the status of THIS episode, finished at the horizon.

    Alpyne's reset() sends the new configuration and then waits for a "ready" engine state. The engine is already
    FINISHED from the previous run, so the wait can return before the new episode has started: the returned status
    is then the previous run's (an exact duplicate) or the new episode PAUSED at time 0 (BUG_LOG B8). Only a status
    with the next episode number, state FINISHED and time = horizon is accepted; otherwise poll, then reset again.
    """
    for attempt in range(1, attempts + 1):
        expected = sim.status().episode_num + 1
        status = _try(lambda: sim.reset(**config))
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if (status is not None and status.episode_num == expected and status.state.name == "FINISHED"
                    and abs(status.time - HORIZON_H) < 1e-6):
                return status, attempt
            time.sleep(0.02)
            status = _try(sim.status)
    last = "no status" if status is None else f"episode {status.episode_num}, {status.state.name}, t={status.time}"
    raise RuntimeError(f"no finished episode after {attempts} resets (last: {last})")


def _run_one(row: dict) -> tuple[dict, pd.DataFrame]:
    """One simulation run: set seed and inputs, run to the horizon, return run summary + per-order table."""
    sim = _sim()
    sim.engine_settings.seed = int(row["seed"])  # sent to the model with every reset
    config = {k: int(row[k]) if k in INT_INPUTS else float(row[k]) for k in INPUTS}
    t0 = time.perf_counter()
    status, attempts = _reset_and_wait(sim, config)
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
        "episode": status.episode_num, "reset_attempts": attempts,
    }
    return summary, orders


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cmd(*args: str) -> str:
    """First output line of a command (stdout or stderr), or '' if it fails."""
    try:
        res = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (res.stdout.strip() or res.stderr.strip()).splitlines()[0] if (res.stdout or res.stderr) else ""


def _provenance(model_zip: Path) -> dict:
    """Everything needed to trace a result back to the exact model, design, code and tools."""
    alp_head = TRACKED["alp"].read_text(encoding="utf-8")[:400]
    anylogic = re.search(r'AnyLogicVersion="([^"]+)"', alp_head)
    return {
        "git_commit": _cmd("git", "rev-parse", "HEAD"),
        "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                         text=True).stdout.strip()),
        "sha256": {name: _sha256(path) for name, path in TRACKED.items()},
        "model_zip": {"file": model_zip.name, "sha256": _sha256(model_zip)},  # changes on every export
        "anylogic_version": anylogic.group(1) if anylogic else None,
        "alpyne_version": importlib.metadata.version("anylogic-alpyne"),
        "python": platform.python_version(),
        "java": _cmd("java", "-version"),
        "horizon_h": HORIZON_H,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> None:
    global HORIZON_H, _MODEL_ZIP, _LOG_DIR
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported RL experiment zip")
    parser.add_argument("--first", type=int, default=0, help="first run_id (inclusive)")
    parser.add_argument("--last", type=int, default=None, help="last run_id (inclusive); default: all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--run-table", type=Path, default=RUN_TABLE, help="one row per run: inputs and seed")
    parser.add_argument("--horizon-days", type=float, default=HORIZON_H / 24, help="length of each run")
    args = parser.parse_args()

    HORIZON_H = args.horizon_days * 24
    TRACKED["run_table"] = args.run_table.resolve()
    runs = pd.read_csv(args.run_table)
    last = runs["run_id"].max() if args.last is None else args.last
    todo = runs[runs["run_id"].between(args.first, last)]

    args.out.mkdir(parents=True, exist_ok=True)
    runs_path, orders_path = args.out / "runs.csv", args.out / "orders.csv.gz"
    manifest_path = (args.out / "manifest.json").resolve()
    prov = _provenance(Path(args.model).resolve())
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"locked": {}, "batches": []}
    for name in LOCKED:  # refuse to mix model versions or designs in one output folder
        old = manifest["locked"].get(name)
        if old and old != prov["sha256"][name]:
            raise SystemExit(f"{name} changed since this folder was started ({manifest_path}); use a new --out folder")
        manifest["locked"][name] = prov["sha256"][name]
    if runs_path.exists():  # resume: skip runs already written
        done = set(pd.read_csv(runs_path)["run_id"])
        todo = todo[~todo["run_id"].isin(done)]
    print(f"{len(todo)} runs to do (run_id {args.first}..{last}), {args.workers} workers")

    _MODEL_ZIP = str(Path(args.model).resolve())
    runs_path, orders_path = runs_path.resolve(), orders_path.resolve()
    log_dir = args.out.resolve() / "logs"
    log_dir.mkdir(exist_ok=True)
    os.chdir(log_dir)  # Alpyne writes its log files to the current folder
    _LOG_DIR = log_dir
    batch = {"started": _now(), "run_ids": [int(args.first), int(last)], "workers": args.workers,
             "n_todo": len(todo), "status": "running", "provenance": prov}
    manifest["batches"].append(batch)
    manifest_path.write_text(json.dumps(manifest, indent=2))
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

    written = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame({"run_id": [], "state": []})
    states = written["state"].value_counts().to_dict()
    missing = set(runs.loc[runs["run_id"].between(args.first, last), "run_id"]) - set(written["run_id"])
    if missing:  # an incomplete batch must never look finished
        raise SystemExit(f"{len(missing)} runs missing, first ones: {sorted(missing)[:10]}; run the same command again")
    batch.update(finished=_now(), wall_s=round(time.perf_counter() - t_start, 1), status="done",
                 states_in_folder=states)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {manifest_path} | states in folder: {states}")


if __name__ == "__main__":
    main()
