"""Part 2, last chapter: simulate a sample of all possible shops, as training and test data for a model that predicts the limit.

The ladder of investment_study.py takes one step at a time and can miss a good combination. Here every combination counts:
  fitters 3 to 6, test stands / technicians 1/1, 2/1 or 2/2, machines 2 or 3, "small orders may pass" no or yes,
  changeover 2.0, 1.6 or 1.2 h, repair of the test stand 9, 7.875 or 6.75 h, assembly time 100, 95 or 90 %,
  test time 100 or 90 %: 2,592 shops.
Limit = most orders a day with 90 % of them shipped within 4.5 days, exactly as in investment_study.py.

  training  300 shops, 50 seeds on the demand levels around the limit
  test       60 other shops, 200 seeds
Both groups contain every combination of people and equipment equally often. The shops that were already simulated for
the ladder are in neither group. Every shop has its own seeds, so that the luck of one shop is not repeated in the next.

Writes data/investment/search_runs.csv.gz (one row per run) and search_shops.csv (one row per shop: inputs, group, limit
and its standard error). A run that is already there is not repeated.

Usage: PYTHONPATH=src:scripts python scripts/investment_search.py --model path/JobShopInvestment.zip
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from investment_model import OUT_DIR, TODAY, run_all
from investment_study import DEMAND_TODAY, RUN_DAYS, RUNS_FILE, crossing, measure

SEARCH_RUNS, SEARCH_SHOPS = OUT_DIR / "search_runs.csv.gz", OUT_DIR / "search_shops.csv"
VALUES = {"crew_size": [3, 4, 5, 6], "stands": [(1, 1), (2, 1), (2, 2)], "n_machines": [2, 3], "small_may_pass": [0, 1],
          "changeover_h": [2.0, 1.6, 1.2], "testbay_mttr_h": [9.0, 7.875, 6.75], "assembly_factor": [1.0, 0.95, 0.9],
          "test_factor": [1.0, 0.9]}
INPUTS = ["crew_size", "n_testers", "n_machines", "n_testbays", "small_may_pass", "changeover_h", "testbay_mttr_h",
          "assembly_factor", "test_factor"]
GROUPS = {"training": (300, 50), "test": (60, 200)}  # shops, seeds
ROUGH_SEEDS, BATCH = 8, 30
GRID = np.round(np.arange(0.70, 2.301, 0.05), 2)  # demand levels; 1.0 = today
FIRST_SEED = 20_000_000


def all_shops() -> pd.DataFrame:
    rows = [dict(zip(VALUES, v)) for v in itertools.product(*VALUES.values())]
    table = pd.DataFrame(rows)
    table["n_testbays"], table["n_testers"] = zip(*table.pop("stands"))
    return table[INPUTS]


def resource_limits(shops: pd.DataFrame) -> pd.DataFrame:
    """Orders a day at which each resource would work without a pause: available hours / mean hours of one order."""
    mean = (0.8 + 1.0 + 1.5) / 3  # mean of the triangular distribution, as a multiple of the usual time
    large = TODAY["share_large"]
    share = np.array([(1 - large) / 2, (1 - large) / 2, large])
    up_m = TODAY["machining_mtbf_h"] / (TODAY["machining_mtbf_h"] + TODAY["machining_mttr_h"])
    up_t = TODAY["testbay_mtbf_h"] / (TODAY["testbay_mtbf_h"] + shops["testbay_mttr_h"])
    machining = mean * share @ [6.0, 8.0, 12.0] + (1 - (share ** 2).sum()) * shops["changeover_h"]
    assembly = mean * share @ [8.0, 10.0, 2 * 15.0] * shops["assembly_factor"]
    test = mean * share @ [3.5, 4.5, 6.5] * shops["test_factor"]
    return pd.DataFrame({"machines_full": 24 * shops["n_machines"] * up_m / machining,
                         "fitters_full": 24 * shops["crew_size"] / assembly,
                         "stands_full": 24 * np.minimum(shops["n_testbays"] * up_t, shops["n_testers"]) / test})


def key(shop: dict) -> str:
    return json.dumps({k: shop[k] for k in INPUTS})


def choose_shops() -> pd.DataFrame:
    """Training and test shops, the same number of each combination of people and equipment (+-1)."""
    shops = all_shops()
    plain = {"small_may_pass": 0, "changeover_h": 2.0, "testbay_mttr_h": 9.0, "assembly_factor": 1.0, "test_factor": 1.0}
    done = {key({**plain, **json.loads(s)}) for s in pd.read_csv(RUNS_FILE, usecols=["shop"])["shop"].unique()}
    shops = shops[[key(s) not in done for s in shops.to_dict("records")]]
    shops = shops.sample(frac=1, random_state=42)
    kind = shops.groupby(["crew_size", "n_testers", "n_machines", "n_testbays"])
    order = pd.DataFrame({"n": kind.cumcount(), "kind": kind.ngroup()}, index=shops.index)
    ids = order.sort_values(["n", "kind"]).index  # one of each combination, then the next of each, ...
    n_test = GROUPS["test"][0]
    chosen = shops.loc[ids[:n_test + GROUPS["training"][0]]].reset_index(names="grid_id")
    chosen.insert(0, "group", np.where(np.arange(len(chosen)) < n_test, "test", "training"))
    return chosen


class Sample:
    def __init__(self, model: str, workers: int, file: Path = SEARCH_RUNS, first_seed: int = FIRST_SEED):
        self.model, self.workers, self.file, self.first_seed = model, workers, file, first_seed
        self.runs = pd.read_csv(file) if file.exists() else pd.DataFrame(columns=["grid_id", "level", "seed_idx"])

    def run(self, wanted: list) -> None:
        """wanted: (shop, level, number of seeds)."""
        have = set(zip(self.runs["grid_id"], self.runs["level"], self.runs["seed_idx"]))
        jobs = {(s["grid_id"], float(level), k): s for s, level, n in wanted for k in range(n)}
        jobs = {j: s for j, s in jobs.items() if j not in have}
        if not jobs:
            return
        inputs = [{**TODAY, **{i: s[i] for i in INPUTS}, "demand_per_day": round(DEMAND_TODAY * level, 4),
                   "seed": self.first_seed + 1000 * int(grid_id) + k} for (grid_id, level, k), s in jobs.items()]
        results = run_all(self.model, inputs, RUN_DAYS, self.workers, measure=measure)
        new = pd.DataFrame([dict(zip(["grid_id", "level", "seed_idx"], j)) | r for j, r in zip(jobs, results)])
        runs = pd.concat([self.runs, new], ignore_index=True) if len(self.runs) else new
        if runs.duplicated([c for c in runs if c not in ("grid_id", "level", "seed_idx")]).any():
            raise SystemExit("two runs with exactly the same results: one of them is a copy (BUG_LOG B20)")
        self.runs = runs
        part = self.file.with_name("part_" + self.file.name)
        runs.to_csv(part, index=False)
        part.replace(self.file)

    def table(self, grid_id: int, seeds: int) -> tuple:
        """Orders in time and orders, one row per seed, one column per level that has all these seeds."""
        d = self.runs[(self.runs["grid_id"] == grid_id) & (self.runs["seed_idx"] < seeds)]
        full = d.groupby("level")["seed_idx"].nunique() == seeds
        d = d[d["level"].isin(full[full].index)]
        ok, n = (d.pivot(index="seed_idx", columns="level", values=c) for c in ("in_time", "orders"))
        return ok.to_numpy(float), n.to_numpy(float), ok.columns.to_numpy()

    def find(self, shops: list, seeds: int, guess: list) -> None:
        """Runs around the limit: first 8 seeds on levels 0.1 apart, then all seeds on four levels 0.05 apart."""
        self.run([(s, level, ROUGH_SEEDS) for s, g in zip(shops, guess) for level in GRID[::2] if abs(level - g) <= 0.301])
        for n in (ROUGH_SEEDS, seeds):
            for _ in range(8):  # until the limit lies between two levels
                more = []
                for s in shops:
                    ok, orders, levels = self.table(s["grid_id"], n)
                    if len(levels) == 0:  # first time with all seeds: two levels below and two above the rough limit
                        rough_ok, rough_orders, rough_levels = self.table(s["grid_id"], ROUGH_SEEDS)
                        at = crossing(rough_ok.sum(0) / rough_orders.sum(0), rough_levels) / DEMAND_TODAY
                        i = int(np.searchsorted(GRID, at))
                        more += [(s, level, n) for level in GRID[max(i - 2, 0):i + 2]]
                    elif np.isnan(crossing(ok.sum(0) / orders.sum(0), levels)):
                        low = ok[:, 0].sum() / orders[:, 0].sum() < 0.9
                        i = int(np.searchsorted(GRID, (levels[0] if low else levels[-1]) - 1e-9))
                        step = 2 if n == ROUGH_SEEDS else 1
                        more.append((s, GRID[i - step if low else i + step], n))
                if not more:
                    break
                self.run(more)
            else:
                raise SystemExit("no limit found")

    def limit(self, grid_id: int, seeds: int) -> tuple:
        """Limit in orders a day and its standard error (200 resamples of the seeds)."""
        ok, orders, levels = self.table(grid_id, seeds)
        pick = np.random.default_rng(0).integers(0, seeds, (200, seeds))
        draws = [crossing(ok[p].sum(0) / orders[p].sum(0), levels) for p in pick]
        return crossing(ok.sum(0) / orders.sum(0), levels), float(np.nanstd(draws, ddof=1))

    def large_in_time(self, grid_id: int, seeds: int, limit: float) -> float:
        """Share of the large orders in time when the shop works at its limit."""
        d = self.runs[(self.runs["grid_id"] == grid_id) & (self.runs["seed_idx"] < seeds)]
        total = d[d.groupby("level")["seed_idx"].transform("nunique") == seeds].groupby("level")[["large_in_time", "large"]].sum()
        return float(np.interp(limit / DEMAND_TODAY, total.index, total["large_in_time"] / total["large"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported investment model")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--shops", type=int, default=None, help="only the first shops, for a quick try")
    args = parser.parse_args()

    shops = choose_shops().head(args.shops)
    sample = Sample(str(Path(args.model).expanduser()), args.workers)
    guess = 0.9 * resource_limits(shops).min(axis=1) / DEMAND_TODAY
    for start in range(0, len(shops), BATCH):
        part = shops.iloc[start:start + BATCH]
        for group, rows in part.groupby("group"):
            sample.find(rows.to_dict("records"), GROUPS[group][1], guess[rows.index].tolist())
        print(f"{start + len(part)} shops, {len(sample.runs):,} runs", flush=True)
    found = [sample.limit(s.grid_id, GROUPS[s.group][1]) for s in shops.itertuples()]
    shops["limit"], shops["limit_se"] = zip(*found)
    shops.round(5).to_csv(SEARCH_SHOPS, index=False)
    print(f"{len(shops)} shops written to {SEARCH_SHOPS}")


if __name__ == "__main__":
    main()
