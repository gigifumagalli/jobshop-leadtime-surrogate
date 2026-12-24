"""Fitter study: why does a shop with 3 or 4 fitters ship less than the load formula expects?

The exported AnyLogic model reports only averages at the end of a run. This script therefore uses a small Python copy of
the same shop, in which every fitter can be followed over time. The copy is used only for this explanation: all lead
times and limits of the project come from AnyLogic.

How the copy hands out the fitters: requests wait in one line. A large order that needs 2 fitters stops everybody behind
it until 2 are free, and the test stand joins the end of the line when it becomes free. The order used inside AnyLogic is
not documented in this project, so this rule was chosen because it gives the measured limits (shop_limits.csv). Two other
rules fit about as well and are run too, to see whether the conclusion depends on the choice:
- assembly_first: orders waiting for assembly always get fitters before the test stand
- early_test: a waiting test keeps its place in the line, and holds up the others, also while the stand is still busy
A check that was not used to choose the rule: the average number of orders in the shop at normal demand, compared with the
AnyLogic runs in data/raw/ (notebook, section 4.2). It rejects stand_first (10-15 % too few orders). The copy has 10-13 %
too many in shops with 3-4 fitters: close enough to compare causes, not to predict lead times.

What-if rules: stand_first (the test stand is served before assembly) and overtake (others may pass a waiting large order).

Writes to data/load_study/ (columns in docs/data_contract.md):
- fitter_copy.csv: one row per design: limits of the copy and use of the fitters' time; other rules only for crews of 3-4
- fitters_over_time.csv: one row per crew size and week: orders in the shop and fitters busy, for the most overloaded design
- crew_limits.csv (only with --model): limit of the same design in AnyLogic with 3 to 6 fitters

Usage:
  uv run python scripts/fitter_study.py
  uv run --group sim python scripts/fitter_study.py --model "path/to/JobShop.zip" --work /tmp/fitter_study
"""

import argparse
import heapq
import random
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import count
from pathlib import Path

import pandas as pd
from generate_design import MACHINING_H, N_MACHINES, SUBASSY_CREW, SUBASSY_H, TEST_H
from load_study import DESIGN_DIR, FLOOD_DAYS, FLOOD_DEMAND, FLOOD_SEEDS, OUT_DIR, WARMUP_D, simulate

N_BAYS = 4
SMALL_CREW = 4
RULES = {"copy": ("end_of_line", False), "stand_first": ("first", False), "overtake": ("end_of_line", True),
         "both": ("first", True), "assembly_first": ("last", False), "assembly_first_overtake": ("last", True),
         "early_test": ("keeps_place", False), "early_test_overtake": ("keeps_place", True)}
RUN_DAYS = 210  # length of the training runs
TIME_SEEDS = 20  # runs averaged in the chart over time
TIME_DAYS = 420


class Shop:
    """One run of the copied shop. `intervals` holds one row per period between two events."""

    def __init__(self, design: dict, demand: float, days: int, seed: int, rule: str = "copy") -> None:
        self.design, self.demand, self.end_h, self.rng = design, demand, days * 24.0, random.Random(seed)
        self.test_place, self.overtake = RULES[rule]
        self.now, self.events, self.ids = 0.0, [], count()
        self.free_fitters, self.free_bays = int(design["crew_size"]), N_BAYS
        self.free_slots = int(design["testbay_buffer"])
        self.machine = ["idle"] * N_MACHINES
        self.machine_failed, self.last_family = [False] * N_MACHINES, [None] * N_MACHINES
        self.stand, self.stand_failed, self.stand_free_since = "idle", False, 0
        self.wait_machine, self.wait_bay, self.wait_slot = deque(), deque(), deque()
        self.wait_fitter: list[tuple[int, str, str]] = []  # (request number, job, family)
        self.in_shop, self.shipped_h, self.intervals = 0, [], []

    def later(self, hours: float, event: str, item=None) -> None:
        heapq.heappush(self.events, (self.now + hours, next(self.ids), event, item))

    def random_time(self, mean_h: float) -> float:
        return self.rng.expovariate(1 / mean_h)

    def work_time(self, mode_h: float) -> float:
        return self.rng.triangular(0.8 * mode_h, 1.5 * mode_h, mode_h)

    def run(self) -> "Shop":
        self.later(self.random_time(24 / self.demand), "arrival")
        for i in range(N_MACHINES):
            self.later(self.random_time(self.design["machining_mtbf_h"]), "machine fails", i)
        self.later(self.random_time(self.design["testbay_mtbf_h"]), "stand fails")
        while self.now < self.end_h:
            time_h, _, event, item = heapq.heappop(self.events)
            time_h = min(time_h, self.end_h)
            stand_waits = self.stand == "idle" and any(job == "test" for _, job, _ in self.wait_fitter)
            self.intervals.append((self.now, time_h - self.now, self.in_shop, self.free_fitters, self.reason_free(),
                                   stand_waits))
            self.now = time_h
            if self.now < self.end_h:
                self.handle(event, item)
                while self.start_work():
                    pass
        return self

    def reason_free(self) -> str:
        """Why fitters are free now: an order for assembly needs more of them, the bays are blocked, or no work."""
        if self.free_fitters == 0:
            return "none free"
        if any(job == "assembly" for _, job, _ in self.wait_fitter):
            return "large order"
        return "bays blocked" if self.wait_slot else "no work"

    def handle(self, event: str, item) -> None:
        d = self.design
        if event == "arrival":
            u = self.rng.random()
            family = "C" if u < d["share_large"] else "A" if u < (1 + d["share_large"]) / 2 else "B"
            self.wait_machine.append(family)
            self.in_shop += 1
            self.later(self.random_time(24 / self.demand), "arrival")
        elif event == "machined":
            i, family = item
            self.machine[i] = "idle"
            self.wait_bay.append(family)
        elif event == "assembled":
            self.free_fitters += SUBASSY_CREW[item]
            self.wait_slot.append(item)  # keeps its bay until a place in front of the test stand is free
        elif event == "tested":
            self.free_fitters += 1
            self.stand, self.stand_free_since = "idle", next(self.ids)
            self.in_shop -= 1
            self.shipped_h.append(self.now)
        elif event == "machine fails":
            self.machine_failed[item] = True  # the repair starts when the running order is finished
        elif event == "machine repaired":
            self.machine[item] = "idle"
            self.later(self.random_time(d["machining_mtbf_h"]), "machine fails", item)
        elif event == "stand fails":
            self.stand_failed = True
        elif event == "stand repaired":
            self.stand, self.stand_free_since = "idle", next(self.ids)
            self.later(self.random_time(d["testbay_mtbf_h"]), "stand fails")

    def start_work(self) -> bool:
        """Start whatever can start now; True if something changed (then look again)."""
        d, changed = self.design, False
        for i in range(N_MACHINES):
            if self.machine[i] == "idle" and self.machine_failed[i]:
                self.machine[i], self.machine_failed[i], changed = "down", False, True
                self.later(self.random_time(d["machining_mttr_h"]), "machine repaired", i)
            elif self.machine[i] == "idle" and self.wait_machine:
                family = self.wait_machine.popleft()
                changeover = d["changeover_h"] if self.last_family[i] not in (None, family) else 0.0
                self.machine[i], self.last_family[i], changed = "busy", family, True
                self.later(self.work_time(MACHINING_H[family]) + changeover, "machined", (i, family))
        if self.stand == "idle" and self.stand_failed:
            self.stand, self.stand_failed, changed = "down", False, True
            self.later(self.random_time(d["testbay_mttr_h"]), "stand repaired")
        while self.free_bays and self.wait_bay:
            self.free_bays, changed = self.free_bays - 1, True
            self.wait_fitter.append((next(self.ids), "assembly", self.wait_bay.popleft()))
        while self.free_slots and self.wait_slot:
            self.free_slots, self.free_bays, changed = self.free_slots - 1, self.free_bays + 1, True
            self.wait_fitter.append((next(self.ids), "test", self.wait_slot.popleft()))
        return self.assign_fitter() or changed

    def assign_fitter(self) -> bool:
        """Give fitters to the first request in the line, following the chosen rule."""
        def place_in_line(request: tuple[int, str, str]) -> tuple[int, int]:
            number, job, _ = request
            if job == "assembly" or self.test_place == "keeps_place":
                return 1, number
            return {"first": 0, "end_of_line": 1, "last": 2}[self.test_place], max(number, self.stand_free_since)

        for request in sorted(self.wait_fitter, key=place_in_line):
            _, job, family = request
            if job == "test" and self.stand != "idle":
                if self.test_place == "keeps_place":
                    return False  # also with overtake: that rule lets others pass a large order, not a waiting test
                continue
            needed = 1 if job == "test" else SUBASSY_CREW[family]
            if self.free_fitters >= needed:
                self.wait_fitter.remove(request)
                self.free_fitters -= needed
                if job == "test":
                    self.stand, self.free_slots = "busy", self.free_slots + 1
                    self.later(self.work_time(TEST_H[family]), "tested", family)
                else:
                    self.later(self.work_time(SUBASSY_H[family]), "assembled", family)
                return True
            if not self.overtake:
                return False
        return False


def flood_run(job: tuple[int, str, int, dict]) -> dict:
    """Limit of one design in the copy, and what happens with the fitters' time after the warm-up."""
    design_id, rule, seed_idx, design = job
    shop = Shop(design, FLOOD_DEMAND, FLOOD_DAYS, 100_000 * (seed_idx + 1) + design_id, rule).run()
    start_h, crew = WARMUP_D * 24, design["crew_size"]
    total = shop.end_h - start_h
    free = dict.fromkeys(["none free", "large order", "bays blocked", "no work"], 0.0)  # free fitter-hours by reason
    large_waits = stand_waits = 0.0
    for begin, hours, _, n_free, reason, waits in shop.intervals:
        if begin >= start_h:
            free[reason] += n_free * hours
            large_waits += hours * (reason == "large order")
            stand_waits += hours * waits
    return {"design_id": design_id, "rule": rule, "limit": sum(h >= start_h for h in shop.shipped_h) / (total / 24),
            "stand_waits": stand_waits / total, "large_waits": large_waits / total,
            "fitters_busy": 1 - sum(free.values()) / total / crew, "free_bays_blocked": free["bays blocked"] / total / crew,
            "free_large_order": free["large order"] / total / crew, "free_no_work": free["no work"] / total / crew}


def normal_run(job: tuple[int, str, int, dict]) -> dict:
    """Average number of orders in the shop after the warm-up, in a run like the training runs (same demand and length)."""
    design_id, rule, seed_idx, design = job
    shop = Shop(design, design["demand_per_day"], RUN_DAYS, 100_000 * (seed_idx + 1) + design_id, rule).run()
    periods = [(hours, in_shop) for begin, hours, in_shop, *_ in shop.intervals if begin >= WARMUP_D * 24]
    return {"design_id": design_id, "rule": rule,
            "in_shop": sum(hours * n for hours, n in periods) / sum(hours for hours, _ in periods)}


def weekly_run(job: tuple[int, int, dict]) -> pd.DataFrame:
    """Orders in the shop and fitters busy, per week, at the normal demand of the design."""
    fitters, seed, design = job
    shop = Shop(design | {"crew_size": fitters}, design["demand_per_day"], TIME_DAYS, seed).run()
    t = pd.DataFrame(shop.intervals, columns=["start_h", "hours", "in_shop", "free", "reason", "stand_waits"])
    week = (t["start_h"] // 168).astype(int)
    hours = t["hours"].groupby(week).sum()
    return pd.DataFrame({"fitters": fitters, "day": hours.index * 7 + 3.5,
                         "orders_in_shop": (t["in_shop"] * t["hours"]).groupby(week).sum() / hours,
                         "fitters_busy": 1 - (t["free"] * t["hours"]).groupby(week).sum() / hours / fitters})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="exported RL experiment zip; without it crew_limits.csv is not rewritten")
    parser.add_argument("--work", type=Path, default=Path(tempfile.gettempdir()) / "fitter_study")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    table = pd.read_csv(DESIGN_DIR / "design_table.csv").set_index("design_id")
    designs = table.to_dict("index")
    limits = pd.read_csv(OUT_DIR / "shop_limits.csv").groupby("design_id")["limit_per_day"].mean()
    fullest = int((table["demand_per_day"] / limits).idxmax())  # the most overloaded design, not a hand-picked one

    jobs = [(i, rule, s, d) for i, d in designs.items() for s in range(FLOOD_SEEDS)
            for rule in (RULES if d["crew_size"] <= SMALL_CREW else ["copy"])]
    normal_jobs = [(i, rule, k, d) for i, d in designs.items() for k in range(FLOOD_SEEDS)
                   for rule in (["copy", "stand_first", "assembly_first", "early_test"] if d["crew_size"] <= SMALL_CREW
                                else ["copy"])]
    weekly = [(fitters, seed, designs[fullest]) for fitters in (4, 5) for seed in range(TIME_SEEDS)]
    with ProcessPoolExecutor(args.workers) as pool:
        flood = pd.DataFrame(pool.map(flood_run, jobs, chunksize=20))
        normal = pd.DataFrame(pool.map(normal_run, normal_jobs, chunksize=20))
        over_time = pd.concat(pool.map(weekly_run, weekly))
    means = flood.groupby(["design_id", "rule"]).mean().unstack()
    out = means["limit"][list(RULES)].add_prefix("limit_")
    out = out.join(means["stand_waits"][["assembly_first", "early_test"]].add_prefix("stand_waits_"))
    out = out.join(means.xs("copy", axis=1, level="rule").drop(columns="limit"))
    in_shop = normal.groupby(["design_id", "rule"])["in_shop"].mean().unstack().add_prefix("in_shop_")
    out.join(in_shop).round(4).to_csv(OUT_DIR / "fitter_copy.csv")
    over_time = over_time.groupby(["fitters", "day"], as_index=False).mean().round(4)
    over_time.insert(0, "design_id", fullest)
    over_time.to_csv(OUT_DIR / "fitters_over_time.csv", index=False)

    if args.model:
        runs = pd.read_csv(DESIGN_DIR / "run_table.csv").query("design_id == @fullest").assign(demand_per_day=FLOOD_DEMAND)
        crews = pd.concat([runs.assign(crew_size=c) for c in (3, 4, 5, 6)], ignore_index=True)
        crews["run_id"] = crews.index
        orders = simulate("crew", crews, FLOOD_DAYS, args.model, args.work, args.workers)
        orders["fitters"] = orders["run_id"].map(crews["crew_size"])
        shipped = orders[orders["ship_d"] >= WARMUP_D].groupby(["design_id", "fitters", "seed_idx"]).size()
        crew_limits = (shipped / (FLOOD_DAYS - WARMUP_D)).rename("limit_per_day").reset_index()
        if len(crew_limits) != len(crews):
            raise SystemExit("crew runs missing")
        crew_limits.round(4).to_csv(OUT_DIR / "crew_limits.csv", index=False)
    print(f"most overloaded design: {fullest}; tables written to {OUT_DIR}")


if __name__ == "__main__":
    main()
