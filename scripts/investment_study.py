"""Part 2: which changes does this shop need when demand grows, and in which order?

Every shop is described by what differs from the starting shop: 3 fitters, 1 test technician, 2 machines, 1 test stand.
Limit = most orders a day with 90 % of them shipped within 4.5 days. Gain = difference of two limits x 365.

Part A  every change alone, from 3 fitters + 1 technician and from 4 + 1.
Part B  a ladder, built by a rule that was written before the runs:
  1. Improve: take the change with the largest gain if it brings at least 25 orders a year. If none does, try pairs.
  2. Otherwise hire or buy, whichever is further above its own hurdle: 71 orders a year for every new position
     (its cost of 307,000 EUR at 4,300 EUR per order) and 25 for a machine or a test stand. If none passes, try pairs.
  3. After each step begin again at 1. Stop when the limit is 30 % above today's demand or when nothing passes.
  A change is not allowed if clearly fewer large orders are in time at the same demand (more than twice the noise).
  A choice is marked as close if the best change is within 15 orders of its hurdle or of the second best.
  The main ladder does not use "test time -10 %", because its source is weak; a second ladder does.
Part C  the steps of both ladders with new random numbers, and the last shop of each ladder without each of its steps.

Random numbers: 400 seeds for parts A and B, 400 other seeds for part C, so that the final numbers are not the lucky
ones of the choice. 20 seeds on all demand levels find the limit roughly, the 400 seeds run on the four levels around it.
All runs are kept in data/investment/study_runs.csv.gz; a run that is already there is not repeated.

Usage: PYTHONPATH=src:scripts python scripts/investment_study.py --model path/JobShopInvestment.zip [--part A|B|C]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from investment_model import run_all
from investment_runs import OUT_DIR, TODAY

DEMAND_TODAY, PROMISE_D, WARMUP_D, RUN_DAYS = 3.44, 4.5, 30, 390
LEVELS = np.round(np.arange(0.85, 1.951, 0.05), 2)
FIRST_LEVELS = 13  # 0.85 to 1.45; higher ones only for shops that still keep the promise there
ROUGH, SEEDS = 20, 400
SEED_SETS = {"choose": 9_100_000, "final": 9_200_000}
RUNS_FILE, LADDER_FILE = OUT_DIR / "study_runs.csv.gz", OUT_DIR / "study_ladders.json"

START = {"crew_size": 3, "n_testers": 1, "n_machines": 2, "n_testbays": 1}
IMPROVE = {"small orders may pass": {"small_may_pass": 1}, "faster changeovers": {"changeover_h": 1.2},
           "faster test-stand repairs": {"testbay_mttr_h": 6.75}, "assembly time -10 %": {"assembly_factor": 0.9}}
TEST_TIME = {"test time -10 %": {"test_factor": 0.9}}
EXPAND = {"one more fitter": {"crew_size": 1}, "one more technician": {"n_testers": 1}, "second test stand": {"n_testbays": 1},
          "second test stand + technician": {"n_testbays": 1, "n_testers": 1}, "third machine": {"n_machines": 1}}  # added to the shop
MOST = {"crew_size": 6, "n_testers": 2, "n_machines": 3, "n_testbays": 2}
HURDLE_STEP, HURDLE_POSITION, CLOSE, TARGET = 25, 71, 15, 1.30


def apply(shop: dict, name: str) -> dict | None:
    """The shop with one change, or None if the change is already there or makes no sense."""
    if name in EXPAND:
        new = {**shop, **{k: shop[k] + n for k, n in EXPAND[name].items()}}
        possible = all(new[k] <= m for k, m in MOST.items()) and new["n_testers"] <= new["n_testbays"]  # one test per stand
        return new if possible else None
    change = {**IMPROVE, **TEST_TIME}[name]
    return None if change.items() <= shop.items() else {**shop, **change}


def hurdle(names: tuple) -> int:
    """Orders a year that the changes must bring."""
    if not any(n in EXPAND for n in names):
        return HURDLE_STEP
    added = [EXPAND.get(n, {}) for n in names]
    positions = sum(a.get("crew_size", 0) + a.get("n_testers", 0) for a in added)
    return HURDLE_POSITION * positions + HURDLE_STEP * sum(("n_machines" in a) + ("n_testbays" in a) for a in added)


def measure(r: dict) -> dict:
    """What one run adds to the results. An order still open at the end counts as late."""
    arrival, days = r["arrival_h"] / 24, (r["ship_h"] - r["arrival_h"]) / 24
    window = (arrival >= WARMUP_D) & (arrival <= RUN_DAYS - PROMISE_D)
    still_open = r["open_arrival_h"] / 24
    missing = ((still_open >= WARMUP_D) & (still_open <= RUN_DAYS - PROMISE_D)).sum()
    large = window & (r["family"] == 2) & (arrival <= 370)  # the type of an open order is not known: leave 20 days to ship
    return {"orders": int(window.sum() + missing), "in_time": int((window & (days <= PROMISE_D)).sum()),
            "large": int(large.sum()), "large_in_time": int((large & (days <= PROMISE_D)).sum()),
            "open_before_370": int(((still_open >= WARMUP_D) & (still_open <= 370)).sum()),
            "use_machines": round(r["util_machines"], 4), "use_fitters": round(r["util_crew"], 4),
            "use_technicians": round(r["util_testers"], 4),
            "testing": round(float((r["ship_h"] - r["test_start_h"]).sum()) / (RUN_DAYS * 24 * r["size_testbays"]), 4)}


def crossing(share: np.ndarray, levels: np.ndarray) -> float:
    """Demand a day where the share in time falls below 90 %, straight line between two levels."""
    below = np.flatnonzero(share < 0.9)
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    return DEMAND_TODAY * (levels[i - 1] + (share[i - 1] - 0.9) / (share[i - 1] - share[i]) * (levels[i] - levels[i - 1]))


class Study:
    def __init__(self, model: str, workers: int):
        self.model, self.workers = model, workers
        self.runs = pd.read_csv(RUNS_FILE) if RUNS_FILE.exists() else pd.DataFrame(columns=["shop", "seed_set", "level", "seed_idx"])
        self.cache = {}
        self._no_copies(self.runs)

    @staticmethod
    def _no_copies(runs: pd.DataFrame) -> None:
        measured = [c for c in runs if c not in ("shop", "seed_set", "level", "seed_idx", "model_version")]
        if len(runs) and runs.duplicated(measured).any():
            raise SystemExit("two runs with exactly the same results: one of them is a copy (BUG_LOG B20)")

    @staticmethod
    def key(shop: dict) -> str:
        return json.dumps(dict(sorted(shop.items())))

    def _run(self, wanted: list) -> None:
        """Run what is missing. wanted: (shop, seed set, level, number of seeds)."""
        have = set(zip(self.runs["shop"], self.runs["seed_set"], self.runs["level"], self.runs["seed_idx"]))
        jobs = [(self.key(s), which, float(level), k, s) for s, which, level, n in wanted for k in range(n)]
        jobs = list({j[:4]: j for j in jobs if j[:4] not in have}.values())
        if not jobs:
            return
        inputs = [{**TODAY, **s, "demand_per_day": round(DEMAND_TODAY * level, 4), "seed": SEED_SETS[which] + k}
                  for _, which, level, k, s in jobs]
        results = run_all(self.model, inputs, RUN_DAYS, self.workers, measure=lambda r: {"model_version": r["model_version"], **measure(r)})
        new = pd.DataFrame([dict(zip(["shop", "seed_set", "level", "seed_idx"], j[:4])) | r for j, r in zip(jobs, results)])
        self.runs = pd.concat([self.runs, new], ignore_index=True) if len(self.runs) else new
        self._no_copies(self.runs)
        RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        part = RUNS_FILE.with_name("part_" + RUNS_FILE.name)
        self.runs.to_csv(part, index=False)
        part.replace(RUNS_FILE)  # never a half-written file
        print(f"  {len(jobs):,} runs", flush=True)

    def _share(self, shop: dict, which: str, seeds: int) -> pd.Series:
        d = self.runs[(self.runs["shop"] == self.key(shop)) & (self.runs["seed_set"] == which) & (self.runs["seed_idx"] < seeds)]
        total = d.groupby("level")[["in_time", "orders"]].sum()
        return total["in_time"] / total["orders"]

    def _around(self, shop: dict, which: str, seeds: int) -> np.ndarray:
        """The two levels below and the two above the crossing."""
        share = self._share(shop, which, seeds)
        below = np.flatnonzero(share.to_numpy() < 0.9)
        if len(below) == 0 or below[0] == 0:
            raise SystemExit(f"limit outside the demand levels: {shop}")
        i = int(np.searchsorted(LEVELS, share.index[below[0]] - 1e-9))
        return LEVELS[max(i - 2, 0):i + 2]

    def prepare(self, shops: list, which: str = "choose") -> None:
        """All runs that the limits of these shops need, in few large batches."""
        self._run([(s, which, level, ROUGH) for s in shops for level in LEVELS[:FIRST_LEVELS]])
        high = [s for s in shops if (self._share(s, which, ROUGH) >= 0.9).all()]
        self._run([(s, which, level, ROUGH) for s in high for level in LEVELS[FIRST_LEVELS:]])
        self._run([(s, which, level, SEEDS) for s in shops for level in self._around(s, which, ROUGH)])
        for _ in range(3):  # 20 seeds can be one level off: then the crossing is not between the levels with 400 seeds
            more = []
            for s in shops:
                share = self._full(s, which)
                if np.isnan(crossing(share.to_numpy(), share.index.to_numpy())):
                    i = np.searchsorted(LEVELS, share.index.to_numpy() - 1e-9)
                    more += [(s, which, LEVELS[i[0] - 1] if share.iloc[0] < 0.9 else LEVELS[i[-1] + 1], SEEDS)]
            if not more:
                return
            self._run(more)
        raise SystemExit("no limit found")

    def _full(self, shop: dict, which: str) -> pd.Series:
        """Share in time at the levels that have all 400 seeds."""
        d = self.runs[(self.runs["shop"] == self.key(shop)) & (self.runs["seed_set"] == which)].groupby("level")
        full = d["seed_idx"].nunique() == SEEDS
        total = d[["in_time", "orders"]].sum()[full]
        return total["in_time"] / total["orders"]

    def limits(self, shop: dict, which: str = "choose") -> dict:
        """Limit for all and for large orders, each with 1,000 resamples of the seeds, and the use of the resources there."""
        key = (self.key(shop), which)
        if key not in self.cache:
            self.prepare([shop], which)
            d = self.runs[(self.runs["shop"] == key[0]) & (self.runs["seed_set"] == which)]
            full = d.groupby("level")["seed_idx"].nunique() == SEEDS
            d = d[d["level"].isin(full[full].index)]
            tables = {c: d.pivot(index="seed_idx", columns="level", values=c) for c in ("in_time", "orders", "large", "large_in_time")}
            levels = tables["orders"].columns.to_numpy()
            pick = np.random.default_rng(0).integers(0, SEEDS, (1000, SEEDS))

            def both(ok: str, n: str) -> tuple:
                a, b = tables[ok].to_numpy(), tables[n].to_numpy()
                return crossing(a.sum(0) / b.sum(0), levels), np.array([crossing(a[p].sum(0) / b[p].sum(0), levels) for p in pick])

            limit, draws = both("in_time", "orders")
            large_share = pd.Series(tables["large_in_time"].sum().to_numpy() / tables["large"].sum().to_numpy(), index=levels)
            use = d.groupby("level")[["use_machines", "use_fitters", "use_technicians", "testing"]].mean()
            at = limit / DEMAND_TODAY
            self.cache[key] = {"limit": limit, "draws": draws, "levels": levels, "large_share": large_share,
                               "large_at_limit": float(np.interp(at, levels, large_share)),
                               **{c: float(np.interp(at, levels, use[c])) for c in use}}
        return self.cache[key]

    def gain(self, shop: dict, before: dict, which: str = "choose") -> dict:
        a, b = self.limits(before, which), self.limits(shop, which)
        draws = (b["draws"] - a["draws"]) * 365
        # Large orders: compared at the demand levels that both shops have in full
        same = np.intersect1d(a["levels"], b["levels"])
        change = self.large_change(shop, before, which, same) if len(same) else (np.nan, np.nan)
        return {"gain": (b["limit"] - a["limit"]) * 365, "low": np.nanpercentile(draws, 2.5), "high": np.nanpercentile(draws, 97.5),
                "limit": b["limit"], "large_at_limit": b["large_at_limit"], "large_change": change[0], "large_change_se": change[1]}

    def large_change(self, shop: dict, before: dict, which: str, levels: np.ndarray) -> tuple:
        """Change of the share of large orders in time at equal demand, and its standard error."""
        out = []
        for s in (shop, before):
            d = self.runs[(self.runs["shop"] == self.key(s)) & (self.runs["seed_set"] == which) & self.runs["level"].isin(levels)]
            d = d.groupby("seed_idx")[["large_in_time", "large"]].sum().to_numpy(float)
            share = d[:, 0].sum() / d[:, 1].sum()
            out.append((share, np.std(d[:, 0] - share * d[:, 1], ddof=1) * np.sqrt(len(d)) / d[:, 1].sum()))
        return out[0][0] - out[1][0], float(np.hypot(out[0][1], out[1][1]))


def candidates(shop: dict, names: list, size: int) -> dict:
    """All shops that one change (size 1) or two changes (size 2) lead to."""
    found = {}
    for combo in itertools.combinations(names, size):
        new = shop
        for n in combo:
            new = apply(new, n) if new else None
        if new and new not in found.values():
            found[combo] = new
    return found


def build_ladder(study, improve: list) -> list:
    """The rule of the docstring. Returns the steps with everything that was tried."""
    shop, steps = dict(START), []
    while study.limits(shop)["limit"] < TARGET * DEMAND_TODAY:
        chosen = None
        tried = []
        for names, size in [(improve, 1), (improve, 2), (list(EXPAND), 1), (improve + list(EXPAND), 2)]:
            options = candidates(shop, names, size)
            study.prepare(list(options.values()))
            rows = []
            for combo, new in options.items():
                g = study.gain(new, shop)
                loses = g["large_change"] < -2 * g["large_change_se"]
                rows.append({"changes": combo, "shop": new, "hurdle": hurdle(combo), "above": g["gain"] - hurdle(combo),
                             "large_orders_lose": bool(loses), **g})
            rows.sort(key=lambda r: -r["above"])
            tried += rows
            passing = [r for r in rows if r["above"] >= 0 and not r["large_orders_lose"]]
            if passing:
                chosen = passing[0]
                others = [r["above"] for r in rows if r is not chosen and not r["large_orders_lose"]]
                chosen["close"] = bool(chosen["above"] < CLOSE or (others and chosen["above"] - others[0] < CLOSE))
                break
        if chosen is None:
            break
        steps.append({"chosen": chosen, "tried": tried})
        shop = chosen["shop"]
        print(f"step {len(steps)}: {' + '.join(chosen['changes'])}: +{chosen['gain']:.0f} ({chosen['low']:.0f} to {chosen['high']:.0f}), "
              f"limit {chosen['limit']:.2f}{', close' if chosen['close'] else ''}", flush=True)
        for r in tried:
            print(f"     {' + '.join(r['changes']):60s} {r['gain']:+5.0f} ({r['low']:+.0f} to {r['high']:+.0f}) hurdle {r['hurdle']}"
                  f"{'  LARGE ORDERS LOSE' if r['large_orders_lose'] else ''}", flush=True)
    return steps


def part_a(study: Study) -> None:
    """Every change alone, from two starting shops, and four people who can all do both jobs."""
    single = [*IMPROVE, *TEST_TIME, *EXPAND]
    extra = {"assembly time -5 %": {"assembly_factor": 0.95}, "machining time -10 %": {"machining_factor": 0.9}}
    shops = {}
    for crew in (3, 4):
        base = {**START, "crew_size": crew}
        shops[crew, "start"] = base
        shops |= {(crew, n): s for n in single if (s := apply(base, n))}
        shops |= {(crew, n): {**base, **c} for n, c in extra.items()}
        shops[crew, "stand + technician + machine"] = apply(apply(base, "second test stand + technician"), "third machine")
        shops[crew, "changeovers + repairs"] = {**base, **IMPROVE["faster changeovers"], **IMPROVE["faster test-stand repairs"]}
        shops[crew, "everybody can do both jobs, test stand first"] = {**base, "crew_size": crew + 1, "n_testers": 0, "test_first": 1}
    for crew in (3, 4):
        study.prepare([s for (c, _), s in shops.items() if c == crew])
    print("| from | change | orders a year (95 % range) | limit | large orders in time there |\n| --- | --- | --- | --- | --- |")
    for (crew, name), shop in shops.items():
        g = study.gain(shop, shops[crew, "start"])
        print(f"| {crew} + 1 | {name} | {g['gain']:+.0f} ({g['low']:+.0f} to {g['high']:+.0f}) | {g['limit']:.2f} | {g['large_at_limit']:.0%} |", flush=True)


def part_b(study: Study) -> None:
    ladders = {}
    for name, improve in [("main", list(IMPROVE)), ("with shorter test time", [*IMPROVE, *TEST_TIME])]:
        print(f"== ladder: {name}", flush=True)
        ladders[name] = build_ladder(study, improve)
        LADDER_FILE.write_text(json.dumps(ladders, indent=1, default=float))


def part_c(study: Study) -> None:
    """New random numbers for every step, and the last shop without each step."""
    for name, steps in json.loads(LADDER_FILE.read_text()).items():
        shops = [dict(START)] + [s["chosen"]["shop"] for s in steps]
        changes = [tuple(s["chosen"]["changes"]) for s in steps]
        without = []
        for i in range(len(changes)):
            shop = dict(START)
            for combo in changes[:i] + changes[i + 1:]:
                for n in combo:
                    shop = apply(shop, n) if shop else None
            without.append(shop)
        study.prepare(shops + [s for s in without if s], "final")
        print(f"== ladder: {name}\n| step | orders a year (95 % range) | hurdle | limit | large in time | use of machines / fitters / technicians / stand "
              "| the last shop without it loses |\n| --- | --- | --- | --- | --- | --- | --- |")
        for i, shop in enumerate(shops):
            r = study.limits(shop, "final")
            use = " / ".join(f"{r[c]:.0%}" for c in ("use_machines", "use_fitters", "use_technicians", "testing"))
            tail = f"{r['limit']:.2f} (+{r['limit'] / DEMAND_TODAY - 1:.0%}) | {r['large_at_limit']:.0%} | {use}"
            if i == 0:
                print(f"| start | | | {tail} | |")
                continue
            g, last = study.gain(shop, shops[i - 1], "final"), ""
            if without[i - 1]:
                w = study.gain(shops[-1], without[i - 1], "final")
                last = f"{w['gain']:.0f} ({w['low']:.0f} to {w['high']:.0f})"
            need, close = hurdle(changes[i - 1]), " (close choice)" if steps[i - 1]["chosen"]["close"] else ""
            print(f"| {' + '.join(changes[i - 1])}{close} | {g['gain']:+.0f} ({g['low']:+.0f} to {g['high']:+.0f}) | {need} | {tail} | {last} |", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported investment model")
    parser.add_argument("--part", choices=["A", "B", "C"], action="append", help="default: all three")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    study = Study(str(Path(args.model).expanduser()), args.workers)
    for part in args.part or ["A", "B", "C"]:
        {"A": part_a, "B": part_b, "C": part_c}[part](study)


if __name__ == "__main__":
    main()
