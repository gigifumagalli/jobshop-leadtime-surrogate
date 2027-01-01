"""Check the exported investment model: same shop as part 1 by default, and every new input does only what it should.

Prints a markdown table; exit code 1 if a check fails.
Usage: uv run --group sim python investment_study/model/check_model.py --part1 path/JobShop.zip --model path/JobShopInvestment.zip
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from investment_model import run_all  # noqa: E402
from investment_runs import TODAY  # noqa: E402
from run_batch import INPUTS, INT_INPUTS  # noqa: E402

QUIET = {**TODAY, "demand_per_day": 0.3, "machining_mtbf_h": 1e9, "testbay_mtbf_h": 1e9}  # orders never wait
BUSY = {**TODAY, "demand_per_day": 3.3}
NO_WAIT = {"crew_size": 12, "demand_per_day": 1.0}  # never a wait for a fitter: a rule must not change anything
SEEDS = range(40)


def steps(r: dict) -> np.ndarray:
    """Hours between the starts of the steps of every shipped order: machining + changeover, assembly, test."""
    return np.diff(np.column_stack([r["machining_start_h"], r["assembly_start_h"], r["test_start_h"], r["ship_h"]]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part1", required=True, help="exported model of part 1")
    parser.add_argument("--model", required=True, help="exported investment model")
    args = parser.parse_args()
    rows = []

    def check(name: str, ok: bool, measured: str) -> None:
        rows.append((name, "PASS" if ok else "FAIL", measured))

    # 1. Same shop: 40 designs of part 1's table and today's shop with 3-6 fitters at two demand levels, 390 days
    table = pd.read_csv(ROOT / "simulation" / "design" / "run_table.csv").sample(40, random_state=1)
    old = [{n: int(r[n]) if n in INT_INPUTS else float(r[n]) for n in INPUTS} | {"seed": int(r["seed"])}
           for r in table.to_dict("records")]
    old += [{**TODAY, "crew_size": c, "demand_per_day": d, "seed": 9_000_000} for c in (3, 4, 5, 6) for d in (3.44, 4.5)]
    a, b = run_all(args.part1, old, 390, part1=True), run_all(args.model, old, 390)
    shared = ["arrival_h", "ship_h", "family", "open_arrival_h", "util_machines", "util_testbay", "util_crew", "n_created"]
    same = [all(np.array_equal(x[k], y[k]) for k in shared) for x, y in zip(a, b)]
    check("Default inputs: same runs as part 1, order by order", all(same),
          f"{sum(same)} of {len(same)} runs identical, {sum(len(x['ship_h']) for x in a):,} orders")

    # 2. Each input alone; all cases in one batch, the same seeds for all
    big = {"n_machines": 3, "n_testbays": 2, "n_bays": 6, "crew_size": 6, "n_testers": 2}
    fail = {"machining_mtbf_h": 100.0, "testbay_mtbf_h": 100.0}
    cases = {"quiet": QUIET, "machining": {**QUIET, "machining_factor": 0.9}, "assembly": {**QUIET, "assembly_factor": 0.9},
             "test": {**QUIET, "test_factor": 0.9}, "machines3": {**QUIET, "n_machines": 3}, "stands2": {**QUIET, "n_testbays": 2},
             "bays6": {**QUIET, "n_bays": 6}, "testers1": {**QUIET, "n_testers": 1}, "testers2": {**QUIET, "n_testers": 2},
             "fail": {**QUIET, **fail, **big}, "flood": {**TODAY, **big, "demand_per_day": 7.5},
             "busy": BUSY, "test_first": {**BUSY, "test_first": 1}, "ignored": {**BUSY, "n_testers": 1, "test_first": 1},
             "tech": {**BUSY, "n_testers": 1}, "busy3": {**BUSY, "crew_size": 3, "n_testers": 1},
             "plenty": {**BUSY, **NO_WAIT}, "plenty_rules": {**BUSY, **NO_WAIT, "test_first": 1, "small_may_pass": 1},
             "both": {**BUSY, "test_first": 1, "small_may_pass": 1}, "pass4": {**BUSY, "small_may_pass": 1},
             "pass3": {**BUSY, "crew_size": 3, "n_testers": 1, "small_may_pass": 1},
             "double": {**BUSY, "demand_per_day": 4.0, "n_testbays": 2, "n_testers": 2, "small_may_pass": 1}}
    flat = run_all(args.model, [{**c, "seed": 500 + k} for c in cases.values() for k in SEEDS], 390)
    out = {name: flat[i * len(SEEDS):(i + 1) * len(SEEDS)] for i, name in enumerate(cases)}

    def mean(case: str, key: str) -> float:
        return float(np.mean([r[key] for r in out[case]]))

    base = [steps(r) for r in out["quiet"]]
    for j, case in enumerate(["machining", "assembly", "test"]):  # the changeover (2 h) must not become shorter
        ratios = []
        for before, r in zip(base, out[case]):
            after = steps(r)
            n = min(len(before), len(after))
            ratios.append(np.median(after[:n] / before[:n], axis=0))
        ratio = np.median(ratios, axis=0)
        others = np.delete(ratio, j)
        check(f"{case}_factor 0.9 shortens only its own step", 0.895 < ratio[j] < 0.93 and np.allclose(others, 1, atol=1e-6),
              "median ratio machining/assembly/test " + "/".join(f"{x:.3f}" for x in ratio))
    for case, key, size_key, size, share in [("machines3", "util_machines", "size_machines", 3, 2 / 3),
                                             ("stands2", "util_testbay", "size_testbays", 2, 1 / 2),
                                             ("bays6", "util_bays", "size_bays", 6, 4 / 6)]:
        ratio = mean(case, key) / mean("quiet", key)
        check(f"{case}: pool has {size} units, use falls to {share:.2f}",
              all(r[size_key] == size for r in out[case]) and abs(ratio - share) < 0.02, f"{ratio:.3f} of the use before")
    for case, n in [("testers1", 1), ("testers2", 2)]:
        total = mean(case, "util_testers") * n + mean(case, "util_crew") * 4
        stand = mean(case, "util_testbay")
        check(f"{case}: technicians do all tests, fitters the rest", all(r["size_testers"] == n for r in out[case])
              and abs(mean(case, "util_testers") * n - stand) < 1e-6 and abs(total - mean("quiet", "util_crew") * 4) < 0.005,
              f"technician hours per stand hour {mean(case, 'util_testers') * n / stand:.3f}")

    # 3. Breakdowns: every unit has its own, as many as the time between failures suggests
    for key, n, mttr in [("machine_breakdowns", 3, TODAY["machining_mttr_h"]), ("testbay_breakdowns", 2, TODAY["testbay_mttr_h"])]:
        counts = np.array([r[key] for r in out["fail"]])
        expected = 390 * 24 / (100 + mttr)
        corr = np.corrcoef(counts.T)[np.triu_indices(n, 1)]
        check(f"{key}: {n} units, each on its own", counts.shape[1] == n and np.all(abs(counts.mean(0) / expected - 1) < 0.07)
              and np.all(abs(corr) < 0.45),
              f"mean per unit {counts.mean(0).round(1).tolist()}, expected up to {expected:.1f}; correlation {corr.round(2).tolist()}")

    # 4. Bookkeeping in every case, also far above today's demand
    balance = all(r["n_created"] == len(r["ship_h"]) + len(r["open_arrival_h"]) for r in flat)
    positive = all((steps(r) > 0).all() and (r["machining_start_h"] >= r["arrival_h"]).all() for r in flat)
    check("All orders accounted for, steps in the right order", balance and positive, f"{len(flat)} runs")
    flood = np.mean([len(r["ship_h"]) for r in out["flood"]]) / 390
    check("Largest shop at 7.5 orders a day runs to the end", flood > 4.5, f"ships {flood:.2f} a day")

    # 5. The two rules
    same = all(np.array_equal(x["ship_h"], y["ship_h"]) for x, y in zip(out["ignored"], out["tech"]))
    check("test_first has no effect with own technicians", same, "identical runs" if same else "runs differ")

    pairs = list(zip(out["plenty"], out["plenty_rules"]))
    same = [len(x["ship_h"]) == len(y["ship_h"]) and np.allclose(x["ship_h"], y["ship_h"], atol=0.01) for x, y in pairs]
    use = np.abs([x["util_crew"] - y["util_crew"] for x, y in pairs]).max()
    check("Enough fitters: our own assignment gives the same runs as AnyLogic's pool", np.mean(same) > 0.9 and use < 0.002,
          f"{sum(same)} of {len(same)} runs the same within 0.01 h; fitter use differs by up to {use:.5f}")

    def days(r: dict, family: int | None = None) -> np.ndarray:
        keep = (r["arrival_h"] > 720) & (True if family is None else r["family"] == family)
        return (r["ship_h"] - r["arrival_h"])[keep] / 24

    def late(case: str) -> np.ndarray:
        return np.array([np.mean(days(r) > 4.5) for r in out[case]])

    gain = late("busy") - late("test_first")
    check("test_first: fewer late orders (4 fitters)", gain.mean() > 3 * gain.std(ddof=1) / np.sqrt(len(gain)),
          f"late {late('busy').mean():.1%} -> {late('test_first').mean():.1%}")

    def overtaken(case: str) -> float:
        """Share of large orders whose assembly starts after a small order that began machining later."""
        hits = total = 0
        for r in out[case]:
            o = np.argsort(r["machining_start_h"])
            start, large = r["assembly_start_h"][o], r["family"][o] == 2
            later_small = np.where(large, np.inf, start)
            first_later = np.minimum.accumulate(later_small[::-1])[::-1]
            hits, total = hits + int((first_later[large] < start[large]).sum()), total + int(large.sum())
        return hits / total

    gain = late("busy3") - late("pass3")
    check("small_may_pass: small orders do pass large ones (3 + 1 workers)", overtaken("pass3") > overtaken("busy3") + 0.05
          and gain.mean() > 3 * gain.std(ddof=1) / np.sqrt(len(gain)),
          f"large orders passed {overtaken('busy3'):.0%} -> {overtaken('pass3'):.0%}; late {late('busy3').mean():.1%} -> {late('pass3').mean():.1%}")
    worst = [max(days(r, 2).max(initial=0) for r in out[c]) for c in ("busy3", "pass3")]
    left = [np.mean([len(r["open_arrival_h"]) for r in out[c]]) for c in ("busy3", "pass3")]
    check("small_may_pass: large orders are still served", left[1] < 1.5 * left[0],
          f"longest large order {worst[0]:.0f} -> {worst[1]:.0f} days, open at the end {left[0]:.1f} -> {left[1]:.1f}")

    # 6. Is a stand or a technician only busy while an order is tested? Repairs count as use of the stand
    def tested(case: str) -> float:
        """Hours of testing per hour of the run, all stands together."""
        return float(np.mean([(r["ship_h"] - r["test_start_h"]).sum() for r in out[case]])) / (390 * 24)

    work, use = tested("double"), 2 * mean("double", "util_testers")
    check("Two stands, two technicians, busy shop: technicians are busy only while testing", abs(use / work - 1) < 0.01,
          f"technicians busy {use:.3f}, testing {work:.3f} (both stands together)")
    idle = {c: mean(c, "util_testbay") - tested(c) - np.mean([np.sum(r["testbay_breakdowns"]) for r in out[c]])
            * TODAY["testbay_mttr_h"] / (390 * 24) for c in ("busy", "test_first", "pass4")}
    check("test_first: the stand hardly waits for a fitter", idle["test_first"] < idle["busy"] + 0.02,
          f"stand held without testing or repair: no rule {idle['busy']:.1%}, test first {idle['test_first']:.1%}; "
          f"small_may_pass without test_first {idle['pass4']:.1%} (not used in the study)")

    share = [np.mean([len(r["ship_h"]) / r["n_created"] for r in out[c]]) for c in ("busy", "test_first", "pass4", "both")]
    check("Shared team: no rule makes the shop get stuck", min(share) > 0.97,
          "shipped, no rule/test first/pass/both " + "/".join(f"{x:.1%}" for x in share))

    print("| Check | Result | Measured |\n| --- | --- | --- |")
    print("\n".join("| " + " | ".join(r) + " |" for r in rows))
    sys.exit(any(r[1] == "FAIL" for r in rows))


if __name__ == "__main__":
    main()
