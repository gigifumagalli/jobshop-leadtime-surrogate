"""Generate the experiment design for the AnyLogic job-shop model.

Writes two files to simulation/design/:
- design_table.csv: 400 design points (design_id + 9 inputs + nominal utilisations), Latin hypercube,
  restricted to a nominal bottleneck utilisation <= RHO_MAX (too low for small crews: see load_study.py)
- run_table.csv: 1,600 runs = 400 designs x 4 seeds. AnyLogic sweeps run_id and reads that row on startup.
  run_id = seed_idx * 400 + design_id, so batch k (run_id 400k..400k+399) is one full pass over all designs.

Usage: uv run python scripts/generate_design.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

N_DESIGNS = 400
N_SEEDS = 4
N_CANDIDATES = 4000  # oversampled Latin hypercube, filtered down to N_DESIGNS stable points
RHO_MAX = 0.95  # above this the queues may never settle, so lead time would depend on run length
DESIGN_SEED = 42
OUT_DIR = Path(__file__).resolve().parents[1] / "simulation" / "design"

# Input space: name -> (low, high, is_integer)
INPUTS = {
    "demand_per_day": (1.5, 5.0, False),
    "share_large": (0.10, 0.50, False),
    "machining_mtbf_h": (50.0, 400.0, False),
    "machining_mttr_h": (2.0, 12.0, False),
    "testbay_mtbf_h": (50.0, 400.0, False),
    "testbay_mttr_h": (2.0, 16.0, False),
    "changeover_h": (0.5, 4.0, False),
    "crew_size": (3, 8, True),
    "testbay_buffer": (1, 6, True),
}

# Fixed model constants: these MUST match the AnyLogic model (see simulation/README.md)
MACHINING_H = {"A": 6.0, "B": 8.0, "C": 12.0}  # A = small, B = medium, C = large unit
SUBASSY_H = {"A": 8.0, "B": 10.0, "C": 15.0}
SUBASSY_CREW = {"A": 1, "B": 1, "C": 2}
TEST_H = {"A": 3.5, "B": 4.5, "C": 6.5}  # the test also holds 1 crew member
# Process times above were chosen so the nominal bottleneck moves between all three resources
# across the design (about 194 machining / 145 test bay / 61 crew out of 400)
N_MACHINES = 2
TRI_MEAN_FACTOR = (0.8 + 1.0 + 1.5) / 3  # mean of triangular(0.8m, m, 1.5m), as a multiple of m


def sample_candidates(n: int, seed: int) -> pd.DataFrame:
    """Latin hypercube sample of the input space, scaled to each input's range."""
    unit = qmc.LatinHypercube(d=len(INPUTS), seed=seed).random(n)
    cols = {}
    for j, (name, (low, high, is_int)) in enumerate(INPUTS.items()):
        if is_int:
            # Equal-width bins over low..high, so every integer gets the same share of points
            cols[name] = (low + np.floor(unit[:, j] * (high - low + 1))).astype(int)
        else:
            cols[name] = low + unit[:, j] * (high - low)
    return pd.DataFrame(cols)


def nominal_utilisation(df: pd.DataFrame) -> pd.DataFrame:
    """Back-of-envelope utilisation of each resource (rate in x mean work / capacity)."""
    p_large = df["share_large"]
    p = {"A": (1 - p_large) / 2, "B": (1 - p_large) / 2, "C": p_large}
    orders_per_h = df["demand_per_day"] / 24

    def mean_hours(times: dict) -> pd.Series:
        return TRI_MEAN_FACTOR * sum(p[f] * times[f] for f in p)

    # Chance that the next order on a machine is a different family, which triggers a changeover
    p_change = 1 - sum(p[f] ** 2 for f in p)
    avail_mach = df["machining_mtbf_h"] / (df["machining_mtbf_h"] + df["machining_mttr_h"])
    avail_test = df["testbay_mtbf_h"] / (df["testbay_mtbf_h"] + df["testbay_mttr_h"])

    subassy_crew_h = TRI_MEAN_FACTOR * sum(p[f] * SUBASSY_H[f] * SUBASSY_CREW[f] for f in p)
    return pd.DataFrame({
        "rho_machining": orders_per_h * (mean_hours(MACHINING_H) + p_change * df["changeover_h"])
        / (N_MACHINES * avail_mach),
        "rho_testbay": orders_per_h * mean_hours(TEST_H) / avail_test,
        "rho_crew": orders_per_h * (subassy_crew_h + mean_hours(TEST_H)) / df["crew_size"],
    })


def main() -> None:
    cand = sample_candidates(N_CANDIDATES, DESIGN_SEED)
    rho = nominal_utilisation(cand)
    cand = pd.concat([cand, rho], axis=1)
    cand["rho_max"] = rho.max(axis=1)

    stable = cand[cand["rho_max"] <= RHO_MAX].reset_index(drop=True)
    if len(stable) < N_DESIGNS:
        raise SystemExit(f"Only {len(stable)} stable candidates; raise N_CANDIDATES or narrow the ranges")
    design = stable.head(N_DESIGNS).copy()
    design.insert(0, "design_id", range(N_DESIGNS))

    # One row per simulation run: the design inputs plus its seed (no derived columns for AnyLogic)
    runs = pd.concat(
        [design[["design_id", *INPUTS]].assign(seed_idx=k) for k in range(N_SEEDS)], ignore_index=True
    )
    runs["seed"] = 100_000 * (runs["seed_idx"] + 1) + runs["design_id"]
    runs.insert(0, "run_id", runs["seed_idx"] * N_DESIGNS + runs["design_id"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    design.round(4).to_csv(OUT_DIR / "design_table.csv", index=False)
    runs.round(4).to_csv(OUT_DIR / "run_table.csv", index=False)

    print(f"Candidates: {len(cand)} | stable (rho_max <= {RHO_MAX}): {len(stable)} | kept: {N_DESIGNS}")
    print(f"Runs: {len(runs)} (run_id 0..{len(runs) - 1})")
    print("Bottleneck counts:", design[["rho_machining", "rho_testbay", "rho_crew"]].idxmax(axis=1)
          .value_counts().to_dict())


if __name__ == "__main__":
    main()
