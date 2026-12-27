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

# The load formula and the constants of the model live in the package, so that training and service use the same code
from jobshop_surrogate.features import (  # noqa: F401  (also imported from here by the other scripts)
    MACHINING_H, N_MACHINES, SUBASSY_CREW, SUBASSY_H, TEST_H, nominal_utilisation)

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
