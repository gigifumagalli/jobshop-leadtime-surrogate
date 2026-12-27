"""Model inputs calculated from the 9 shop inputs: the load of each resource and its queue term.

Training notebook, prediction service and experiment design all use this file, so the same shop always gets the same
numbers. Everything here is a formula on the inputs: no simulation result is needed.
"""

import numpy as np
import pandas as pd

INPUTS = ["demand_per_day", "share_large", "machining_mtbf_h", "machining_mttr_h", "testbay_mtbf_h", "testbay_mttr_h",
          "changeover_h", "crew_size", "testbay_buffer"]
LOADS = ["load_machining", "load_testbay", "load_crew"]
QUEUES = ["queue_machining", "queue_testbay", "queue_crew"]
LEAD_TIME_INPUTS = [*INPUTS, "load_corrected", *LOADS, *QUEUES]  # inputs of the lead-time model

# Fixed model constants: these MUST match the AnyLogic model (see simulation/README.md)
MACHINING_H = {"A": 6.0, "B": 8.0, "C": 12.0}  # A = small, B = medium, C = large unit
SUBASSY_H = {"A": 8.0, "B": 10.0, "C": 15.0}
SUBASSY_CREW = {"A": 1, "B": 1, "C": 2}
TEST_H = {"A": 3.5, "B": 4.5, "C": 6.5}  # the test also holds 1 crew member
# Process times above were chosen so the nominal bottleneck moves between all three resources
# across the design (about 194 machining / 145 test bay / 61 crew out of 400)
N_MACHINES = 2
TRI_MEAN_FACTOR = (0.8 + 1.0 + 1.5) / 3  # mean of triangular(0.8m, m, 1.5m), as a multiple of m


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


def add_loads(df: pd.DataFrame) -> pd.DataFrame:
    """Add the load of the three resources (0-1) and the highest of them, `load_corrected`.

    The crew's load is corrected with `crew_size - share_large`: not every free hour of a fitter can be used
    (notebooks/01_eda.ipynb, section 4.5).
    """
    rho = nominal_utilisation(df)
    crew = rho["rho_crew"] * df["crew_size"] / (df["crew_size"] - df["share_large"])
    out = df.assign(load_machining=rho["rho_machining"], load_testbay=rho["rho_testbay"], load_crew=crew)
    return out.assign(load_corrected=out[LOADS].max(axis=1))


def add_queues(df: pd.DataFrame) -> pd.DataFrame:
    """Add one queue term per resource: log(1 / (1 - load)). Needs the columns of `add_loads`.

    In a simple queue (M/M/1) the lead time grows with 1 / (1 - load); the model predicts a logarithm, so the term is the
    logarithm of that. It does not exist for a load of 100% or more: such a shop has no normal lead time.
    """
    if (df[LOADS] >= 1).any(axis=None):
        raise ValueError("load of 100% or more: the queue grows without end, no lead time can be predicted")
    return df.assign(**{queue: -np.log1p(-df[load]) for queue, load in zip(QUEUES, LOADS)})


LIMIT_INPUTS = ["crew_size", "share_large", "limit_machining", "limit_testbay", "limit_crew", "limit_lowest"]


def add_limits(df: pd.DataFrame) -> pd.DataFrame:
    """Add the logarithm of the calculated limit (orders per day) of the three resources and the lowest of them.

    The limit is the demand at which a load reaches 100%. It does not depend on the demand of the shop, so the column
    `demand_per_day` is not needed. These columns are the inputs of the model that recognises shops that are too full.
    """
    load_of_one_order = add_loads(df.assign(demand_per_day=1.0))[LOADS]
    limits = {load.replace("load", "limit"): -np.log(load_of_one_order[load]) for load in LOADS}
    out = df.assign(**limits)
    return out.assign(limit_lowest=out[list(limits)].min(axis=1))


def limit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Exactly the inputs of the limit model, in the right order. Training and service both use this function."""
    return add_limits(df)[LIMIT_INPUTS]
