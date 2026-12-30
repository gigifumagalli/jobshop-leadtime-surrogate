"""Would a spreadsheet be enough? Textbook queueing formulas against the model of this project.

The static model uses the 9 inputs and the process times, but no simulation result. Everything in it could be written in a spreadsheet:
- every station (2 machines, 4 bays, 1 test stand) is a queue: Kingman's formula, for several machines in the form of Sakasegawa.
  Breakdowns make the work longer and less regular (Hopp and Spearman, Factory Physics)
- the fitters are one more queue that every order visits twice, for assembly and for test
- the p90 comes from a gamma distribution with the mean and the variance of the sum

Both are compared with the average of the 4 simulation runs of a shop. Only the 291 training shops are used, and our model is trained
without the shop that it predicts (cross-validation), so the final test stays closed.

Run from the repository root: uv run python scripts/compare_spreadsheet.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

from jobshop_surrogate.features import MACHINING_H, SUBASSY_H, TEST_H, TRI_MEAN_FACTOR, nominal_utilisation
from jobshop_surrogate.train import fit_lead_time, lead_time_features

DATA = Path(__file__).resolve().parents[1] / "data"
TRI_VARIANCE = (0.8**2 + 1 + 1.5**2 - 0.8 - 0.8 * 1.5 - 1.5) / 18  # of triangular(0.8m, m, 1.5m), as a multiple of m²


def work_time(shares: dict, hours: dict) -> tuple[pd.Series, pd.Series]:
    """Mean and variance of the working time over the three order types."""
    mean = sum(shares[f] * TRI_MEAN_FACTOR * hours[f] for f in shares)
    square = sum(shares[f] * hours[f] ** 2 * (TRI_MEAN_FACTOR**2 + TRI_VARIANCE) for f in shares)
    return mean, square - mean**2


def waiting(load, machines, irregularity, hours):
    """Mean and variance of the waiting time in one queue."""
    has_to_wait = load ** (np.sqrt(2 * (machines + 1)) - 1)
    mean = irregularity * has_to_wait / (machines * (1 - load)) * hours
    return mean, mean**2 * (2 / has_to_wait - 1)


def station(orders_per_h, mean, variance, machines, arrivals, up_h=None, repair_h=0.0):
    """Mean and variance of the time at a station, and how irregularly the orders leave it."""
    available = 1.0 if up_h is None else up_h / (up_h + repair_h)
    hours = mean / available
    work = variance / mean**2 + 2 * available * (1 - available) * repair_h / mean
    load = orders_per_h * hours / machines
    wait, wait_variance = waiting(load, machines, (arrivals + work) / 2, hours)
    leaving = 1 + (1 - load**2) * (arrivals - 1) + load**2 / np.sqrt(machines) * (work - 1)
    return wait + hours, wait_variance + work * hours**2, leaving


def static_p90(shops: pd.DataFrame) -> pd.Series:
    """The delivery date (days) of the spreadsheet model."""
    large = shops["share_large"]
    shares = {"A": (1 - large) / 2, "B": (1 - large) / 2, "C": large}
    orders_per_h = shops["demand_per_day"] / 24
    changeover = 1 - sum(share**2 for share in shares.values())  # chance that the next order is of another type

    machining, machining_var = work_time(shares, MACHINING_H)
    machining = machining + changeover * shops["changeover_h"]
    machining_var = machining_var + changeover * (1 - changeover) * shops["changeover_h"] ** 2
    assembly, assembly_var = work_time(shares, SUBASSY_H)
    test, test_var = work_time(shares, TEST_H)

    t1, v1, leaving = station(orders_per_h, machining, machining_var, 2, 1.0, shops["machining_mtbf_h"], shops["machining_mttr_h"])
    t2, v2, leaving = station(orders_per_h, assembly, assembly_var, 4, leaving)
    t3, v3, _ = station(orders_per_h, test, test_var, 1, leaving, shops["testbay_mtbf_h"], shops["testbay_mttr_h"])
    load = nominal_utilisation(shops)["rho_crew"]
    t4, v4 = waiting(load, shops["crew_size"], 1.0, load * shops["crew_size"] / (2 * orders_per_h))

    mean, variance = t1 + t2 + t3 + 2 * t4, v1 + v2 + v3 + 2 * v4
    return pd.Series(stats.gamma.ppf(0.9, mean**2 / variance, scale=variance / mean) / 24, index=shops.index)


def our_p90(runs: pd.DataFrame, shops: pd.DataFrame) -> pd.Series:
    """Our model in cross-validation: 5 folds of shops, repeated with 5 divisions, average of the logarithms."""
    logs = []
    for seed in range(5):
        for train, held_out in GroupKFold(5, shuffle=True, random_state=seed).split(runs, groups=runs["design_id"]):
            new = shops.loc[runs["design_id"].iloc[held_out].unique()]
            logs.append(pd.Series(fit_lead_time(runs.iloc[train]).predict(lead_time_features(new)), index=new.index))
    return np.exp(pd.concat(logs).groupby(level=0).mean())[shops.index]


def main() -> None:
    group = pd.read_csv(DATA / "processed" / "shop_split.csv").set_index("design_id")["group"]
    runs = pd.read_csv(DATA / "processed" / "training_table.csv")
    runs = runs[runs["design_id"].map(group) == "training"].reset_index(drop=True)
    shops = runs.drop_duplicates("design_id").set_index("design_id")
    limit = pd.read_csv(DATA / "load_study" / "shop_limits.csv").groupby("design_id")["limit_per_day"].mean()
    load, fitters = shops["demand_per_day"] / limit[shops.index], shops["crew_size"]

    logs = np.log(runs["p90_days"]).groupby(runs["design_id"])
    simulation, chance = logs.mean()[shops.index], np.sqrt(logs.var().mean() / 4)  # chance left in the average of 4 runs
    dates = {"spreadsheet": static_p90(shops), "our model": our_p90(runs, shops)}

    print(f"chance in the average of 4 runs: {100 * chance:.1f} %\n")
    groups = {"5-8 fitters, up to 85 % full": (fitters >= 5) & (load <= 0.85), "5-8 fitters, above 85 % full": (fitters >= 5) & (load > 0.85),
              "3-4 fitters": fitters <= 4, "all": fitters > 0}
    for name, chosen in groups.items():
        print(f"{name} ({chosen.sum()} shops)")
        for model, days in dates.items():
            error = (np.log(days) - simulation)[chosen]
            own = np.sqrt(max((error**2).mean() - chance**2, 0))
            print(f"  {model:12s} error without chance {100 * own:4.1f} %, on average {100 * np.expm1(error.mean()):+5.1f} %")
    print("\nTwo shops that are both about 80 % full in the spreadsheet (days):")
    table = shops[["demand_per_day", "crew_size"]].assign(
        load_spreadsheet=nominal_utilisation(shops).max(axis=1), real_load=load, simulation=np.exp(simulation), **dates)
    print(table.loc[[6, 15]].round(2).to_string())

    design = pd.read_csv(DATA.parent / "simulation" / "design" / "design_table.csv").set_index("design_id")
    left_out = design.loc[design.index.difference(group.index)]  # the shops above 95 % of their limit
    print(f"\ntoo full: {len(left_out)} shops, {(left_out['demand_per_day'] > limit[left_out.index]).sum()} of them get more orders than they can "
          f"ship; the spreadsheet gives a date to {static_p90(left_out).notna().sum()}, {static_p90(left_out).min():.1f} to {static_p90(left_out).max():.1f} days")


if __name__ == "__main__":
    main()
