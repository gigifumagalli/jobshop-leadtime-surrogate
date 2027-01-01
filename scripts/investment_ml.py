"""Part 2, last chapter: models that predict the limit of a shop, and the search for cheaper shops.

Used by investment_study/investment.ipynb. Run as a script it simulates the shops that the search proposes:
for each demand growth and each equipment class (no purchase, machine, stand, both) the cheapest shop whose predicted limit
is above the demand by 0, 1 and 2 typical errors of the model. The same is done with the spreadsheet, as a fair rival.
Second round (only the chosen model): a good shop may lie just below the line, because the model underrates it. So all shops that
are cheaper than the cheapest confirmed one and whose predicted limit is at most 2 typical errors too low are simulated too.
Final check: among so many candidates, the cheapest one that passes is often only lucky. So for each growth and class the cheapest
passing shop is simulated again with 400 new seeds. If it fails now, the next cheapest is tried, and so on.

Cost of a shop: investment_money.yearly_cost plus a placeholder for the assembly project. Machines and stands have no price:
shops are only compared with shops that have the same equipment. "Test time -10 %" is left out, as in the main ladder.

Writes data/investment/search_checks.csv (one row per proposal), search_second_round.csv (one row per shop, growth and class), search_final.csv
(one row per final check) and their runs, search_check_runs.csv.gz and search_final_runs.csv.gz. Both use new seeds, so that the
checks are independent of the runs the model has learned from.

Usage: PYTHONPATH=src:scripts python scripts/investment_ml.py --model path/JobShopInvestment.zip --best "Gaussian process"
"""
import argparse
from pathlib import Path

import investment_money as money
import numpy as np
import pandas as pd
from investment_model import OUT_DIR
from investment_search import INPUTS, SEARCH_SHOPS, Sample, all_shops, resource_limits
from scipy.optimize import least_squares
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

CHECKS, CHECK_RUNS = OUT_DIR / "search_checks.csv", OUT_DIR / "search_check_runs.csv.gz"
SECOND = OUT_DIR / "search_second_round.csv"
FINAL, FINAL_RUNS = OUT_DIR / "search_final.csv", OUT_DIR / "search_final_runs.csv.gz"
GROWTH = [0.10, 0.20, 0.30, 0.40, 0.60]
CHECK_SEEDS, FIRST_CHECK_SEED = 200, 30_000_000
FINAL_SEEDS, FIRST_FINAL_SEED = 400, 40_000_000
RESOURCES = ["machines_full", "fitters_full", "stands_full"]


def features(shops: pd.DataFrame) -> pd.DataFrame:
    """The levers, the demand at which each resource would be full (calculated by hand) and the lowest of the three."""
    full = resource_limits(shops)
    return pd.concat([shops[INPUTS], full, full.min(axis=1).rename("lowest")], axis=1)


class Spreadsheet(RegressorMixin, BaseEstimator):
    """The hand calculation, adjusted to the simulated shops.

    tuned=False: one factor times the lowest of the three numbers.
    tuned=True: one factor for each resource, a bonus for the passing rule, and a soft minimum: resources that are almost equally
    full disturb each other. Five numbers, as a careful planner could fit them in a spreadsheet.
    """

    def __init__(self, tuned: bool = False):
        self.tuned = tuned

    def _tuned(self, p, X):
        factor = np.column_stack([np.full(len(X), p[0]), p[1] + p[3] * X["small_may_pass"], np.full(len(X), p[2])])
        full = X[RESOURCES].to_numpy() * factor
        return (full ** -p[4]).sum(axis=1) ** (-1 / p[4])

    def fit(self, X, y):
        if self.tuned:
            start, low, high = [0.9, 0.9, 0.9, 0.05, 10], [0.5, 0.5, 0.5, -0.3, 2], [1.5, 1.5, 1.5, 0.5, 100]
            self.numbers_ = least_squares(lambda p: self._tuned(p, X) - y, start, bounds=(low, high)).x
        else:
            self.numbers_ = [float(X["lowest"] @ y / (X["lowest"] @ X["lowest"]))]
        return self

    def predict(self, X):
        return self._tuned(self.numbers_, X) if self.tuned else self.numbers_[0] * X["lowest"].to_numpy()


class ShareOfLowest(RegressorMixin, BaseEstimator):
    """Predicts which share of the lowest hand-calculated limit the shop reaches, and multiplies it again."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y / X["lowest"])
        return self

    def predict(self, X):
        return self.model.predict(X) * X["lowest"].to_numpy()


def ridge(degree: int):
    steps = [StandardScaler(), PolynomialFeatures(degree, include_bias=False), StandardScaler(), RidgeCV(np.logspace(-4, 3, 22))]
    return make_pipeline(*steps)


class OnlyLevers(RegressorMixin, BaseEstimator):
    """Ridge that sees the levers only, not the hand calculation."""

    def fit(self, X, y):
        self.model_ = ridge(1).fit(X[INPUTS], y)
        return self

    def predict(self, X):
        return self.model_.predict(X[INPUTS])


def models() -> dict:
    kernel = ConstantKernel() * RBF(np.ones(13), (1e-1, 1e4)) + WhiteKernel()
    return {
        "spreadsheet, one factor": Spreadsheet(),
        "spreadsheet, five numbers": Spreadsheet(tuned=True),
        "Ridge, settings only": OnlyLevers(),
        "Ridge, squares and products": ShareOfLowest(ridge(2)),
        "gradient boosting": ShareOfLowest(GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.7, random_state=0)),
        "Gaussian process": ShareOfLowest(make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel, normalize_y=True, random_state=0))),
    }


def rmse(predicted, true) -> float:
    """Typical error in orders a year."""
    return 365 * float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(true)) ** 2)))


def cross_validated(model, shops: pd.DataFrame, seed: int = 0) -> np.ndarray:
    return cross_val_predict(model, features(shops), shops["limit"].to_numpy(), cv=KFold(5, shuffle=True, random_state=seed))


def equipment(shops: pd.DataFrame) -> pd.Series:
    names = {(2, 1): "no purchase", (3, 1): "machine", (2, 2): "stand", (3, 2): "machine + stand"}
    return pd.Series([names[pair] for pair in zip(shops["n_machines"], shops["n_testbays"])], index=shops.index)


def yearly_cost(shops: pd.DataFrame) -> np.ndarray:
    """Known costs a year and the placeholder for the assembly project (half of it for -5 %)."""
    known = np.array([money.yearly_cost(s) for s in shops.to_dict("records")])
    return known + money.SPREAD * money.ASSEMBLY_PROJECT * (1 - shops["assembly_factor"].to_numpy()) / 0.1


def searched_shops() -> pd.DataFrame:
    """All shops without "test time -10 %", with their equipment class and yearly cost."""
    shops = all_shops()
    shops = shops[shops["test_factor"] == 1.0]
    return shops.assign(equipment=equipment(shops), cost=yearly_cost(shops)).rename_axis("grid_id").reset_index()


def proposals(shops: pd.DataFrame, predicted: np.ndarray, error: float) -> pd.DataFrame:
    """For each growth, class and margin the cheapest shop whose predicted limit is high enough. error: orders a day."""
    found = []
    table = shops.assign(predicted=predicted).sort_values(["cost", "predicted"], ascending=[True, False])
    for growth in GROWTH:
        for kind, group in table.groupby("equipment", sort=False):
            for margin in (0, 1, 2):
                enough = group[group["predicted"] >= money.DEMAND_TODAY * (1 + growth) + margin * error]
                if len(enough):
                    found.append({"growth": growth, "margin": margin, **enough.iloc[0].to_dict()})
    return pd.DataFrame(found)


def near_misses(shops: pd.DataFrame, predicted: np.ndarray, error: float, checks: pd.DataFrame) -> pd.DataFrame:
    """Shops below the line that are cheaper than the cheapest confirmed shop of the same growth and class."""
    table, found = shops.assign(predicted=predicted), []
    for growth in GROWTH:
        needed = money.DEMAND_TODAY * (1 + growth)
        for kind, group in table.groupby("equipment", sort=False):
            confirmed = checks[(checks["growth"] == growth) & (checks["equipment"] == kind) & (checks["limit"] >= needed)]
            cheapest = confirmed["cost"].min() if len(confirmed) else np.inf
            near = group[(group["cost"] < cheapest - 1) & group["predicted"].between(needed - 2 * error, needed, inclusive="left")]
            found.append(near.assign(growth=growth))
    return pd.concat(found, ignore_index=True)


def simulate(sample: Sample, table: pd.DataFrame, seeds: int) -> pd.DataFrame:
    """The table with the simulated limit, its standard error and the large orders in time at the limit."""
    shops = table.drop_duplicates("grid_id")
    sample.find(shops.to_dict("records"), seeds, (shops["predicted"] / money.DEMAND_TODAY).tolist())
    found = {g: sample.limit(g, seeds) for g in shops["grid_id"]}
    large = {g: sample.large_in_time(g, seeds, found[g][0]) for g in shops["grid_id"]}
    return table.assign(limit=[found[g][0] for g in table["grid_id"]], limit_se=[found[g][1] for g in table["grid_id"]],
                        large_in_time=[large[g] for g in table["grid_id"]])


def final_checks(passed: pd.DataFrame, sample: Sample) -> pd.DataFrame:
    """For each growth and class: the candidates in the order of their cost, until one passes with new seeds."""
    waiting = {k: d.sort_values(["cost", "limit"], ascending=[True, False]).drop_duplicates("grid_id")
               for k, d in passed.groupby(["growth", "equipment"])}
    done = []
    while waiting:
        now = simulate(sample, pd.concat([d.head(1) for d in waiting.values()]).rename(columns={"limit": "first_limit"}), FINAL_SEEDS)
        now["passes"] = now["limit"] >= money.DEMAND_TODAY * (1 + now["growth"])
        done.append(now)
        ready = {(x.growth, x.equipment) for x in now.itertuples() if x.passes}
        waiting = {k: d.iloc[1:] for k, d in waiting.items() if k not in ready and len(d) > 1}
    return pd.concat(done, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="exported investment model")
    parser.add_argument("--best", required=True, choices=list(models()), help="model chosen with the training shops")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    zip_file = str(Path(args.model).expanduser())

    training = pd.read_csv(SEARCH_SHOPS).query("group == 'training'").reset_index(drop=True)
    grid, found = searched_shops(), []
    for name in ("spreadsheet, five numbers", args.best):
        error = rmse(cross_validated(models()[name], training), training["limit"]) / 365
        model = models()[name].fit(features(training), training["limit"].to_numpy())
        predicted = model.predict(features(grid))
        found.append(proposals(grid, predicted, error).assign(model=name))

    sample = Sample(zip_file, args.workers, CHECK_RUNS, FIRST_CHECK_SEED)
    checks = simulate(sample, pd.concat(found, ignore_index=True), CHECK_SEEDS)
    checks.round(5).to_csv(CHECKS, index=False)
    print(f"first round: {len(checks)} proposals, {checks['grid_id'].nunique()} different shops", flush=True)

    second = simulate(sample, near_misses(grid, predicted, error, checks[checks["model"] == args.best]), CHECK_SEEDS)  # predictions of the chosen model
    second.round(5).to_csv(SECOND, index=False)
    print(f"second round: {len(second)} shops", flush=True)

    both = pd.concat([checks[checks["model"] == args.best], second], ignore_index=True)
    passed = both[both["limit"] >= money.DEMAND_TODAY * (1 + both["growth"])]
    final = final_checks(passed.drop(columns=["limit_se", "large_in_time", "model", "margin"]),
                         Sample(zip_file, args.workers, FINAL_RUNS, FIRST_FINAL_SEED))
    final.round(5).to_csv(FINAL, index=False)
    print(f"final check: {len(final)} shops, {final['passes'].sum()} of them passed again", flush=True)


if __name__ == "__main__":
    main()
