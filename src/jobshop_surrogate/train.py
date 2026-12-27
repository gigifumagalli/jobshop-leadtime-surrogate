"""Train the two final models and save them for the service.

1. Repeat the final test of notebooks/02_model_selection.ipynb (section 6): train on the 291 training shops, compare with
   the 20-run averages of the 73 test shops. This proves that the script builds the same models as the notebook. If the
   result is different, nothing is saved.
2. Train again with the same settings on all shops: the lead-time model on the 382 shops that are not too full (4 runs
   each), the limit model on all 400 shops. These two models go into the service.

All settings were chosen in the notebook and are fixed here.

Run from the repository root: uv run python -m jobshop_surrogate.train
"""

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from jobshop_surrogate.features import INPUTS, LEAD_TIME_INPUTS, LIMIT_INPUTS, add_loads, add_queues, limit_features

ROOT = Path(__file__).resolve().parents[2]  # src/jobshop_surrogate/train.py -> repository root
DEFAULT_MODEL = ROOT / "models" / "model.bin"

LEAD_TIME_ALPHA = 3  # notebook, section 3
LIMIT_ALPHA = 0.03  # notebook, section 5.1
NOTEBOOK_RESULT = {"lead_time_error_pct": 6.5, "limit_error_pct": 1.1}  # notebook, section 6, 73 test shops


def build_lead_time_model() -> Pipeline:
    """Ridge on the 9 inputs, the loads and the queue terms. Predicts the logarithm of the p90 (days)."""
    return make_pipeline(StandardScaler(), Ridge(alpha=LEAD_TIME_ALPHA))


def build_limit_model() -> Pipeline:
    """Ridge with squares and products of 6 inputs. Predicts the logarithm of the limit (orders per day)."""
    return make_pipeline(
        StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=LIMIT_ALPHA)
    )


def lead_time_features(shops: pd.DataFrame) -> pd.DataFrame:
    return add_queues(add_loads(shops[INPUTS]))[LEAD_TIME_INPUTS]


def fit_lead_time(runs: pd.DataFrame) -> Pipeline:
    return build_lead_time_model().fit(lead_time_features(runs), np.log(runs["p90_days"]))


def fit_limit(design: pd.DataFrame, limits: pd.Series) -> Pipeline:
    return build_limit_model().fit(limit_features(design), np.log(limits.loc[design.index]))


def error_pct(predicted_log: np.ndarray, true_log: pd.Series) -> float:
    """Root mean squared error of the logarithms, in percent (as in the notebook)."""
    return float(100 * np.sqrt(np.mean((predicted_log - true_log) ** 2)))


def outward_range(values: pd.Series) -> tuple[float, float]:
    """Lowest and highest value, rounded outward to two digits: 0.1001-0.4999 becomes 0.10-0.50, so round numbers fit."""
    def rounded(value: float, direction) -> float:
        digits = 1 - math.floor(math.log10(value))
        return round(direction(round(value * 10**digits, 9)) / 10**digits, 9)

    return rounded(values.min(), math.floor), rounded(values.max(), math.ceil)


def repeat_final_test(runs: pd.DataFrame, design: pd.DataFrame, limits: pd.Series) -> dict[str, float]:
    """The final test of the notebook: models that have never seen the 73 test shops."""
    group = pd.read_csv(ROOT / "data" / "processed" / "shop_split.csv").set_index("design_id")["group"]
    test_runs = pd.read_csv(ROOT / "data" / "test_runs" / "test_p90.csv")
    average = np.log(test_runs["p90_days"]).groupby(test_runs["design_id"]).mean()  # 20 runs per shop
    test_shops = design.loc[group.index[group == "test"]]
    not_closed = design.loc[design.index.difference(group.index[group != "training"])]  # training shops + 18 too full

    lead_time_model = fit_lead_time(runs[runs["design_id"].map(group) == "training"])
    limit_model = fit_limit(not_closed, limits)
    return {
        "lead_time_error_pct": error_pct(lead_time_model.predict(lead_time_features(test_shops)), average[test_shops.index]),
        "limit_error_pct": error_pct(limit_model.predict(limit_features(test_shops)), np.log(limits[test_shops.index])),
    }


def train(model_path: Path) -> None:
    runs = pd.read_csv(ROOT / "data" / "processed" / "training_table.csv")  # 382 shops x 4 runs
    design = pd.read_csv(ROOT / "simulation" / "design" / "design_table.csv").set_index("design_id")  # 400 shops
    limits = pd.read_csv(ROOT / "data" / "load_study" / "shop_limits.csv").groupby("design_id")["limit_per_day"].mean()

    test = repeat_final_test(runs, design, limits)
    for name, expected in NOTEBOOK_RESULT.items():
        if round(test[name], 1) != expected:
            raise SystemExit(f"{name} is {test[name]:.2f}, the notebook has {expected}: nothing saved")
    print(f"final test repeated: lead time {test['lead_time_error_pct']:.2f}%, limit {test['limit_error_pct']:.2f}%")

    # What the service needs besides the models: how far it may go (rules 1 and 3 of section 5.2)
    shops = runs[INPUTS]
    bundle = {
        "lead_time_model": fit_lead_time(runs),
        "limit_model": fit_limit(design, limits),
        "input_ranges": {name: outward_range(shops[name]) for name in INPUTS},
        "max_calculated_load": float(add_loads(shops)["load_corrected"].max()),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(bundle, f)

    metadata = {
        "lead_time_model": {
            "model": "StandardScaler + Ridge on log(p90 in days)", "alpha": LEAD_TIME_ALPHA, "inputs": LEAD_TIME_INPUTS,
            "shops": int(runs["design_id"].nunique()), "runs": len(runs),
        },
        "limit_model": {
            "model": "squares and products (degree 2) + Ridge on log(limit in orders per day)", "alpha": LIMIT_ALPHA,
            "inputs": LIMIT_INPUTS, "shops": len(design),
        },
        "input_ranges": bundle["input_ranges"],
        "max_calculated_load": round(bundle["max_calculated_load"], 4),
        "final_test": {
            "note": "73 test shops, models trained without them; the saved models were trained again on all shops",
            **{name: round(value, 2) for name, value in test.items()},
        },
    }
    model_path.with_name("metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"final models: lead time {metadata['lead_time_model']['shops']} shops, limit {len(design)} shops")
    print(f"saved {model_path} and metadata.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the lead-time model and the limit model")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="where to save the models")
    train(parser.parse_args().model)
