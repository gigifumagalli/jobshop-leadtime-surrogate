"""FastAPI service: which delivery time can this shop promise?

The request holds the 9 numbers that describe the shop. Two models answer: the limit model estimates how many orders per
day the shop can ship, the lead-time model predicts the p90 lead time. Four rules decide if a date is given
(notebooks/02_model_selection.ipynb, section 5.2). The formulas are the same code as in training (features.py).

Run locally from the repository root: uv run uvicorn jobshop_surrogate.predict:app --port 9696
"""

import hashlib
import os
import pickle
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from jobshop_surrogate.features import LEAD_TIME_INPUTS, add_loads, add_queues, limit_features

ROOT = Path(__file__).resolve().parents[2]  # src/jobshop_surrogate/predict.py -> repository root
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.bin"))
MODEL_BYTES = MODEL_PATH.read_bytes()
BUNDLE = pickle.loads(MODEL_BYTES)
MODEL_SHA256 = hashlib.sha256(MODEL_BYTES).hexdigest()

WARNING_LOAD = 0.90  # both lines come from the EDA (section 4.3)
MAX_LOAD = 0.95

EXAMPLE = {
    "demand_per_day": 3.0, "share_large": 0.25,
    "machining_mtbf_h": 220, "machining_mttr_h": 7, "testbay_mtbf_h": 230, "testbay_mttr_h": 9,
    "changeover_h": 2.0, "crew_size": 6, "testbay_buffer": 4,
}


class Shop(BaseModel):
    """How the shop is running. Impossible values are rejected here; unusual ones get an answer from the rules."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra={"examples": [EXAMPLE]})  # unknown fields -> 422

    demand_per_day: float = Field(gt=0, description="orders per day")
    share_large: float = Field(ge=0, le=1, description="share of large orders, 0 to 1")
    machining_mtbf_h: float = Field(gt=0, description="machines: hours between breakdowns")
    machining_mttr_h: float = Field(gt=0, description="machines: hours per repair")
    testbay_mtbf_h: float = Field(gt=0, description="test stand: hours between breakdowns")
    testbay_mttr_h: float = Field(gt=0, description="test stand: hours per repair")
    changeover_h: float = Field(ge=0, description="hours per changeover")
    crew_size: int = Field(ge=1, le=1000, description="fitters")
    testbay_buffer: int = Field(ge=0, le=1000, description="waiting places in front of the test stand; the model has learned no "
                                "effect of them, so do not compare dates for different values")


    @field_validator("*", mode="before")
    @classmethod
    def no_true_or_false(cls, value: object) -> object:
        if isinstance(value, bool):  # otherwise true would silently count as 1
            raise ValueError("a number is needed, not true or false")
        return value


class Answer(BaseModel):
    answer: Literal["date", "date_with_warning", "no_date"]
    p90_days: float | None = Field(description="9 out of 10 orders ship within this number of days")
    message: str
    estimated_load: float | None = Field(description="demand divided by the estimated limit, 1 = full")
    limit_per_day: float | None = Field(description="estimated number of orders per day that the shop can ship")


def outside_range(shop: dict[str, float]) -> dict[str, str]:
    """Every input that is outside the range of the training data, with a text for the planner."""
    return {
        name: f"{name} = {shop[name]:g} (range {low:g} to {high:g})"
        for name, (low, high) in BUNDLE["input_ranges"].items()
        if not low <= shop[name] <= high
    }


def percent(load: float) -> str:
    """One decimal, or two if the load would look as if it were exactly on one of the two lines."""
    text = f"{load:.1%}"
    return f"{load:.2%}" if text in (f"{WARNING_LOAD:.1%}", f"{MAX_LOAD:.1%}") else text


def estimate_limit(shop: dict[str, float]) -> float:
    """Orders per day that the shop can ship. The demand of the shop plays no role."""
    return float(np.exp(BUNDLE["limit_model"].predict(limit_features(pd.DataFrame([shop])))[0]))


def decide(shop: dict[str, float]) -> Answer:
    """The four rules, in the order of the notebook."""
    # Rule 1: outside the training range neither of the two models can be trusted
    if outside := outside_range(shop):
        message = "No date: outside the range the model was trained on: " + ", ".join(outside.values()) + "."
        limit = None
        if list(outside) == ["demand_per_day"]:  # the limit does not depend on the demand, so it can still be given
            limit = round(estimate_limit(shop), 2)
            message += f" This shop can ship about {limit:.1f} orders per day."
        return Answer(answer="no_date", p90_days=None, message=message, estimated_load=None, limit_per_day=limit)

    limit = estimate_limit(shop)
    load = shop["demand_per_day"] / limit
    shown = {"estimated_load": round(load, 3), "limit_per_day": round(limit, 2)}

    # Rule 2: too full, the lead time would never settle
    if load > MAX_LOAD:
        message = (f"No date: the shop is too close to its limit (estimated load {percent(load)}, no date above {MAX_LOAD:.0%}). "
                   f"It can ship about {limit:.1f} orders per day and receives {shop['demand_per_day']:g}.")
        return Answer(answer="no_date", p90_days=None, message=message, **shown)

    # Rule 3: the lead-time model works with the calculated load and has never seen a higher one
    row = add_loads(pd.DataFrame([shop]))
    calculated_load, highest = row["load_corrected"].iloc[0], BUNDLE["max_calculated_load"]
    if calculated_load > highest:
        message = (f"No date: the estimated load is {percent(load)}, below the line of {MAX_LOAD:.0%}, but a simpler check gives "
                   f"{calculated_load:.1%}, more than in any shop used for training ({highest:.1%}). A date would be a guess.")
        return Answer(answer="no_date", p90_days=None, message=message, **shown)

    # Rule 4: a date, with a warning when the shop is almost full
    days = float(np.exp(BUNDLE["lead_time_model"].predict(add_queues(row)[LEAD_TIME_INPUTS])[0]))
    message = f"9 out of 10 orders ship within {days:.1f} days (estimated load {percent(load)})."
    if load > WARNING_LOAD:
        message += " Warning: the shop is almost full. Dates are less reliable here and were often too early in the test."
        return Answer(answer="date_with_warning", p90_days=round(days, 2), message=message, **shown)
    return Answer(answer="date", p90_days=round(days, 2), message=message, **shown)


app = FastAPI(title="Job-shop lead-time surrogate")


@app.exception_handler(RequestValidationError)
def rejected(_: Request, error: RequestValidationError) -> JSONResponse:
    # Without the value that was sent: NaN cannot be written as JSON and would turn the 422 into a 500 (BUG_LOG B11)
    details = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_sha256": MODEL_SHA256}


@app.post("/predict")
def predict(shop: Shop) -> Answer:
    return decide(shop.model_dump())
