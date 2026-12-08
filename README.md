# Job-Shop Lead-Time Surrogate

**A DES reduced-order surrogate:** a machine-learning model that predicts the **p90 order lead time** of a
heavy-equipment job shop from its operating parameters in milliseconds, instead of a full discrete-event simulation run.

> Status: work in progress (ML Zoomcamp 2026, Capstone 1).

## Problem

<!-- TODO: who uses it (capacity / operations planner), which decision it supports (what-if on demand, crew,
breakdowns, buffers), why a surrogate (thousands of scenarios instantly), what p90 means for on-time delivery. -->

## Data

Synthetic, generated with an AnyLogic DES model of a 4-step job shop (machining, sub-assembly, test bay, ship).
1,600 runs = 400 Latin-hypercube designs x 4 random seeds. Model spec, inputs and output format:
[simulation/README.md](simulation/README.md). The data is committed, so AnyLogic is not needed to run anything here.

## Architecture

```mermaid
flowchart LR
    subgraph OFF["Offline: build and train (run once)"]
        direction TB
        subgraph P1["1 · Generate the dataset"]
            direction TB
            D["generate_design.py<br/>400 LHS designs × 4 seeds"]
            S["AnyLogic DES, run headless via Alpyne<br/>1,600 runs × 210 days"]
            R["data/raw/<br/>runs + per-order lead times"]
            D --> S --> R
        end
        subgraph P2["2 · Train the surrogate"]
            direction TB
            F["warm-up cut →<br/>log(p90) target + utilisation features"]
            CV["GroupKFold CV by design point<br/>Ridge / RF / XGBoost / LightGBM<br/>vs seed-noise floor"]
            M["model file<br/>+ training input ranges"]
            F --> CV --> M
        end
        R --> F
    end
    subgraph ON["Online: serving (milliseconds, no AnyLogic, no JVM)"]
        direction TB
        subgraph P3["3 · Package the API"]
            direction TB
            API["FastAPI · POST /predict<br/>9 inputs → range (OOD) check →<br/>p90 lead time in hours + OOD warning"]
            DK["Docker image"]
            API --> DK
        end
        subgraph P4["4 · Deploy and query"]
            direction TB
            CL["AWS serverless<br/>(App Runner / Lambda)"]
            U["planner · Streamlit UI · HTTP client"]
            U -->|request| CL
        end
        DK --> CL
    end
    M -->|copied into the image| API
```

| Piece | Role |
| --- | --- |
| **FastAPI** | web service around the model: takes the 9 inputs as JSON, checks them against the training ranges, returns the predicted p90 lead time |
| **Docker** | one image with the service, the model file and the locked dependencies; runs the same locally and in the cloud |
| **AWS App Runner / Lambda** | managed hosting for the image: no servers to manage, pay per use |

AnyLogic is used **only offline**, to generate the training data. The serving container holds the trained model and
Python, nothing from the simulation. That is what makes it a DES reduced-order surrogate: the planner gets the answer
in milliseconds without simulation software.

## Repository layout

| Path | Content |
| --- | --- |
| `simulation/` | model spec, experiment design (`design/`), AnyLogic model generated as code (`model/`), screenshots |
| `data/raw/` | simulation output: one row per run, one row per order |
| `data/processed/` | one row per run: inputs + lead-time statistics |
| `notebooks/` | EDA, model selection, tuning |
| `scripts/` | `generate_design.py` (experiment design), `verify_model.py` (model checks), `run_batch.py` (headless simulation runs) |
| `tests/` | `pytest`: the committed model matches its generator |
| `DECISIONS.md` | one dated line per design decision |
| `BUG_LOG.md` | every defect found: root cause, fix, prevention rule |
| `src/jobshop_surrogate/` | training script, prediction service |
| `models/` | trained model |

## How to run

<!-- TODO: uv sync, train, serve, Docker, cloud URL -->

```bash
uv sync                                   # create .venv from uv.lock
uv run python scripts/generate_design.py  # regenerate the experiment design (already committed)
```
