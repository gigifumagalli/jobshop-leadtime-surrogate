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
