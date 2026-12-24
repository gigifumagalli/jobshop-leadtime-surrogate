# Job-Shop Lead-Time Surrogate

**A DES reduced-order surrogate:** a machine-learning model that predicts the **p90 order lead time** of a
heavy-equipment job shop from its operating parameters in milliseconds, instead of a full discrete-event simulation run.

> Status: work in progress (ML Zoomcamp 2026, Capstone 1).

## Problem

A make-to-order shop builds heavy equipment: every order is machined, assembled by a shared crew of fitters, tested
on a single test stand and shipped. When a customer asks *"when will my order ship?"*, the planner has to promise a
date the shop will actually keep.

**Who uses it:** the operations or capacity planner, and through an API, the sales team or the ERP system that quotes
delivery dates.

**What it predicts:** the **p90 lead time**, i.e. the number of days within which 90 % of orders ship (lead time =
ship time − order arrival time). Quoting p90 instead of the average is the difference between keeping 9 promises out
of 10 and missing many of them: across the 1,600 simulation runs, promising the mean would make 43 % of the orders late.

**Which decisions it supports:** the p90 depends on how the shop is running right now, described by 9 inputs:
demand, product mix, breakdown behaviour of the CNC centres and of the test stand, changeover time, crew size and the
buffer in front of the test stand. The planner asks what-if questions such as:

- *Demand goes from 3 to 4 orders a day next quarter: what delivery time can we still promise?*
- *The test stand now fails every 100 h instead of every 300 h: how much longer must the quote be?*
- *Is one more fitter or one more buffer slot the cheaper way to bring the p90 back to where it was?*

**Why a surrogate and not the simulation itself:** a discrete-event simulation (DES) answers these questions, but
only with simulation software, a licence and someone who can run it. One answer also needs several replications
(random seeds) of a long run, because a single run gives a noisy p90. The surrogate is a machine-learning model
built from these simulation runs: it returns the p90 in milliseconds through an HTTP API, with no simulation
software, and warns when a request lies outside the range it was trained on. That makes thousands of what-if
questions (a sweep over crew sizes, a quote for every incoming order) cheap.

This model is deliberately small (one run takes about 0.1 s), so the whole training set can be generated on a
laptop. The method is aimed at real plant models, where one run takes minutes to hours. Everything here is
synthetic and generic: invented process times, no company data. It is a **DES reduced-order surrogate**, not a
digital twin: it is not connected to a live shop.

## Data

Synthetic, generated with an AnyLogic DES model of a 4-step job shop (machining, sub-assembly, test bay, ship).
1,600 runs = 400 Latin-hypercube designs x 4 random seeds. The runs were spent on many different shops rather than on many
repetitions: with 9 inputs, the model needs to see many different shops. 4 seeds per shop, put together over all shops,
show how large chance is. The split is a compromise, not a calculated optimum (EDA notebook, section 6). Model spec, inputs and output format:
[simulation/README.md](simulation/README.md). The data is committed, so AnyLogic is not needed to run anything here.
The 1,528 runs of the 382 designs that are not too full are used for training and testing (see the table below).

### Data quality in simulation output

Simulated data has no typing errors, but four effects can bias the results. Each one is handled in the EDA
notebook before any model is trained:

| Issue | Why it matters | How it is handled |
| --- | --- | --- |
| **Warm-up** | every run starts with an empty shop, so early orders flow through too fast and bias the p90 low | cut the first days, chosen from the data (Welch's method: average the number of orders in the shop over many runs, cut where the curve becomes flat) |
| **Orders still open at the end** | orders in the shop at day 210 have no lead time yet. Two out of three arrived in the last 2 days (new, not slow), the others are really slow: ignoring them makes the p90 too low, counting them all as late makes it too high | Kaplan-Meier estimate of the p90: each open order counts only for the days it was observed; compared with the two simpler rules |
| **Shops that are too full** | close to their limit, shops need longer than 210 days to settle; above it the queue grows without end and no p90 exists. The load formula used to design the experiment is too low for crews of 3-4 fitters (up to 16 points), so some overloaded shops got through. Cause: the fitters are one team for assembly and the test stand, so they are busy only 85-90 % of the time even in a full shop (`scripts/fitter_study.py`) | real limit of every shop measured in a separate experiment (`scripts/load_study.py`); the 18 designs above 95 % real load are left out of the training data |
| **Seed noise** | 4 replications of each design differ by chance alone | spread between seeds = the noise floor, about 16 % (6 % in quiet shops, 27 % in busy ones): the lowest error any model can reach when it is tested on single runs. The test shops will also be simulated with 20 seeds, so that the model can be compared with a more precise value |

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
            F["drop designs above 95 % real load →<br/>warm-up cut →<br/>log(p90) target + utilisation features"]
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
            API["FastAPI · POST /predict<br/>9 inputs → load + range (OOD) checks →<br/>p90 lead time, warning, or no date if too full"]
            DK["Docker image"]
            API --> DK
        end
        subgraph P4["4 · Deploy and query"]
            direction TB
            CL["AWS Lambda (eu-north-1)<br/>container image + Function URL<br/>Lambda Web Adapter"]
            U["planner · Streamlit UI · HTTP client"]
            U -->|request| CL
        end
        DK --> CL
    end
    M -->|copied into the image| API
```

| Piece | Role |
| --- | --- |
| **FastAPI** | web service around the model: takes the 9 inputs as JSON, checks them against the training ranges and the estimated load of the shop, returns the predicted p90 lead time (with a warning from 90 % load, no date above 95 %) |
| **Docker** | one image with the service, the model file and the locked dependencies; runs the same locally and in the cloud |
| **AWS Lambda + Lambda Web Adapter** | runs the same image serverless behind a public HTTPS Function URL: the Web Adapter passes Lambda's requests to uvicorn, so FastAPI is unchanged. Pay per request (near zero at this traffic); the first request after an idle period is slower (cold start) |

AnyLogic is used **only offline**, to generate the training data. The serving container holds the trained model and
Python, nothing from the simulation. That is what makes it a DES reduced-order surrogate: the planner gets the answer
in milliseconds without simulation software.

## Repository layout

| Path | Content |
| --- | --- |
| `simulation/` | model spec, experiment design (`design/`), AnyLogic model generated as code (`model/`), screenshots |
| `data/raw/` | simulation output: one row per run, one row per order |
| `data/load_study/` | measured limit of every shop, p90 over time in runs of 1,260 days, and the time that small crews lose |
| `data/processed/` | `training_table.csv`, written by the EDA notebook: one row per run with the inputs, the loads and the p90 |
| `notebooks/` | EDA, model selection, tuning |
| `scripts/` | `generate_design.py` (experiment design), `verify_model.py` (model checks), `run_batch.py` (headless simulation runs), `check_data.py` (load checks on the output), `load_study.py` (how full each shop can get), `fitter_study.py` (why small crews lose capacity) |
| `docs/` | `data_contract.md`: columns and guarantees of the simulation output, the load study and the training table |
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
