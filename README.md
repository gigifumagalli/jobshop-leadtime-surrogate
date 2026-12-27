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
- *One more fitter could be hired: how much shorter does the quote get, or is the crew not what holds the shop back?*

One of the 9 inputs is not a lever here: the model cannot say whether more waiting places at the test stand help, because
the simulated shops show no clear effect of them.

**Why a surrogate and not the simulation itself:** a discrete-event simulation (DES) answers these questions, but
only with simulation software, a licence and someone who can run it. One answer also needs several replications
(random seeds) of a long run, because a single run gives a noisy p90. The surrogate is a machine-learning model
built from these simulation runs: it returns the p90 in milliseconds through an HTTP API, with no simulation
software, and gives no date when a request lies outside the range it was trained on. That makes thousands of what-if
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
| `tests/` | `pytest`: the AnyLogic model matches its generator, the formulas, and the service gives the answers of the notebook |
| `DECISIONS.md` | one dated line per design decision |
| `BUG_LOG.md` | every defect found: root cause, fix, prevention rule |
| `src/jobshop_surrogate/` | `features.py` (load formulas, shared by training and service), `train.py`, `predict.py` (FastAPI service) |
| `models/` | `model.bin` (both trained models and the training ranges), `metadata.json` (settings, ranges, test result) |

## How to run

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.11 and all packages. Data and trained models are committed, so
every step works on its own.

```bash
uv sync                                                        # create .venv from uv.lock
uv run pytest                                                  # tests
uv run python -m jobshop_surrogate.train                       # train again: writes models/model.bin and metadata.json
uv run uvicorn jobshop_surrogate.predict:app --port 9696       # start the service, docs on http://localhost:9696/docs
```

The training script first repeats the final test of the notebook (error on the 73 test shops) and stops if the result is
different. So the saved models are built in the same way as the tested ones; they are then trained on all shops.

**With Docker:**

```bash
docker build -t jobshop-surrogate .
docker run --rm -p 9696:9696 jobshop-surrogate
```

**Ask for a date:**

```bash
curl -s localhost:9696/predict -H 'Content-Type: application/json' -d '{
  "demand_per_day": 3.0, "share_large": 0.25,
  "machining_mtbf_h": 220, "machining_mttr_h": 7, "testbay_mtbf_h": 230, "testbay_mttr_h": 9,
  "changeover_h": 2.0, "crew_size": 6, "testbay_buffer": 4}'
```

```json
{"answer": "date", "p90_days": 2.33, "message": "9 out of 10 orders ship within 2.3 days (estimated load 67.3%).",
 "estimated_load": 0.673, "limit_per_day": 4.46}
```

| Input | Meaning | Range |
| --- | --- | --- |
| `demand_per_day` | orders per day | 1.5 - 4.6 |
| `share_large` | share of large orders | 0.10 - 0.50 |
| `machining_mtbf_h` | machines: hours between breakdowns | 50 - 400 |
| `machining_mttr_h` | machines: hours per repair | 2 - 12 |
| `testbay_mtbf_h` | test stand: hours between breakdowns | 53 - 400 |
| `testbay_mttr_h` | test stand: hours per repair | 2 - 16 |
| `changeover_h` | hours per changeover | 0.5 - 4 |
| `crew_size` | number of fitters | 3 - 8 |
| `testbay_buffer` | waiting places in front of the test stand | 1 - 6 |

`limit_per_day` is the number of orders per day that the shop can ship, estimated by a second model, and `estimated_load` is the
demand divided by it. `answer` is `date`, `date_with_warning` (estimated load above 90 %) or `no_date`. There is no date if an
input is outside the range of the table, if the shop is too close to its limit (estimated load above 95 %), or if a simpler check
of the load puts the shop above every shop used for training (rare). `message` gives the reason. Dates for different numbers of
waiting places should not be compared: the model has learned no effect of them.

**The questions of the planner, asked for this shop:**

| Question | Change | Answer |
| --- | --- | --- |
| More demand | 4 orders a day instead of 3 | 4.3 days instead of 2.3; estimated load 90 %, just below the warning |
| More breakdowns | test stand fails every 100 h instead of 230 h | 2.5 days instead of 2.3 |
| One more fitter | 7 fitters instead of 6 | 2.29 days instead of 2.33: the crew is not what holds this shop back |
| Fewer fitters | 3 fitters instead of 6 | no date: too close to its limit, it can ship about 3.1 orders a day |

<!-- TODO: cloud URL -->
