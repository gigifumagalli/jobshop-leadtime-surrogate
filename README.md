# Job-Shop Lead-Time Surrogate

**Which delivery date can a factory promise?** A machine-learning model, built from 1,600 runs of a factory simulation, answers
in milliseconds. It predicts the **90th percentile of the lead time (p90)**: the number of days within which 9 out of 10 orders ship.

![The simulated job shop: orders pass machining, assembly, test and shipping](images/job_shop.png)

**In short**

- **Question:** which delivery date can this shop promise, so that 9 out of 10 orders ship in time?
- **Data:** 1,600 runs of a simulated shop, 400 different shops with 4 runs each.
- **Result on 73 new shops:** the date is typically wrong by 6.5 %, about 5 hours on a date of 3 days. A perfect model would show 3.4 %, because
  the simulation itself includes random variation.
- **Service:** a web API that gives a date, a date with a warning, or no date and the reason.

**Built with:** AnyLogic (discrete-event simulation) · Python, pandas, scikit-learn, XGBoost, LightGBM · FastAPI · Docker · AWS Lambda

**Try it: [open the web app](https://jobshop-leadtime.streamlit.app/)**, no installation and no account needed. It loads in about 10 seconds. After 12 hours without
visitors it sleeps: then click "Yes, get this app back up!" and wait about a minute.

[![The web app: a busy shop, its delivery date and what would make it faster](images/app.png)](https://jobshop-leadtime.streamlit.app/)

**For developers:** [open the API](https://b3wasnfmkckeiszcfg4hhme4pq0jbhvc.lambda-url.eu-north-1.on.aws/docs), then `POST /predict` → "Try it
out" → "Execute". After a pause the first answer takes about 3 to 6 seconds.

Capstone 1 of the [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) 2026, by Luigi Fumagalli
([LinkedIn](https://www.linkedin.com/in/luigi-fumagalli/)).

**Contents:** [Problem](#problem) · [The simulated shop](#the-simulated-shop) · [Data](#data) · [Model and result](#model-and-result) ·
[Would a spreadsheet
be enough?](#would-a-spreadsheet-be-enough) · [Limits](#limits) · [Architecture](#architecture) · [Repository layout](#repository-layout) · [How to run](#how-to-run) · [The service in
the cloud](#the-service-in-the-cloud) · [Next steps in a real plant](#next-steps-in-a-real-plant)

## Problem

A make-to-order shop builds heavy equipment: every order is machined, assembled by a shared crew of fitters, tested
on a single test stand and shipped. When a customer asks *"when will my order ship?"*, the planner has to promise a
date the shop will actually keep.

**Who uses it:** the operations or capacity planner, and through an API, the sales team or the ERP system that quotes
delivery dates.

**What it predicts:** the **90th percentile of the lead time**, in short **p90**: the number of days within which 90 % of the orders ship
(lead time = ship time − order arrival time). Quoting p90 instead of the average is the difference between keeping 9 promises out
of 10 and missing many of them: across the 1,600 simulation runs, promising the mean would make 43 % of the orders late.

**Which decisions it supports:** the p90 depends on how the shop is running right now, described by 9 inputs:
demand, product mix, breakdown behaviour of the CNC centres and of the test stand, changeover time, crew size and the
buffer in front of the test stand. The planner asks what-if questions such as:

- *Demand goes from 3 to 4 orders a day next quarter: what delivery time can we still promise?*
- *The test stand now fails every 100 h instead of every 300 h: how much longer must the quote be?*
- *One more fitter could be hired: how much shorter does the quote get, or is the crew not what holds the shop back?*

**Why not ask the simulation itself?** Every answer needs simulation software, a licence and several long runs. The model needs runs too, but
once and in advance; after that an answer takes milliseconds. This pays off when many questions follow. More in
[The simulated shop](#the-simulated-shop), and what this means for a slow simulation in [Limits](#limits).

## The simulated shop

**What is a discrete-event simulation (DES)?** A computer model of a process, here a factory. It moves from event to event: an order
arrives, a machine starts, a machine breaks down, a repair ends. Between two events nothing changes, so the clock jumps to the next one, and
210 days in this shop take about 0.05 seconds. Arrivals, working times and breakdowns are random, as in a real factory, so two runs of the
same shop give different results, unless they start from the same random numbers (the same *seed*). Engineers use such models to test a
change on the computer before they pay for it in the factory. Well-known tools are AnyLogic, Plant Simulation and Arena.

**What is a surrogate, and why build one?** A fast stand-in for a slow model. The simulation can answer the questions of the planner, but only
with simulation software, a licence and someone who can run it, and one answer needs several long runs, because the p90 of a single run
depends on chance. The surrogate is a machine-learning model that has learned from many simulation runs which inputs lead to which result.
It answers in milliseconds through a web API, and gives no date when a request is outside the range it was trained on or when the shop is
too full. That makes thousands of what-if questions cheap: a sweep over crew sizes, or a quote for every incoming order. The technical name
is *DES reduced-order surrogate*.

**This shop** builds heavy equipment, as in the picture at the top. An order is machined on one of 2 CNC machines, assembled in one of 4 bays,
tested on the only test stand and shipped. Machines and the test stand break down, and a machine needs a changeover when the next order is of
another type. The fitters are one team for assembly and test, so the two steps compete for them. Orders wait at every step, and this waiting
makes the delivery date hard to predict.

![The same shop in the AnyLogic editor](images/anylogic_model.png)

**The same shop in AnyLogic.** The row in the middle is the way of an order, from `source` (it arrives) to `sink` (it ships). At a "seize"
block the order waits until what it needs is free: a machine, a bay, a fitter, a waiting place or the test stand. At a later "release" block
it gives it back. The three dark blocks are the work itself: machining, assembly and test. At the top left are the 9 inputs, below the row
the resources and the two sources of breakdowns.

The shop is small on purpose, so the whole training set can be generated on a laptop. In a model of a real plant one run takes minutes to
hours; this project has not tried that (see [Limits](#limits)). Everything here is synthetic: invented process times, no company data. It is
not a digital twin, because it is not connected to a live shop.

## Data

Synthetic, generated with a model of this shop in AnyLogic: 400 shops × 4 runs = 1,600 runs of 210 days. The 9 inputs of the 400 shops are
spread evenly over their ranges (a Latin hypercube design), and the 4 runs of a shop differ only in their random numbers. Many shops were
preferred to many runs per shop, because the model has to learn the effect of 9 inputs. The 4 runs, taken over all shops, are enough to
measure the random variation. This is a compromise, not a calculated optimum (EDA notebook, section 6). 382 shops with 1,528 runs are used for
training and testing; 18 are too full (see the table below). Model, inputs and output format: [simulation/README.md](simulation/README.md).
The data is committed, so AnyLogic is not needed to run anything here.

The analysis is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). **What drives the lead time** (section 7), with the other inputs held equal:

- **Orders per day:** the p90 is 2.1 times as long in the fifth of the shops with the most orders as in the fifth with the fewest.
- **Share of large orders:** 1.45 times as long, compared in the same way.
- **Fitters:** about a quarter shorter with 7-8 fitters than with 3-4.
- **How full the shop is** explains most of the differences. The p90 grows slowly at first and steeply when a shop is almost full, so the model
  also gets the calculated load of the shop as an input.

### Data quality in simulation output

Simulated data has no typing errors, but four effects can bias the results. Each one is handled in the EDA
notebook before any model is trained:

| Issue | Why it matters | How it is handled |
| --- | --- | --- |
| **Warm-up** | every run starts with an empty shop, so early orders flow through too fast and bias the p90 low | cut the first 30 days, chosen from the data (Welch's method: average the number of orders in the shop over many runs, cut where the curve becomes flat) |
| **Orders still open at the end** | orders in the shop at day 210 have no lead time yet. Two out of three arrived in the last 2 days (new, not slow), the others are really slow: ignoring them makes the p90 too low, counting them all as late makes it too high | Kaplan-Meier estimate of the p90: each open order counts only for the days it was observed; compared with the two simpler rules |
| **Shops that are too full** | close to their limit, shops need longer than 210 days to settle; above it the queue grows without end and no p90 exists. The load formula used to design the experiment is too low for crews of 3-4 fitters (up to 16 points), so some overloaded shops got through. | real limit of every shop measured in a separate experiment (`scripts/load_study.py`); the 18 shops above 95 % real load are left out of the training data |
| **Seed noise** | the 4 runs of a shop differ by chance alone | spread between seeds = the noise floor, about 16 % for all shops (6 % in quiet shops, 27 % in busy ones; 15.1 % for the training shops alone): the lowest error any model can reach when it is tested on single runs. The test shops are therefore simulated with 20 seeds, and the model is compared with their average |

## Model and result

Details: [notebooks/02_model_selection.ipynb](notebooks/02_model_selection.ipynb).

**What the model learns:** the logarithm of the p90, so that an error of 10 % counts the same in a fast and in a slow shop. Besides the
9 inputs it gets formulas from queueing theory: how full the machines, the test stand and the crew are, and how fast a queue grows
when they are almost full.

**How the shops are split:** by shop, never by run. The 4 runs of a shop have the same inputs, so with a split by run the model would be
tested on shops it already knows. Of the 382 shops, 291 are used for training and 73 for the final test. The other 18 have 4.0 to 4.6 orders
a day, more than any training shop: they are an extra test just outside the range. (They are not the 18 shops that were left out as too
full; the equal number is a coincidence.)

**Error** means the same in every table: the root mean squared error of the logarithm of the p90. It reads as a percentage: 6.5 % says that a
date is typically 6.5 % too early or too late.

**Four models, tuned with `GridSearchCV`** (5 folds of shops, repeated with 5 different divisions):

| Model | Error in the cross-validation, on single runs |
| --- | --- |
| always the same date | 35.5 % |
| Random forest | 16.7 % |
| XGBoost | 16.2 % |
| LightGBM | 16.1 % |
| **Ridge (chosen)** | **15.4 %** |
| perfect model (noise floor) | 15.1 % |

Two runs of the same shop differ by chance, so even a perfect model is wrong by about 15 % on a single run. Ridge, a linear model, wins
by a small margin, because the queueing formulas already contain the curve that the other models have to learn. The idea is published for
another type of surrogate: a simple queueing model as an extra input made the predictions for a hospital and a cargo terminal much more
exact ([Shen, Hong and Zhang, 2018](https://doi.org/10.1080/24725854.2018.1465242)).

**The final test** was opened once, and nothing was changed afterwards. Each of the 73 test shops was simulated 20 times, and the
predicted date is compared with the average of the 20 runs, where most of the random variation averages out:

| Final test, 73 new shops | Result |
| --- | --- |
| Error | **6.5 %** (perfect model: 3.4 %; the same date for every shop: 31 %) |
| Dates within 10 % of the simulation | 66 of 73 |
| Orders that ship within the promised date | 89 % (goal: 90 %) |
| Shops with the right answer (date, or date with a warning) | 73 of 73 |

On the 18 shops with high demand the error is 7.1 % (perfect model: 6.1 %), 16 dates are within 10 %, and 83 % of the orders ship in time.
The models in the service are trained again on all 382 shops, so the service accepts up to 4.6 orders a day.

![Predicted and simulated p90 of the test shops](images/final_test.png)

**How to read it:** every point is one shop; the grey band means "within 10 %". On the left, a point below the line is a date that is too
early. On the right, the same shops are sorted by how full they are: the larger errors all belong to shops above 85 % load. The orange
triangles are the 18 shops with high demand.

**A second model** estimates how many orders a day a shop can ship (error on the test shops: 1.1 %). The service uses it to decide when to
add a warning and when to give no date.

## Would a spreadsheet be enough?

**For two thirds of the shops, yes.** Planners often work with static models: capacity calculations and queueing formulas in a spreadsheet.
They are quick to build, easy to check and need no simulation. So I built one with textbook formulas only and compared it with the
simulation, on the 291 training shops ([scripts/compare_spreadsheet.py](scripts/compare_spreadsheet.py)):

| Shops | Number | Spreadsheet | Model of this project |
| --- | --- | --- | --- |
| 5 to 8 fitters, up to 85 % full | 195 | no error beyond chance | no error beyond chance |
| 5 to 8 fitters, above 85 % full | 28 | 14 % too late on average | right on average, single dates about 8 % off |
| 3 or 4 fitters | 68 | 13 % too early on average | 1 % too early on average, single dates about 5 % off |

**An example:** the spreadsheet says that both of these shops are about 80 % full.

| Shop | Simulation | Spreadsheet | Model of this project |
| --- | --- | --- | --- |
| 5 fitters, 3.8 orders a day | 2.5 days | 2.5 days | 2.7 days |
| 3 fitters, 2.3 orders a day (one of the largest differences) | **7.7 days** | **4.8 days** | 7.6 days |

A large order needs two fitters at the same moment. In a team of three, one of them often has to wait although there is work. The formulas
count working hours, so they do not see this: the second shop is really 95 % full.

**The spreadsheet does not show when it is wrong.** 18 of the 400 simulated shops are too full for a reliable date, and it gives a date to all
of them. The result also depends on who builds it: two other versions with textbook formulas were wrong by 16 % and 19 % over all shops, this one by 11 %, the
model by 3 %.

**What each part is good for:** the formulas are the right start, and the model uses them as inputs. The simulation shows where they fail and
by how much. The machine-learning model is these formulas, corrected with the simulation results, and it answers at once without simulation
software. For a few questions about a simulation as fast as this one, running it directly is just as exact.

## Limits

- **Very busy shops are the weak point.** In the busiest fifth of the test shops the error is 12.8 %, and the dates are 7.7 % too early on
  average. Six dates were more than 10 % too early. Four of these come with a warning, but the largest one (22 %) does not: this shop is
  at 87 % load, and the warning starts at 90 %.
- **89 % is an average.** In an unlucky half-year (1 in 10 is worse) only 82 % of the orders ship in time. In the busiest
  fifth of the shops it is 84 % on average and 66 % in an unlucky half-year.
- **Only this kind of shop:** 2 machines, 4 assembly bays, 1 test stand, and inputs inside the training ranges. The model cannot say what a
  third machine would change, and for a shop with 8 fitters it cannot say what a ninth would bring.
- **Waiting places at the test stand:** the simulated shops show no clear effect, so the model gives no advice on them. This does not prove
  that there is none.
- **Synthetic data:** the process times are invented. For a real plant, the same steps would start from its own, validated simulation model.
- **Not tried on a slow simulation:** when one run takes minutes to hours, the runs are the main cost. They are made once and can run in
  parallel, if the licence allows it, and far fewer can be enough. With about 230 training runs instead of 930, the error on single runs
  rises from 15.4 % to 16.0 %, and the model's own part of it, without chance, from about 3.4 % to 5.4 %
  ([notebook 02](notebooks/02_model_selection.ipynb), section 4.3). So few are enough because the model is small: it learns 17 numbers, and
  the formulas give the curve. Two cautions: the formulas were chosen with all training runs, and the second model and the final test
  need runs too. For only a few questions, simulate directly.
- **No monitoring:** nobody compares the promised dates with real ones. What a plant would need is in
  [Next steps in a real plant](#next-steps-in-a-real-plant).

## Architecture

```mermaid
flowchart LR
    subgraph OFF["Offline: build and train (run once)"]
        direction TB
        subgraph P1["1 · Generate the dataset"]
            direction TB
            D["generate_design.py<br/>400 shops × 4 seeds"]
            S["AnyLogic DES, run headless via Alpyne<br/>1,600 runs × 210 days"]
            R["data/raw/<br/>runs + per-order lead times"]
            D --> S --> R
        end
        subgraph P2["2 · Train the surrogate"]
            direction TB
            F["leave out shops above 95 % load →<br/>cut the warm-up →<br/>log(p90) as target + load formulas"]
            CV["cross-validation, split by shop<br/>Ridge / random forest / XGBoost / LightGBM<br/>compared with the noise floor"]
            M["model file<br/>+ training input ranges"]
            F --> CV --> M
        end
        R --> F
    end
    subgraph ON["Online: serving (milliseconds, no AnyLogic)"]
        direction TB
        subgraph P3["3 · Package the API"]
            direction TB
            API["FastAPI · POST /predict<br/>9 inputs → range and load checks →<br/>date, date with a warning, or no date"]
            DK["Docker image"]
            API --> DK
        end
        subgraph P4["4 · Deploy and query"]
            direction TB
            CL["AWS Lambda (eu-north-1)<br/>container image + Function URL<br/>Lambda Web Adapter"]
            U["planner in the browser (/docs) · other programs"]
            U -->|request| CL
        end
        DK --> CL
    end
    M -->|copied into the image| API
```

AnyLogic is used **only offline**, to generate the training data. The serving container holds the trained model and Python, nothing from the
simulation.

## Repository layout

| Path | Content |
| --- | --- |
| `simulation/` | model spec, experiment design (`design/`), AnyLogic model generated as code (`model/`) |
| `data/raw/` | simulation output: one row per run, one row per order |
| `data/load_study/` | measured limit of every shop, p90 over time in runs of 1,260 days, and the time that small crews lose |
| `data/processed/` | `training_table.csv`, written by the EDA notebook: one row per run with the inputs, the loads and the p90 |
| `data/test_runs/` | p90 of the test shops, 20 runs each |
| `notebooks/` | `01_eda.ipynb` (from the raw orders to the training table), `02_model_selection.ipynb` (split, features, tuning, final test) |
| `scripts/` | `generate_design.py` (experiment design), `verify_model.py` (model checks), `run_batch.py` (headless simulation runs), `check_data.py` (load checks on the output), `load_study.py` (how full each shop can get), `compare_spreadsheet.py` (would a spreadsheet be enough), `fitter_study.py` (why small crews lose capacity), `test_runs.py` (20 runs for each test shop), `deploy_aws.sh` (deployment on AWS Lambda), `aws_dashboard.json` (its monitoring dashboard), `draw_shop.py` (the picture at the top) |
| `docs/` | `data_contract.md`: columns and guarantees of the simulation output, the load study and the training table |
| `app/` | web app (Streamlit): `streamlit_app.py` (the page), `shop.py` (what it calculates), `requirements.txt` (only for the app) |
| `tests/` | `pytest`: the AnyLogic model matches its generator, the formulas, the service gives the answers of the notebook, and the web app those of the service |
| `DECISIONS.md` | one dated line per design decision |
| `BUG_LOG.md` | every defect found: root cause, fix, prevention rule |
| `src/jobshop_surrogate/` | `features.py` (load formulas, shared by training and service), `train.py`, `predict.py` (FastAPI service) |
| `models/` | `model.bin` (both trained models and the training ranges), `metadata.json` (settings, ranges, test result) |

## How to run

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.11 and all packages. Data and trained models are committed, so
every step works on its own.

```bash
git clone https://github.com/gigifumagalli/jobshop-leadtime-surrogate.git
cd jobshop-leadtime-surrogate
uv sync                                                        # create the virtual environment .venv from uv.lock
uv run pytest                                                  # tests
uv run python -m jobshop_surrogate.train                       # train again: writes models/model.bin and metadata.json
uv run uvicorn jobshop_surrogate.predict:app --port 9696       # start the service, docs on http://localhost:9696/docs
```

`uv run` uses the environment by itself. To activate it by hand: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`).

The training script (`train`) first repeats the final test of the notebook (error on the 73 test shops) and stops if the result is
different. So the saved models are built in the same way as the tested ones; they are then trained on all shops.

**Notebooks:** they are saved with their results. To run them again (about 3 minutes on a laptop), open them in VS Code with the `.venv`
kernel, or run:

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_model_selection.ipynb
```

**With Docker:**

```bash
docker build -t jobshop-surrogate .
docker run --rm -p 9696:9696 jobshop-surrogate
```

**Web app:** online at [jobshop-leadtime.streamlit.app](https://jobshop-leadtime.streamlit.app/), or on your own computer:

```bash
uv run --no-project --python 3.11 --with-requirements app/requirements.txt streamlit run app/streamlit_app.py
```

The large date comes from the service in the cloud. The two charts need about 40 answers, so the app calculates them itself, with the same model
file and the same rules. It does this for the large date too when the service does not answer within 2.5 seconds, and says so.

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

**Example questions of a planner for this shop:**

| Question | Change | Answer |
| --- | --- | --- |
| More demand | 4 orders a day instead of 3 | 4.34 days instead of 2.33; estimated load 89.8 %, just below the warning line of 90 % |
| More breakdowns | test stand fails every 100 h instead of every 300 h (this shop has 230 h) | 2.55 days instead of 2.29: a small effect at this load. With 4 orders a day it is 5.5 days instead of 4.2, with a warning |
| One more fitter | 7 fitters instead of 6 | 2.29 days instead of 2.33: the crew is not what holds this shop back |
| Fewer fitters | 3 fitters instead of 6 | no date: too close to its limit, it can ship about 3.1 orders a day |

## The service in the cloud

The same Docker image runs on AWS Lambda behind a public address: **[open the
service](https://b3wasnfmkckeiszcfg4hhme4pq0jbhvc.lambda-url.eu-north-1.on.aws/docs)**

```bash
curl -s https://b3wasnfmkckeiszcfg4hhme4pq0jbhvc.lambda-url.eu-north-1.on.aws/predict \
  -H 'Content-Type: application/json' -d '{
  "demand_per_day": 3.0, "share_large": 0.25,
  "machining_mtbf_h": 220, "machining_mttr_h": 7, "testbay_mtbf_h": 230, "testbay_mttr_h": 9,
  "changeover_h": 2.0, "crew_size": 6, "testbay_buffer": 4}'
```

The answer is the same as on your own computer: 2.33 days. The address stays online at least until the end of the peer review in January
2027. If the first try gives an error, try again after a minute: Lambda puts a function to sleep after some weeks without requests.

![The same request in the browser, 29 December 2026](images/cloud_request.png)

**Is it the same service?** 8 requests gave the same answers from the container on the author's computer and from the cloud, including the
two that are rejected. `/health` returns the fingerprint (SHA-256) of the model file, and it is the one of `models/model.bin`.

**Speed:** a normal answer takes about 15 ms inside Lambda, and 0.1 to 0.3 s with the connection. The first request after a pause is slower,
because Lambda has to start the container: 2.9 s after one hour without requests and 5.7 s after a night. The very first request after the
upload took 17.6 s. Each of these three was measured once.

| Setting | Value | Why |
| --- | --- | --- |
| Memory | 2,048 MB, of which about 275 MB are used | on Lambda more memory also means more processor time, which should shorten the start. Other sizes were not tried |
| Rights | the function can only write its log | whoever misuses the address gains nothing but computing time |
| Login | none, on purpose | reviewers must be able to open it. With real plant data it would need one |
| Log | time, IP address, path and status of each request, deleted after 30 days | the 9 numbers of a request are not stored |
| Requests at the same time | at most 10 (limit of the AWS account) | also limits what misuse can cost: the account runs on free credits, so there is no bill, but if the credits are used up, the address goes offline. A budget alert sends an e-mail at 5 USD a month |

**Deploy it yourself:** you need Docker, an AWS account and the [AWS CLI](https://docs.aws.amazon.com/cli/), logged in.

```bash
AWS_REGION=eu-north-1 scripts/deploy_aws.sh      # builds the image, creates everything on AWS and prints the address
```

It takes about two minutes when the image is already built. The script is for the first deployment and stops if something with the same name
exists. It builds for the processor of your computer; the live service was built on arm64 (Apple Silicon), the version for Intel and AMD has
not been tested.

**Dashboard:** `aws cloudwatch put-dashboard --dashboard-name jobshop-surrogate --dashboard-body file://scripts/aws_dashboard.json` (the region is
written in the file).

<details>
<summary>Delete everything again</summary>


```bash
export AWS_REGION=eu-north-1 NAME=jobshop-surrogate
aws lambda delete-function-url-config --function-name "${NAME}"
aws lambda delete-function --function-name "${NAME}"
aws logs delete-log-group --log-group-name "/aws/lambda/${NAME}"
aws iam detach-role-policy --role-name "${NAME}" --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
aws iam delete-role --role-name "${NAME}"
aws ecr delete-repository --repository-name "${NAME}" --force
aws cloudwatch delete-dashboards --dashboard-names "${NAME}"
```

</details>

## Next steps in a real plant

This project ends with a tested service in the cloud. In a company the work goes on, because a model can become wrong without any error
message. Nothing in the last column is built; it shows how the project could be extended.

| Question | MLOps term | Already here | What a plant would add |
| --- | --- | --- | --- |
| **Is the service healthy?** | Service monitoring | a dashboard with requests, answer times and errors ([aws_dashboard.json](scripts/aws_dashboard.json)); a budget alert | an alarm for errors and slow answers |
| **Are the inputs still normal?** | Data drift detection | inputs outside the training ranges get no date | store the 9 inputs of every request, and watch how often there is a warning or no date. If this grows, the shop has moved away from the training data |
| **Are the dates still right?** | Performance monitoring, concept drift | one test on simulated shops: 89 % of the orders ship in time | store each promised date with the real shipping date. The truth arrives after a few days. If clearly fewer than 9 out of 10 orders ship in time, look for the cause |
| **How is the model updated?** | Retraining (continuous training), shadow mode | `train.py` repeats the final test and stops if the result differs; code, data and model are versioned together | first correct the simulation and check it against the real plant, then run it again and train on the new runs. Let the new model answer next to the old one, without showing its dates, before it takes over |
| **How does a change reach the users?** | CI/CD | tests and a deployment script, both started by hand | run the tests at every change and deploy only if they pass; keep the last version ready to go back |
| **Is it useful, and can it be explained?** | Business KPIs, governance | the inputs are few and known, and every "no date" comes with a reason; no personal data | compare late orders, penalties and time per quote before and after; name a person who decides when the model is switched off |

**What is special about a surrogate:** it learns from a simulation, not from the plant. So there are two possible reasons for wrong dates. If the
model no longer agrees with the simulation, train it again. If the simulation no longer agrees with the plant, for example after a new machine
or a new shift plan, training again on the old runs does not help: the simulation has to be updated first.
