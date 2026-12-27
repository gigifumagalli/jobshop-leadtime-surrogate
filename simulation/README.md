# Simulation: synthetic heavy-equipment job shop (AnyLogic PLE)

The training data comes from a discrete-event simulation (DES) built in **AnyLogic Personal Learning Edition**.
You do **not** need AnyLogic to use this repo: the simulation output is committed under `data/`, and everything
downstream (notebook, `train.py`, the service) is plain Python. This folder documents how the data was generated.

The model is fully synthetic and generic: invented process times, three product families, one line.

## Pipeline

```text
scripts/generate_design.py   ->  design/run_table.csv            1,600 runs: 400 designs x 4 seeds
model/build_alp.py           ->  model/JobShop/JobShop.alp       the AnyLogic model, generated as code
AnyLogic PLE (editor)        ->  Build, Export as "Reinforcement Learning" experiment (zip, not committed)
scripts/run_batch.py         ->  data/raw/runs.csv, data/raw/orders.csv.gz   headless runs via Alpyne
```

**Model as code.** An AnyLogic model (`.alp`) is an XML file. `model/build_alp.py` writes it from Python, so every
block, parameter and line of Java logic is reviewable in a diff. Open the generated `.alp` in AnyLogic to see the
flowchart or watch an animated run.

**Headless runs.** PLE cannot export a standalone application, but it can export a Reinforcement Learning
experiment, which [Alpyne](https://github.com/the-anylogic-company/Alpyne) (AnyLogic's Python library) runs without
the editor. The RL "configuration" is used only to pass the 9 inputs; there are no actions or rewards.

## The shop

```text
Orders -> Machining (2 CNC) -> Sub-assembly (4 bays, shared crew) -> [buffer] -> Test bay (1 stand + 1 crew) -> Ship
```

| Element | Logic |
| --- | --- |
| Orders | Poisson arrivals at `demand_per_day`. Family C (large) with probability `share_large`; A and B (small, medium) split the rest equally. One agent type `Order` with a `family` variable. |
| Machining | 2 identical CNC centres. Time = triangular(0.8m, m, 1.5m), m = 6 / 8 / 12 h (A / B / C). A **changeover** of `changeover_h` is added when a centre's previous order was a different family. |
| Sub-assembly | 4 assembly bays (fixed). The order takes a bay, then 1 / 1 / 2 crew from the shared pool of `crew_size`; time triangular with m = 8 / 10 / 15 h; then the crew is released. |
| Test-bay buffer | `testbay_buffer` slots. A finished sub-assembly waits **in its bay** for a free slot (blocking). The crew is not held while blocked, which keeps the model free of deadlocks (crew stuck on blocked units while the test bay waits for crew). |
| Test bay | 1 test stand + 1 crew from the same pool, seized together. Time triangular with m = 3.5 / 4.5 / 6.5 h. |
| Breakdowns | CNC centres and test stand: time to failure exponential with mean `*_mtbf_h`, repair exponential with mean `*_mttr_h`. **Non-preemptive:** a failure waits for the running order to finish, then the unit is down for the repair. |
| Ship | Sink. Lead time = ship time - arrival time. |

**Library rule:** Process Modeling Library only. PLE stops runs that use the Material Handling Library at 5 model
hours ("Material Handling Library in Anylogic Personal Learning Edition allows simulation of 5 hours only"), so no
conveyors, cranes or AGVs. Process Modeling Library runs reach the full horizon (checked).

**Time:** model time unit = hours. Horizon = 210 days (5,040 h). The warm-up cut is chosen in the notebook from the
data, not here.

The process times above are mirrored in `src/jobshop_surrogate/features.py` (nominal utilisation) and
`model/build_alp.py` (the model). Change all three places or none. `scripts/fitter_study.py` takes the times from
`generate_design.py`, but has its own copy of the 4 bays and of the spread of the times (0.8 and 1.5).

## Inputs (one row of `design/run_table.csv` per run)

| Input | Range | Meaning |
| --- | --- | --- |
| `demand_per_day` | 1.5 - 5.0 | order arrival rate |
| `share_large` | 0.10 - 0.50 | share of family C |
| `machining_mtbf_h`, `machining_mttr_h` | 50 - 400, 2 - 12 | CNC breakdowns |
| `testbay_mtbf_h`, `testbay_mttr_h` | 50 - 400, 2 - 16 | test stand breakdowns |
| `changeover_h` | 0.5 - 4.0 | family changeover on a CNC centre |
| `crew_size` | 3 - 8 | shared crew |
| `testbay_buffer` | 1 - 6 | buffer slots before the test bay |

The design is a Latin hypercube, meant to stay in the **stable region**: designs whose back-of-envelope bottleneck
utilisation is above 0.95 are dropped, because there the queue never settles and lead time would depend on the run
length. The load study below shows that the formula is too low for crews of 3-4 fitters, so 6 designs are overloaded
and 12 more are above 95 % real load; the EDA notebook leaves these 18 out of the training data. 400 designs x 4 seeds = 1,600 runs, `run_id = seed_idx * 400 + design_id`. Each run's random seed is in
`run_table.csv`, so any run can be reproduced exactly.

## Output

| File | One row per | Columns |
| --- | --- | --- |
| `data/raw/runs.csv` | run | `run_id`, `design_id`, `seed_idx`, `seed`, `state` (FINISHED if the run reached the horizon), `n_shipped`, `n_open`, utilisation of machines / test bay / crew, `wall_s` |
| `data/raw/orders.csv.gz` | order | `run_id`, `family` (0 = A, 1 = B, 2 = C), `arrival_h`, `ship_h` (empty: still in the shop at the end) |

Lead time statistics (mean, p50, **p90**), throughput and WIP are computed in Python from `orders.csv.gz`.
Orders still in the shop at the end are kept, so runs whose WIP keeps growing can be spotted.

## Verification

`scripts/verify_model.py` runs the exported model headless and checks it before any data is generated. Every check is
computed from the raw per-order output or an independent counter, so none is true by construction. Last result
(2026-12-08, default inputs, seed 1):

| Check | Result | Measured | Criterion |
| --- | --- | --- | --- |
| Trace: isolated orders, lead time / sum of process modes | PASS | 11 orders, ratio 1.01 - 1.23 | every ratio within [0.8, 1.5] (triangular bounds) |
| Run reaches the horizon | PASS | FINISHED | FINISHED |
| Conservation: created = shipped + open | PASS | 640 = 636 + 4 (Source counter) | exact |
| Arrival rate matches demand | PASS | 640 orders (expected 630) | within 4 sd (Poisson) |
| Family mix: share of large units | PASS | 0.297 (input 0.3) | within 4 sd (binomial) |
| Little's law | PASS | WIP 5.51 vs lambda*W 5.49 | within 5 % |
| Utilisation machines / test bay / crew vs nominal | PASS | 0.694 / 0.692 / 0.556 vs 0.688 / 0.679 / 0.551 | within 0.05 |
| Same seed reproduces the run | PASS | identical | identical order by order |
| Different seed changes the run | PASS | differs | differs |

The batch runner was also checked: 20 runs on 4 threads reproduce an earlier, separate batch order by order.
`tests/test_model_generator.py` checks that regenerating the model reproduces the committed `.alp` exactly.

## Load study: how full can a shop get?

`scripts/load_study.py` runs two extra experiments on the same model and writes two small tables to `data/load_study/`:

| Experiment | Setting | Result |
| --- | --- | --- |
| Flood | all 400 designs, 10 orders per day, 4 seeds, 390 days | limit of each shop = orders shipped per day after day 30; real load = demand / limit |
| Long runs | the 149 designs above 75 % load (formula or real), normal demand, 4 seeds, 1,260 days | p90 per 180-day period: later periods 3-7 % higher up to 95 % real load, 32 % higher at 95-100 %, growing without end above 100 % |

`scripts/fitter_study.py` explains why crews of 3-4 ship less than the formula expects: a small Python copy of the shop follows
every fitter over time (its rule for handing out fitters was chosen to match the limits above; the number of orders in the shop at
normal demand is an independent check: exact on average with 6 or more fitters, 10-13 % too high with 3-4), and with `--model` the most overloaded design is flooded again in
AnyLogic with 3 to 6 fitters.

The analysis is in `notebooks/01_eda.ipynb`, section 4.

## Rebuilding the data

```bash
python3 simulation/model/build_alp.py                       # 1. generate the model
# 2. AnyLogic PLE: File > Open simulation/model/JobShop/JobShop.alp, Build (F7),
#    right-click the model > Export > Reinforcement Learning > JobShop.zip
uv run --group sim python scripts/verify_model.py --model path/to/JobShop.zip            # 3. verify (exit 1 on FAIL)
uv run --group sim python scripts/run_batch.py --model path/to/JobShop.zip --workers 4   # 4. run all 1,600
uv run --group sim python scripts/load_study.py --model path/to/JobShop.zip --work /tmp/load_study   # 5. load study
uv run --group sim python scripts/fitter_study.py --model path/to/JobShop.zip --work /tmp/fitter_study   # 6. fitter study
```

Needs Java on the PATH (tested with OpenJDK 21) and AnyLogic PLE 8.9.10 for step 2.
