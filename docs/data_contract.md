# Data contract: simulation output, load study and training table

The first sections describe `data/raw/`: what `scripts/run_batch.py` writes and what every later step may rely on. `scripts/check_data.py` checks it; run it
after every batch and before any analysis (`BUG_LOG.md` rule 9).

## Files

| File | Grain | Rows |
| --- | --- | --- |
| `runs.csv` | one row per simulation run | 1,600 = 400 designs × 4 seeds |
| `orders.csv.gz` | one row per order that entered the shop | ~926,000 |
| `manifest.json` | provenance: git commit, SHA-256 of the generator, `.alp`, design table and exported model, tool versions, one entry per batch | — |

Inputs of each run are **not** repeated in the output: join `runs.csv` to `simulation/design/design_table.csv` on
`design_id` (9 inputs + nominal utilisations `rho_*`).

## `runs.csv`

| Column | Type | Meaning |
| --- | --- | --- |
| `run_id` | int | 0–1599, `= seed_idx · 400 + design_id` (key) |
| `design_id` | int | 0–399, row of the design table |
| `seed_idx`, `seed` | int | replication 0–3 and the random seed passed to AnyLogic |
| `state` | str | engine state at the end; always `FINISHED` |
| `model_time_h` | float | always 5040 (210 days) |
| `n_shipped`, `n_open` | int | orders shipped by the end / still in the shop at the end |
| `util_machines`, `util_testbay`, `util_crew` | float | measured utilisation over the whole run (0–1) |
| `wall_s` | float | wall-clock seconds of the run |
| `message` | str | engine message, normally empty |
| `episode`, `reset_attempts` | int | Alpyne episode number of the accepted run and resets needed (B8 guard; 1 normally) |

## `orders.csv.gz`

| Column | Type | Meaning |
| --- | --- | --- |
| `run_id` | int | joins to `runs.csv` |
| `family` | int | 0 = A small, 1 = B medium, 2 = C large; **empty for open orders** (not observed) |
| `arrival_h` | float | arrival time in model hours (0–5040) |
| `ship_h` | float | ship time in model hours; **empty if the order was still in the shop at the end** |

Lead time of an order = `ship_h − arrival_h` (hours). No warm-up has been removed: the cut is decided in the EDA
notebook, from the data.

## Guarantees (checked by `scripts/check_data.py`)

1. Every planned `run_id` appears exactly once, `FINISHED` at 5040 h, with the planned design and seed.
2. Per run, order rows = `n_shipped + n_open`, and the empty `ship_h` count = `n_open`.
3. No negative lead time; `family` is empty exactly for the open orders.
4. Arrivals per run within 5 standard deviations of `demand_per_day × 210` (Poisson).
5. No two runs have identical outputs (the symptom of the stale-status bug, `BUG_LOG.md` B8).
6. Same seed and inputs give bit-identical output: the committed batch (4 workers) matched a 1-worker batch on all
   1,600 runs and all order rows (2026-12-20).

## Known properties (not errors)

- Open orders grow with load: median 4 per run, maximum ~130 (≈14 % of a run's orders). Two out of
  three arrived in the last 2 days (new, not slow), the others are really slow. The EDA notebook (section 3) counts them
  with a Kaplan-Meier estimate of the p90.
- Measured utilisation tracks the nominal `rho_*` (correlation 0.985–0.991); single runs differ by up to ~0.1
  because of random demand and breakdowns. A gap much larger than that is a symptom of B8 (in the faulty first
  batch it reached 0.5).

## Load study (`data/load_study/`)

Written by `scripts/load_study.py` (first two files) and `scripts/fitter_study.py` (the others), used in section 4 of the EDA notebook. Not training data.

| File | Grain | Columns |
| --- | --- | --- |
| `shop_limits.csv` | one row per design and seed (400 × 4) | `design_id`, `seed_idx`, `limit_per_day`: orders shipped per day from day 30 to day 390 when the shop receives 10 orders per day |
| `long_runs.csv` | one row per run and 180-day period (596 runs × 6 periods) | `run_id`, `design_id`, `seed_idx`, `from_day`, `to_day`, `p90_days` (Kaplan-Meier, orders arriving in the period), `arrived_per_day`, `shipped_per_day` |
| `fitter_copy.csv` | one row per design (400) | `limit_copy`: limit in the Python copy of the shop; `limit_stand_first`, `limit_overtake`, `limit_both`: limits with changed rules; `limit_assembly_first`, `limit_early_test` (each also with `_overtake`) and `stand_waits_*`: two other rules for handing out fitters (all these only for crews of 3-4). Shares of time (0-1) in the flood test: `fitters_busy`, `free_bays_blocked`, `free_large_order`, `free_no_work` (these four add up to 1), `stand_waits`, `large_waits`. `in_shop_*`: average number of orders in the shop from day 30 to 210 at normal demand, with each of the four rules (crews of 5-8: only `in_shop_copy`) |
| `fitters_over_time.csv` | one row per crew size and week, design 162 | `design_id`, `fitters`, `day` (middle of the week), `orders_in_shop`, `fitters_busy`: average of 20 runs of the Python copy |
| `crew_limits.csv` | one row per crew size and seed (4 × 4), design 162 | `design_id`, `fitters`, `seed_idx`, `limit_per_day`: measured in AnyLogic like `shop_limits.csv` |

The scripts stop with an error if any AnyLogic run is missing. The raw orders of these runs are not committed.

## Training table (`data/processed/training_table.csv`)

Written by `notebooks/01_eda.ipynb` (section 8), one row per run: 1,528 rows = 382 designs × 4 seeds. The lead-time
model starts from this file. The second model, which recognises shops that are too full, uses the measured limits of all
400 designs instead (`data/load_study/shop_limits.csv`).

| Column | Use | Meaning |
| --- | --- | --- |
| `run_id`, `seed_idx` | key | the run in the raw data; never an input |
| `design_id` | grouping | keeps the 4 runs of a design together when the data is split; never an input |
| `demand_per_day` | input | orders arriving per day, on average |
| `share_large` | input | share of large orders (0-1) |
| `machining_mtbf_h`, `machining_mttr_h` | input | CNC machines: average hours between breakdowns, average repair hours |
| `testbay_mtbf_h`, `testbay_mttr_h` | input | test stand: average hours between breakdowns, average repair hours |
| `changeover_h` | input | hours to set up a machine for another product family |
| `crew_size` | input | number of fitters |
| `testbay_buffer` | input | waiting places in front of the test stand |
| `load_machining`, `load_testbay`, `load_crew` | candidate input | calculated load of each resource (0-1): `rho_machining`, `rho_testbay`, `rho_crew · crew_size / (crew_size − share_large)` |
| `load_corrected` | input | highest of the three loads. The `rho_*` come from `nominal_utilisation` in `src/jobshop_surrogate/features.py`; training and prediction service must use the same code |
| `real_load` | reporting only | demand / measured limit (mean of 4 seeds); **never an input**, it does not exist for a new shop |
| `p90_days` | target | Kaplan-Meier p90 of the orders arriving after day 30, in days; the training code takes the logarithm |

Left out: the 18 designs with `real_load` above 0.95. The notebook checks the file after saving it and stops if a check fails.
Training code must select its inputs from an explicit list, so that `real_load` can never slip in.

## Split of the shops and test runs

| File | Grain | Columns |
| --- | --- | --- |
| `data/processed/shop_split.csv` | one row per shop (382) | `design_id`, `group`: `training` (291), `test` (73) or `high demand` (18, 4 or more orders per day). Written by `notebooks/02_model_selection.ipynb`, section 1 |
| `data/test_runs/test_p90.csv` | one row per run (91 shops × 20 seeds) | `design_id`, `seed_idx` (0-19), `p90_days`: same calculation as in the training table. Written by `scripts/test_runs.py` for the shops that are not `training`. Seeds 0-3 repeat the runs of `data/raw/` and must give the same p90 |

**The test and high-demand shops are never used to choose a model, an input or a setting.** If the split changes, run
`scripts/test_runs.py` again: the notebook stops if the shops in the two files differ.
