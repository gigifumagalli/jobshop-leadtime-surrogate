# Data contract: simulation output (`data/raw/`)

What `scripts/run_batch.py` writes and what every later step may rely on. `scripts/check_data.py` checks it; run it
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

- Open orders grow with load: median 4 per run, maximum ~130 (≈14 % of a run's orders). They are the slowest
  orders, so how they enter the p90 is a modelling decision, made in the EDA notebook.
- Measured utilisation tracks the nominal `rho_*` (correlation 0.985–0.991); single runs differ by up to ~0.1
  because of random demand and breakdowns. A gap much larger than that is a symptom of B8 (in the faulty first
  batch it reached 0.5).

## Load study (`data/load_study/`)

Written by `scripts/load_study.py`, used in section 4 of the EDA notebook. Not training data.

| File | Grain | Columns |
| --- | --- | --- |
| `shop_limits.csv` | one row per design and seed (400 × 4) | `design_id`, `seed_idx`, `limit_per_day`: orders shipped per day from day 30 to day 390 when the shop receives 10 orders per day |
| `long_runs.csv` | one row per run and 180-day period (596 runs × 6 periods) | `run_id`, `design_id`, `seed_idx`, `from_day`, `to_day`, `p90_days` (Kaplan-Meier, orders arriving in the period), `arrived_per_day`, `shipped_per_day` |

The script stops with an error if any run is missing. The raw orders of these runs are not committed.
