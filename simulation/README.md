# Simulation: synthetic heavy-equipment job shop (AnyLogic PLE)

The training data comes from a discrete-event simulation (DES) built in **AnyLogic Personal Learning Edition**.
You do **not** need AnyLogic to use this repo: the simulation output is committed under `data/`, and everything
downstream (notebook, `train.py`, the service) is plain Python. This folder documents how the data was generated.

The model is fully synthetic and generic: invented process times, three product families, one line.

## The shop

```text
Orders (Poisson, 3 families) -> Machining (2 CNC centres) -> Sub-assembly (crew) -> [buffer] -> Test bay (1 stand + 1 crew) -> Ship
```

| Element | Logic |
| --- | --- |
| Orders | Poisson arrivals at `demand_per_day`. Family C (large) with probability `share_large`, A and B (small, medium) split the rest equally. One agent type `Order` with a `family` parameter (not one agent type per family). |
| Machining | 2 identical CNC centres. Time = triangular(0.8m, m, 1.5m), m = 6 / 8 / 12 h (A / B / C). A **changeover** of `changeover_h` is added when a centre's previous order was a different family. Breakdowns: time to failure exponential with mean `machining_mtbf_h`, repair exponential with mean `machining_mttr_h` (per centre). |
| Sub-assembly | Shared crew pool of `crew_size`. Seizes 1 / 1 / 2 crew, time triangular with m = 8 / 10 / 15 h. If the test-bay buffer is full, the order waits here **still holding its crew** (blocking). |
| Test-bay buffer | Queue with capacity `testbay_buffer` (floor space for large units). |
| Test bay | 1 test stand + 1 crew from the same pool. Time triangular with m = 3.5 / 4.5 / 6.5 h. Breakdowns with `testbay_mtbf_h` / `testbay_mttr_h`. |
| Ship | Sink. Lead time = ship time - arrival time. |

**Library rule:** Process Modeling Library only (Source, Queue, Seize, Delay, Release, Service, ResourcePool, Sink).
PLE caps the model time of runs that use the other libraries (Material Handling etc.) at a few hours, so no conveyors,
cranes or AGVs.

**Time:** model time unit = hours. Horizon = 210 days (5,040 h): about 30 days of warm-up plus 180 days of data.
The exact warm-up cut is chosen in the notebook from the data, not here.

The constants above are mirrored in `scripts/generate_design.py`. Change both or neither.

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

The design is a Latin hypercube, kept to the **stable region**: designs whose back-of-envelope bottleneck
utilisation is above 0.95 are dropped, because there the queue never settles and lead time would depend on the run
length. 400 designs x 4 seeds = 1,600 runs. `run_id = seed_idx * 400 + design_id`, so each block of 400 runs
(one Parameter Variation batch, under the PLE limit of 500) covers every design once.

## How a run gets its inputs

The Parameter Variation experiment sweeps a single integer parameter `run_id` (for example 0..399 for batch 1).
On startup, `Main` looks up that row of `run_table.csv` and sets the 9 inputs and the random seed from it.
(Either through AnyLogic's built-in database, imported from the CSV, or with a plain Java file read.)

## Output (one file per run)

Each run writes `run_XXXX.csv` (XXXX = `run_id`), one line per order that left the shop:

| Column | Meaning |
| --- | --- |
| `run_id` | links back to the inputs in `run_table.csv` |
| `order_id` | sequence number |
| `family` | A / B / C |
| `t_arrival_h`, `t_ship_h` | model time in hours |

At the end of the run it also writes one line per order still in the shop, with `t_ship_h` empty (needed to spot
runs whose WIP keeps growing). One file per run means parallel runs never write to the same file.
Lead time statistics (mean, p50, **p90**), throughput and WIP are computed in Python from these files.
