# Decisions

One line per decision: date, what, why. Newest last. Details of the model: [simulation/README.md](simulation/README.md).

| Date | Decision | Why |
| --- | --- | --- |
| 2026-12-08 | Synthetic data from a DES model instead of a public dataset | The project is a reduced-order surrogate of a simulation; generating the data gives full control of inputs, seeds and noise. |
| 2026-12-08 | Target = p90 order lead time (log scale in the model) | Planners commit delivery dates on the tail, not the mean; lead time explodes near capacity, so a log target keeps errors comparable. |
| 2026-12-08 | AnyLogic PLE, Process Modeling Library only | Free edition; it stops Material Handling Library runs at 5 model hours, while Process Modeling Library runs reach the 210-day horizon (checked). |
| 2026-12-08 | Latin hypercube of 9 inputs, filtered to nominal bottleneck utilisation <= 0.95 | Space-filling design; above 0.95 queues never settle and lead time would depend on run length, not on the inputs. |
| 2026-12-08 | 400 designs x 4 seeds = 1,600 runs | The spread across seeds measures the noise floor that no model can beat; 400 designs cover 9 inputs. |
| 2026-12-08 | Process times tuned so the nominal bottleneck moves (machining 194 / test bay 145 / crew 61 designs) | With one fixed bottleneck the surrogate would learn little; a moving bottleneck makes the problem non-trivial. |
| 2026-12-08 | Blocked units wait in their assembly bay; the crew is released before waiting for a buffer slot | Holding the crew while blocked can deadlock the shop (crew stuck on blocked units while the test bay waits for crew). |
| 2026-12-08 | Breakdowns are non-preemptive (the running order finishes, then the repair starts) | Keeps preemption logic out of the first model version; long-run availability is unchanged. |
| 2026-12-10 | Failure clocks run on calendar time (a unit can fail while idle), not on operating time | Availability = MTBF / (MTBF + MTTR) independent of load, so utilisation can be verified by hand; at the simulated loads (rho 0.5-0.95) operating-time failures would shift availability by < 1 point (rho 0.7, MTBF 200 h: 0.971 vs 0.979). Weakest for the CNCs (wear-driven failures); operating-time failures for machining are a next-version item. |
| 2026-12-08 | Model as code: `simulation/model/build_alp.py` generates the `.alp`; the `.alp` is a build artefact | Every block and line of logic is reviewable in a diff; a test fails if the committed `.alp` differs from a regeneration (catches editor-side edits). |
| 2026-12-08 | Headless runs through an exported RL experiment + Alpyne; the RL "configuration" only passes the inputs | PLE has no standalone export; Alpyne (AnyLogic's Python library) runs the RL export without the editor. |
| 2026-12-08 | Batch runner uses threads (one model instance each), model starts serialised by a lock | Multiprocessing workers exit without cleanup and orphaned the JVMs; Alpyne changes the working folder while a model starts. |
| 2026-12-08 | Statistics (p90, throughput, WIP, warm-up cut) computed in Python from per-order output | Recomputable without new runs; the model stays lean. Utilisation comes from the engine's own resource statistics. |
| 2026-12-08 | Each output folder carries a `manifest.json`; resuming with a different `.alp` or design is refused | Every ML result traces back to the exact model, design, code commit and tool versions. |
| 2026-12-08 | Validation split by `design_id` (GroupKFold), never by row | The 4 seeds of a design are near-duplicates; a row split would leak and flatter the error. |
| 2026-12-21 | Cloud target: AWS Lambda (container image + Function URL) with the Lambda Web Adapter, region eu-north-1; App Runner dropped | The AWS account is restricted to eu-north-1, where App Runner does not exist. The Web Adapter runs the unchanged FastAPI image; cost is near zero, so the public URL can stay live after the peer review. Trade-off: cold start on the first request after idle time. |
