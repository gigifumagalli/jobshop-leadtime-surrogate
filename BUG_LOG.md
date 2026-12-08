# Bug log

Every defect that reached a build, a run or a review, with its root cause and the rule that prevents it from happening
again. Read the **Prevention rules** before changing `simulation/model/build_alp.py` or the run scripts. Newest last;
add an entry the same day a bug is found.

## Prevention rules (distilled from the entries below)

1. **Check the return type of every AnyLogic API call before using it in generated Java**, and cast explicitly to the
   declared type. Generated code often stores values in boxed types (`Double`), and Java will not box a `long` or an
   `int` into a `Double`. Check the type with:
   `javap -cp "/Applications/AnyLogic 8 PLE.app/Contents/Resources/Java/plugins/com.anylogic.process_modeling_library_8.9.10.202609221911/lib/ProcessModelingLibrary.jar" com.anylogic.libraries.processmodeling.<Class>`
   (B7)
2. **Seize blocks that use `resourcePool` need `seizeFromOnePool=true`.** Without it, the block takes its units from an
   empty resource set and lets the agent through. (B1)
3. **Release blocks release `ALL_FROM_POOLS`** unless a partial release is intended. A multi-unit seize is not
   returned in full otherwise. (B3)
4. **Set agent fields in the Source's `onAtExit`, never in `newEntity`.** An agent's variable initial values are
   applied after construction and overwrite anything set in `newEntity`. (B2)
5. **A model is "OK" only after a run to the full horizon** (headless, `verify_model.py`). A visual run stopped
   early hides end-of-run errors, such as resources still held when an agent is disposed. (B3)
6. **Generators must be pure:** reset every counter or global at the start of `build()`. `tests/test_model_generator.py`
   catches drift. (B6)
7. **Alpyne: one model per thread, never one per process.** Model starts go through `_START_LOCK`, because Alpyne
   changes the process-wide working folder while a model starts. (B4, B5)
8. **Before asking for a rebuild in the editor**, say exactly what changed and how to confirm the new version is loaded,
   because the editor keeps the old model in memory. (B7)

## Entries

| ID | Date | Symptom | Root cause | Fix | Caught by | Prevention |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 2026-12-08 | Runtime: "Agent passed the block immediately due to empty resource set(s)", then a Release error | Seize with `resourcePool` but without `seizeFromOnePool=true` | `seizeFromOnePool=true` on every single-pool Seize | First animated run | Rule 2 |
| B2 | 2026-12-08 | `arrival_h` and `family` all 0 in the output | Fields set in Source `newEntity` were overwritten by the agent's variable initial values | Initialise in Source `onAtExit` (`initOrder(agent)`) | First headless smoke test | Rule 4 |
| B3 | 2026-12-08 | "Agent being disposed possesses 1 unreleased resource units Pool(s): root.crew" | Release returned only part of a 2-unit crew seize | Release mode `ALL_FROM_POOLS` | Headless run to the horizon (the animated run was stopped before the error) | Rules 3, 5 |
| B4 | 2026-12-08 | Batch hung; orphaned Java processes | `multiprocessing` workers exit with `os._exit`, skip Alpyne's cleanup, and leave the model JVMs holding the pipe | Threads with one model instance each | Smoke batch | Rule 7 |
| B5 | 2026-12-08 | `FileNotFoundError` in `getcwd` at exit | Alpyne changes the process-wide working folder while a model starts, and parallel starts raced | `_START_LOCK` around model start, then `chdir` back to the log folder | Smoke batch with 4 threads | Rule 7 |
| B6 | 2026-12-08 | Regenerating the `.alp` gave different element IDs | Global ID counter in `build_alp.py` not reset between builds | Reset to `ID_BASE` at the start of `build()` | Writing the regeneration test | Rule 6 |
| B7 | 2026-12-08 | Build error: "Type mismatch: cannot convert from long to Double" (RLExperiment), so the export failed | `root.source.count()` returns `long`; the generated observation code holds it in a `Double` | `(double) root.source.count()` | AnyLogic build (Problems view) | Rules 1, 8 |
