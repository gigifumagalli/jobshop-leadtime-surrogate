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

9. **Never trust a status just because `reset()` returned it.** Accept a run only if `episode_num` = previous + 1,
   state FINISHED and time = horizon (`_reset_and_wait` in `run_batch.py`). After every batch, check for runs with
   identical outputs and compare a sample against a 1-worker batch: same seed and inputs must give identical output. (B8)
10. **A status request during a run may fail; ask again until the deadline, and never let a batch end silently.** Accept
    only complete batches: `run_batch.py` stops with an error if a planned run is missing. Do not pipe its output through
    a filter that hides the traceback. (B9)
11. **No `DataFrame.style` in the notebooks:** it needs `jinja2`, which is not a dependency. Format with `.round()` and
    `.astype(object).fillna(...)`. Install an edited notebook only if its full run ended without an error. (B10)
12. **Test a service with values that are not numbers (`NaN`, `Infinity`), not only with values that are too high or too low.** Also try
   absurdly large whole numbers and `true`; give every number an upper limit. An error answer must never contain the value that was
   sent. (B11, B12)
13. **In shell commands write `${NAME}`, not `$NAME`, when text follows directly.** In zsh, the standard shell of macOS, a colon and a
   letter after a variable can change the value without an error message: `$ACCOUNT:role` loses the `:r`, and `$REPO:lambda-v2` loses the
   `:l` and is turned into small letters. (B13)
14. **In Streamlit, only the visitor changes a slider or a choice; the program never does.** If a program sets or clears it while the visitor
   is already making the next movement, one of the two changes is lost. To load other values, make new sliders with a new key and new
   start values. Test such pages in a real browser, with quick movements and many repetitions: slow single clicks do not show it. (B14)
15. **Code of our own in a Streamlit page starts again after every change: stop the old timer before starting a new one.** Count how often the
   page is built, not only whether it looks right. (B15)
16. **Test every new rule of the simulation model with runs, alone and under load, before using its results.** A rule can compile, run to
   the end and still stop the shop. Look at the orders shipped, not only at the state FINISHED. (B16, B17)
17. **Do not steer AnyLogic's resource pool with priorities or conditions when one order needs several units or several pools.** Idle units
   can stay blocked. Write the rule as our own function with one waiting list, and keep the pool only for the plain case. (B16, B17)
18. **An extra block in the flow changes the runs, even if nothing waits there**, because events at the same moment change their order. If
   old and new runs must be identical, change settings of existing blocks only. (B18)

19. **Never wait for a process by its name with `pgrep -f`:** the waiting command contains the name itself and waits forever. Use the
   process number (`wait`, `kill -0`) or a finished-marker in a file. (B19)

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
| B8 | 2026-12-20 | First full batch (4 workers): 8 runs were exact copies of another run's output on the same thread (e.g. 166 = 161), 1 run PAUSED at time 0 with no orders. Visible only as arrivals 4–10 sd from demand × 210 d; 2 of the 8 did not even show there | Race in Alpyne: `reset()` sends the configuration, then `lock()` waits for a ready state; the engine is still FINISHED from the previous run, so the wait can return the previous episode's status (or the new one PAUSED at t = 0) | `_reset_and_wait`: record `episode_num` before the reset, accept only episode + 1, FINISHED, t = horizon; poll, else reset again (3 attempts). Data regenerated | Load checks (arrival rate vs demand, duplicate outputs); a full 1-worker batch matched the 4-worker batch on 1,592/1,600 runs, differing exactly on the 8 | Rule 9 |
| B9 | 2026-12-23 | Flood batch stopped after about 100-140 of 800 runs, twice; a third identical batch completed | "500 Server Error" on Alpyne's `/status` while a run was still going; probably the order lists were read while the model was changing them (not proven: the model logs are empty). The exception ended the batch, and the first time a `grep` on the output hid it | `_try`: an HTTP error means "not ready yet", poll again; acceptance rules of B8 unchanged. Batch ends with an error if runs are missing | Completeness check of the output; traceback in the second attempt | Rule 10 |
| B10 | 2026-12-23 | "The '.style' accessor requires jinja2" in a notebook table (the second time), and an older draft was installed over the notebook | `.style` needs a package that is not in the environment; the command that ran the notebook was piped, so its failure did not stop the copy step | Plain table; backup restored; the copy step now depends on the exit code | Full run of the notebook | Rule 11 |
| B11 | 2026-12-27 | Service: a request with `NaN` got "500 Internal Server Error" instead of a rejection | The check rejected the value, but FastAPI puts the rejected value into its error answer, and `NaN` cannot be written as JSON | Own error answer without the value; `allow_inf_nan=False` in the request model; tests for `NaN` and `Infinity` | 4,575 ordinary and extreme requests sent to the service before the commit | Rule 12 |
| B12 | 2026-12-27 | Service: `crew_size` with more than 300 digits got "500 Internal Server Error" | Python accepts whole numbers of any size, but the message formatted them as a decimal number, which overflows | Upper limit of 1,000 for both whole-number inputs (HTTP 422 above it), tests | Review by Antigravity (unusual requests) before the commit | Rule 12 |
| B13 | 2026-12-29 | AWS refused to create the Lambda function: `ValidationException` for the role | The command contained `$ACCOUNT:role/...`. zsh reads `:r` after a variable as an instruction to cut the file extension, so the role became `<account>ole/...` | `${ACCOUNT}:role/...` | Deployment by Antigravity, first try | Rule 13 |
| B14 | 2026-12-30 | Web app: a slider moved quickly two times jumped back, for example from 4.2 to 4.0 orders a day | The examples were a choice that stays selected. Moving a slider had to clear it, and a second quick movement brought the choice back, together with its old values. A first fix (new sliders for every example, but still this choice) made it worse: 44 of 140 checks wrong | The examples are now buttons, and a click makes new sliders with the values of the example. After that the slider and the answer agreed in 36 of 36 quick tries | Repeated test in a real browser before the commit | Rule 14 |
| B15 | 2026-12-30 | Web app: after switching between light and dark several times, the page was built again and again, about 7 times a second, and charts could keep the old colours | The code of the light/dark button started a timer at every call. Streamlit calls it again after every change without stopping the old one, so old timers with outdated information argued with the new one | Only one timer per button. 48 quick switches then needed 52 page builds, all with the right colours | Repeated browser test and a log of both sides, before the commit | Rule 15 |
| B16 | 2027-01-01 | Investment model, rule "small orders may pass": in some runs nothing was shipped after a few days; all four bays held large orders while the fitters had nothing to do | The pool's "request choice condition" was used to skip a request for two fitters while only one was free. The runs suggest that a fitter who has refused a request is not asked again when the second one becomes free | Own function `nextOrder` instead of the pool | `check_model.py`, first export | Rules 16, 17 |
| B17 | 2027-01-01 | Investment model, rule "test stand first": late orders rose from 5 % to 83 % instead of falling. A second version with priorities (stand first, then the fitter) stopped the shop completely, also for the rule "small orders first" | While a request with a higher priority waited, free fitters were kept from the other orders (seen order by order: two fitters free, the next large order started only when the test ended). In the second version the fitters counted as busy although hardly anything was made; the exact reason inside the pool is not known | Own functions `askForFitter`, `nextOrder`, `startWork`, `workDone`; no priorities | `check_model.py`, first and second export | Rules 16, 17 |
| B18 | 2027-01-01 | Investment model, second version: with the default inputs only 2 of 48 runs were the same as in part 1, before it was 48 of 48 | An extra Seize block in front of the test, which every order passed without waiting, changed the order of events at the same moment | No extra block; rules only through settings of the existing blocks | `check_model.py`, second export | Rule 18 |
| B19 | 2027-01-01 | A review stood still for about half an hour although nothing was being calculated | Five commands waited with `until ! pgrep -f <script name>`; each of them contains the name and so found itself and the others | Loops stopped, finished results were intact | List of running processes | Rule 19 |
| B20 | 2027-01-01 | Investment study: 1 of 134,700 runs was an exact copy of the run before it on the same thread (4 + 1, demand level 1.15, seeds 13 and 18) | Same race in Alpyne as B8, rarer form: the answer had the new episode number, FINISHED and the right end time, but the orders of the previous run. Probably the parts of the answer are read at slightly different moments (not proven) | `investment_model._run` compares the arrival times with the previous run of the same model instance and runs again if they are equal; the study stops if two stored runs are equal; the one run replaced | Search for identical results over all runs; 1,500 random runs repeated, all equal to the stored ones | Rule 9 |
