# Lakehouse PoC notebooks

Notebooks for the experiments in the paper (E1-E4, plus E1b). Synthetic data only. Tested on Databricks Free Edition with serverless compute.

| notebook | what |
|---|---|
| `00_common` | widgets, shared dataset, helpers (run by the others) |
| `01_logic` | decision rules in plain Python (Eq. 1-4, Algorithms 1-2, watchdog) |
| `10_E1_step_restart` | E1 step restart: correctness and cost |
| `15_E1b_slow_source` | E1b step restart when the early steps are slow (simulated slow source) |
| `20_E2_commit_ordering` | E2 commit order, replay, reprocessing |
| `30_E3_release_policy` | E3 release policy, publication, watchdog |
| `40_E4_inline_quality` | E4 in-line data quality |
| `90_summary` | checks every run against the expected results |
| `95_figures_tables` | figures, LaTeX tables, CSV |

`archive/` has the E1 notebook used for run 1 (don't import it). `tests/` runs the logic and control flow locally without Spark.

## Changes for run 3

- New `15_E1b_slow_source`. Same 4-step task as E1, but step 1 waits 120 s and step 2 waits 60 s, like a slow source system and a slow lookup (3 min in total, widget `e1b_wait_s`). The wait is a `time.sleep`, so it is simulated and has to be reported that way. It shows how much a repair saves when the expensive work is before the failed step, and checks Eq. 5 against new data.
- 90 checks E1b (steps as expected, full rerun runs 4 steps, output equals a clean run).
- 95 adds `fig_e1b_saving`, a LaTeX table `tab:res_e1b` with the Eq. 5 prediction, and `e1b_summary.csv`.
- Default schema is now `lakehouse_poc_v3`, so run 2 stays as it is.

## Changes since run 1

- E1 rewritten. In run 1 the checkpoint repair was slower than a full rerun. The cause was the checkpoint bookkeeping: two `MERGE` commits per step plus repeated version lookups, on steps that only took 1-2 s of real work. The new version reads state and versions once per run and writes one append-only `DONE` row per step. The run-1 logic is still there as mode `checkpoint_naive` so both can be compared. There are now 3 sizes (100k, 1M, 5M orders), a `no_failure` case, and the time is split into work / state / commit. A stopped run can be resumed.
- E2: a failure in any mode other than `append_idempotent` now stops the notebook.
- E3: the transaction case checks that the first block failed because of the injected error.
- E4: the Spark row split is compared with the reference rule on all rows (was a 2,000-row sample). Gold exposure is measured on the gold table.
- 90/95: checks and outputs updated for the above. Medians are exact (`percentile`, not `percentile_approx`).
- Default schema was changed to `lakehouse_poc_v2` for run 2, so run 1 stayed as it was.

## How to run

1. Import every `.py` file except `archive/` and `tests/` into one workspace folder. Keep the names (`%run ./00_common`). Attach to Serverless.
2. Widgets: the defaults are fine. Check every notebook uses the same values: `catalog` = `workspace`, `schema` = `lakehouse_poc_v3`, `rows` = `100000`, `repetitions` = `3`, `rebuild_dataset` = `no`.
3. E1 test run (10-20 min, 21 trials). Open `10_E1_step_restart`, run the first 3 cells so the widgets show up, then set:
   - `e1_sizes` = `100000`
   - `e1_timing_reps` = `1`
   - `e1_include_naive` = `yes`, `e1_parallel_lookups` = `yes`
   - `e1_run_id` = `2026-12-29T00:00:00+00:00-test`

   Run all. Every line should end with `equal=True`, and in the last table `correct_steps` and `correct_outputs` should equal `trials`. If not, stop there.
4. E1 full run (225 trials, about 2-4 h). Set `e1_sizes` = `100000,1000000,5000000`, `e1_timing_reps` = `5`, `e1_run_id` = `2026-12-30T00:00:00+00:00` and run all. The run id has to sort after the test id (it's compared as text).
5. If it stops (timeout, quota), run it again with the same `e1_run_id`. Trials already saved are skipped. You can also do one size per session the same way.
6. Not enough compute for the full E1: use `e1_timing_reps` = `3` or `e1_include_naive` = `no`, and note which one you used.
7. Run `15_E1b_slow_source` (about 75 min). Defaults: `e1b_rows` = `100000`, `e1b_wait_s` = `120,60,0,0`, `e1b_reps` = `3`. Leave `e1b_run_id` empty; if it stops, set it to the `run_id` printed in the first cell and run again. Every line should end with `equal=True`.
8. Run `20_E2_commit_ordering`, `30_E3_release_policy`, `40_E4_inline_quality` (any order).
9. Run `90_summary`. Everything should be `PASS`, apart from `NOT_AVAILABLE` for a feature the workspace doesn't have (E3 transaction case needs catalog commits).
10. Run `95_figures_tables`. Output goes to Catalog > workspace > lakehouse_poc_v3 > Volumes > poc_outputs:
   - `fig_e1_saving`, `fig_e1b_saving`, `fig_e2_commit`, `fig_e4_quality` (.pdf and .png)
   - `tables_results.tex`
   - `results_long.csv`, `e1_summary.csv`, `e1b_summary.csv`

Send back the whole `poc_outputs` folder (or at least the CSVs and `tables_results.tex`).

Total time: E1 2-4 h, E1b about 75 min, E2-E4 about 30 min, 90/95 a few minutes.

## Expected results (set before running)

| scenario | expected | notebook |
|---|---|---|
| S1 | late / missing feeds flagged at the due time and the cutoff, no job needed | E3 |
| S2 | MERGE, batch-scoped overwrite and idempotent append give the clean output after a crash between the two commits; plain append duplicates the batch; checkpoint-first loses it | E2 |
| S3 | checkpoint repair reruns only the steps from the failed one on, at every size | E1 |
| S3 (E1b) | with slow early steps, the checkpoint repair still reruns only the steps from the failed one on; the time saved is close to Eq. 5 with the E1 coefficients | E1b |
| S4 | refreshed input, output changed outside the task, or new rules make the affected steps rerun | E1 |
| S5 | batch with more than 5% unfixable error rows, or a critical violation, stops before any write | E4 |
| S6 | bad rows quarantined, counts balance, corrected rows revalidated, no bad row in silver or gold | E4 |
| S7 | missing mandatory feed holds the product, last known-good release stays | E3 |
| S8 | missing optional feed gives a labelled partial release (carry forward or exclude), then a full release when it arrives | E3 |
| S9 | replayed older batch doesn't overwrite newer rows, watermark doesn't go back | E2 |
| S10 | failure between the two product tables: pinned reads stay consistent, rerun finishes the release from the staged versions | E3 |

E1 timing has no expected winner. A checkpoint repair only saves time when the skipped work costs more than reading and writing the checkpoint state. The run shows where that point is, and what checkpoints cost when nothing fails.

## Local tests

```
python3 tests/test_logic.py
python3 tests/test_e1_flow.py
python3 tests/test_e1b_flow.py
python3 tests/test_e2_flow.py
python3 tests/test_e3_flow.py
python3 tests/test_figures.py
```

They use fake tables and made-up numbers to check the logic, control flow and table/figure output. The Spark code itself only runs on Databricks.

## Notes

- HTML exports of the notebooks include the workspace ID. Share the `.py` files and CSVs instead.
- Clean up: `DROP SCHEMA workspace.lakehouse_poc_v3 CASCADE` (and `lakehouse_poc_v2` once the paper is done)
