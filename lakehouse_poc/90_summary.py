# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## Summary + checks
# MAGIC Takes the latest run of each experiment from `poc_results` and checks every run against the expected responses from the scenario table in the paper (written before running).
# MAGIC Checks are saved to `poc_checks`, used by `95_figures_tables`.

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

import pandas as pd

res = spark.table(RESULTS)
latest = res.groupBy("experiment").agg(F.max("run_ts").alias("run_ts"))
res = res.join(latest, ["experiment", "run_ts"])
wide = (res.groupBy("experiment", "case_name", "mode", "repetition")
           .pivot("metric").agg(F.first("value")).toPandas())
print("runs used:", latest.toPandas().to_dict("records"))

# COMMAND ----------

def check(rows, scenario, label, predicate):
    sub = rows.copy()
    ok = sub.apply(predicate, axis=1) if len(sub) else pd.Series(dtype=bool)
    return {"scenario": scenario, "check": label, "runs": int(len(sub)), "passed": int(ok.sum()) if len(sub) else 0}


def g(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v] if not isinstance(v, (list, tuple, set)) else df[df[k].isin(v)]
    return df


checks = []
e1, e2, e3, e4 = (g(wide, experiment=x) for x in ("E1", "E2", "E3", "E4"))

if len(e1):
    checks.append(check(g(e1, mode=["checkpoint", "checkpoint_naive"]), "S3/S4",
                        "checkpoint repair re-runs exactly the expected steps (failure, refreshed input, modified output, new rules)",
                        lambda r: r.steps_as_expected == 1))
    checks.append(check(g(e1, mode="full"), "baseline", "full rerun re-executes all four steps",
                        lambda r: r.steps_rerun == 4))
    checks.append(check(e1, "S3/S4", "repaired output equals a clean run", lambda r: r.output_equals_clean == 1))

e1b = g(wide, experiment="E1b")
if len(e1b):
    checks.append(check(g(e1b, mode="checkpoint"), "S3 (E1b)",
                        "slow early steps: checkpoint repair re-runs exactly the expected steps",
                        lambda r: r.steps_as_expected == 1))
    checks.append(check(g(e1b, mode="full"), "baseline (E1b)", "full rerun re-executes all four steps",
                        lambda r: r.steps_rerun == 4))
    checks.append(check(e1b, "S3 (E1b)", "repaired output equals a clean run", lambda r: r.output_equals_clean == 1))

if len(e2):
    crash = g(e2, case_name="crash_between_commits")
    ok = crash[crash["error"] != 1] if "error" in crash else crash
    checks.append(check(g(ok, mode=["append_idempotent", "merge", "scoped_overwrite"]), "S2",
                        "no duplicate or missing rows; output equals clean",
                        lambda r: r.duplicate_rows == 0 and r.missing_rows == 0 and r.output_equals_clean == 1))
    checks.append(check(g(ok, mode="append"), "S2 baseline", "plain append duplicates the crashed batch",
                        lambda r: r.duplicate_rows > 0))
    checks.append(check(g(ok, mode="checkpoint_first"), "S2 baseline", "checkpoint-first loses the crashed batch",
                        lambda r: r.missing_rows > 0))
    if "error" in crash and (crash["error"] == 1).any():
        checks.append({"scenario": "S2", "check": "modes not available in this workspace: "
                       + ", ".join(sorted(set(crash[crash["error"] == 1]["mode"]))), "runs": 0, "passed": 0})
    rp = g(e2, case_name="replay_older_batch")
    checks.append(check(g(rp, mode="merge_seq_guard"), "S9", "replayed older batch overwrites nothing; watermark stays",
                        lambda r: r.overwritten_newer_rows == 0 and r.watermark_moved_back == 0))
    checks.append(check(g(rp, mode="merge_plain"), "S9 baseline", "plain MERGE lets the older batch overwrite newer rows",
                        lambda r: r.overwritten_newer_rows > 0))
    ci = g(e2, case_name="changed_input")
    checks.append(check(g(ci, mode=["merge_with_delete", "scoped_overwrite"]), "V-D",
                        "reprocessing with a corrected input equals a clean load", lambda r: r.output_equals_clean == 1))
    checks.append(check(g(ci, mode="merge_plain"), "V-D baseline", "plain MERGE leaves removed rows behind",
                        lambda r: r.stale_rows > 0))

if len(e3):
    pol = g(e3, mode="policy", case_name=list(set(e3["case_name"]) - {"crash_during_publication", "transactional"}))
    checks.append(check(pol, "S7/S8", "final state, first release tick and re-release as expected",
                        lambda r: r.final_state == r.expected_final_state
                        and r.first_release_tick == r.expected_first_release_tick
                        and r.rereleased == r.expected_rereleased))
    checks.append(check(g(pol, case_name=["mandatory_missing", "partial_approval_refused"]), "S7",
                        "held product keeps the last known-good release", lambda r: r.lkg_preserved == 1))
    checks.append(check(g(pol, case_name="optional_missing"), "S8", "carry forward: last released data used and labelled",
                        lambda r: r.promotions_carried == 1 and r.discounted_values_empty == 0))
    checks.append(check(g(pol, case_name="optional_missing_exclude"), "S8", "exclude: values from the feed left empty and labelled",
                        lambda r: r.promotions_excluded == 1 and r.discounted_values_empty == 1))
    checks.append(check(g(e3, mode="clock", case_name=["optional_late", "optional_missing", "mandatory_late_in_window",
                                                         "mandatory_missing", "partial_approval_refused"]),
                        "baseline", "clock-driven publish mixes business dates", lambda r: r.mixed_business_dates == 1))
    checks.append(check(g(pol, case_name=["optional_late", "mandatory_missing"]), "S1",
                        "watchdog flags a late feed at its due time, without a job", lambda r: r.watchdog_late_at_due >= 1))
    checks.append(check(g(pol, case_name="mandatory_missing"), "S1",
                        "watchdog flags the missing feed at the cutoff", lambda r: r.watchdog_missing_at_cutoff >= 1))
    cr = g(e3, case_name="crash_during_publication")
    checks.append(check(cr, "S10", "registry keeps the previous release and pinned reads stay consistent",
                        lambda r: r.registry_shows_previous_release == 1 and r.pinned_read_consistent == 1))
    checks.append(check(cr, "S10", "rerun publishes from the staged versions and completes the release",
                        lambda r: r.recovered_release_is_cycle == 1 and r.tables_consistent_after_recovery == 1
                        and r.staged_versions_reused == 1))
    checks.append(check(cr, "S10 limit", "latest-version readers saw a mixed product before recovery (expected limit)",
                        lambda r: r.latest_read_mixed_before_recovery == 1))
    tx = g(e3, case_name="transactional")
    if len(tx) and "error" in tx and (tx["error"] == 1).all():
        checks.append({"scenario": "VI-H", "check": "multi-table transactions not available in this workspace",
                       "runs": int(len(tx)), "passed": 0})
    elif len(tx):
        checks.append(check(tx[tx["error"] != 1], "VI-H",
                            "transaction fails for the injected reason, rolls back and commits both tables together",
                            lambda r: r.failure_was_injected == 1 and r.rolled_back_together == 1
                            and r.committed_together == 1))

if len(e4):
    inl = g(e4, mode="inline")
    checks.append(check(inl, "S5", "batch stopped exactly when expected", lambda r: r.batch_failed == r.expected_batch_failed))
    checks.append(check(inl, "S5/S6", "no bad row reaches silver or gold (gold measured on the gold table)",
                        lambda r: r.bad_rows_in_silver == 0 and r.bad_rows_reaching_gold == 0))
    checks.append(check(g(inl, batch_failed=0), "S6", "counts balance (Eq. 3)", lambda r: r.balance_ok == 1))
    checks.append(check(inl, "S6", "Spark split agrees with the reference rule", lambda r: r.crosscheck_mismatches == 0))
    checks.append(check(g(e4, mode="posthoc", case_name=["r_2", "r_10", "r_30", "r_40", "critical"]), "baseline",
                        "checks after the write let bad rows into silver and gold",
                        lambda r: r.bad_rows_in_silver > 0 and r.bad_rows_reaching_gold > 0))

# an experiment that didn't run should show up as a failed check, not just be missing
for name in ("E1", "E1b", "E2", "E3", "E4"):
    if not len(g(wide, experiment=name)):
        checks.append({"scenario": name, "check": "experiment missing", "runs": 0, "passed": 0})

checks_df = pd.DataFrame(checks)
# 0 runs is not a pass
checks_df["all_passed"] = (checks_df["runs"] > 0) & (checks_df["runs"] == checks_df["passed"])
checks_df["status"] = checks_df.apply(lambda row: "NOT_AVAILABLE" if "not available" in row["check"]
                                      else ("PASS" if row["all_passed"] else "FAIL_OR_MISSING"), axis=1)
spark.createDataFrame(checks_df.astype({"runs": int, "passed": int})).write.mode("overwrite").saveAsTable(tbl("poc_checks"))
display(checks_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## All metrics (median / min / max over reps)

# COMMAND ----------

display(res.groupBy("experiment", "case_name", "mode", "metric")
           .agg(F.expr("percentile(value, 0.5)").alias("median"), F.min("value").alias("min"),
                F.max("value").alias("max"), F.count("*").alias("runs"))
           .where(~F.col("metric").startswith("expected"))
           .orderBy("experiment", "case_name", "mode", "metric"))
