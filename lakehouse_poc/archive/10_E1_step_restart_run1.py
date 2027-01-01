# Databricks notebook source
# MAGIC %md
# MAGIC ## E1 - step restart, run 1 (archived, don't import)
# MAGIC The version used for run 1, kept for reference. Replaced by `10_E1_step_restart`.
# MAGIC
# MAGIC 4 steps (load -> conform -> validate -> write), each step pins its input versions and writes a staging table for the batch.
# MAGIC Checkpoint per step: input versions, output version, config hash. Failure at the start of step k, then repaired with:
# MAGIC - `checkpoint` - Algorithm 1, skip completed steps unless Eq. 1 says run
# MAGIC - `full` - rerun everything from step 1
# MAGIC
# MAGIC | case | between failure and repair | checkpoint should rerun |
# MAGIC |---|---|---|
# MAGIC | `fail_at_2/3/4` | nothing | k..4 |
# MAGIC | `input_refreshed` | customers reloaded (input of step 2) | 2..4 |
# MAGIC | `output_modified` | step 2 output changed outside the task | 2..4 |
# MAGIC | `config_changed` | new rules for step 3 | 3..4 |
# MAGIC
# MAGIC Warm-up per rep, shuffled order (seeded). Repaired output has to match a clean run.

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

TASK = "e1_orders_conform"
BRONZE, CUST, SILVER = "e1_bronze_orders", "e1_customers", "e1_silver_orders"
BATCH = f"{BASE_DATES[0]}#1"
BKEY = BASE_DATES[0].replace("-", "")
S1, S2, S3 = f"e1_stg_load_{BKEY}", f"e1_stg_conform_{BKEY}", f"e1_stg_validate_{BKEY}"
RULES = {"load": "v1", "conform": "v1", "validate": {"version": "v1", "high_amount": 500}, "write": "v1"}


def step_load(b, pinned):
    read_at(BRONZE, pinned[BRONZE]).where(F.col("batch_id") == b).write.mode("overwrite").saveAsTable(tbl(S1))


def step_conform(b, pinned):
    cust = read_at(CUST, pinned[CUST]).select("customer_id", "segment", "region")
    read_at(S1, pinned[S1]).join(cust, "customer_id", "left").write.mode("overwrite").saveAsTable(tbl(S2))


def step_validate(b, pinned):
    hi = RULES["validate"]["high_amount"]
    (read_at(S2, pinned[S2])
     .withColumn("is_valid", F.col("customer_id").isNotNull() & (F.col("amount") >= 0))
     .withColumn("amount_band", F.when(F.col("amount") >= hi, "HIGH").otherwise("NORMAL"))
     .write.mode("overwrite").saveAsTable(tbl(S3)))


def step_write(b, pinned):
    src = read_at(S3, pinned[S3])
    if not exists(SILVER):
        src.limit(0).write.saveAsTable(tbl(SILVER))
    src.createOrReplaceTempView("e1_src")
    spark.sql(f"""MERGE INTO {tbl(SILVER)} t USING e1_src s ON t.order_id = s.order_id
                  WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")


STEPS = [  # (step, rules key, inputs, output, fn)
    (1, "load", [BRONZE], S1, step_load),
    (2, "conform", [S1, CUST], S2, step_conform),
    (3, "validate", [S2], S3, step_validate),
    (4, "write", [S3], SILVER, step_write),
]


def run_task(b, mode, fail_at=None):
    # mode "checkpoint" = Algorithm 1, "full" = run everything. returns (steps, seconds)
    run_id, executed, t0 = new_run_id(), [], time.time()
    state = ckpt_read(TASK, b) if mode == "checkpoint" else {}
    rerun = False
    for i, key, inputs, output, fn in STEPS:
        current = {t: table_version(t) for t in inputs}
        h_now = config_hash(RULES[key])
        st = state.get(i, {})
        out_now = table_version(output) if exists(output) else None
        if mode == "checkpoint" and not rerun and not must_run(
                st.get("status"), st.get("pinned"), current,
                st.get("output_version"), out_now, st.get("fingerprint"), h_now):
            continue
        rerun = True
        pinned = current
        if mode == "checkpoint":
            ckpt_write(TASK, b, i, RUNNING, run_id, pinned)
        if fail_at == i:
            if mode == "checkpoint":
                ckpt_write(TASK, b, i, FAILED, run_id, pinned)
            raise InjectedFailure(f"injected failure at step {i}")
        fn(b, pinned)  # output first
        if mode == "checkpoint":  # then checkpoint
            ckpt_write(TASK, b, i, DONE, run_id, pinned, table_version(output), h_now)
        executed.append(i)
    return executed, time.time() - t0


def setup():
    drop(BRONZE, CUST, S1, S2, S3, SILVER)
    ckpt_reset(TASK)
    RULES["validate"] = {"version": "v1", "high_amount": 500}
    base_orders(0).withColumn("batch_id", F.lit(BATCH)).write.saveAsTable(tbl(BRONZE))
    base_customers(0).write.saveAsTable(tbl(CUST))


def between_failure_and_repair(case_name):
    if case_name == "input_refreshed":  # another process refreshes an input of step 2
        base_customers(1).write.mode("overwrite").saveAsTable(tbl(CUST))
    elif case_name == "output_modified":  # step 2's staging output is changed outside the task
        spark.sql(f"UPDATE {tbl(S2)} SET segment = 'UNKNOWN' WHERE customer_id % 50 = 0")
    elif case_name == "config_changed":  # a new release changes step 3's rules
        RULES["validate"] = {"version": "v2", "high_amount": 750}


# COMMAND ----------

CASES = {  # case -> (failing step, expected steps re-run by the checkpoint repair)
    "fail_at_2": (2, [2, 3, 4]), "fail_at_3": (3, [3, 4]), "fail_at_4": (4, [4]),
    "input_refreshed": (4, [2, 3, 4]), "output_modified": (4, [2, 3, 4]), "config_changed": (4, [3, 4]),
}
for rep in range(REPETITIONS):
    warm = warm_up()
    order = shuffled([(c, m) for c in CASES for m in ("checkpoint", "full")], seed=1000 + rep)
    for pos, (case_name, mode) in enumerate(order):
        k, expected_ckpt = CASES[case_name]
        setup()
        try:
            run_task(BATCH, mode, fail_at=k)
        except InjectedFailure:
            pass
        between_failure_and_repair(case_name)
        executed, secs = run_task(BATCH, mode)  # repair
        fp_repaired = fingerprint(SILVER)
        # clean run with the same inputs/rules to compare against
        drop(S1, S2, S3, SILVER)
        ckpt_reset(TASK)
        _, clean_secs = run_task(BATCH, "full")
        fp_clean = fingerprint(SILVER)
        expected = expected_ckpt if mode == "checkpoint" else [1, 2, 3, 4]
        record("E1", case_name, mode, rep, {
            "steps_rerun": len(executed),
            "first_step_rerun": executed[0] if executed else 0,
            "repair_seconds": secs,
            "clean_full_seconds": clean_secs,
            "output_equals_clean": fp_repaired == fp_clean,
            "expected_steps_rerun": len(expected),
            "steps_as_expected": executed == expected,
            "run_position": pos,
            "warm_up_seconds": warm,
        }, detail={"executed": executed, "expected": expected})
        print(f"rep {rep} #{pos:2d} {case_name:16s} {mode:10s} steps {executed} "
              f"{secs:6.1f}s (clean {clean_secs:6.1f}s) equal={fp_repaired == fp_clean}")

# COMMAND ----------

display(spark.sql(f"""
  SELECT case_name, mode, metric, percentile_approx(value, 0.5) AS median, min(value) AS min, max(value) AS max, count(*) AS runs
  FROM {RESULTS} WHERE experiment = 'E1' AND run_ts = '{RUN_TS}'
  GROUP BY ALL ORDER BY case_name, mode, metric"""))
