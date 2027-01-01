# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## E1 - step restart (Algorithm 1, Eq. 1), scenarios S3/S4
# MAGIC Two things to check:
# MAGIC 1. a repair starts at the first step that has to run again, and the result matches a clean run
# MAGIC 2. when a checkpoint repair is actually faster than re-running the whole task, and what checkpoints cost when nothing fails
# MAGIC
# MAGIC Task has 4 steps: load -> conform -> validate -> write. Steps 1-3 write staging tables for the batch, step 4 merges into silver.
# MAGIC
# MAGIC Modes:
# MAGIC - `checkpoint` - Algorithm 1. Reads checkpoint state and table versions once per run, then one append-only `DONE` insert per step after the step's output is committed.
# MAGIC - `checkpoint_naive` - what I ran in run 1: `MERGE` for RUNNING and DONE on every step, and version lookups per input/output. Kept to compare.
# MAGIC - `full` - plain notebook rerun from step 1, latest tables, no checkpoints.
# MAGIC
# MAGIC Cases: failure at step 2, 3 or 4, a run with no failure, and three cases for Eq. 1 (`input_refreshed`, `output_modified`, `config_changed`, smallest size only).
# MAGIC Only the repair is timed (or the whole run for `no_failure`), split into work / state / commit.
# MAGIC
# MAGIC Sizes come from the `e1_sizes` widget, one source table per size.

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

import json
import time
from concurrent.futures import ThreadPoolExecutor

dbutils.widgets.text("e1_sizes", "100000,1000000,5000000")
dbutils.widgets.text("e1_timing_reps", "5")
dbutils.widgets.dropdown("e1_include_naive", "yes", ["yes", "no"])
dbutils.widgets.dropdown("e1_parallel_lookups", "yes", ["yes", "no"])
dbutils.widgets.text("e1_run_id", "")
SIZES = sorted(int(s) for s in dbutils.widgets.get("e1_sizes").replace(" ", "").split(",") if s)
TIMING_REPS = int(dbutils.widgets.get("e1_timing_reps"))
MODES = ["checkpoint", "full"] + (["checkpoint_naive"] if dbutils.widgets.get("e1_include_naive") == "yes" else [])
PARALLEL = dbutils.widgets.get("e1_parallel_lookups") == "yes"
# set e1_run_id to resume a run that stopped - trials already saved under that id are skipped.
# needs to sort after older run ids (ISO timestamp)
if dbutils.widgets.get("e1_run_id").strip():
    RUN_TS = dbutils.widgets.get("e1_run_id").strip()
print(f"run_id={RUN_TS} sizes={SIZES} reps={TIMING_REPS} modes={MODES} parallel={PARALLEL}")

# COMMAND ----------

TASK = "e1_orders_conform"
BATCH = f"{BASE_DATES[0]}#1"
BKEY = BASE_DATES[0].replace("-", "")
CUST, SILVER = "e1_customers", "e1_silver_orders"
S1, S2, S3 = f"e1_stg_load_{BKEY}", f"e1_stg_conform_{BKEY}", f"e1_stg_validate_{BKEY}"
CKPT_LEAN = tbl("ops_checkpoint_log")  # append only
RULES = {"load": "v1", "conform": "v1", "validate": {"version": "v1", "high_amount": 500}, "write": "v1"}
SRC = {}  # size -> bronze table, read only


def bronze_for(n):
    return f"e1_src_orders_{n}"


def _gen_e1_orders(n):
    # same as _gen_orders in 00_common (day 0) plus batch_id
    start = 10_000_000
    hh = lambda salt, mod: F.pmod(F.xxhash64(F.col("order_id"), F.lit(salt)), F.lit(mod))
    cat = hh(3, len(CATEGORIES)).cast("int")
    return (spark.range(start, start + n).withColumnRenamed("id", "order_id")
            .withColumn("business_date", F.lit(BASE_DATES[0]).cast("date"))
            .withColumn("customer_id", hh(1, N_CUSTOMERS))
            .withColumn("amount", (hh(2, 100_000) / 100).cast("decimal(12,2)"))
            .withColumn("category", F.element_at(F.array(*[F.lit(c) for c in CATEGORIES]), cat + 1))
            .withColumn("email", F.concat(F.lit("user"), F.col("customer_id").cast("string"), F.lit("@example.com")))
            .withColumn("batch_id", F.lit(BATCH)))


def ensure_sources():
    for n in SIZES:
        name = bronze_for(n)
        if not exists(name) or spark.table(tbl(name)).count() != n:
            drop(name)
            _gen_e1_orders(n).write.saveAsTable(tbl(name))
        SRC[n] = name
    spark.sql(f"""CREATE TABLE IF NOT EXISTS {CKPT_LEAN} (task STRING, batch_id STRING, step INT, run_id STRING,
                  status STRING, pinned STRING, output_version BIGINT, config_hash STRING, ts TIMESTAMP)""")


def src(name, pinned):
    # pinned version for the checkpoint modes, latest for the plain run
    return read_at(name, pinned[name]) if pinned else spark.table(tbl(name))


def step_load(b, bronze, pinned):
    src(bronze, pinned).where(F.col("batch_id") == b).write.mode("overwrite").saveAsTable(tbl(S1))


def step_conform(b, bronze, pinned):
    cust = src(CUST, pinned).select("customer_id", "segment", "region")
    src(S1, pinned).join(cust, "customer_id", "left").write.mode("overwrite").saveAsTable(tbl(S2))


def step_validate(b, bronze, pinned):
    hi = RULES["validate"]["high_amount"]
    (src(S2, pinned)
     .withColumn("is_valid", F.col("customer_id").isNotNull() & (F.col("amount") >= 0))
     .withColumn("amount_band", F.when(F.col("amount") >= hi, "HIGH").otherwise("NORMAL"))
     .write.mode("overwrite").saveAsTable(tbl(S3)))


def step_write(b, bronze, pinned):
    s = src(S3, pinned)
    if not exists(SILVER):
        s.limit(0).write.saveAsTable(tbl(SILVER))
    s.createOrReplaceTempView("e1_src")
    spark.sql(f"""MERGE INTO {tbl(SILVER)} t USING e1_src s ON t.order_id = s.order_id
                  WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")


def steps_for(bronze):  # (step, rules key, inputs, output, fn)
    return [(1, "load", [bronze], S1, step_load),
            (2, "conform", [S1, CUST], S2, step_conform),
            (3, "validate", [S2], S3, step_validate),
            (4, "write", [S3], SILVER, step_write)]

# COMMAND ----------

# checkpoint store for mode "checkpoint"
def version_or_none(name):
    try:
        return spark.sql(f"DESCRIBE HISTORY {tbl(name)} LIMIT 1").select("version").first()[0]
    except Exception:
        return None  # table not there yet


def versions_of(names):
    names = sorted(set(names))
    if PARALLEL:
        try:
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                return dict(zip(names, pool.map(version_or_none, names)))
        except Exception:
            pass
    return {n: version_or_none(n) for n in names}


def ckpt_latest(task, b):
    rows = spark.sql(f"""
        SELECT step, pinned, output_version, config_hash FROM {CKPT_LEAN}
        WHERE task = '{task}' AND batch_id = '{b}' AND status = 'DONE'
        QUALIFY row_number() OVER (PARTITION BY step ORDER BY ts DESC) = 1""").collect()
    return {r["step"]: {"status": DONE, "pinned": json.loads(r["pinned"]), "output_version": r["output_version"],
                        "config_hash": r["config_hash"]} for r in rows}


def ckpt_done(task, b, step, run_id, pinned, output_version, h):
    spark.sql(f"""INSERT INTO {CKPT_LEAN} VALUES ('{task}', '{b}', {step}, '{run_id}', 'DONE',
                  '{json.dumps(pinned)}', {int(output_version)}, '{h}', current_timestamp())""")


def ckpt_clear(task):
    spark.sql(f"DELETE FROM {CKPT_LEAN} WHERE task = '{task}'")
    ckpt_reset(task)  # old store, used by checkpoint_naive

# COMMAND ----------

# each runner returns (steps executed, timings)
def run_checkpoint(b, bronze, fail_at=None):
    steps = steps_for(bronze)
    t = {"state": 0.0, "work": 0.0, "commit": 0.0, "work_by_step": {}}
    t0 = time.perf_counter()
    run_id = new_run_id()
    state = ckpt_latest(TASK, b)
    versions = versions_of([x for s in steps for x in s[2] + [s[3]]])
    t["state"] += time.perf_counter() - t0
    executed, rerun = [], False
    for i, key, inputs, output, fn in steps:
        t1 = time.perf_counter()
        h_now = config_hash(RULES[key])
        st = state.get(i, {})
        current = {x: versions[x] for x in inputs}
        missing = versions.get(output) is None or any(v is None for v in current.values())
        skip = (not rerun) and not missing and not must_run(st.get("status"), st.get("pinned"), current,
                                                            st.get("output_version"), versions.get(output),
                                                            st.get("config_hash"), h_now)
        t["state"] += time.perf_counter() - t1
        if skip:
            continue
        rerun = True
        if fail_at == i:
            raise InjectedFailure(f"injected failure at step {i}")
        t2 = time.perf_counter()
        fn(b, bronze, current)  # output first
        t3 = time.perf_counter()
        versions[output] = version_or_none(output)
        ckpt_done(TASK, b, i, run_id, current, versions[output], h_now)  # then checkpoint
        t4 = time.perf_counter()
        t["work"] += t3 - t2
        t["work_by_step"][i] = t3 - t2
        t["commit"] += t4 - t3
        executed.append(i)
    t["total"] = time.perf_counter() - t0
    return executed, t


def run_checkpoint_naive(b, bronze, fail_at=None):
    # same as run 1
    steps = steps_for(bronze)
    t = {"state": 0.0, "work": 0.0, "commit": 0.0, "work_by_step": {}}
    t0 = time.perf_counter()
    run_id = new_run_id()
    state = ckpt_read(TASK, b)
    t["state"] += time.perf_counter() - t0
    executed, rerun = [], False
    for i, key, inputs, output, fn in steps:
        t1 = time.perf_counter()
        current = {x: table_version(x) for x in inputs}
        h_now = config_hash(RULES[key])
        st = state.get(i, {})
        out_now = table_version(output) if exists(output) else None
        skip = (not rerun) and not must_run(st.get("status"), st.get("pinned"), current,
                                            st.get("output_version"), out_now, st.get("fingerprint"), h_now)
        t["state"] += time.perf_counter() - t1
        if skip:
            continue
        rerun = True
        t2 = time.perf_counter()
        ckpt_write(TASK, b, i, RUNNING, run_id, current)
        if fail_at == i:
            ckpt_write(TASK, b, i, FAILED, run_id, current)
            raise InjectedFailure(f"injected failure at step {i}")
        t3 = time.perf_counter()
        fn(b, bronze, current)
        t4 = time.perf_counter()
        ckpt_write(TASK, b, i, DONE, run_id, current, table_version(output), h_now)
        t5 = time.perf_counter()
        t["work"] += t4 - t3
        t["work_by_step"][i] = t4 - t3
        t["commit"] += (t3 - t2) + (t5 - t4)
        executed.append(i)
    t["total"] = time.perf_counter() - t0
    return executed, t


def run_full(b, bronze, fail_at=None):
    t = {"state": 0.0, "work": 0.0, "commit": 0.0, "work_by_step": {}}
    t0 = time.perf_counter()
    executed = []
    for i, key, inputs, output, fn in steps_for(bronze):
        if fail_at == i:
            raise InjectedFailure(f"injected failure at step {i}")
        t2 = time.perf_counter()
        fn(b, bronze, None)
        t["work_by_step"][i] = time.perf_counter() - t2
        t["work"] += t["work_by_step"][i]
        executed.append(i)
    t["total"] = time.perf_counter() - t0
    return executed, t


RUNNERS = {"checkpoint": run_checkpoint, "checkpoint_naive": run_checkpoint_naive, "full": run_full}

# COMMAND ----------

# case -> (step that fails, steps a checkpoint repair should run)
CASES = {
    "fail_at_2": (2, [2, 3, 4]), "fail_at_3": (3, [3, 4]), "fail_at_4": (4, [4]),
    "no_failure": (None, [1, 2, 3, 4]),
    "input_refreshed": (4, [2, 3, 4]), "output_modified": (4, [2, 3, 4]), "config_changed": (4, [3, 4]),
}
TIMING_CASES = ["fail_at_2", "fail_at_3", "fail_at_4", "no_failure"]
INVALIDATION_CASES = ["input_refreshed", "output_modified", "config_changed"]  # smallest size only


def reset_state():
    drop(S1, S2, S3, SILVER)
    base_customers(0).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl(CUST))
    RULES["validate"] = {"version": "v1", "high_amount": 500}
    ckpt_clear(TASK)


def apply_change(case_name):
    # what changes between the failed run and the repair
    if case_name == "input_refreshed":  # customers reloaded (input of step 2)
        base_customers(1).write.mode("overwrite").saveAsTable(tbl(CUST))
    elif case_name == "output_modified":  # someone updates step 2's output
        spark.sql(f"UPDATE {tbl(S2)} SET segment = 'UNKNOWN' WHERE customer_id % 50 = 0")
    elif case_name == "config_changed":  # new rules for step 3
        RULES["validate"] = {"version": "v2", "high_amount": 750}


CLEAN = {}  # (size, variant) -> fingerprint of a clean run


def clean_fingerprint(n, case_name):
    variant = {"input_refreshed": "customers_v1", "config_changed": "rules_v2"}.get(case_name, "base")
    if (n, variant) not in CLEAN:
        reset_state()
        if variant == "customers_v1":
            apply_change("input_refreshed")
        if variant == "rules_v2":
            apply_change("config_changed")
        run_full(BATCH, SRC[n])
        CLEAN[(n, variant)] = fingerprint(SILVER)
    return CLEAN[(n, variant)]


def run_trial(n, case_name, mode, rep, pos, warm):
    k, expected_ckpt = CASES[case_name]
    clean_fp = clean_fingerprint(n, case_name)
    reset_state()
    runner = RUNNERS[mode]
    if k is not None:
        try:
            runner(BATCH, SRC[n], fail_at=k)  # not timed
        except InjectedFailure:
            pass
        apply_change(case_name)
    executed, t = runner(BATCH, SRC[n])  # timed
    equal = fingerprint(SILVER) == clean_fp
    expected = [1, 2, 3, 4] if mode == "full" else expected_ckpt
    metrics = {
        "rows_per_delivery": n, "steps_rerun": len(executed),
        "first_step_rerun": executed[0] if executed else 0,
        "repair_seconds": t["total"], "work_seconds": t["work"], "state_seconds": t["state"],
        "commit_seconds": t["commit"],
        "output_equals_clean": equal, "expected_steps_rerun": len(expected),
        "steps_as_expected": executed == expected, "run_position": pos, "warm_up_seconds": warm,
    }
    metrics.update({f"work_step_{i}_seconds": s for i, s in t["work_by_step"].items()})
    record("E1", f"{case_name}@{n}", mode, rep, metrics, detail={"executed": executed, "expected": expected})
    print(f"n={n:>9,} rep {rep} #{pos:2d} {case_name:16s} {mode:17s} steps {executed} "
          f"total {t['total']:6.1f}s = work {t['work']:5.1f} + state {t['state']:5.1f} + commit {t['commit']:5.1f}"
          f"  equal={equal}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run
# MAGIC Per size and rep: warm-up, then every (case, mode) in shuffled order (seeded).

# COMMAND ----------

ensure_sources()
done = {(r["case_name"], r["mode"], r["repetition"]) for r in spark.table(RESULTS)
        .where(f"experiment = 'E1' AND run_ts = '{RUN_TS}' AND metric = 'repair_seconds'")
        .select("case_name", "mode", "repetition").collect()}
trial_plan = []
for n in SIZES:
    cases = TIMING_CASES + (INVALIDATION_CASES if n == SIZES[0] else [])
    for rep in range(TIMING_REPS):
        trial_plan.append((n, rep, shuffled([(c, m) for c in cases for m in MODES], seed=2000 + 31 * rep + n % 997)))
total = sum(len(p) for _, _, p in trial_plan)
print(f"{total} trials, {len(done)} already done")

for n, rep, order in trial_plan:
    todo = [(pos, c, m) for pos, (c, m) in enumerate(order) if (f"{c}@{n}", m, rep) not in done]
    if not todo:
        continue
    t_start = time.perf_counter()
    for t in (CKPT_LEAN, CKPT):  # compact both stores, not timed
        spark.sql(f"OPTIMIZE {t}")
    warm = warm_up()
    for pos, case_name, mode in todo:
        run_trial(n, case_name, mode, rep, pos, warm)
    print(f"size {n:,} rep {rep}: {len(todo)} trials, {(time.perf_counter() - t_start) / 60:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results

# COMMAND ----------

res = (spark.table(RESULTS).where(f"experiment = 'E1' AND run_ts = '{RUN_TS}'")
       .withColumn("case", F.split("case_name", "@")[0])
       .withColumn("rows", F.split("case_name", "@")[1].cast("long")))
display(res.where("metric IN ('repair_seconds','work_seconds','state_seconds','commit_seconds','steps_rerun')")
        .groupBy("rows", "case", "mode", "metric")
        .agg(F.expr("percentile(value, 0.5)").alias("median"), F.min("value").alias("min"),
             F.max("value").alias("max"), F.count("*").alias("runs"))
        .orderBy("rows", "case", "metric", "mode"))

# COMMAND ----------

# saved = median(full) - median(checkpoint), > 0 means checkpoint was faster
med = (res.where("metric = 'repair_seconds'").groupBy("rows", "case", "mode")
       .agg(F.expr("percentile(value, 0.5)").alias("median_s")).toPandas()
       .pivot_table(index=["rows", "case"], columns="mode", values="median_s"))
for m in [c for c in med.columns if c.startswith("checkpoint")]:
    med[f"saved_by_{m}"] = med["full"] - med[m]
display(med.reset_index())

# COMMAND ----------

display(spark.sql(f"""
  SELECT COUNT(DISTINCT case_name, mode, repetition) AS trials,
         COUNT_IF(metric = 'steps_as_expected' AND value = 1) AS correct_steps,
         COUNT_IF(metric = 'output_equals_clean' AND value = 1) AS correct_outputs
  FROM {RESULTS} WHERE experiment = 'E1' AND run_ts = '{RUN_TS}'"""))
