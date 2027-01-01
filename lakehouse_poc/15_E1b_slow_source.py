# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## E1b - step restart when the early steps are expensive
# MAGIC E1 showed the skip rule works, but the task was small: steps 1-3 took a few seconds and the last step (the MERGE) was the expensive one, so a repair had little to skip.
# MAGIC In real pipelines the expensive part is often at the start: an extract from a slow database, an API with rate limits, an enrichment lookup.
# MAGIC
# MAGIC Same 4-step task as E1 (load -> conform -> validate -> write), with one change:
# MAGIC - step 1 (extract) waits `e1b_wait_s[0]` seconds, like a slow source system
# MAGIC - step 2 (conform) waits `e1b_wait_s[1]` seconds, like a slow lookup service
# MAGIC
# MAGIC The wait is simulated with `time.sleep`, it is not real compute. That is on purpose: it gives the early steps a known cost, so the result can be checked against Eq. 5 (the cost model in Section XI-D, fitted on E1).
# MAGIC
# MAGIC Modes: `checkpoint` (Algorithm 1, same code as E1) and `full` (plain rerun from step 1). Cases: failure at step 2, 3 or 4, and a run with no failure.
# MAGIC Only the repair is timed (or the whole run for `no_failure`). For `full` the failed run before the repair is skipped, it doesn't change what a full rerun does.

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

import json
import time
from concurrent.futures import ThreadPoolExecutor

dbutils.widgets.text("e1b_rows", "100000")
dbutils.widgets.text("e1b_wait_s", "120,60,0,0")  # 3 min of slow source in total
dbutils.widgets.text("e1b_reps", "3")
dbutils.widgets.text("e1b_run_id", "")
N = int(dbutils.widgets.get("e1b_rows"))
WAIT = [float(x) for x in dbutils.widgets.get("e1b_wait_s").replace(" ", "").split(",")]
WAIT = (WAIT + [0.0, 0.0, 0.0, 0.0])[:4]
REPS = int(dbutils.widgets.get("e1b_reps"))
MODES = ["checkpoint", "full"]
# same as E1: set the run id again to resume a run that stopped
if dbutils.widgets.get("e1b_run_id").strip():
    RUN_TS = dbutils.widgets.get("e1b_run_id").strip()
print(f"run_id={RUN_TS} rows={N} wait per step={WAIT} reps={REPS}")

# COMMAND ----------

TASK = "e1b_orders_conform"
BATCH = f"{BASE_DATES[0]}#1"
BKEY = BASE_DATES[0].replace("-", "")
CUST, SILVER = "e1b_customers", "e1b_silver_orders"
S1, S2, S3 = f"e1b_stg_load_{BKEY}", f"e1b_stg_conform_{BKEY}", f"e1b_stg_validate_{BKEY}"
BRONZE = f"e1b_src_orders_{N}"
CKPT_LEAN = tbl("ops_checkpoint_log")  # same append-only store as E1, rows are kept apart by task
RULES = {"load": "v1", "conform": "v1", "validate": {"version": "v1", "high_amount": 500}, "write": "v1"}


def ensure_source():
    if not exists(BRONZE) or spark.table(tbl(BRONZE)).count() != N:
        drop(BRONZE)
        start = 10_000_000
        hh = lambda salt, mod: F.pmod(F.xxhash64(F.col("order_id"), F.lit(salt)), F.lit(mod))
        cat = hh(3, len(CATEGORIES)).cast("int")
        (spark.range(start, start + N).withColumnRenamed("id", "order_id")
         .withColumn("business_date", F.lit(BASE_DATES[0]).cast("date"))
         .withColumn("customer_id", hh(1, N_CUSTOMERS))
         .withColumn("amount", (hh(2, 100_000) / 100).cast("decimal(12,2)"))
         .withColumn("category", F.element_at(F.array(*[F.lit(c) for c in CATEGORIES]), cat + 1))
         .withColumn("email", F.concat(F.lit("user"), F.col("customer_id").cast("string"), F.lit("@example.com")))
         .withColumn("batch_id", F.lit(BATCH))
         .write.saveAsTable(tbl(BRONZE)))
    spark.sql(f"""CREATE TABLE IF NOT EXISTS {CKPT_LEAN} (task STRING, batch_id STRING, step INT, run_id STRING,
                  status STRING, pinned STRING, output_version BIGINT, config_hash STRING, ts TIMESTAMP)""")


def src(name, pinned):
    return read_at(name, pinned[name]) if pinned else spark.table(tbl(name))


def slow_source(step):
    # stands in for a slow extract or lookup; part of the step's work
    if WAIT[step - 1] > 0:
        time.sleep(WAIT[step - 1])


def step_load(b, pinned):
    slow_source(1)
    src(BRONZE, pinned).where(F.col("batch_id") == b).write.mode("overwrite").saveAsTable(tbl(S1))


def step_conform(b, pinned):
    slow_source(2)
    cust = src(CUST, pinned).select("customer_id", "segment", "region")
    src(S1, pinned).join(cust, "customer_id", "left").write.mode("overwrite").saveAsTable(tbl(S2))


def step_validate(b, pinned):
    slow_source(3)
    hi = RULES["validate"]["high_amount"]
    (src(S2, pinned)
     .withColumn("is_valid", F.col("customer_id").isNotNull() & (F.col("amount") >= 0))
     .withColumn("amount_band", F.when(F.col("amount") >= hi, "HIGH").otherwise("NORMAL"))
     .write.mode("overwrite").saveAsTable(tbl(S3)))


def step_write(b, pinned):
    slow_source(4)
    s = src(S3, pinned)
    if not exists(SILVER):
        s.limit(0).write.saveAsTable(tbl(SILVER))
    s.createOrReplaceTempView("e1b_src")
    spark.sql(f"""MERGE INTO {tbl(SILVER)} t USING e1b_src s ON t.order_id = s.order_id
                  WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")


def steps():  # (step, rules key, inputs, output, fn)
    return [(1, "load", [BRONZE], S1, step_load),
            (2, "conform", [S1, CUST], S2, step_conform),
            (3, "validate", [S2], S3, step_validate),
            (4, "write", [S3], SILVER, step_write)]

# COMMAND ----------

# checkpoint store, same as E1
def version_or_none(name):
    try:
        return spark.sql(f"DESCRIBE HISTORY {tbl(name)} LIMIT 1").select("version").first()[0]
    except Exception:
        return None


def versions_of(names):
    names = sorted(set(names))
    try:
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            return dict(zip(names, pool.map(version_or_none, names)))
    except Exception:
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

# COMMAND ----------

def run_checkpoint(b, fail_at=None):
    t = {"state": 0.0, "work": 0.0, "commit": 0.0, "work_by_step": {}}
    t0 = time.perf_counter()
    run_id = new_run_id()
    state = ckpt_latest(TASK, b)
    versions = versions_of([x for s in steps() for x in s[2] + [s[3]]])
    t["state"] += time.perf_counter() - t0
    executed, rerun = [], False
    for i, key, inputs, output, fn in steps():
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
        fn(b, current)  # output first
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


def run_full(b, fail_at=None):
    t = {"state": 0.0, "work": 0.0, "commit": 0.0, "work_by_step": {}}
    t0 = time.perf_counter()
    executed = []
    for i, key, inputs, output, fn in steps():
        if fail_at == i:
            raise InjectedFailure(f"injected failure at step {i}")
        t2 = time.perf_counter()
        fn(b, None)
        t["work_by_step"][i] = time.perf_counter() - t2
        t["work"] += t["work_by_step"][i]
        executed.append(i)
    t["total"] = time.perf_counter() - t0
    return executed, t


RUNNERS = {"checkpoint": run_checkpoint, "full": run_full}

# COMMAND ----------

# case -> (step that fails, steps a checkpoint repair should run)
CASES = {"fail_at_2": (2, [2, 3, 4]), "fail_at_3": (3, [3, 4]), "fail_at_4": (4, [4]), "no_failure": (None, [1, 2, 3, 4])}


def reset_state():
    drop(S1, S2, S3, SILVER)
    base_customers(0).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl(CUST))
    ckpt_clear(TASK)


CLEAN = {}


def clean_fingerprint():
    # one clean run without the waits, the output doesn't depend on them
    if "base" not in CLEAN:
        saved = list(WAIT)
        WAIT[:] = [0.0, 0.0, 0.0, 0.0]
        reset_state()
        run_full(BATCH)
        CLEAN["base"] = fingerprint(SILVER)
        WAIT[:] = saved
    return CLEAN["base"]


def run_trial(case_name, mode, rep, pos, warm):
    k, expected_ckpt = CASES[case_name]
    clean_fp = clean_fingerprint()
    reset_state()
    runner = RUNNERS[mode]
    if k is not None and mode == "checkpoint":
        try:
            runner(BATCH, fail_at=k)  # the run that fails, not timed
        except InjectedFailure:
            pass
    executed, t = runner(BATCH)  # timed
    equal = fingerprint(SILVER) == clean_fp
    expected = [1, 2, 3, 4] if mode == "full" else expected_ckpt
    metrics = {
        "rows_per_delivery": N, "steps_rerun": len(executed),
        "first_step_rerun": executed[0] if executed else 0,
        "repair_seconds": t["total"], "work_seconds": t["work"], "state_seconds": t["state"],
        "commit_seconds": t["commit"],
        "output_equals_clean": equal, "expected_steps_rerun": len(expected),
        "steps_as_expected": executed == expected, "run_position": pos, "warm_up_seconds": warm,
    }
    metrics.update({f"work_step_{i}_seconds": s for i, s in t["work_by_step"].items()})
    metrics.update({f"wait_step_{i + 1}_seconds": w for i, w in enumerate(WAIT)})
    record("E1b", f"{case_name}@{N}", mode, rep, metrics, detail={"executed": executed, "expected": expected})
    print(f"rep {rep} #{pos} {case_name:11s} {mode:10s} steps {executed} "
          f"total {t['total']:6.1f}s = work {t['work']:6.1f} + state {t['state']:4.1f} + commit {t['commit']:4.1f}"
          f"  equal={equal}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run
# MAGIC Per rep: warm-up, then every (case, mode) in shuffled order (seeded). About 25 min per rep with the default waits (75 min for 3 reps).

# COMMAND ----------

ensure_source()
done = {(r["case_name"], r["mode"], r["repetition"]) for r in spark.table(RESULTS)
        .where(f"experiment = 'E1b' AND run_ts = '{RUN_TS}' AND metric = 'repair_seconds'")
        .select("case_name", "mode", "repetition").collect()}
print(f"{len(CASES) * len(MODES) * REPS} trials, {len(done)} already done")

for rep in range(REPS):
    order = shuffled([(c, m) for c in CASES for m in MODES], seed=7000 + 31 * rep)
    todo = [(pos, c, m) for pos, (c, m) in enumerate(order) if (f"{c}@{N}", m, rep) not in done]
    if not todo:
        continue
    t_start = time.perf_counter()
    spark.sql(f"OPTIMIZE {CKPT_LEAN}")  # not timed
    warm = warm_up()
    for pos, case_name, mode in todo:
        run_trial(case_name, mode, rep, pos, warm)
    print(f"rep {rep}: {len(todo)} trials, {(time.perf_counter() - t_start) / 60:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results

# COMMAND ----------

res = (spark.table(RESULTS).where(f"experiment = 'E1b' AND run_ts = '{RUN_TS}'")
       .withColumn("case", F.split("case_name", "@")[0]))
med = (res.where("metric = 'repair_seconds'").groupBy("case", "mode")
       .agg(F.expr("percentile(value, 0.5)").alias("median_s")).toPandas()
       .pivot_table(index="case", columns="mode", values="median_s"))
med["saved_s"] = med["full"] - med["checkpoint"]
med["saved_pct"] = 100 * med["saved_s"] / med["full"]
display(med.reset_index())

# COMMAND ----------

display(spark.sql(f"""
  SELECT COUNT(DISTINCT case_name, mode, repetition) AS trials,
         COUNT_IF(metric = 'steps_as_expected' AND value = 1) AS correct_steps,
         COUNT_IF(metric = 'output_equals_clean' AND value = 1) AS correct_outputs
  FROM {RESULTS} WHERE experiment = 'E1b' AND run_ts = '{RUN_TS}'"""))
