# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## E2 - commit order, batch order, reprocessing (S2, S9)
# MAGIC Can a crash, a replayed old batch or a corrected delivery leave bad data in silver?
# MAGIC
# MAGIC **crash_between_commits (S2)** - 3 deliveries written to silver, one step per batch. Batch 2 crashes after the output commit and before the checkpoint, then the step runs again.
# MAGIC
# MAGIC | mode | write | order | expected |
# MAGIC |---|---|---|---|
# MAGIC | `append` (baseline) | append | output, checkpoint | batch 2 twice |
# MAGIC | `append_idempotent` | append + `txnAppId`/`txnVersion` | output, checkpoint | clean |
# MAGIC | `merge` | MERGE on order_id | output, checkpoint | clean |
# MAGIC | `scoped_overwrite` | `replaceWhere batch_id = ...` | output, checkpoint | clean |
# MAGIC | `checkpoint_first` (baseline) | MERGE | checkpoint, output | batch 2 lost |
# MAGIC
# MAGIC **replay_older_batch (S9)** - batch 1 sets orders to NEW, batch 2 sets them to SHIPPED with new amounts, then batch 1 is loaded again. `merge_plain` updates on any key match and sets the watermark to the batch seq. `merge_seq_guard` only updates if the incoming seq is not lower and only moves the watermark forward. Expect the baseline to revert every order and move the watermark back, and the guarded one to change nothing.
# MAGIC
# MAGIC **changed_input (Section V-D)** - load a delivery, then a corrected one for the same batch with 5% of rows removed and 5% changed. `merge_plain` keeps the removed rows. `merge_with_delete` and `scoped_overwrite` should match a clean load of the corrected file.
# MAGIC
# MAGIC If the workspace doesn't accept `txnAppId`/`txnVersion`, that mode is recorded with `error = 1` (not available).

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

TASK = "e2_write_orders"
TARGET, WM = "e2_silver_orders", "e2_watermark"
BATCHES = [(f"{d}#1", i, i + 1) for i, d in enumerate(BASE_DATES)]  # (batch_id, day, seq)
CRASH_SEQ = 2


def batch_df(batch_id, day, seq):
    return base_orders(day).withColumn("batch_id", F.lit(batch_id)).withColumn("batch_seq", F.lit(seq))


def write_output(df, mode, batch_id, seq, app_id):
    if mode == "append":
        df.write.mode("append").saveAsTable(tbl(TARGET))
    elif mode == "append_idempotent":
        df.write.mode("append").option("txnAppId", app_id).option("txnVersion", seq).saveAsTable(tbl(TARGET))
    elif mode == "scoped_overwrite":
        if exists(TARGET):
            df.write.mode("overwrite").option("replaceWhere", f"batch_id = '{batch_id}'").saveAsTable(tbl(TARGET))
        else:
            df.write.saveAsTable(tbl(TARGET))
    else:  # merge, checkpoint_first
        if not exists(TARGET):
            df.limit(0).write.saveAsTable(tbl(TARGET))
        df.createOrReplaceTempView("e2_src")
        spark.sql(f"""MERGE INTO {tbl(TARGET)} t USING e2_src s ON t.order_id = s.order_id
                      WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")


def run_step(batch_id, day, seq, mode, app_id, crash):
    if ckpt_read(TASK, batch_id).get(1, {}).get("status") == DONE:
        return "skipped"
    run_id = new_run_id()
    ckpt_write(TASK, batch_id, 1, RUNNING, run_id)
    df = batch_df(batch_id, day, seq)
    if mode == "checkpoint_first":  # wrong order on purpose
        ckpt_write(TASK, batch_id, 1, DONE, run_id)
        if crash:
            raise InjectedFailure("crash after checkpoint, before output")
        write_output(df, mode, batch_id, seq, app_id)
        return "ran"
    write_output(df, mode, batch_id, seq, app_id)
    if crash:
        raise InjectedFailure("crash after output, before checkpoint")
    ckpt_write(TASK, batch_id, 1, DONE, run_id, output_version=table_version(TARGET))
    return "ran"


def run_all(mode, app_id, inject):
    for batch_id, day, seq in BATCHES:
        try:
            run_step(batch_id, day, seq, mode, app_id, inject and seq == CRASH_SEQ)
        except InjectedFailure:
            run_step(batch_id, day, seq, mode, app_id, False)  # repair


def dup_missing():
    df = spark.table(tbl(TARGET))
    n, distinct = df.count(), df.select("order_id").distinct().count()
    return n, n - distinct, ROWS * len(BATCHES) - distinct


# S9 replay
def status_batch(seq, status, amount_factor):
    return (base_orders(0).select("order_id", "customer_id", "amount")
            .withColumn("amount", (F.col("amount") * amount_factor).cast("decimal(12,2)"))
            .withColumn("status", F.lit(status)).withColumn("batch_seq", F.lit(seq)))


def merge_status(df, guarded):
    df.createOrReplaceTempView("e2_status_src")
    cond = "AND s.batch_seq >= t.batch_seq" if guarded else ""
    spark.sql(f"""MERGE INTO {tbl(TARGET)} t USING e2_status_src s ON t.order_id = s.order_id
                  WHEN MATCHED {cond} THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")


def set_watermark(seq, guarded, expected):
    if guarded:
        r = spark.sql(f"""UPDATE {tbl(WM)} SET value = greatest(value, {seq})
                          WHERE feed = 'orders' AND value = {expected}""").first()
        if r is not None and "num_affected_rows" in r.asDict() and r["num_affected_rows"] == 0:
            raise WatermarkConflict("watermark moved since the run started")
    else:
        spark.sql(f"UPDATE {tbl(WM)} SET value = {seq} WHERE feed = 'orders'")


def watermark():
    return spark.table(tbl(WM)).where("feed = 'orders'").first()["value"]


def run_replay(mode):
    guarded = mode == "merge_seq_guard"
    drop(TARGET, WM)
    spark.createDataFrame([("orders", 0)], "feed string, value int").write.saveAsTable(tbl(WM))
    status_batch(1, "NEW", 1.0).limit(0).write.saveAsTable(tbl(TARGET))
    for seq, status, factor in ((1, "NEW", 1.0), (2, "SHIPPED", 1.1)):
        wm0 = watermark()
        merge_status(status_batch(seq, status, factor), guarded)
        set_watermark(seq, guarded, wm0)
    wm_before = watermark()
    wm0 = watermark()
    merge_status(status_batch(1, "NEW", 1.0), guarded)  # replay batch 1
    set_watermark(1, guarded, wm0)
    reverted = spark.table(tbl(TARGET)).where("status = 'NEW'").count()
    wm_after = watermark()
    return {"overwritten_newer_rows": reverted, "watermark_before": wm_before, "watermark_after": wm_after,
            "watermark_moved_back": int(wm_after < wm_before)}


# corrected delivery for the same batch
def corrected(df):
    u = h(F.col("order_id"), 77, 1000)
    return (df.where(u >= 50)  # drop 5%
              .withColumn("amount", F.when(u < 100, (F.col("amount") + 1).cast("decimal(12,2)"))
                                     .otherwise(F.col("amount"))))  # change 5%


def run_changed_input(mode):
    batch_id = f"{BASE_DATES[1]}#1"
    first = base_orders(1).withColumn("batch_id", F.lit(batch_id))
    second = corrected(first)
    drop(TARGET)
    second.write.saveAsTable(tbl(TARGET)); fp_clean = fingerprint(TARGET); drop(TARGET)  # reference
    first.write.saveAsTable(tbl(TARGET))
    if mode == "scoped_overwrite":
        second.write.mode("overwrite").option("replaceWhere", f"batch_id = '{batch_id}'").saveAsTable(tbl(TARGET))
    else:
        second.createOrReplaceTempView("e2_corr")
        delete = (f"WHEN NOT MATCHED BY SOURCE AND t.batch_id = '{batch_id}' THEN DELETE"
                  if mode == "merge_with_delete" else "")
        spark.sql(f"""MERGE INTO {tbl(TARGET)} t USING e2_corr s ON t.order_id = s.order_id
                      WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT * {delete}""")
    stale = spark.table(tbl(TARGET)).join(second.select("order_id"), "order_id", "left_anti").count()
    return {"stale_rows": stale, "output_equals_clean": fingerprint(TARGET) == fp_clean}


# COMMAND ----------

CRASH_MODES = ["append", "append_idempotent", "merge", "scoped_overwrite", "checkpoint_first"]
for rep in range(DETERMINISTIC_REPS):
    for mode in CRASH_MODES:
        app_id = f"e2-{mode}-{RUN_TS}-{rep}"
        try:
            drop(TARGET); ckpt_reset(TASK)
            run_all(mode, app_id + "-clean", inject=False)
            fp_clean = fingerprint(TARGET)
            drop(TARGET); ckpt_reset(TASK)
            run_all(mode, app_id, inject=True)
            n, dup, missing = dup_missing()
            record("E2", "crash_between_commits", mode, rep, {
                "rows": n, "duplicate_rows": dup, "missing_rows": missing,
                "output_equals_clean": fingerprint(TARGET) == fp_clean, "error": 0})
            print(f"rep {rep} crash   {mode:18s} rows {n} duplicates {dup} missing {missing}")
        except Exception as e:  # only append_idempotent is allowed to fail here
            if mode != "append_idempotent":
                raise
            record("E2", "crash_between_commits", mode, rep, {"error": 1}, detail={"error": str(e)[:300]})
            print(f"rep {rep} crash   {mode:18s} ERROR {str(e)[:120]}")
    for mode in ("merge_plain", "merge_seq_guard"):
        m = run_replay(mode)
        record("E2", "replay_older_batch", mode, rep, m)
        print(f"rep {rep} replay  {mode:18s} {m}")
    for mode in ("merge_plain", "merge_with_delete", "scoped_overwrite"):
        m = run_changed_input(mode)
        record("E2", "changed_input", mode, rep, m)
        print(f"rep {rep} changed {mode:18s} {m}")

# COMMAND ----------

display(spark.sql(f"""
  SELECT case_name, mode, metric, percentile(value, 0.5) AS median, min(value) AS min, max(value) AS max, count(*) AS runs
  FROM {RESULTS} WHERE experiment = 'E2' AND run_ts = '{RUN_TS}'
  GROUP BY ALL ORDER BY case_name, mode, metric"""))
