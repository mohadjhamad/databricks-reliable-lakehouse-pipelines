# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## E4 - in-line data quality (Eq. 2, row split, Eq. 3, revalidation), S5/S6
# MAGIC How many bad rows end up in silver and gold when the checks run before the write, vs. checks that run after it?
# MAGIC Gold is measured on the gold table: orders it counts beyond the rule-valid silver rows, and the revenue difference.
# MAGIC
# MAGIC Batch = delivery 3 from the base data with faults at rate r (base table not touched):
# MAGIC - missing customer (r/2), negative amount (r/2): error, no fix
# MAGIC - misspelled category (r): error, has an approved temporary fix
# MAGIC - bad email (r): warn
# MAGIC - case `critical`: a few null amounts (critical rule)
# MAGIC
# MAGIC Modes:
# MAGIC - `inline` - theta = 5% unfixable error rows (Eq. 2), row split by precedence, fix + recheck, quarantine, balance check (Eq. 3), owner corrections revalidated before they're written
# MAGIC - `posthoc` - baseline, write everything then run the same checks as a report
# MAGIC
# MAGIC Checks are Spark expressions with DQX-style error/warn levels. The Spark split is compared with `row_outcome` from `01_logic` on every row.
# MAGIC
# MAGIC Expected (written before the run): `inline` stops the batch for r >= 10% and for `critical`, no bad row reaches silver or gold, counts always balance. `posthoc` puts bad rows in silver and gold whenever r > 0.

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

BRONZE, SILVER, QUAR, GOLD = "e4_bronze_orders", "e4_silver_orders", "e4_quarantine", "e4_gold_by_category"
THETA = 0.05
RULE_VERSION = "v1"
FIX_FROM, FIX_TO = "ELECTRNICS", "ELECTRONICS"  # approved temp fix
CASES = [("r_0", 0.0, 0.0), ("r_2", 0.02, 0.0), ("r_10", 0.10, 0.0), ("r_30", 0.30, 0.0),
         ("r_40", 0.40, 0.0), ("critical", 0.0, 0.001)]
VALID_CATS = F.array(*[F.lit(c) for c in CATEGORIES])


def classify(df):
    # same precedence as row_outcome() in 01_logic
    fixed_cat = F.when(F.col("category") == FIX_FROM, F.lit(FIX_TO)).otherwise(F.col("category"))
    df = (df
          .withColumn("e_customer", F.col("customer_id").isNull())
          .withColumn("e_amount", F.coalesce(F.col("amount") < 0, F.lit(False)))
          .withColumn("e_category", ~F.array_contains(VALID_CATS, F.col("category")))
          .withColumn("fix_applies", F.col("category") == FIX_FROM)
          .withColumn("passes_after_fix", F.array_contains(VALID_CATS, fixed_cat))
          .withColumn("w_email", ~F.coalesce(F.col("email").rlike(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"), F.lit(False)))
          .withColumn("c_amount_null", F.col("amount").isNull()))
    unfixable = F.col("e_customer") | F.col("e_amount") | (F.col("e_category") & ~F.col("fix_applies"))
    outcome = (F.when(unfixable, "quarantined")
                .when(F.col("e_category"), F.when(F.col("passes_after_fix"), "fixed").otherwise("quarantined"))
                .when(F.col("w_email"), "warned")
                .otherwise("valid"))
    return (df.withColumn("unfixable", unfixable).withColumn("outcome", outcome)
              .withColumn("original_category", F.col("category"))
              .withColumn("category", F.when(F.col("outcome") == "fixed", fixed_cat).otherwise(F.col("category"))))


SILVER_COLS = ["order_id", "business_date", "customer_id", "amount", "category", "original_category",
               "email", "batch_id", "outcome"]


def merge_silver(df):
    df = df.select(*SILVER_COLS)
    if not spark.catalog.tableExists(tbl(SILVER)):
        df.limit(0).write.saveAsTable(tbl(SILVER))
    df.createOrReplaceTempView("e4_src")
    spark.sql(f"""MERGE INTO {tbl(SILVER)} t USING e4_src s ON t.order_id = s.order_id
                  WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *""")


ERROR_RULES = (F.col("customer_id").isNull() | (F.col("amount") < 0) | F.col("amount").isNull()
               | ~F.array_contains(VALID_CATS, F.col("category")))


def gold_exposure():
    # orders / revenue in gold beyond what the valid silver rows account for
    g = spark.table(tbl(GOLD)).agg(F.sum("orders").alias("o"), F.sum("revenue").alias("r")).first()
    ok = spark.table(tbl(SILVER)).where(~ERROR_RULES).agg(F.count("*").alias("o"), F.sum("amount").alias("r")).first()
    return int((g["o"] or 0) - (ok["o"] or 0)), abs(float(g["r"] or 0) - float(ok["r"] or 0))


def bad_rows_in_silver():
    return spark.table(tbl(SILVER)).where(ERROR_RULES).count()


def build_gold():
    spark.table(tbl(SILVER)).groupBy("category").agg(F.sum("amount").alias("revenue"), F.count("*").alias("orders")) \
         .write.mode("overwrite").saveAsTable(tbl(GOLD))


def crosscheck(classified):
    # Spark split vs row_outcome(), every row. Returns number of mismatches
    rows = classified.select("e_customer", "e_amount", "e_category", "fix_applies", "passes_after_fix",
                             "w_email", "outcome").collect()
    bad = 0
    for r in rows:
        errors = {n for n in ("customer", "amount", "category") if r[f"e_{n}"]}
        fixable = {"category"} if r["fix_applies"] else set()
        warnings = {"email"} if r["w_email"] else set()
        if row_outcome(errors, fixable, warnings, r["passes_after_fix"]) != r["outcome"]:
            bad += 1
    return bad


def run_inline(batch_id):
    df = classify(spark.table(tbl(BRONZE)).where(F.col("batch_id") == batch_id))
    agg = df.agg(F.count("*").alias("n"),
                 F.sum(F.col("unfixable").cast("int")).alias("e"),
                 F.max(F.col("c_amount_null").cast("int")).alias("crit")).first()
    n, e, crit = agg["n"], agg["e"] or 0, bool(agg["crit"])
    m = {"rows_in": n, "unfixable_error_rows": e, "crosscheck_mismatches": crosscheck(df)}
    if batch_fails(n, e, crit, THETA):  # Eq. 2, nothing written
        m.update({"batch_failed": 1, "rows_written": 0, "bad_rows_in_silver": 0, "balance_ok": 1})
        return m
    counts = {r["outcome"]: r["c"] for r in df.groupBy("outcome").agg(F.count("*").alias("c")).collect()}
    v, w, f, q = (counts.get(k, 0) for k in ("valid", "warned", "fixed", "quarantined"))
    merge_silver(df.where(F.col("outcome") != "quarantined"))
    quarantine = (df.where(F.col("outcome") == "quarantined")
                    .withColumn("failed_rules", F.concat_ws(",",
                        F.when(F.col("e_customer"), F.lit("customer_id_not_null")),
                        F.when(F.col("e_amount"), F.lit("amount_non_negative")),
                        F.when(F.col("e_category"), F.lit("category_valid"))))
                    .withColumn("rule_version", F.lit(RULE_VERSION)).withColumn("status", F.lit("OPEN")))
    quarantine = quarantine.select(*SILVER_COLS, "failed_rules", "rule_version", "status")
    if spark.catalog.tableExists(tbl(QUAR)):  # rerun of a batch replaces its own rows
        quarantine.write.mode("overwrite").option("replaceWhere", f"batch_id = '{batch_id}'").saveAsTable(tbl(QUAR))
    else:
        quarantine.write.saveAsTable(tbl(QUAR))
    m.update({"batch_failed": 0, "valid": v, "warned": w, "fixed": f, "quarantined": q,
              "balance_ok": int(counts_balance(n, v, w, f, q)), "rows_written": v + w + f})
    # owner fixes half the quarantined rows correctly, the other half not
    if q:
        corrected = (spark.table(tbl(QUAR)).where((F.col("batch_id") == batch_id) & (F.col("status") == "OPEN"))
                     .withColumn("good", F.pmod(F.col("order_id"), F.lit(2)) == 0)
                     .withColumn("customer_id", F.when(F.col("good"), F.coalesce(F.col("customer_id"),
                                 F.pmod(F.col("order_id"), F.lit(N_CUSTOMERS)))).otherwise(F.col("customer_id")))
                     .withColumn("amount", F.when(F.col("good"), F.abs(F.col("amount"))).otherwise(F.col("amount")))
                     .withColumn("category", F.when(F.col("good") & ~F.array_contains(VALID_CATS, F.col("category")),
                                 F.lit("HOME")).otherwise(F.col("category")))
                     .drop("good", "outcome", "original_category", "failed_rules", "rule_version", "status"))
        rechecked = classify(corrected)  # revalidate
        passed = rechecked.where(F.col("outcome") != "quarantined")
        n_pass = passed.count()
        merge_silver(passed)
        passed.select("order_id").createOrReplaceTempView("e4_resolved")
        spark.sql(f"""MERGE INTO {tbl(QUAR)} t USING e4_resolved s ON t.order_id = s.order_id
                      WHEN MATCHED THEN UPDATE SET status = 'RESOLVED'""")
        m.update({"revalidated_pass": n_pass, "revalidated_fail": q - n_pass})
    m["bad_rows_in_silver"] = bad_rows_in_silver()
    return m


def run_posthoc(batch_id):
    df = spark.table(tbl(BRONZE)).where(F.col("batch_id") == batch_id)
    merge_silver(df.withColumn("original_category", F.col("category")).withColumn("outcome", F.lit("unchecked")))
    report = classify(df).agg(F.count("*").alias("n"), F.sum(F.col("unfixable").cast("int")).alias("e")).first()
    return {"rows_in": report["n"], "unfixable_error_rows": report["e"] or 0, "batch_failed": 0,
            "rows_written": report["n"], "bad_rows_in_silver": bad_rows_in_silver()}


# COMMAND ----------

for rep in range(DETERMINISTIC_REPS):
    for case_name, r, null_amount in CASES:
        for mode in ("inline", "posthoc"):
            drop(BRONZE, SILVER, QUAR, GOLD)
            batch_id = f"{BASE_DATES[2]}#{case_name}"
            inject_faults(base_orders(2), seed=40 + rep, null_customer=r / 2, negative_amount=r / 2,
                          bad_category=r, bad_email=r, null_amount=null_amount) \
                .withColumn("batch_id", F.lit(batch_id)).write.saveAsTable(tbl(BRONZE))
            m = run_inline(batch_id) if mode == "inline" else run_posthoc(batch_id)
            if spark.catalog.tableExists(tbl(SILVER)):
                build_gold()
                m["bad_rows_reaching_gold"], m["gold_revenue_error"] = gold_exposure()
            else:
                m["bad_rows_reaching_gold"], m["gold_revenue_error"] = 0, 0.0
            m["expected_batch_failed"] = int(mode == "inline" and (r >= 0.10 or null_amount > 0))
            record("E4", case_name, mode, rep, m)
            print(f"rep {rep} {case_name:8s} {mode:7s} {m}")

# COMMAND ----------

display(spark.sql(f"""
  SELECT case_name, mode, metric, percentile(value, 0.5) AS median, min(value) AS min, max(value) AS max, count(*) AS runs
  FROM {RESULTS} WHERE experiment = 'E4' AND run_ts = '{RUN_TS}'
  GROUP BY ALL ORDER BY case_name, mode, metric"""))
