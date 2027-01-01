# Databricks notebook source
# MAGIC %md
# MAGIC ## Common setup
# MAGIC Shared helpers, called from every experiment with `%run ./00_common`. Written for Databricks Free Edition (serverless).
# MAGIC
# MAGIC - Everything goes into one schema, `workspace.lakehouse_poc_v3` by default (see widgets).
# MAGIC - The base tables (`poc_base_orders`, `poc_base_customers`, `poc_base_promotions`) are generated once and all experiments read from them. Faults are added on copies, the base tables are never changed.
# MAGIC - Results go to `poc_results`. `95_figures_tables` writes the charts and LaTeX tables to the `poc_outputs` volume.

# COMMAND ----------

# MAGIC %run ./01_logic

# COMMAND ----------

import hashlib
import json
import random
import time
import uuid
from datetime import date, datetime, timedelta, timezone

from pyspark.sql import functions as F

try:
    dbutils.widgets.text("catalog", "workspace")
    dbutils.widgets.text("schema", "lakehouse_poc_v3")
    dbutils.widgets.text("repetitions", "3")
    dbutils.widgets.text("rows", "100000")
    dbutils.widgets.dropdown("rebuild_dataset", "no", ["no", "yes"])
    CATALOG = dbutils.widgets.get("catalog")
    SCHEMA = dbutils.widgets.get("schema")
    REPETITIONS = int(dbutils.widgets.get("repetitions"))
    ROWS = int(dbutils.widgets.get("rows"))
    REBUILD = dbutils.widgets.get("rebuild_dataset") == "yes"
except NameError:  # local run, no dbutils
    CATALOG, SCHEMA, REPETITIONS, ROWS, REBUILD = "workspace", "lakehouse_poc_v3", 1, 10000, False

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.poc_outputs")
OUT_DIR = f"/Volumes/{CATALOG}/{SCHEMA}/poc_outputs"
N_CUSTOMERS = 2000
CATEGORIES = ["BOOKS", "ELECTRONICS", "GROCERY", "HOME", "TOYS"]
BASE_DATES = ["2026-01-15", "2026-01-16", "2026-01-17"]  # one delivery per day
RUN_TS = datetime.now(timezone.utc).isoformat(timespec="seconds")
# E2-E4 give the same answer every time, 3 reps is enough for them
DETERMINISTIC_REPS = min(REPETITIONS, 3)
print(f"schema={CATALOG}.{SCHEMA} reps={REPETITIONS} rows={ROWS} run_ts={RUN_TS}")

# COMMAND ----------

def tbl(name):
    return f"{CATALOG}.{SCHEMA}.{name}"


def drop(*names):
    for n in names:
        spark.sql(f"DROP TABLE IF EXISTS {tbl(n)}")


def exists(name):
    return spark.catalog.tableExists(tbl(name))


def table_version(name):
    return spark.sql(f"DESCRIBE HISTORY {tbl(name)} LIMIT 1").select("version").first()[0]


def read_at(name, version):
    return spark.sql(f"SELECT * FROM {tbl(name)} VERSION AS OF {int(version)}")


def fingerprint(name, cols=None):
    # row count + sum of row hashes, so row order doesn't matter
    df = spark.table(tbl(name))
    cols = cols or sorted(df.columns)
    r = df.select(F.count(F.lit(1)).alias("n"),
                  F.coalesce(F.sum(F.xxhash64(*cols).cast("decimal(38,0)")), F.lit(0)).alias("h")).first()
    return int(r["n"]), str(r["h"])


def config_hash(obj):
    # H in Eq. 1
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def shuffled(items, seed):
    items = list(items)
    random.Random(seed).shuffle(items)
    return items


def warm_up():
    # throwaway queries so serverless start-up isn't counted in the first timed trial
    t0 = time.time()
    # decimal so the sum can't overflow (ANSI mode is on by default on serverless)
    spark.range(0, 200000).withColumn("x", F.xxhash64("id").cast("decimal(38,0)")).agg(F.sum("x")).collect()
    spark.table(tbl("poc_base_orders")).limit(1000).collect()
    return time.time() - t0


class InjectedFailure(Exception):
    pass


# COMMAND ----------

RESULTS = tbl("poc_results")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {RESULTS} (
  experiment STRING, case_name STRING, mode STRING, repetition INT,
  metric STRING, value DOUBLE, detail STRING, run_ts STRING)""")


def record(experiment, case_name, mode, repetition, metrics, detail=None):
    # one row per metric, bools stored as 0/1
    rows = [(experiment, case_name, mode, int(repetition), k,
             float(v) if v is not None else None, json.dumps(detail) if detail else None, RUN_TS)
            for k, v in metrics.items()]
    spark.createDataFrame(rows, "experiment string, case_name string, mode string, repetition int, "
                                "metric string, value double, detail string, run_ts string") \
         .write.mode("append").saveAsTable(RESULTS)


# COMMAND ----------

# checkpoint state
CKPT = tbl("ops_checkpoint")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {CKPT} (
  task STRING, batch_id STRING, step INT, status STRING, run_id STRING,
  pinned STRING, output_version BIGINT, fingerprint STRING, updated_at TIMESTAMP)""")
if "fingerprint" not in spark.table(CKPT).columns:  # older version of the table
    spark.sql(f"ALTER TABLE {CKPT} ADD COLUMNS (fingerprint STRING)")


def ckpt_reset(task):
    spark.sql(f"DELETE FROM {CKPT} WHERE task = '{task}'")


def ckpt_read(task, batch_id):
    rows = spark.sql(f"SELECT step, status, pinned, output_version, fingerprint FROM {CKPT} "
                     f"WHERE task = '{task}' AND batch_id = '{batch_id}'").collect()
    return {r["step"]: {"status": r["status"], "pinned": json.loads(r["pinned"] or "{}"),
                        "output_version": r["output_version"], "fingerprint": r["fingerprint"]} for r in rows}


def ckpt_write(task, batch_id, step, status, run_id, pinned=None, output_version=None, fingerprint=None):
    spark.createDataFrame(
        [(task, batch_id, step, status, run_id, json.dumps(pinned or {}), output_version, fingerprint)],
        "task string, batch_id string, step int, status string, run_id string, pinned string, "
        "output_version bigint, fingerprint string"
    ).createOrReplaceTempView("ckpt_src")
    spark.sql(f"""MERGE INTO {CKPT} t USING ckpt_src s
      ON t.task = s.task AND t.batch_id = s.batch_id AND t.step = s.step
      WHEN MATCHED THEN UPDATE SET status = s.status, run_id = s.run_id, pinned = s.pinned,
                                   output_version = s.output_version, fingerprint = s.fingerprint,
                                   updated_at = current_timestamp()
      WHEN NOT MATCHED THEN INSERT (task, batch_id, step, status, run_id, pinned, output_version, fingerprint, updated_at)
                           VALUES (s.task, s.batch_id, s.step, s.status, s.run_id, s.pinned, s.output_version,
                                   s.fingerprint, current_timestamp())""")


def new_run_id():
    return uuid.uuid4().hex[:12]


# COMMAND ----------

# synthetic data, hash based so it's the same on every run
def h(col_expr, salt, mod):
    return F.pmod(F.xxhash64(col_expr, F.lit(salt)), F.lit(mod))


def _gen_orders(day_index, n):
    start = (day_index + 1) * 10_000_000
    df = spark.range(start, start + n).withColumnRenamed("id", "order_id")
    cat_idx = h(F.col("order_id"), 3, len(CATEGORIES)).cast("int")
    return (df
            .withColumn("business_date", F.lit(BASE_DATES[day_index]).cast("date"))
            .withColumn("customer_id", h(F.col("order_id"), 1, N_CUSTOMERS))
            .withColumn("amount", (h(F.col("order_id"), 2, 100_000) / 100).cast("decimal(12,2)"))
            .withColumn("category", F.element_at(F.array(*[F.lit(c) for c in CATEGORIES]), cat_idx + 1))
            .withColumn("email", F.concat(F.lit("user"), F.col("customer_id").cast("string"), F.lit("@example.com"))))


def _gen_customers(variant):
    df = spark.range(0, N_CUSTOMERS).withColumnRenamed("id", "customer_id")
    seg = F.element_at(F.array(F.lit("RETAIL"), F.lit("SMB"), F.lit("ENTERPRISE")),
                       (h(F.col("customer_id"), 21 + variant, 3) + 1).cast("int"))
    region = F.element_at(F.array(F.lit("NORTH"), F.lit("SOUTH"), F.lit("EAST"), F.lit("WEST")),
                          (h(F.col("customer_id"), 22, 4) + 1).cast("int"))
    return df.withColumn("segment", seg).withColumn("region", region).withColumn("variant", F.lit(variant))


def ensure_base_dataset():
    if REBUILD:
        drop("poc_base_orders", "poc_base_customers", "poc_base_promotions")
    if not exists("poc_base_orders"):
        df = _gen_orders(0, ROWS)
        for d in range(1, len(BASE_DATES)):
            df = df.unionByName(_gen_orders(d, ROWS))
        df.write.saveAsTable(tbl("poc_base_orders"))
    if not exists("poc_base_customers"):
        _gen_customers(0).unionByName(_gen_customers(1)).write.saveAsTable(tbl("poc_base_customers"))
    if not exists("poc_base_promotions"):
        rows = [(c, (5 + 5 * i + shift) / 100.0, shift) for shift in (0, 1) for i, c in enumerate(CATEGORIES)]
        spark.createDataFrame(rows, "category string, discount double, variant int") \
             .write.saveAsTable(tbl("poc_base_promotions"))
    n = spark.table(tbl("poc_base_orders")).count()
    assert n == ROWS * len(BASE_DATES), (
        f"poc_base_orders has {n} rows but rows={ROWS}; set rebuild_dataset = yes to regenerate it")


def base_orders(day_index):
    return spark.table(tbl("poc_base_orders")).where(F.col("business_date") == BASE_DATES[day_index])


def base_customers(variant=0, business_date=None):
    df = spark.table(tbl("poc_base_customers")).where(F.col("variant") == variant).drop("variant")
    return df.withColumn("business_date", F.lit(business_date or BASE_DATES[0]).cast("date"))


def base_promotions(variant=0, business_date=None):
    df = spark.table(tbl("poc_base_promotions")).where(F.col("variant") == variant).drop("variant")
    return df.withColumn("business_date", F.lit(business_date or BASE_DATES[0]).cast("date"))


def inject_faults(df, seed, null_customer=0.0, negative_amount=0.0, bad_category=0.0, bad_email=0.0, null_amount=0.0):
    # each fault drawn independently from order_id
    u = lambda salt: h(F.col("order_id"), seed * 1000 + salt, 1_000_000) / F.lit(1_000_000.0)
    return (df
            .withColumn("customer_id", F.when(u(11) < null_customer, F.lit(None).cast("bigint")).otherwise(F.col("customer_id")))
            .withColumn("amount", F.when(u(12) < negative_amount, -F.col("amount")).otherwise(F.col("amount")))
            .withColumn("amount", F.when(u(15) < null_amount, F.lit(None).cast("decimal(12,2)")).otherwise(F.col("amount")))
            .withColumn("category", F.when(u(13) < bad_category, F.lit("ELECTRNICS")).otherwise(F.col("category")))
            .withColumn("email", F.when(u(14) < bad_email, F.lit("not-an-email")).otherwise(F.col("email"))))


ensure_base_dataset()
print("00_common loaded")
