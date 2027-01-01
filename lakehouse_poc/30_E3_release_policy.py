# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## E3 - release policy, publication, watchdog (Algorithm 2, Eq. 4), S1/S7/S8/S10
# MAGIC Checks:
# MAGIC - each policy leaves gold in the state it should
# MAGIC - consumers can see which inputs were fresh, carried forward or excluded
# MAGIC - a failure in the middle of publishing doesn't give consumers a mixed release
# MAGIC - the watchdog flags late/missing feeds even if no job started
# MAGIC
# MAGIC Product `daily_sales` = 2 gold tables (by region+category, by segment). Feeds: orders, customers (mandatory), promotions (optional).
# MAGIC Simulated clock in ticks: due 4, wait 2 (so deadline 6), cutoff 8. The previous cycle is already released (last known good).
# MAGIC
# MAGIC - `policy` - Algorithm 2: build in staging, check Eq. 4, registry STAGED, publish both tables from the staged versions, registry RELEASED
# MAGIC - `clock` - baseline, publishes at the due tick with whatever data is there
# MAGIC
# MAGIC Other cases: `optional_missing_exclude` (exclude instead of carry forward), `crash_during_publication` (S10, fails after the first table), `transactional` (both tables in one `BEGIN ATOMIC`, needs catalog commits, otherwise recorded as not available).

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

SO, SC, SP = "e3_silver_orders", "e3_silver_customers", "e3_silver_promotions"
G = ["e3_gold_by_region", "e3_gold_by_segment"]  # same product
STAGE = {g: g + "_stage" for g in G}
REG = "e3_release_registry"
D0, D1 = BASE_DATES[0], BASE_DATES[1]
DUE, WAIT, CUTOFF, TICKS = 4, 2, 8, range(0, 9)
MANDATORY, OPTIONAL = {"orders", "customers"}, {"promotions"}
EPS_ABS, EPS_REL = 0.01, 1e-9
STATE_CODE = {None: 0, "HELD": 1, "PARTIAL": 2, "RELEASED": 3}

# arrival tick per feed for cycle D1 (None = never comes), approval_required, approved, promotions mode
CASES = {
    "all_on_time":              ({"orders": 1, "customers": 2, "promotions": 3}, False, False, "carry"),
    "optional_late":            ({"orders": 1, "customers": 2, "promotions": 7}, False, False, "carry"),
    "optional_missing":         ({"orders": 1, "customers": 2, "promotions": None}, False, False, "carry"),
    "optional_missing_exclude": ({"orders": 1, "customers": 2, "promotions": None}, False, False, "exclude"),
    "mandatory_late_in_window": ({"orders": 5, "customers": 2, "promotions": 3}, False, False, "carry"),
    "mandatory_missing":        ({"orders": 1, "customers": None, "promotions": 3}, False, False, "carry"),
    "partial_approval_refused": ({"orders": 1, "customers": 2, "promotions": None}, True, False, "carry"),
}
EXPECTED = {  # final state, first release tick, rereleased
    "all_on_time": ("RELEASED", 3, 0), "optional_late": ("RELEASED", 6, 1),
    "optional_missing": ("PARTIAL", 6, 0), "optional_missing_exclude": ("PARTIAL", 6, 0),
    "mandatory_late_in_window": ("RELEASED", 5, 0),
    "mandatory_missing": ("HELD", -1, 0), "partial_approval_refused": ("HELD", -1, 0),
}


def deliver(feed, d, variant):
    # feed for date d lands in silver
    if feed == "orders":
        day = BASE_DATES.index(d)
        df = base_orders(day).select("order_id", "business_date", "customer_id", "amount", "category")
        if exists(SO):
            df.write.mode("overwrite").option("replaceWhere", f"business_date = '{d}'").saveAsTable(tbl(SO))
        else:
            df.write.saveAsTable(tbl(SO))
    elif feed == "customers":
        base_customers(variant, d).write.mode("overwrite").saveAsTable(tbl(SC))
    else:
        base_promotions(variant, d).write.mode("overwrite").saveAsTable(tbl(SP))


def asof(feed):
    t = {"orders": SO, "customers": SC, "promotions": SP}[feed]
    v = spark.table(tbl(t)).agg(F.max("business_date")).first()[0]
    return str(v) if v else None


def build_candidate(order_date, use_promotions=True):
    # both gold tables into staging, returns (a_in, a_gold) for the Eq. 4 check
    o = spark.table(tbl(SO)).where(F.col("business_date") == order_date)
    c = spark.table(tbl(SC)).select("customer_id", "region", "segment")
    j = o.join(c, "customer_id", "left").fillna({"region": "UNKNOWN", "segment": "UNKNOWN"})
    if use_promotions:
        j = j.join(spark.table(tbl(SP)).select("category", "discount"), "category", "left")
        disc = F.sum(F.col("amount") * (1 - F.coalesce(F.col("discount"), F.lit(0.0))))
        p_asof = asof("promotions")
    else:  # excluded -> leave the promo columns empty
        disc = F.lit(None).cast("double")
        p_asof = None
    common = [F.lit(order_date).cast("date").alias("orders_asof"),
              F.lit(asof("customers")).cast("date").alias("customers_asof"),
              F.lit(p_asof).cast("date").alias("promotions_asof")]
    (j.groupBy("region", "category").agg(F.sum("amount").alias("revenue"), disc.alias("discounted_revenue"))
      .select("*", *common).write.mode("overwrite").saveAsTable(tbl(STAGE[G[0]])))
    (j.groupBy("segment").agg(F.sum("amount").alias("revenue"), F.count("*").alias("orders"))
      .select("*", *common).write.mode("overwrite").saveAsTable(tbl(STAGE[G[1]])))
    a_in = float(o.agg(F.sum("amount")).first()[0] or 0)
    a_gold = float(spark.table(tbl(STAGE[G[0]])).agg(F.sum("revenue")).first()[0] or 0)
    return a_in, a_gold


_REG_SEQ = [0]


def registry_write(cycle, tick, status, mode, versions, input_status):
    _REG_SEQ[0] += 1
    spark.createDataFrame(
        [(_REG_SEQ[0], "daily_sales", cycle, tick, status, json.dumps(versions),
          json.dumps({f: asof(f) for f in ("orders", "customers", "promotions")}), json.dumps(input_status), mode)],
        "seq int, product string, cycle string, tick int, status string, versions string, asof string, "
        "input_status string, mode string").write.mode("append").saveAsTable(tbl(REG))


def registry_latest(cycle=None, status=None):
    df = spark.table(tbl(REG))
    if cycle:
        df = df.where(F.col("cycle") == cycle)
    if status:
        df = df.where(F.col("status") == status)
    rows = df.orderBy(F.col("seq").desc()).limit(1).collect()
    return rows[0] if rows else None


def publish(tick, mode, input_status, crash_after_first=False, staged=None, recovering=False, cycle=None):
    # Algorithm 2 lines 16-18. Each table is overwritten from a fixed staged version, so doing it
    # twice is fine. On recovery the staged versions come from the registry.
    cycle = cycle or D1
    staged = staged or {g: table_version(STAGE[g]) for g in G}
    if not recovering:
        registry_write(cycle, tick, "STAGED", mode, {"staged": staged}, input_status)
    for i, g in enumerate(G):
        read_at(STAGE[g], staged[g]).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(tbl(g))
        if crash_after_first and i == 0:
            raise InjectedFailure("failure after the first table was published")
    published = {g: table_version(g) for g in G}
    registry_write(cycle, tick, "RELEASED", mode, {"staged": staged, "published": published}, input_status)
    return published


def setup():
    drop(SO, SC, SP, REG, *G, *STAGE.values())
    _REG_SEQ[0] = 0
    for f in ("orders", "customers", "promotions"):
        deliver(f, D0, 0)
    build_candidate(D0)
    for g in G:
        spark.table(tbl(STAGE[g])).write.saveAsTable(tbl(g))  # last known good = D0
    registry_write(D0, 0, "RELEASED", "setup", {"published": {g: table_version(g) for g in G}},
                   {f: "FRESH" for f in ("orders", "customers", "promotions")})
    return {g: table_version(g) for g in G}


def gold_dates(name=G[0]):
    r = spark.table(tbl(name)).select("orders_asof", "customers_asof", "promotions_asof").first()
    return [str(x) if x is not None else None for x in r]


# COMMAND ----------

def run_case(case_name, arrivals, approval_required, approved, opt_mode, mode, rep):
    lkg = setup()
    state, first_release, rereleased = None, -1, 0
    last_status = {}
    watch_due, watch_cutoff = {}, {}
    for tick in TICKS:
        for feed, t_arr in arrivals.items():
            if t_arr == tick:
                deliver(feed, D1, 1)
        if tick == DUE:
            watch_due = {f: feed_status(tick, DUE, CUTOFF, arrivals[f], arrivals[f]) for f in arrivals}
        if tick == CUTOFF:
            watch_cutoff = {f: feed_status(tick, DUE, CUTOFF, arrivals[f], arrivals[f]) for f in arrivals}

        if mode == "clock":
            if tick == DUE:
                build_candidate(asof("orders"))
                publish(tick, mode, {}, cycle=asof("orders"))
                state, first_release = "RELEASED", tick
            continue

        # Algorithm 2
        if state == "RELEASED":
            continue
        fresh = {f for f in arrivals if asof(f) is not None and asof(f) >= D1}
        if state == "PARTIAL" and not ({f for f in OPTIONAL if last_status.get(f) != "FRESH"} & fresh):
            continue  # nothing new since the partial release
        decision = release_decision(fresh, MANDATORY, OPTIONAL, tick, DUE, WAIT,
                                    approval_required=approval_required, approved=approved)
        if decision == "WAIT":
            continue
        if decision == "HELD":
            state = state or "HELD"
            continue
        used, status = inputs_used(fresh, MANDATORY, OPTIONAL, {"promotions": opt_mode})
        a_in, a_gold = build_candidate(D1, use_promotions="promotions" in used)
        if not gate_passes({f: asof(f) for f in arrivals}, MANDATORY, D1, a_in, a_gold, EPS_ABS, EPS_REL):
            state = state or "HELD"
            continue
        publish(tick, mode, status)
        if state == "PARTIAL" and decision == "RELEASED":
            rereleased = 1
        if first_release < 0:
            first_release = tick
        state, last_status = decision, status

    dates = gold_dates()
    versions_now = {g: table_version(g) for g in G}
    exp_state, exp_tick, exp_rerel = EXPECTED[case_name]
    disc_null = spark.table(tbl(G[0])).where("discounted_revenue IS NULL").count()
    metrics = {
        "final_state": STATE_CODE.get(state, 0),
        "first_release_tick": first_release,
        "rereleased": rereleased,
        "lkg_preserved": int(state == "HELD" and versions_now == lkg and dates[0] == D0),
        "gold_orders_asof_is_cycle": int(dates[0] == D1),
        "mixed_business_dates": int(len({d for d in dates if d}) > 1),
        "promotions_carried": int(last_status.get("promotions") == "CARRIED"),
        "promotions_excluded": int(last_status.get("promotions") == "EXCLUDED"),
        "discounted_values_empty": int(disc_null > 0),
        "watchdog_late_at_due": sum(1 for s in watch_due.values() if s == "LATE"),
        "watchdog_missing_at_cutoff": sum(1 for s in watch_cutoff.values() if s == "MISSING"),
    }
    if mode == "policy":
        metrics.update({"expected_final_state": STATE_CODE[exp_state], "expected_first_release_tick": exp_tick,
                        "expected_rereleased": exp_rerel})
    record("E3", case_name, mode, rep, metrics,
           detail={"state": state, "gold_dates": dates, "input_status": last_status,
                   "watch_due": watch_due, "watch_cutoff": watch_cutoff})
    print(f"rep {rep} {case_name:25s} {mode:6s} state {state} first {first_release} rerel {rereleased} "
          f"dates {dates} inputs {last_status}")


def run_crash_during_publication(rep):
    setup()
    for f in ("orders", "customers", "promotions"):
        deliver(f, D1, 1)
    used, status = inputs_used(MANDATORY | OPTIONAL, MANDATORY, OPTIONAL, {"promotions": "carry"})
    build_candidate(D1)
    staged = {g: table_version(STAGE[g]) for g in G}
    try:
        publish(6, "policy", status, crash_after_first=True, staged=staged)
    except InjectedFailure:
        pass
    # before recovery
    last_rel = registry_latest(status="RELEASED")
    pinned = json.loads(last_rel["versions"])["published"]
    pinned_dates = {gold_dates_at(g, pinned[g]) for g in G}
    latest_dates = {gold_dates(g)[0] for g in G}
    m = {"registry_shows_previous_release": int(last_rel["cycle"] == D0),
         "pinned_read_consistent": int(len(pinned_dates) == 1),
         "latest_read_mixed_before_recovery": int(len(latest_dates) > 1)}
    # rerun: registry says STAGED -> publish from the recorded versions.
    # rebuild staging with other data first, it shouldn't be used
    build_candidate(D0)
    st = registry_latest(D1)
    action = publication_action(st["status"])
    rec_staged = json.loads(st["versions"])["staged"]
    if action == "PUBLISH_FROM_STAGED":
        publish(7, "policy", status, staged=rec_staged, recovering=True)
    final = registry_latest(status="RELEASED")
    final_dates = {gold_dates(g)[0] for g in G}
    m.update({"recovered_release_is_cycle": int(final["cycle"] == D1),
              "tables_consistent_after_recovery": int(final_dates == {D1}),
              "staged_versions_reused": int(rec_staged == staged)})
    record("E3", "crash_during_publication", "policy", rep, m)
    print(f"rep {rep} crash_during_publication {m}")


def gold_dates_at(name, version):
    return str(read_at(name, version).select("orders_asof").first()[0])


def run_transactional(rep):
    # needs catalog commits, otherwise recorded as error
    try:
        setup()
        for g in G:
            spark.sql(f"ALTER TABLE {tbl(g)} SET TBLPROPERTIES ('delta.feature.catalogManaged' = 'supported')")
        for f in ("orders", "customers", "promotions"):
            deliver(f, D1, 1)
        build_candidate(D1)
        before = {g: table_version(g) for g in G}
        stmts = [f"INSERT OVERWRITE {tbl(g)} SELECT * FROM {tbl(STAGE[g])}" for g in G]
        first_error = ""
        try:  # fail after both writes, nothing should commit
            spark.sql("BEGIN ATOMIC " + "; ".join(stmts) + "; SELECT raise_error('injected failure'); END;")
        except Exception as e:
            first_error = str(e)
        failure_was_injected = int("injected failure" in first_error)
        rolled_back = int({g: table_version(g) for g in G} == before and gold_dates(G[0])[0] == D0)
        spark.sql("BEGIN ATOMIC " + "; ".join(stmts) + "; END;")
        committed = int({gold_dates(g)[0] for g in G} == {D1})
        record("E3", "transactional", "policy", rep, {"failure_was_injected": failure_was_injected,
                                                      "rolled_back_together": rolled_back,
                                                      "committed_together": committed, "error": 0},
               detail={"first_block_error": first_error[:300]})
        print(f"rep {rep} transactional injected={failure_was_injected} rolled_back={rolled_back} committed={committed}")
    except Exception as e:
        record("E3", "transactional", "policy", rep, {"error": 1}, detail={"error": str(e)[:300]})
        print(f"rep {rep} transactional not available: {str(e)[:120]}")

# COMMAND ----------

for rep in range(DETERMINISTIC_REPS):
    for case_name, (arrivals, appr_req, appr, opt_mode) in CASES.items():
        for mode in ("policy", "clock"):
            run_case(case_name, arrivals, appr_req, appr, opt_mode, mode, rep)
    run_crash_during_publication(rep)
    run_transactional(rep)

# COMMAND ----------

display(spark.sql(f"""
  SELECT case_name, mode, metric, percentile(value, 0.5) AS median, min(value) AS min, max(value) AS max, count(*) AS runs
  FROM {RESULTS} WHERE experiment = 'E3' AND run_ts = '{RUN_TS}'
  GROUP BY ALL ORDER BY case_name, mode, metric"""))
