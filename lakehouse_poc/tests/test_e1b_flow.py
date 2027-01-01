# E1b control flow with fake tables (no Spark, no real waits)
# python3 tests/test_e1b_flow.py
import hashlib, json, os, time, uuid
HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"time": time, "uuid": uuid, "json": json}
exec(open(os.path.join(HERE, "..", "01_logic.py")).read(), ns)
src = open(os.path.join(HERE, "..", "15_E1b_slow_source.py")).read()
defs = src[src.index('TASK = "e1b_orders_conform"'):src.index("# MAGIC ## Run")]
defs = "\n".join(l for l in defs.splitlines() if not l.startswith("# MAGIC") and "COMMAND" not in l)


class InjectedFailure(Exception):
    pass


slept = []
fake_time = type("T", (), {"sleep": staticmethod(lambda s: slept.append(s)), "perf_counter": staticmethod(time.perf_counter)})
ns.update(InjectedFailure=InjectedFailure, BASE_DATES=["2026-01-15"], F=None, CATEGORIES=[], N_CUSTOMERS=1,
          tbl=lambda n: n, N=1000, WAIT=[120.0, 60.0, 0.0, 0.0], RESULTS="poc_results",
          ThreadPoolExecutor=__import__("concurrent.futures").futures.ThreadPoolExecutor)
exec(defs, ns)
ns["time"] = fake_time  # sleeps are recorded, not waited

versions, content, ckpt, recorded = {}, {}, [], []


def bump(t, value=None):
    versions[t] = versions.get(t, -1) + 1
    if value is not None:
        content[t] = value


def fake_steps():
    S1, S2, S3, CUST, SILVER, BRONZE = ns["S1"], ns["S2"], ns["S3"], ns["CUST"], ns["SILVER"], ns["BRONZE"]
    def load(b, p): ns["slow_source"](1); bump(S1, ("load", content[BRONZE]))
    def conform(b, p): ns["slow_source"](2); bump(S2, ("conform", content[S1], content[CUST]))
    def validate(b, p): ns["slow_source"](3); bump(S3, ("validate", content[S2]))
    def write(b, p): ns["slow_source"](4); bump(SILVER, ("silver", content[S3]))
    return [(1, "load", [BRONZE], S1, load), (2, "conform", [S1, CUST], S2, conform),
            (3, "validate", [S2], S3, validate), (4, "write", [S3], SILVER, write)]


def drop(*names):
    for n in names:
        versions.pop(n, None); content.pop(n, None)


def reset_state():
    drop(ns["S1"], ns["S2"], ns["S3"], ns["SILVER"])
    bump(ns["CUST"], "customers_v0")
    ckpt.clear()


def ckpt_latest(task, b):
    return {r["step"]: {"status": "DONE", "pinned": r["pinned"], "output_version": r["ov"], "config_hash": r["h"]}
            for r in ckpt if r["task"] == task and r["b"] == b}


ns.update(
    steps=fake_steps, drop=drop, reset_state=reset_state, ckpt_latest=ckpt_latest,
    version_or_none=lambda n: versions.get(n), versions_of=lambda names: {n: versions.get(n) for n in set(names)},
    config_hash=lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:16],
    new_run_id=lambda: "r",
    ckpt_done=lambda task, b, step, run_id, pinned, ov, h: ckpt.append(
        {"task": task, "b": b, "step": step, "pinned": dict(pinned), "ov": ov, "h": h}),
    ckpt_clear=lambda task: ckpt.clear(),
    fingerprint=lambda t: json.dumps(content.get(t)),
    record=lambda exp, case, mode, rep, metrics, detail=None: recorded.append((exp, case, mode, metrics)),
    print=lambda *a, **k: None,
)
ns["RUNNERS"].update(checkpoint=ns["run_checkpoint"], full=ns["run_full"])
versions[ns["BRONZE"]] = 0
content[ns["BRONZE"]] = "orders"

# expected slow-source waits in the timed run (the repair)
expect_wait = {("fail_at_2", "checkpoint"): 60, ("fail_at_3", "checkpoint"): 0, ("fail_at_4", "checkpoint"): 0,
               ("no_failure", "checkpoint"): 180}
fail = 0
for case in ns["CASES"]:
    for mode in ("checkpoint", "full"):
        recorded.clear()
        ns["run_trial"](case, mode, 0, 0, 0.0)
        slept.clear()
        # re-run the timed part alone to count the waits it pays
        reset_state()
        k = ns["CASES"][case][0]
        if k is not None and mode == "checkpoint":
            try:
                ns["RUNNERS"][mode](ns["BATCH"], fail_at=k)
            except InjectedFailure:
                pass
        slept.clear()
        ns["RUNNERS"][mode](ns["BATCH"])
        waited = sum(slept)
        exp_c, c, m, met = recorded[-1]
        want = expect_wait.get((case, mode), 180)
        ok = (exp_c == "E1b" and met["steps_as_expected"] and met["output_equals_clean"] and waited == want
              and met["wait_step_1_seconds"] == 120)
        fail += not ok
        print(("ok  " if ok else "FAIL"), f"{case:11s} {mode:10s} steps {met['steps_rerun']} "
              f"waited {waited:.0f}s (expected {want}) equal {met['output_equals_clean']}")
assert ns["WAIT"] == [120.0, 60.0, 0.0, 0.0], "clean run must restore the waits"
assert fail == 0, f"{fail} failures"
print("E1b flow: all cases as expected")
