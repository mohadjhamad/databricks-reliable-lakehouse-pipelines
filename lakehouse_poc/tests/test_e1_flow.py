# E1 control flow with fake tables (no Spark), all cases x all modes
# python3 tests/test_e1_flow.py
import hashlib, json, os, time, uuid
HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"time": time, "uuid": uuid, "json": json}
exec(open(os.path.join(HERE, "..", "01_logic.py")).read(), ns)
src = open(os.path.join(HERE, "..", "10_E1_step_restart.py")).read()
defs = src[src.index('TASK = "e1_orders_conform"'):src.index("# MAGIC ## Run")]
defs = "\n".join(l for l in defs.splitlines() if not l.startswith("# MAGIC") and "COMMAND" not in l)


class InjectedFailure(Exception):
    pass


ns.update(InjectedFailure=InjectedFailure, BASE_DATES=["2026-01-15"], F=None, CATEGORIES=[], N_CUSTOMERS=1,
          tbl=lambda n: n, PARALLEL=False, SIZES=[1000], RESULTS="poc_results")
exec(defs, ns)

versions, content, ckpt_lean, ckpt_naive, recorded = {}, {}, [], {}, []


def bump(t, value=None):
    versions[t] = versions.get(t, -1) + 1
    if value is not None:
        content[t] = value


def fake_steps(bronze):
    R = ns["RULES"]
    def load(b, br, pinned): bump(ns["S1"], ("load", content[bronze]))
    def conform(b, br, pinned): bump(ns["S2"], ("conform", content[ns["S1"]], content[ns["CUST"]]))
    def validate(b, br, pinned): bump(ns["S3"], ("validate", content[ns["S2"]], R["validate"]["high_amount"]))
    def write(b, br, pinned): bump(ns["SILVER"], ("silver", content[ns["S3"]]))
    S1, S2, S3, CUST, SILVER = ns["S1"], ns["S2"], ns["S3"], ns["CUST"], ns["SILVER"]
    return [(1, "load", [bronze], S1, load), (2, "conform", [S1, CUST], S2, conform),
            (3, "validate", [S2], S3, validate), (4, "write", [S3], SILVER, write)]


def ckpt_latest(task, b):
    out = {}
    for r in ckpt_lean:
        if r["task"] == task and r["batch_id"] == b:
            out[r["step"]] = {"status": "DONE", "pinned": r["pinned"], "output_version": r["output_version"],
                              "config_hash": r["config_hash"]}
    return out


def drop(*names):
    for n in names:
        versions.pop(n, None); content.pop(n, None)


def reset_state():
    drop(ns["S1"], ns["S2"], ns["S3"], ns["SILVER"])
    bump(ns["CUST"], "customers_v0")
    ns["RULES"]["validate"] = {"version": "v1", "high_amount": 500}
    ckpt_lean.clear(); ckpt_naive.clear()


def apply_change(case):
    if case == "input_refreshed":
        bump(ns["CUST"], "customers_v1")
    elif case == "output_modified":
        bump(ns["S2"], ("tampered",))
    elif case == "config_changed":
        ns["RULES"]["validate"] = {"version": "v2", "high_amount": 750}


ns.update(
    steps_for=fake_steps, drop=drop, reset_state=reset_state, apply_change=apply_change,
    version_or_none=lambda n: versions.get(n), table_version=lambda n: versions[n], exists=lambda n: n in versions,
    config_hash=lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:16],
    new_run_id=lambda: "r", ckpt_latest=ckpt_latest,
    ckpt_done=lambda task, b, step, run_id, pinned, ov, h: ckpt_lean.append(
        {"task": task, "batch_id": b, "step": step, "pinned": dict(pinned), "output_version": ov, "config_hash": h}),
    ckpt_clear=lambda task: (ckpt_lean.clear(), ckpt_naive.clear()),
    ckpt_read=lambda task, b: {k[2]: v for k, v in ckpt_naive.items() if k[:2] == (task, b)},
    ckpt_write=lambda task, b, step, status, run_id, pinned=None, ov=None, fp=None: ckpt_naive.__setitem__(
        (task, b, step), {"status": status, "pinned": dict(pinned or {}), "output_version": ov, "fingerprint": fp}),
    fingerprint=lambda t: json.dumps(content.get(t)),
    record=lambda exp, case, mode, rep, metrics, detail=None: recorded.append((case, mode, metrics)),
    print=lambda *a, **k: None,
)
ns["RUNNERS"].update(checkpoint=ns["run_checkpoint"], checkpoint_naive=ns["run_checkpoint_naive"],
                     full=ns["run_full"])
versions["e1_src_orders_1000"] = 0
content["e1_src_orders_1000"] = "orders"
ns["SRC"][1000] = "e1_src_orders_1000"

fail = 0
for case in ns["CASES"]:
    for mode in ("checkpoint", "checkpoint_naive", "full"):
        recorded.clear()
        ns["run_trial"](1000, case, mode, 0, 0, 0.0)
        c, m, met = recorded[-1]
        ok = met["steps_as_expected"] and met["output_equals_clean"]
        fail += not ok
        print(("ok  " if ok else "FAIL"), f"{case:16s} {mode:17s} steps {met['steps_rerun']} "
              f"expected {met['expected_steps_rerun']} equal {met['output_equals_clean']}")
# run again with nothing changed -> lean mode should skip everything
reset_state()
ns["run_checkpoint"]("2026-01-15#1", "e1_src_orders_1000")
executed, _ = ns["run_checkpoint"]("2026-01-15#1", "e1_src_orders_1000")
assert executed == [], executed
print("ok   rerun with nothing changed skips all steps")
assert fail == 0, f"{fail} failures"
print("E1 run 2 flow: all cases as expected")
