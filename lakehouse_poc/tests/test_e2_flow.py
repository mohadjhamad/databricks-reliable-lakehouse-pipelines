# E2 crash / commit order with a fake target table. python3 tests/test_e2_flow.py
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ns = {}
exec(open(os.path.join(HERE, "..", "01_logic.py")).read(), ns)
src = open(os.path.join(HERE, "..", "20_E2_commit_ordering.py")).read()
defs = src[src.index("TASK = "):src.index("# S9 replay")].replace("# COMMAND ----------", "")
class InjectedFailure(Exception): pass
ns.update(InjectedFailure=InjectedFailure, ROWS=5, BASE_DATES=["d0", "d1", "d2"])
exec(defs, ns)

target, ckpt, txn = [], {}, {}
def batch_df(batch_id, day, seq): return [(seq * 10_000_000 + i, batch_id) for i in range(ns["ROWS"])]
def write_output(df, mode, batch_id, seq, app_id):
    global target
    if mode == "append":
        target += df
    elif mode == "append_idempotent":
        if txn.get(app_id, 0) < seq:
            target += df; txn[app_id] = seq
    elif mode == "scoped_overwrite":
        target = [r for r in target if r[1] != batch_id] + df
    else:
        keys = {r[0] for r in df}; target = [r for r in target if r[0] not in keys] + df
def measure():
    ids = [r[0] for r in target]
    return len(ids), len(ids) - len(set(ids)), 3 * ns["ROWS"] - len(set(ids))
ns.update(batch_df=batch_df, write_output=write_output, new_run_id=lambda: "r", table_version=lambda t: 0,
          ckpt_read=lambda task, b: {k[2]: v for k, v in ckpt.items() if k[:2] == (task, b)},
          ckpt_write=lambda task, b, step, status, run_id, pinned=None, output_version=None:
              ckpt.__setitem__((task, b, step), {"status": status}))
for mode in ("append", "append_idempotent", "merge", "scoped_overwrite", "checkpoint_first"):
    target.clear(); ckpt.clear(); txn.clear()
    ns["run_all"](mode, "app", inject=True)
    n, dup, missing = measure()
    if mode == "append": assert dup == ns["ROWS"] and missing == 0
    elif mode == "checkpoint_first": assert missing == ns["ROWS"] and dup == 0
    else: assert dup == 0 and missing == 0
    print("ok", mode, "rows", n, "duplicates", dup, "missing", missing)

# S9: seq guard + forward-only watermark
rows = {k: (2, "SHIPPED") for k in range(5)}  # after batch 2
for k in rows:  # replay batch 1
    if ns["merge_should_replace"](1, rows[k][0]): rows[k] = (1, "NEW")
assert all(v == (2, "SHIPPED") for v in rows.values())
assert ns["advance_watermark"](2, 2, 1) == 2
print("E2 flow: all modes as expected")
