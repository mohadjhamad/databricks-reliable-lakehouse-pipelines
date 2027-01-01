# E3 flow (Algorithm 2, exclude/carry, watchdog, recovery) with fake tables. python3 tests/test_e3_flow.py
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"json": json}
exec(open(os.path.join(HERE, "..", "01_logic.py")).read(), ns)
src = open(os.path.join(HERE, "..", "30_E3_release_policy.py")).read()
defs = src[src.index("SO, SC, SP ="):src.index("for rep in range(DETERMINISTIC_REPS):")].replace("# COMMAND ----------", "")
class InjectedFailure(Exception): pass
ns.update(InjectedFailure=InjectedFailure, BASE_DATES=["d0", "d1", "d2"], F=None)
exec(defs, ns)
D0, D1, G = ns["D0"], ns["D1"], ns["G"]

st = {}
def reset():
    st.clear(); st.update(feeds={}, stage={}, gold={}, gv={g: 0 for g in G}, sv={g: 0 for g in G}, hist={}, reg=[])
def deliver(feed, d, variant): st["feeds"][feed] = d
def asof(feed): return st["feeds"].get(feed)
def build_candidate(order_date, use_promotions=True):
    p = asof("promotions") if use_promotions else None
    for g in G:
        st["sv"][g] += 1
        st["hist"][(g, st["sv"][g])] = (order_date, asof("customers"), p)
    return 100.0, 100.0
def table_version(name):
    return st["gv"][name] if name in st["gv"] else st["sv"][name.replace("_stage", "")]
def registry_write(cycle, tick, status, mode, versions, input_status):
    st["reg"].append({"cycle": cycle, "status": status, "versions": json.dumps(versions)})
def registry_latest(cycle=None, status=None):
    rows = [r for r in st["reg"] if (cycle is None or r["cycle"] == cycle) and (status is None or r["status"] == status)]
    return rows[-1] if rows else None
def publish(tick, mode, input_status, crash_after_first=False, staged=None, recovering=False, cycle=None):
    cycle = cycle or D1
    staged = staged or dict(st["sv"])
    if not recovering:
        registry_write(cycle, tick, "STAGED", mode, {"staged": staged}, input_status)
    for i, g in enumerate(G):
        st["gold"][g] = st["hist"][(g, staged[g])]; st["gv"][g] += 1
        st["hist"][("gold", g, st["gv"][g])] = st["gold"][g]
        if crash_after_first and i == 0:
            raise InjectedFailure("x")
    registry_write(cycle, tick, "RELEASED", mode, {"staged": staged, "published": dict(st["gv"])}, input_status)
def setup():
    reset()
    for f in ("orders", "customers", "promotions"): deliver(f, D0, 0)
    build_candidate(D0); publish(0, "setup", {}, cycle=D0)
    return dict(st["gv"])
def gold_dates(name=G[0]): return list(st["gold"][name])
def gold_dates_at(name, version): return st["hist"][("gold", name, version)][0]
out = []
def record(exp, case, mode, rep, metrics, detail=None): out.append((case, mode, metrics, detail))
class Q:  # stands in for spark.table(...).where(...).count()
    def table(self, n): return self
    def where(self, c): return self
    def count(self): return 1 if st["gold"][G[0]][2] is None else 0
ns.update(deliver=deliver, asof=asof, build_candidate=build_candidate, table_version=table_version,
          registry_write=registry_write, registry_latest=registry_latest, publish=publish, setup=setup,
          gold_dates=gold_dates, gold_dates_at=gold_dates_at, record=record, spark=Q(), tbl=lambda n: n,
          print=lambda *a, **k: None)

for case, (arr, req, appr, mode_opt) in ns["CASES"].items():
    for mode in ("policy", "clock"):
        ns["run_case"](case, arr, req, appr, mode_opt, mode, 0)
ns["run_crash_during_publication"](0)

inv = {v: k for k, v in ns["STATE_CODE"].items()}
fail = 0
for case, mode, m, d in out:
    if case == "crash_during_publication":
        ok = all(m[k] == 1 for k in m)
    elif mode == "policy":
        exp = ns["EXPECTED"][case]
        got = (inv[m["final_state"]], m["first_release_tick"], m["rereleased"])
        ok = got == exp
        if got[0] == "HELD": ok = ok and m["lkg_preserved"] == 1
        if case == "optional_missing": ok = ok and m["promotions_carried"] == 1 and m["discounted_values_empty"] == 0
        if case == "optional_missing_exclude": ok = ok and m["promotions_excluded"] == 1 and m["discounted_values_empty"] == 1
    else:
        ok = m["mixed_business_dates"] == (0 if case == "all_on_time" else 1)
    fail += not ok
    print(("ok  " if ok else "FAIL"), f"{case:26s} {mode:6s}", {k: v for k, v in m.items() if not k.startswith("expected")})
assert fail == 0, f"{fail} failures"
print("E3 flow: all cases as expected")
