# tests for 01_logic.py, no Spark. python3 tests/test_logic.py
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ns = {}
exec(open(os.path.join(HERE, "..", "01_logic.py")).read(), ns)
g = type("L", (), ns)


def test_skip_rule():
    done = {"status": g.DONE, "pinned": {"orders": 3}, "current": {"orders": 3}}
    assert not g.must_run(done["status"], done["pinned"], done["current"])
    assert g.must_run(g.DONE, {"orders": 3}, {"orders": 4})  # input refreshed by another process
    assert g.must_run(g.RUNNING, {"orders": 3}, {"orders": 3})  # crash left the step RUNNING
    assert g.must_run(None, {}, {})  # never ran
    steps = [
        {"status": g.DONE, "pinned": {"bronze": 1}, "current": {"bronze": 1}},
        {"status": g.DONE, "pinned": {"stg1": 1, "customers": 5}, "current": {"stg1": 1, "customers": 5}},
        {"status": g.FAILED, "pinned": {"stg2": 1}, "current": {"stg2": 1}},
        {"status": None, "pinned": {}, "current": {}},
    ]
    assert g.first_step_to_run(steps) == 2  # S3: resume at step 3
    steps[1]["current"]["customers"] = 6
    assert g.first_step_to_run(steps) == 1  # S4: rerun from step 2
    all_done = [{"status": g.DONE, "pinned": {"t": 1}, "current": {"t": 1}}] * 4
    assert g.first_step_to_run(all_done) == 4
    # own output modified outside the task, and a new code/configuration version
    assert g.must_run(g.DONE, {"a": 1}, {"a": 1}, recorded_output=7, current_output=8)
    assert not g.must_run(g.DONE, {"a": 1}, {"a": 1}, recorded_output=7, current_output=7)
    assert g.must_run(g.DONE, {"a": 1}, {"a": 1}, recorded_fingerprint="v1", current_fingerprint="v2")
    steps = [dict(status=g.DONE, pinned={"a": 1}, current={"a": 1}, recorded_fingerprint="h", current_fingerprint="h"),
             dict(status=g.DONE, pinned={"b": 1}, current={"b": 1}, recorded_output=3, current_output=4),
             dict(status=g.DONE, pinned={"c": 1}, current={"c": 1})]
    assert g.first_step_to_run(steps) == 1


def test_batch_order():
    assert g.merge_should_replace(5, 4) and g.merge_should_replace(5, 5) and g.merge_should_replace(1, None)
    assert not g.merge_should_replace(3, 4)  # S9: an older batch never wins
    assert g.advance_watermark(10, 10, 12) == 12
    assert g.advance_watermark(10, 10, 8) == 10  # never moves back
    assert g.advance_watermark(None, None, 3) == 3
    try:
        g.advance_watermark(12, 10, 11)  # another run moved it meanwhile
        raise AssertionError("conflict expected")
    except g.WatermarkConflict:
        pass


def test_threshold():
    assert not g.batch_fails(1000, 20, False, 0.05)  # S6: 2% passes
    assert g.batch_fails(1000, 300, False, 0.05)  # S5: 30% fails
    assert g.batch_fails(1000, 0, True, 0.05)  # critical rule always fails
    assert not g.batch_fails(1000, 50, False, 0.05)  # exactly at theta passes
    try:
        g.batch_fails(0, 0, False, 0.05)
        raise AssertionError("empty batch must raise")
    except ValueError:
        pass


def test_row_outcome_precedence():
    assert g.row_outcome({"cust"}, set(), set(), False) == "quarantined"
    assert g.row_outcome({"cust", "cat"}, {"cat"}, set(), True) == "quarantined"  # unfixable wins
    assert g.row_outcome({"cat"}, {"cat"}, {"email"}, True) == "fixed"  # fixed beats warned
    assert g.row_outcome({"cat"}, {"cat"}, set(), False) == "quarantined"  # fix did not help
    assert g.row_outcome(set(), set(), {"email"}, False) == "warned"
    assert g.row_outcome(set(), set(), set(), False) == "valid"
    assert g.counts_balance(10, 6, 2, 1, 1) and not g.counts_balance(10, 6, 2, 1, 2)


def test_gate():
    asof = {"orders": 20, "customers": 20, "promotions": 19}
    assert g.gate_passes(asof, ["orders", "customers"], 20, 1000.0, 1000.004, 0.01, 1e-6)
    assert not g.gate_passes(asof, ["orders", "customers", "promotions"], 20, 1000.0, 1000.0, 0.01, 1e-6)
    assert not g.gate_passes(asof, ["orders"], 20, 1000.0, 990.0, 0.01, 1e-6)
    assert g.gate_passes(asof, ["orders"], 20, 1e9, 1e9 + 50, 0.01, 1e-6)  # relative term scales


def test_release_policy():
    M, O = {"orders", "customers"}, {"promotions"}
    due, wait = 4, 2
    assert g.release_decision(M | O, M, O, 3, due, wait) == "RELEASED"
    assert g.release_decision(M, M, O, 5, due, wait) == "WAIT"  # inside the window
    assert g.release_decision(M, M, O, 6, due, wait) == "PARTIAL"  # S8
    assert g.release_decision({"orders"} | O, M, O, 6, due, wait) == "HELD"  # S7
    assert g.release_decision(M, M, O, 6, due, wait, approval_required=True) == "HELD"
    assert g.release_decision(M, M, O, 6, due, wait, approval_required=True, approved=True) == "PARTIAL"
    assert g.release_decision(M | O, M, O, 6, due, wait, gate_ok=False) == "HELD"


def test_inputs_used_and_publication():
    M, O = {"orders", "customers"}, {"promotions"}
    used, st = g.inputs_used(M, M, O, {"promotions": "carry"})
    assert used == M | O and st["promotions"] == "CARRIED"
    used, st = g.inputs_used(M, M, O, {"promotions": "exclude"})
    assert used == M and st["promotions"] == "EXCLUDED"
    used, st = g.inputs_used({"orders", "promotions"}, M, O, {})
    assert st["customers"] == "MISSING" and "customers" not in used
    assert g.publication_action(None) == "BUILD"
    assert g.publication_action("STAGED") == "PUBLISH_FROM_STAGED"  # S10
    assert g.publication_action("RELEASED") == "NOTHING"


def test_watchdog():
    assert g.feed_status(now=2, due=4, cutoff=8) == "EXPECTED"
    assert g.feed_status(now=4, due=4, cutoff=8) == "LATE"  # S1: no job needed
    assert g.feed_status(now=8, due=4, cutoff=8) == "MISSING"
    assert g.feed_status(now=3, due=4, cutoff=8, arrived_at=2) == "ARRIVED"
    assert g.feed_status(now=5, due=4, cutoff=8, arrived_at=2) == "LATE"  # arrived, not released
    assert g.feed_status(now=5, due=4, cutoff=8, arrived_at=2, released_at=3) == "RELEASED"
    assert g.feed_status(now=5, due=4, cutoff=8, failed=True) == "FAILED"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
