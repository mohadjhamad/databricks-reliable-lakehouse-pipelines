# Databricks notebook source
# MAGIC %md
# MAGIC ## Decision rules
# MAGIC Plain Python, no Spark, so the rules can be tested locally (`tests/test_logic.py`). Loaded by `00_common`.
# MAGIC
# MAGIC | function | paper |
# MAGIC |---|---|
# MAGIC | `must_run`, `first_step_to_run` | Eq. 1, Algorithm 1 |
# MAGIC | `merge_should_replace`, `advance_watermark` | batch order, watermark |
# MAGIC | `batch_fails` | Eq. 2 |
# MAGIC | `row_outcome`, `counts_balance` | row split, Eq. 3 |
# MAGIC | `gate_passes` | Eq. 4 |
# MAGIC | `release_decision`, `inputs_used` | Algorithm 2 |
# MAGIC | `publication_action` | rerun after a failed publish |
# MAGIC | `feed_status` | watchdog |

# COMMAND ----------

DONE, RUNNING, FAILED = "DONE", "RUNNING", "FAILED"


def must_run(status, pinned_versions, current_versions, recorded_output=None, current_output=None,
             recorded_fingerprint=None, current_fingerprint=None):
    # Eq. 1. Output and config are only compared when they were recorded.
    if status != DONE:
        return True
    for table, consumed in (pinned_versions or {}).items():
        if current_versions.get(table, -1) > consumed:
            return True
    if recorded_output is not None and current_output is not None and current_output != recorded_output:
        return True
    if recorded_fingerprint is not None and current_fingerprint is not None and current_fingerprint != recorded_fingerprint:
        return True
    return False


def first_step_to_run(steps):
    # Algorithm 1 lines 2-6. Returns the 0-based index of the first step to run
    # (everything after it runs too), or len(steps) if nothing has to run.
    for i, s in enumerate(steps):
        if must_run(s.get("status"), s.get("pinned"), s.get("current", {}),
                    s.get("recorded_output"), s.get("current_output"),
                    s.get("recorded_fingerprint"), s.get("current_fingerprint")):
            return i
    return len(steps)


def merge_should_replace(incoming_seq, stored_seq):
    # older batch never overwrites a newer row
    return stored_seq is None or incoming_seq >= stored_seq


class WatermarkConflict(Exception):
    pass


def advance_watermark(current, expected, candidate):
    # compare-and-set, only moves forward. expected = value read at the start of the run
    if current != expected:
        raise WatermarkConflict(f"watermark is {current}, run expected {expected}")
    return candidate if current is None or candidate > current else current


def batch_fails(n, n_error_unfixable, critical_violated, theta):
    # Eq. 2. An empty batch should have been caught by the readiness check already.
    if n <= 0:
        raise ValueError("empty batch: handle it as missing data in the readiness check")
    return (n_error_unfixable / n) > theta or bool(critical_violated)


def row_outcome(errors, fixable, warnings, passes_after_fix):
    # precedence: unfixable error > fixable error > warning > valid
    errors, fixable, warnings = set(errors), set(fixable), set(warnings)
    if errors:
        if errors <= fixable:
            return "fixed" if passes_after_fix else "quarantined"
        return "quarantined"
    return "warned" if warnings else "valid"


def counts_balance(n, valid, warned, fixed, quarantined):  # Eq. 3
    return n == valid + warned + fixed + quarantined


def gate_passes(asof_by_feed, mandatory, d_c, a_in, a_gold, eps_abs, eps_rel):
    # Eq. 4
    fresh = all(asof_by_feed.get(i) is not None and asof_by_feed[i] >= d_c for i in mandatory)
    return fresh and abs(a_in - a_gold) <= max(eps_abs, eps_rel * abs(a_in))


def release_decision(fresh, mandatory, optional, now, due, wait,
                     gate_ok=True, approval_required=False, approved=False):
    # Algorithm 2 -> WAIT / HELD / PARTIAL / RELEASED
    fresh, mandatory, optional = set(fresh), set(mandatory), set(optional)
    if fresh != (mandatory | optional) and now < due + wait:
        return "WAIT"
    if not mandatory <= fresh:
        return "HELD"
    if not gate_ok:
        return "HELD"
    missing_optional = optional - fresh
    if missing_optional and approval_required and not approved:
        return "HELD"
    return "PARTIAL" if missing_optional else "RELEASED"


def inputs_used(fresh, mandatory, optional, modes):
    # Algorithm 2 line 8. modes: optional feed -> "exclude" or "carry"
    fresh = set(fresh)
    status = {}
    for i in set(mandatory) | set(optional):
        if i in fresh:
            status[i] = "FRESH"
        elif i in optional and modes.get(i, "exclude") == "carry":
            status[i] = "CARRIED"
        elif i in optional:
            status[i] = "EXCLUDED"
        else:
            status[i] = "MISSING"
    used = {i for i, st in status.items() if st in ("FRESH", "CARRIED")}
    return used, status


def publication_action(registry_status):
    # STAGED means the last run failed while publishing, so publish again from the staged versions
    if registry_status is None:
        return "BUILD"
    if registry_status == "STAGED":
        return "PUBLISH_FROM_STAGED"
    return "NOTHING"


def feed_status(now, due, cutoff, arrived_at=None, released_at=None, failed=False):
    # doesn't need a job to have started: no file -> LATE at due, MISSING at cutoff
    if failed:
        return "FAILED"
    if released_at is not None and released_at <= now:
        return "RELEASED"
    if arrived_at is not None and arrived_at <= now:
        return "LATE" if now >= due else "ARRIVED"
    if now >= cutoff:
        return "MISSING"
    if now >= due:
        return "LATE"
    return "EXPECTED"
