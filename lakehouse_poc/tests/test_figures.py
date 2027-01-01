# runs the helper cell of 95_figures_tables on made-up numbers (test only, not results)
# and checks all figures/tables get written and the LaTeX compiles. python3 tests/test_figures.py [out_dir]
import os, random, subprocess, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "95_figures_tables.py")).read()
cell = src[src.index("# helpers - pandas/matplotlib only"):src.index("files = build_all(")].replace("# COMMAND ----------", "")
ns = {}
exec(cell, ns)
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/figtest"
rnd = random.Random(1)
rows = []
def add(exp, case, mode, rep, **m):
    rows.extend(dict(experiment=exp, case_name=case, mode=mode, repetition=rep, metric=k, value=float(v)) for k, v in m.items())
for rep in range(3):
    for n in (100_000, 1_000_000, 5_000_000):
        work = 1.0 + n / 1e6 * 2.0
        cases = ["fail_at_2", "fail_at_3", "fail_at_4", "no_failure"] + (
            ["input_refreshed", "output_modified", "config_changed"] if n == 100_000 else [])
        for c in cases:
            k = {"fail_at_2": 3, "fail_at_3": 2, "fail_at_4": 1, "no_failure": 4, "input_refreshed": 3,
                 "output_modified": 3, "config_changed": 2}[c]
            for mode, over in (("checkpoint", 2.0), ("checkpoint_naive", 6.0), ("full", 0.0)):
                steps = 4 if mode == "full" else k
                w = steps * work + rnd.random()
                st, cm = (0.0, 0.0) if mode == "full" else (over * 0.5, over * steps * 0.5)
                add("E1", f"{c}@{n}", mode, rep, repair_seconds=w + st + cm, work_seconds=w, state_seconds=st,
                    commit_seconds=cm, steps_rerun=steps, steps_as_expected=1, output_equals_clean=1)
                if c == "fail_at_4":
                    add("E1", f"{c}@{n}", mode, rep, work_step_4_seconds=work + (0.3 if mode != "full" else 0))
    # E1b: step times 120 + 60 + 2 + 3 s (made up)
    wst = [120.0, 60.0, 2.0, 3.0]
    for c, k in (("fail_at_2", 2), ("fail_at_3", 3), ("fail_at_4", 4), ("no_failure", 1)):
        for mode in ("checkpoint", "full"):
            run = list(range(k, 5)) if mode == "checkpoint" else [1, 2, 3, 4]
            w = sum(wst[i - 1] for i in run) + rnd.random()
            st, cm = (1.6, 1.75 * len(run)) if mode == "checkpoint" else (0.0, 0.0)
            add("E1b", f"{c}@100000", mode, rep, repair_seconds=w + st + cm, work_seconds=w, state_seconds=st,
                commit_seconds=cm, steps_rerun=len(run), steps_as_expected=1, output_equals_clean=1,
                **{f"work_step_{i}_seconds": wst[i - 1] for i in run})
    for m in ns["E2_CRASH"]:
        if m == "append_idempotent":
            add("E2", "crash_between_commits", m, rep, error=1); continue
        add("E2", "crash_between_commits", m, rep, duplicate_rows=100 if m == "append" else 0,
            missing_rows=100 if m == "checkpoint_first" else 0, output_equals_clean=int(m not in ("append", "checkpoint_first")), error=0)
    add("E2", "replay_older_batch", "merge_plain", rep, overwritten_newer_rows=40, watermark_moved_back=1)
    add("E2", "replay_older_batch", "merge_seq_guard", rep, overwritten_newer_rows=0, watermark_moved_back=0)
    for m in ("merge_plain", "merge_with_delete", "scoped_overwrite"):
        add("E2", "changed_input", m, rep, stale_rows=7 if m == "merge_plain" else 0, output_equals_clean=int(m != "merge_plain"))
    for c in ns["E3_CASES"]:
        add("E3", c, "policy", rep, final_state=3, first_release_tick=4, rereleased=0, mixed_business_dates=0, lkg_preserved=0)
        add("E3", c, "clock", rep, mixed_business_dates=1)
    add("E3", "crash_during_publication", "policy", rep, registry_shows_previous_release=1, pinned_read_consistent=1,
        latest_read_mixed_before_recovery=1, staged_versions_reused=1, tables_consistent_after_recovery=1)
    add("E3", "transactional", "policy", rep, error=0, failure_was_injected=1, rolled_back_together=1,
        committed_together=1)
    for c, x in ns["E4_RATES"] + [("critical", None)]:
        stop = int(c == "critical" or (x or 0) >= 10)
        add("E4", c, "inline", rep, batch_failed=stop, quarantined=0 if stop else x * 10, fixed=0 if stop else x * 5,
            bad_rows_in_silver=0, bad_rows_reaching_gold=0, balance_ok=1)
        add("E4", c, "posthoc", rep, batch_failed=0, bad_rows_in_silver=(x or 0.1) * 10,
            bad_rows_reaching_gold=(x or 0.1) * 10)
long = pd.DataFrame(rows)
checks = pd.DataFrame([dict(scenario="S2", check="no duplicates", runs=3, passed=3)])
files = ns["build_all"](long, checks, out)
assert "fig_e1b_saving.pdf" in files and "e1b_summary.csv" in files, files
sm = pd.read_csv(os.path.join(out, "e1b_summary.csv"))
print(sm[["case", "checkpoint_s", "full_s", "saved_pct", "saved_s", "predicted_saved_s"]].round(1).to_string(index=False))
ns["write_template"](os.path.join(out, "results_templates.tex"))
for f in files + ["results_templates.tex"]:
    assert os.path.getsize(os.path.join(out, f)) > 0, f
import shutil
cls = os.path.join(HERE, "..", "..", "paper", "IEEEtran.cls")
if os.path.exists(cls):
    shutil.copy(cls, out)
for tex in ("tables_results.tex", "results_templates.tex"):
    doc = os.path.join(out, "check_" + tex)
    preamble = ("\\documentclass[journal]{IEEEtran}" if os.path.exists(os.path.join(out, "IEEEtran.cls"))
                else "\\documentclass[twocolumn]{article}")
    open(doc, "w").write(preamble + "\\usepackage{booktabs,xcolor}\\begin{document}\\input{"
                         + tex + "}\\end{document}\n")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", os.path.basename(doc)],
                       cwd=out, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:]
print("figures and tables: all produced;", ", ".join(files))
