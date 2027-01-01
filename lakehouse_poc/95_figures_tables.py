# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## Figures and tables
# MAGIC Run `90_summary` first. Uses the latest run of each experiment and writes to the `poc_outputs` volume:
# MAGIC - `fig_e1_saving` - E1, time saved by checkpoint repair vs full rerun, by delivery size (dashed = no failure, i.e. the cost of checkpoints)
# MAGIC - `fig_e1b_saving` - E1b, repair time with slow early steps: checkpoint vs full rerun, with the saving in %
# MAGIC - `fig_e2_commit` - E2, duplicate/missing rows after a crash between the two commits
# MAGIC - `fig_e4_quality` - E4, bad rows in silver vs fault rate
# MAGIC - `tables_results.tex` - LaTeX tables, median [min-max] over reps, plus the checks
# MAGIC - `results_long.csv`, `e1_summary.csv`, `e1b_summary.csv` - raw values
# MAGIC
# MAGIC Figures are 3.5 in wide (IEEE column), grayscale with hatching. Experiments with no results are skipped.

# COMMAND ----------

# MAGIC %run ./00_common

# COMMAND ----------

import os
import pandas as pd

res = spark.table(RESULTS)
latest = res.groupBy("experiment").agg(F.max("run_ts").alias("run_ts"))
long = res.join(latest, ["experiment", "run_ts"]).drop("detail").toPandas()
checks = spark.table(tbl("poc_checks")).toPandas() if exists("poc_checks") else pd.DataFrame()
print("runs used:", latest.toPandas().to_dict("records"))

# COMMAND ----------

# helpers - pandas/matplotlib only, no Spark (tests/test_figures.py runs this cell locally)
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "hatch.linewidth": 0.5,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
COL_W = 3.5  # inches
DARK, LIGHT, EDGE = "0.30", "0.82", "0.15"

CASE_LABEL = {
    # E1
    "fail_at_2": "Failure at step 2", "fail_at_3": "Failure at step 3", "fail_at_4": "Failure at step 4",
    "input_refreshed": "Input refreshed", "output_modified": "Output modified", "config_changed": "Rules changed",
    # E2
    "crash_between_commits": "Failure between commits", "replay_older_batch": "Older batch replayed",
    "changed_input": "Corrected input reprocessed",
    # E3
    "all_on_time": "All on time", "optional_late": "Optional feed late", "optional_missing": "Optional missing (carry)",
    "optional_missing_exclude": "Optional missing (exclude)", "mandatory_late_in_window": "Mandatory late, in window",
    "mandatory_missing": "Mandatory missing", "partial_approval_refused": "Partial release not approved",
    "crash_during_publication": "Failure during publication", "transactional": "Multi-table transaction",
    # E4
    "r_0": "r = 0 %", "r_2": "r = 2 %", "r_10": "r = 10 %", "r_30": "r = 30 %", "r_40": "r = 40 %",
    "critical": "Critical rule broken",
}
MODE_LABEL = {
    "checkpoint": "Checkpoint", "checkpoint_naive": "Checkpoint (run 1)", "full": "Full re-run",
    "append": "Plain append", "append_idempotent": "Idempotent append", "merge": "MERGE on key",
    "scoped_overwrite": "Batch-scoped overwrite", "checkpoint_first": "Checkpoint first",
    "merge_plain": "Plain MERGE", "merge_seq_guard": "MERGE with sequence guard",
    "merge_with_delete": "MERGE with batch delete",
    "policy": "Algorithm 2", "clock": "Clock (baseline)", "inline": "In-line checks", "posthoc": "Checks after write",
}
STATE_NAME = {0: "--", 1: "Held", 2: "Partial", 3: "Released"}
E1_ORDER = ["fail_at_2", "fail_at_3", "fail_at_4", "no_failure", "input_refreshed", "output_modified", "config_changed"]
E1_MODES = ["checkpoint", "checkpoint_naive", "full"]
E1_LABEL = {"fail_at_2": "Failure at step 2", "fail_at_3": "Failure at step 3", "fail_at_4": "Failure at step 4",
            "no_failure": "No failure (normal run)", "input_refreshed": "Customer input refreshed",
            "output_modified": "Step 2 output modified", "config_changed": "Validation rule changed"}
E2_CRASH = ["append", "append_idempotent", "merge", "scoped_overwrite", "checkpoint_first"]
E3_CASES = ["all_on_time", "optional_late", "optional_missing", "optional_missing_exclude",
            "mandatory_late_in_window", "mandatory_missing", "partial_approval_refused"]
E4_RATES = [("r_0", 0), ("r_2", 2), ("r_10", 10), ("r_30", 30), ("r_40", 40)]


def values(long, exp, case, mode, metric):
    s = long[(long.experiment == exp) & (long.case_name == case) & (long["mode"] == mode) & (long.metric == metric)]
    return s["value"].dropna()


def stat(long, exp, case, mode, metric):
    v = values(long, exp, case, mode, metric)
    return None if v.empty else (float(v.median()), float(v.min()), float(v.max()), int(v.size))


def fmt(x, digits):
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.{digits}f}"


def cell(long, exp, case, mode, metric, digits=1, template=False):
    # "median [min--max]", or one value if all reps agree
    if template:
        return r"\tbd"
    s = stat(long, exp, case, mode, metric)
    if s is None:
        return "--"
    med, lo, hi, _ = s
    return fmt(med, digits) if lo == hi else f"{fmt(med, digits)} [{fmt(lo, digits)}--{fmt(hi, digits)}]"


def passes(long, exp, case, mode, metric, template=False):
    if template:
        return r"\tbd"
    v = values(long, exp, case, mode, metric)
    return "--" if v.empty else f"{int((v == 1).sum())}/{v.size}"


def state(long, exp, case, mode, metric, template=False):
    if template:
        return r"\tbd"
    v = values(long, exp, case, mode, metric)
    if v.empty:
        return "--"
    names = sorted({STATE_NAME.get(int(x), "?") for x in v})
    return "/".join(names)


def has(long, exp):
    return (long.experiment == exp).any()


def tex(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def table(caption, label, colspec, header, rows, wide=False, note=None):
    env = "table*" if wide else "table"
    out = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
           " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    if note:
        out.append(rf"\par\smallskip\parbox{{\linewidth}}{{\scriptsize {note}}}")
    out.append(rf"\end{{{env}}}")
    return "\n".join(out)


NOTE = "Median over repetitions; [min--max] when runs differ; k/n = runs meeting the condition; -- = not recorded."


def tables_tex(long, checks, template=False):
    T = template
    parts = [r"% Generated by 95_figures_tables. Median [min--max] over repetitions.",
             r"% Needs \usepackage{booktabs}." + (r" Template: replace every \tbd with a measured value." if T else ""),
             r"\providecommand{\tbd}{\textcolor{red}{TBD}}", ""]
    if T or has(long, "E1"):
        parts += e1_tables(long, T)
    if T or has(long, "E1b"):
        parts.append(e1b_table(long, T))
    if T or has(long, "E2"):
        def unavailable(m):
            e = values(long, "E2", "crash_between_commits", m, "error")
            return not T and not e.empty and (e == 1).all()
        rows = [[tex(CASE_LABEL["crash_between_commits"]) if i == 0 else "", tex(MODE_LABEL[m])]
                + (["n/a", "n/a", "--", "--", "n/a"] if unavailable(m) else
                   [cell(long, "E2", "crash_between_commits", m, "duplicate_rows", 0, T),
                    cell(long, "E2", "crash_between_commits", m, "missing_rows", 0, T), "--", "--",
                    passes(long, "E2", "crash_between_commits", m, "output_equals_clean", T)])
                for i, m in enumerate(E2_CRASH)]
        rows += [[tex(CASE_LABEL["replay_older_batch"]) if i == 0 else "", tex(MODE_LABEL[m]), "--", "--",
                  cell(long, "E2", "replay_older_batch", m, "overwritten_newer_rows", 0, T), "--",
                  passes(long, "E2", "replay_older_batch", m, "watermark_moved_back", T) + r"$^\dagger$"]
                 for i, m in enumerate(["merge_plain", "merge_seq_guard"])]
        rows += [[tex(CASE_LABEL["changed_input"]) if i == 0 else "", tex(MODE_LABEL[m]), "--", "--", "--",
                  cell(long, "E2", "changed_input", m, "stale_rows", 0, T),
                  passes(long, "E2", "changed_input", m, "output_equals_clean", T)]
                 for i, m in enumerate(["merge_plain", "merge_with_delete", "scoped_overwrite"])]
        parts.append(table("E2: Commit Ordering, Batch Order and Changed Inputs", "tab:res_e2", "llccccc",
                           ["Case", "Write mode", "Dup.", "Missing", "Overwritten", "Stale", "= clean"], rows, wide=True,
                           note=NOTE + r" n/a = write mode not available in the workspace. $^\dagger$For the replay case the last column counts runs in which the watermark moved back."))
    if T or has(long, "E3"):
        rows = [[tex(CASE_LABEL[c]), state(long, "E3", c, "policy", "final_state", T),
                 cell(long, "E3", c, "policy", "first_release_tick", 0, T), cell(long, "E3", c, "policy", "rereleased", 0, T),
                 passes(long, "E3", c, "policy", "mixed_business_dates", T),
                 passes(long, "E3", c, "clock", "mixed_business_dates", T),
                 passes(long, "E3", c, "policy", "lkg_preserved", T)] for c in E3_CASES]
        parts.append(table("E3: Release Policies (Algorithm 2)", "tab:res_e3", "lcccccc",
                           ["Case", "State", "First tick", "Re-rel.", "Mixed (Alg. 2)", "Mixed (clock)", "LKG kept"],
                           rows, wide=True, note=NOTE + " Ticks: due 4, deadline 6, cutoff 8; -1 = never released. "
                                                        "LKG = last known-good release (applies to held products). Carry forward uses the last released "
                                                        "promotions on purpose and labels them, so it counts as mixed."))
        crash = [("Registry kept the previous release", "registry_shows_previous_release"),
                 ("Pinned reads consistent during the failure", "pinned_read_consistent"),
                 ("Latest-version reads mixed during the failure", "latest_read_mixed_before_recovery"),
                 ("Rerun published from the recorded staged versions", "staged_versions_reused"),
                 ("Both tables at the new cycle after the rerun", "tables_consistent_after_recovery")]
        rows = [[tex(lbl), passes(long, "E3", "crash_during_publication", "policy", m, T)] for lbl, m in crash]
        tx_err = values(long, "E3", "transactional", "policy", "error")
        if T or (not tx_err.empty and (tx_err == 0).any()):
            rows += [["Transaction failed for the injected reason", passes(long, "E3", "transactional", "policy", "failure_was_injected", T)],
                     ["Transaction rolled back both tables", passes(long, "E3", "transactional", "policy", "rolled_back_together", T)],
                     ["Transaction committed both tables", passes(long, "E3", "transactional", "policy", "committed_together", T)]]
        elif not tx_err.empty:
            rows += [["Multi-table transaction", "not available"]]
        parts.append(table("E3: Failure During Publication of a Two-Table Product", "tab:res_e3b", "lc",
                           ["Condition", "Runs"], rows, note="k/n = runs meeting the condition."))
    if T or has(long, "E4"):
        rows = []
        for c, _ in E4_RATES + [("critical", None)]:
            for m in ("inline", "posthoc"):
                rows.append([tex(CASE_LABEL[c]) if m == "inline" else "", tex(MODE_LABEL[m]),
                             passes(long, "E4", c, m, "batch_failed", T),
                             cell(long, "E4", c, m, "quarantined", 0, T) if m == "inline" else "--",
                             cell(long, "E4", c, m, "fixed", 0, T) if m == "inline" else "--",
                             cell(long, "E4", c, m, "bad_rows_in_silver", 0, T),
                             cell(long, "E4", c, m, "bad_rows_reaching_gold", 0, T),
                             passes(long, "E4", c, m, "balance_ok", T) if m == "inline" else "--"])
        parts.append(table("E4: In-Line Data Quality (Eq.~(2), Eq.~(3))", "tab:res_e4", "llcccccc",
                           ["Faults", "Checks", "Stopped", "Quar.", "Fixed", "Bad in silver", "Bad in gold", "Balance"],
                           rows, wide=True, note=NOTE + r" $r$ = injected fault rate; $\theta = 5\%$. Bad in gold ="
                                                     r" orders counted in the gold table beyond the rule-valid silver rows."))
    if T or len(checks):
        if T:
            rows = [[r"\tbd", r"\tbd", r"\tbd"]]
        else:
            rows = [[tex(str(r.scenario)), tex(str(r.check)), f"{int(r.passed)}/{int(r.runs)}"] for r in checks.itertuples()]
        parts.append(table("Expectation Checks (Fixed Before Running)", "tab:res_checks", "llc",
                           ["Scen.", "Check", "Passed"], rows, wide=True,
                           note="0/0 = no runs for the check (e.g., a feature not available in the workspace)."))
    return "\n\n".join(parts) + "\n"


def _save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".png"), bbox_inches="tight")
    plt.close(fig)
    return [name + ".pdf", name + ".png"]


def e1_frame(long):
    # case_name is "case@rows"
    d = long[(long.experiment == "E1") & long.case_name.str.contains("@", na=False)].copy()
    if d.empty:
        return d
    d[["case", "rows"]] = d["case_name"].str.split("@", expand=True)
    d["rows"] = d["rows"].astype(int)
    return d


def e1_stat(d, rows, case, mode, metric):
    v = d[(d.rows == rows) & (d.case == case) & (d["mode"] == mode) & (d.metric == metric)]["value"].dropna()
    return None if v.empty else (float(v.median()), float(v.min()), float(v.max()), int(v.size))


def rows_label(n):
    return f"{n // 1_000_000}M" if n % 1_000_000 == 0 else (f"{n // 1000}k" if n % 1000 == 0 else str(n))


def e1_fmt(s, digits=1, template=False):
    if template:
        return r"\tbd"
    if s is None:
        return "--"
    med, lo, hi, _ = s
    return fmt(med, digits) if lo == hi else f"{fmt(med, digits)} [{fmt(lo, digits)}--{fmt(hi, digits)}]"


def e1_summary(long):
    d = e1_frame(long)
    out = []
    if d.empty:
        return pd.DataFrame(out)
    for n in sorted(d.rows.unique()):
        for case in [c for c in E1_ORDER if ((d.rows == n) & (d.case == c)).any()]:
            row = {"rows": n, "case": case}
            for mode in E1_MODES:
                for metric in ("repair", "work", "state", "commit"):
                    st = e1_stat(d, n, case, mode, f"{metric}_seconds")
                    row[f"{mode}_{metric}_s"] = st[0] if st else None
            st = e1_stat(d, n, case, "checkpoint", "steps_rerun")
            row["checkpoint_steps"] = st[0] if st else None
            if row["checkpoint_repair_s"] is not None and row["full_repair_s"] is not None:
                row["saved_s"] = row["full_repair_s"] - row["checkpoint_repair_s"]
            out.append(row)
    return pd.DataFrame(out)


def e1_tables(long, T):
    d = e1_frame(long)
    sizes = [100_000, 1_000_000, 5_000_000] if T else sorted(d.rows.unique())
    modes = E1_MODES if T else [m for m in E1_MODES if (d["mode"] == m).any()]
    rows = []
    for n in sizes:
        cases = E1_ORDER if T and n == sizes[0] else (E1_ORDER[:4] if T else
                                                      [c for c in E1_ORDER if ((d.rows == n) & (d.case == c)).any()])
        for k, case in enumerate(cases):
            st = None if T else e1_stat(d, n, case, "checkpoint", "steps_rerun")
            rows.append([rows_label(n) if k == 0 else "", tex(E1_LABEL[case]),
                         r"\tbd" if T else (f"{st[0]:.0f} of 4" if st else "--")]
                        + [e1_fmt(None if T else e1_stat(d, n, case, m, "repair_seconds"), 1, T) for m in modes])
    t1 = table("E1: Recovery Time by Delivery Size and Mode", "tab:res_e1", "ll" + "c" * (1 + len(modes)),
               ["Orders", "Case", "Steps"] + [MODE_LABEL[m] + " (s)" for m in modes], rows, wide=True,
               note=NOTE + " Steps = steps re-run by the checkpoint repair; a full re-run always runs 4. For the"
                           " no-failure case the time is a whole run, so the difference between modes is what keeping"
                           " checkpoints costs on a normal run.")
    rows = []
    for n in sizes:
        for m in [x for x in modes if x != "full"] + ["full"]:
            parts = [None if T else e1_stat(d, n, "fail_at_4", m, f"{p}_seconds")
                     for p in ("work", "state", "commit", "repair")]
            rows.append([rows_label(n), tex(MODE_LABEL[m])] + [e1_fmt(p, 1, T) for p in parts])
    t2 = table("E1: Where Recovery Time Goes, Failure at Step 4 (Median s)", "tab:res_e1_parts", "llcccc",
               ["Orders", "Mode", "Work", "State", "Commit", "Total"], rows,
               note="Work = the step functions; state = reading checkpoints, version lookups and skip decisions;"
                    " commit = recording checkpoints.")
    return [t1, t2]


E1B_CASES = ["fail_at_2", "fail_at_3", "fail_at_4", "no_failure"]
E1B_K = {"fail_at_2": 2, "fail_at_3": 3, "fail_at_4": 4, "no_failure": 1}  # first step a repair runs


def med(v):
    v = v.dropna()
    return None if v.empty else float(v.median())


def e1_coefficients(long):
    # c_r, c_d, c_p of Eq. 5, taken from the E1 checkpoint runs
    d = e1_frame(long)
    if d.empty:
        return None
    ck = d[d["mode"] == "checkpoint"]
    piv = ck.pivot_table(index=["case_name", "repetition"], columns="metric", values="value")
    c_r = med(piv["state_seconds"])
    c_d = med(piv["commit_seconds"] / piv["steps_rerun"].where(piv["steps_rerun"] > 0))
    pin = []
    for n in sorted(d.rows.unique()):
        a = e1_stat(d, n, "fail_at_4", "checkpoint", "work_step_4_seconds")
        b = e1_stat(d, n, "fail_at_4", "full", "work_step_4_seconds")
        if a and b:
            pin.append(max(0.0, a[0] - b[0]))
    c_p = float(pd.Series(pin).median()) if pin else 0.0
    if c_r is None or c_d is None:
        return None
    return {"c_r": c_r, "c_d": c_d, "c_p": c_p}


def e1b_summary(long):
    d = long[long.experiment == "E1b"].copy()
    if d.empty:
        return pd.DataFrame()
    d["case"] = d["case_name"].str.split("@").str[0]
    coef = e1_coefficients(long)
    v = lambda c, m, metric: med(d[(d.case == c) & (d["mode"] == m) & (d.metric == metric)]["value"])
    w = {i: v("no_failure", "full", f"work_step_{i}_seconds") for i in range(1, 5)}
    out = []
    for c in E1B_CASES:
        ck, fu = v(c, "checkpoint", "repair_seconds"), v(c, "full", "repair_seconds")
        row = {"case": c, "checkpoint_s": ck, "full_s": fu, "checkpoint_steps": v(c, "checkpoint", "steps_rerun")}
        for m in ("checkpoint", "full"):
            for p in ("work", "state", "commit"):
                row[f"{m}_{p}_s"] = v(c, m, f"{p}_seconds")
        if ck is not None and fu is not None:
            row["saved_s"] = fu - ck
            row["saved_pct"] = 100.0 * (fu - ck) / fu
        k = E1B_K[c]
        if coef and all(w[i] is not None for i in range(1, 5)):
            row["predicted_saved_s"] = (sum(w[i] for i in range(1, k)) - coef["c_r"]
                                        - (4 - k + 1) * (coef["c_d"] + coef["c_p"]))
        out.append(row)
    sm = pd.DataFrame(out)
    if coef:
        for key, val in coef.items():
            sm[key] = val
    return sm


def e1b_table(long, T):
    sm = None if T else e1b_summary(long)
    rows = []
    for c in E1B_CASES:
        if T:
            rows.append([tex(E1_LABEL[c])] + [r"\tbd"] * 6)
            continue
        r = sm[sm.case == c].iloc[0] if len(sm) and (sm.case == c).any() else {}
        f = lambda k, dg=1: "--" if (not len(r)) or k not in r or pd.isna(r[k]) else fmt(round(float(r[k]), dg), dg)
        steps = "--" if not len(r) or pd.isna(r.get("checkpoint_steps")) else f"{float(r['checkpoint_steps']):.0f} of 4"
        cells = [e1_fmt(None if not has(long, "E1b") else _e1b_stat(long, c, "checkpoint"), 1),
                 e1_fmt(None if not has(long, "E1b") else _e1b_stat(long, c, "full"), 1)]
        rows.append([tex(E1_LABEL[c]), steps] + cells + [f("saved_s"), f("saved_pct", 0), f("predicted_saved_s")])
    return table("E1b: Recovery Time with Slow Early Steps", "tab:res_e1b", "lcccccc",
                 ["Case", "Steps", "Checkpoint (s)", "Full re-run (s)", "Saved (s)", "Saved (\\%)", "Eq.~5 (s)"],
                 rows, wide=True,
                 note=NOTE + " Steps 1 and 2 include a simulated wait for a slow source (see the notebook widgets)."
                             " Saved = full re-run minus checkpoint (medians). Eq.~5 = saving predicted from the E1"
                             " coefficients and the E1b step times, before looking at the E1b repairs.")


def _e1b_stat(long, case, mode):
    v = long[(long.experiment == "E1b") & (long.case_name.str.startswith(case + "@")) & (long["mode"] == mode)
             & (long.metric == "repair_seconds")]["value"].dropna()
    return None if v.empty else (float(v.median()), float(v.min()), float(v.max()), int(v.size))


def fig_e1b(long, out_dir):
    sm = e1b_summary(long)
    if sm.empty or "saved_pct" not in sm:
        return []
    sm = sm.set_index("case").reindex(E1B_CASES)
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    x = range(len(E1B_CASES))
    w = 0.38
    ax.bar([i - w / 2 for i in x], sm["full_s"], width=w, color=LIGHT, edgecolor=EDGE, linewidth=0.4,
           hatch="////", label=MODE_LABEL["full"])
    ax.bar([i + w / 2 for i in x], sm["checkpoint_s"], width=w, color=DARK, edgecolor=EDGE, linewidth=0.4,
           label=MODE_LABEL["checkpoint"])
    for i, c in enumerate(E1B_CASES):
        p = sm.loc[c, "saved_pct"]
        if pd.notna(p):
            top = max(sm.loc[c, "full_s"], sm.loc[c, "checkpoint_s"])
            ax.text(i, top * 1.03, f"{p:.0f}% saved" if p >= 0 else f"{-p:.0f}% slower", ha="center", va="bottom", fontsize=6)
    short = {"fail_at_2": "Failure at\nstep 2", "fail_at_3": "Failure at\nstep 3", "fail_at_4": "Failure at\nstep 4",
             "no_failure": "No failure\n(normal run)"}
    ax.set_xticks(list(x), [short[c] for c in E1B_CASES], fontsize=6.5)
    ax.set_ylabel("Recovery time (s, median)")
    ax.set_ylim(0, float(sm[["full_s", "checkpoint_s"]].max().max()) * 1.18)
    ax.grid(axis="y", linewidth=0.3, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.4)
    return _save(fig, out_dir, "fig_e1b_saving")


def fig_e1(long, out_dir):
    sm = e1_summary(long)
    if sm.empty or "saved_s" not in sm:
        return []
    sizes = sorted(sm.rows.unique())
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    styles = {"fail_at_2": ("-", "o", "0.15"), "fail_at_3": ("-", "s", "0.35"), "fail_at_4": ("-", "^", "0.55"),
              "no_failure": ("--", "D", "0.15")}
    for case, (ls, mk, col) in styles.items():
        s = sm[sm.case == case].sort_values("rows")
        if s.empty or s["saved_s"].isna().all():
            continue
        ax.plot(s["rows"], s["saved_s"], linestyle=ls, marker=mk, markersize=3.5, color=col, linewidth=1.0,
                markerfacecolor="white" if case == "no_failure" else col, label=E1_LABEL[case])
    ax.axhline(0, color="0.4", linewidth=0.6)
    ax.text(sizes[0], -0.25, " break-even", va="top", ha="left", fontsize=6, color="0.3")
    ax.set_xscale("log")
    ax.set_xticks(sizes, [rows_label(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Orders per delivery")
    ax.set_ylabel("Time saved vs. full re-run (s)")
    ax.grid(axis="y", linewidth=0.3, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5, handlelength=2.2)
    return _save(fig, out_dir, "fig_e1_saving")


def fig_e2(long, out_dir):
    modes = [m for m in E2_CRASH if not values(long, "E2", "crash_between_commits", m, "error").empty]
    if not modes:
        return []
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    w = 0.38
    top = 0
    for i, m in enumerate(modes):
        err = values(long, "E2", "crash_between_commits", m, "error")
        if (err == 1).all():
            ax.text(i, 0, "n/a", ha="center", va="bottom", fontsize=6)
            continue
        for metric, col, hatch, dx, lbl in [("duplicate_rows", DARK, None, -w / 2, "Duplicate rows"),
                                            ("missing_rows", LIGHT, "////", w / 2, "Missing rows")]:
            s = stat(long, "E2", "crash_between_commits", m, metric)
            if not s:
                continue
            med, lo, hi, _ = s
            top = max(top, hi)
            ax.bar(i + dx, med, width=w, color=col, edgecolor=EDGE, linewidth=0.4, hatch=hatch,
                   label=lbl if not ax.get_legend_handles_labels()[1].count(lbl) else None)
            ax.text(i + dx, med, f"{med:.0f}", ha="center", va="bottom", fontsize=6)
    short = {"append": "Plain\nappend", "append_idempotent": "Idempotent\nappend", "merge": "MERGE\non key",
             "scoped_overwrite": "Scoped\noverwrite", "checkpoint_first": "Checkpoint\nfirst"}
    ax.set_xticks(range(len(modes)), [short[m] for m in modes], fontsize=6.5)
    ax.set_ylabel("Rows after recovery (median)")
    ax.set_ylim(0, max(top, 1) * 1.12)
    ax.grid(axis="y", linewidth=0.3, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.4)
    return _save(fig, out_dir, "fig_e2_commit")


def fig_e4(long, out_dir):
    pts = [(c, x) for c, x in E4_RATES if stat(long, "E4", c, "posthoc", "bad_rows_in_silver")]
    if not pts:
        return []
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for mode, ls, mk, mfc in [("posthoc", "-", "s", EDGE), ("inline", "--", "o", "white")]:
        xs, ys = [], []
        for c, x in pts:
            s = stat(long, "E4", c, mode, "bad_rows_in_silver")
            if s:
                xs.append(x); ys.append(s[0])
        ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=4, color=EDGE, markerfacecolor=mfc, linewidth=1.0,
                label=MODE_LABEL[mode])
        if xs:
            ax.annotate(MODE_LABEL[mode], (xs[-1], ys[-1]), xytext=(4, 0 if mode == "posthoc" else 7),
                        textcoords="offset points", va="center", fontsize=6)
        stopped = [x for c, x in pts if (values(long, "E4", c, mode, "batch_failed") == 1).all()
                   and not values(long, "E4", c, mode, "batch_failed").empty]
        for x in stopped:
            ax.annotate("stopped", (x, 0), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=5.5)
    ax.set_xlabel("Injected fault rate r (%)")
    ax.set_ylabel("Bad rows in silver (median)")
    ax.set_xlim(-1.5, max(x for _, x in pts) * 1.3)
    ymax = max([stat(long, "E4", c, "posthoc", "bad_rows_in_silver")[0] for c, _ in pts] + [1])
    ax.set_ylim(-0.12 * ymax, ymax * 1.08)  # a bit below 0 so the in-line series at 0 is visible
    ax.spines["bottom"].set_position(("data", -0.12 * ymax))
    ax.grid(linewidth=0.3, color="0.85")
    ax.set_axisbelow(True)
    return _save(fig, out_dir, "fig_e4_quality")


def build_all(long, checks, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = fig_e1(long, out_dir) + fig_e1b(long, out_dir) + fig_e2(long, out_dir) + fig_e4(long, out_dir)
    with open(os.path.join(out_dir, "tables_results.tex"), "w") as f:
        f.write(tables_tex(long, checks))
    long.to_csv(os.path.join(out_dir, "results_long.csv"), index=False)
    e1_summary(long).to_csv(os.path.join(out_dir, "e1_summary.csv"), index=False)
    e1b_summary(long).to_csv(os.path.join(out_dir, "e1b_summary.csv"), index=False)
    return files + ["tables_results.tex", "results_long.csv", "e1_summary.csv", "e1b_summary.csv"]


def write_template(path):
    # empty version of the tables (\\tbd everywhere)
    with open(path, "w") as f:
        f.write(tables_tex(pd.DataFrame(columns=["experiment", "case_name", "mode", "metric", "value"]),
                           pd.DataFrame(), template=True))

# COMMAND ----------

files = build_all(long, checks, OUT_DIR)
print(OUT_DIR, files)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preview

# COMMAND ----------

for name in ("fig_e1_saving", "fig_e1b_saving", "fig_e2_commit", "fig_e4_quality"):
    p = os.path.join(OUT_DIR, name + ".png")
    if os.path.exists(p):
        displayHTML(f"<p>{name}</p>")
        import matplotlib.image as mpimg
        img = mpimg.imread(p)
        fig, ax = plt.subplots(figsize=(img.shape[1] / 150, img.shape[0] / 150))
        ax.imshow(img); ax.axis("off"); display(fig); plt.close(fig)
print(open(os.path.join(OUT_DIR, "tables_results.tex")).read())
