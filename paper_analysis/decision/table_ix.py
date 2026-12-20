"""table_ix.py -- assembles Table IX (decision margins and selection errors) from the decision-study outputs.

Usage: python3 paper_analysis/decision/table_ix.py   (after d3_selection.py, d4_maps.py and d7_configs.py)
Writes paper_analysis/outputs/decision/table_ix.csv and prints the table.

Columns (all derived from simulated runs and idle powers from device currents; none is measured):
  switch        range over windows of the idle power at which the slowest candidate becomes best, as a share of P_AS
                (full candidate sets, no latency bound)
  held-out      strictly suboptimal choices with held-out candidates only: idle-state rule, window's own fit
  displacement  largest |predicted - true| position of that switch, percent of P_AS: transferred, two runs
  wrong         share of idle powers from 0 to 1.5 P_AS decided wrongly by transferred coefficients, within 1% of the
                switch and more than 5% from it (distance to the nearest true breakpoint as a share of P_AS), percent
  full-set      the rule and every coefficient set are optimal in every full-set case (checked, printed as a count)
"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import paths  # noqa: E402

D = paths.OUT_DECISION
CONFIGS = [("main", "Main DDR4"), ("S3", "Cache-filtered"), ("S4", "Four-channel"), ("S5", "HBM2")]
COEF = ["zero-run transfer", "one-run intercept", "two-run", "own fit"]

b4 = pd.read_csv(os.path.join(D, "d4_boundaries.csv"))
z4 = pd.read_csv(os.path.join(D, "d4_regret_by_zone.csv"))
d3 = pd.read_csv(os.path.join(D, "d3_selection_summary.csv"))
c7 = pd.read_csv(os.path.join(D, "d7_config_summary.csv"))

rows = []
for cfg, label in CONFIGS:
    b = b4[(b4.config == cfg) & (b4.candidate_set == "full") & (b4.constraint == "none")]
    sw = b[b.method == "two-run"]
    lo, hi = (sw.true_last / sw.P_as).min(), (sw.true_last / sw.P_as).max()
    disp = {m: 100 * ((b[b.method == m].pred_last - b[b.method == m].true_last).abs() / b[b.method == m].P_as).max()
            for m in ["zero-run transfer", "two-run"]}
    h = d3[(d3.config == cfg) & (d3.candidate_set == "hold")].set_index("method")
    z = z4[(z4.config == cfg) & (z4.candidate_set == "full") & (z4.constraint == "none") & (z4.method == "zero-run transfer")]
    def share(zone):
        g = z[z.zone == zone]
        return 100 * (g.share_suboptimal * g.grid_points).sum() / g.grid_points.sum()
    s7 = c7[c7.config == cfg].set_index("method")
    full_bad = int(s7.loc[["idle-state heuristic"] + COEF, "full_suboptimal"].sum())
    rows.append(dict(configuration=label, switch_lo=lo, switch_hi=hi,
                     heldout_rule=int(h.loc["idle-state heuristic", "suboptimal_strict"]),
                     heldout_own_fit=int(h.loc["own fit", "suboptimal_strict"]),
                     heldout_cases=int(h.loc["own fit", "evaluated"]),
                     disp_transferred=disp["zero-run transfer"], disp_two_runs=disp["two-run"],
                     wrong_within_1=share("within 1% of a true boundary"),
                     wrong_beyond_5=share("more than 5% from a boundary"),
                     full_cases=int(s7.loc["own fit", "full_evaluated"]), full_suboptimal_all_methods=full_bad))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(D, "table_ix.csv"), index=False)
for r in T.itertuples():
    print(f"{r.configuration:15s} {r.switch_lo:.2f}-{r.switch_hi:.2f}  {r.heldout_rule}, {r.heldout_own_fit}"
          f"  {r.disp_transferred:.1f}, {r.disp_two_runs:.2f}  {r.wrong_within_1:.0f}, {r.wrong_beyond_5:.1f}"
          f"  (full set: {r.full_suboptimal_all_methods} suboptimal of {r.full_cases}; held out: {r.heldout_cases})")
