"""d7_configs.py -- per-configuration summary for the three additional memory configurations.

Reads the outputs of d3_selection.py, d4_maps.py and d5_bound.py and recomputes each coefficient set's
run-energy error against simulator-observed execution energy. Writes
  d5_coefficient_errors.csv   per window and method: relative coefficient errors and run-energy errors
  d7_config_summary.csv       per configuration and method: errors, suboptimal counts, regrets, boundary shifts
  d7_config_facts.csv         per configuration: windows, strides, clock, idle powers, case counts, intermediate winners
Usage: python3 paper_analysis/decision/d7_configs.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlib

CONFIGS = ["main", "S3", "S4", "S5"]
METHODS = ["idle-state heuristic", "race", "default", "zero-run transfer", "one-run intercept", "one-run slope", "two-run", "own fit"]
MODEL = ["zero-run transfer", "one-run intercept", "one-run slope", "two-run", "own fit"]
TCK = {"main": 0.625, "S3": 0.625, "S4": 0.625, "S5": 1.0}
LABEL = {"main": "DDR4 single channel (main)", "S3": "DDR4 cache-filtered", "S4": "DDR4 four channels", "S5": "HBM2"}


def coefficient_errors():
    rows, facts = [], []
    for key in CONFIGS:
        df, P, meta = dlib.load(key); C = dlib.coefficient_sets(df, meta)
        ns = [len(meta[w]["strides"]) for w in meta]
        facts.append(dict(config=key, label=LABEL[key], windows=len(meta), families="; ".join(sorted({meta[w]["family"] for w in meta})),
                          strides_per_window=f"{min(ns)}-{max(ns)}", tCK_ns=TCK[key], **{f"P_{k}": v for k, v in P.items()}))
        for win, g in df.groupby("window"):
            g = g.set_index("stride"); a0, b0 = C[win]["own fit"]
            for meth in MODEL:
                a1, b1 = C[win][meth]; err = 100 * (a1 * g.Ncmd + b1 * g["T"] - g.E) / g.E
                rows.append(dict(config=key, window=win, family=meta[win]["family"], method=meth, da_rel=(a1 - a0) / a0, db_rel=(b1 - b0) / b0,
                                 max_abs_energy_err=float(err.abs().max()), mean_abs_energy_err=float(err.abs().mean()),
                                 dN_range_rel=float((g.Ncmd.max() - g.Ncmd.min()) / g.Ncmd.max())))
    return pd.DataFrame(rows), pd.DataFrame(facts)


def main():
    CE, F = coefficient_errors(); CE.to_csv(f"{dlib.OUT}/d5_coefficient_errors.csv", index=False)
    S = pd.read_csv(f"{dlib.OUT}/d3_selection_summary.csv"); B = pd.read_csv(f"{dlib.OUT}/d4_boundaries.csv")
    Z = pd.read_csv(f"{dlib.OUT}/d4_regret_by_zone.csv"); I = pd.read_csv(f"{dlib.OUT}/d4_intervals.csv")
    out = []
    for key in CONFIGS:
        for meth in METHODS:
            r = dict(config=key, method=meth)
            for cs in ["full", "hold", "common"]:
                q = S[(S.config == key) & (S.candidate_set == cs) & (S.method == meth)].iloc[0]
                r[f"{cs}_evaluated"] = int(q.evaluated); r[f"{cs}_suboptimal"] = int(q.suboptimal); r[f"{cs}_max_regret"] = float(q.max_regret)
            ce = CE[(CE.config == key) & (CE.method == meth)]
            if len(ce):
                r.update(median_max_energy_err=float(ce.max_abs_energy_err.median()), max_energy_err=float(ce.max_abs_energy_err.max()),
                         median_abs_db_rel=float(ce.db_rel.abs().median()), max_abs_db_rel=float(ce.db_rel.abs().max()),
                         median_abs_da_rel=float(ce.da_rel.abs().median()))
            b = B[(B.config == key) & (B.method == meth) & (B.candidate_set == "full") & (B.constraint == "none")]
            if len(b):
                r["max_boundary_shift_rel_Pas"] = float(((b.pred_first - b.true_first).abs() / b.P_as).max())
            z = Z[(Z.config == key) & (Z.method == meth) & (Z.candidate_set == "full") & (Z.constraint == "none") & (Z.zone == "physical")]
            if len(z):
                r.update(physical_share_suboptimal_mean=float(z.share_suboptimal.mean()), physical_share_suboptimal_max=float(z.share_suboptimal.max()),
                         physical_max_regret=float(z.max_regret.max()))
            out.append(r)
    T = pd.DataFrame(out); T.to_csv(f"{dlib.OUT}/d7_config_summary.csv", index=False)
    sim = I[I.source == "simulator"]
    for cs in ["full", "hold", "common"]:
        for con in ["none", "latency"]:
            q = sim[(sim.candidate_set == cs) & (sim.constraint == con) & (sim.winner_kind == "intermediate")]
            F[f"intermediate_{cs}_{con}"] = [int((q.config == k).sum()) for k in F.config]
            F[f"intermediate_{cs}_{con}_max_width_rel_Pas"] = [float(q[q.config == k].width_rel_Pas.max()) if (q.config == k).any() else 0.0 for k in F.config]
    F["full_set_cases"] = [int(S[(S.config == k) & (S.candidate_set == "full") & (S.method == "own fit")].cases.iloc[0]) for k in F.config]
    F.to_csv(f"{dlib.OUT}/d7_config_facts.csv", index=False)
    # run-energy error against selection regret, per window and coefficient set (full set, five idle cases, no latency bound)
    d3 = pd.read_csv(f"{dlib.OUT}/d3_selection_cases.csv.gz")
    alt = ["zero-run transfer", "one-run intercept", "one-run slope", "two-run"]
    reg = d3[(d3.candidate_set == "full") & (d3.constraint == "none") & d3.method.isin(alt)].groupby(["config", "window", "method"]).regret.max().rename("max_regret").reset_index()
    M = CE[CE.method.isin(alt)].merge(reg, on=["config", "window", "method"])
    M.to_csv(f"{dlib.OUT}/d7_error_vs_regret.csv", index=False)
    return T, F, CE, M


if __name__ == "__main__":
    T, F, CE, M = main()
    pd.set_option("display.width", 250)
    big = M.max_abs_energy_err > 5
    print("energy error against regret: correlation", round(float(np.corrcoef(M.max_abs_energy_err, M.max_regret)[0, 1]), 3),
          "| window-method cases above 5% error:", int(big.sum()), "of which with no suboptimal choice:", int((big & (M.max_regret <= dlib.TOL)).sum()))
    print(F.T.to_string())
    print(T[["config", "method", "full_suboptimal", "hold_suboptimal", "common_suboptimal", "full_max_regret", "hold_max_regret", "median_max_energy_err",
             "max_energy_err", "max_abs_db_rel", "max_boundary_shift_rel_Pas", "physical_share_suboptimal_mean", "physical_max_regret"]].round(4).to_string())
