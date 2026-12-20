"""d9_check.py -- second code path for the key results. Written separately from d3, d4 and d6.

Checks
  1. Decision maps: brute-force argmin of E_k + (H - T_k) P on a 20,001-point grid over [0, 1.5 P_AS] for every window
     (full candidate set, no latency bound) against the exact intervals in d4_intervals.csv (points within 1e-9 of a
     breakpoint skipped); and the share of the physical idle range where each coefficient set chooses wrongly, against
     d4_regret_by_zone.csv (grid shares, so a small difference is expected).
  2. Selection: every full, held-out and common case of d3 recomputed with plain numpy (no dlib.choose, true_energy or
     static_choice): choice and regret compared with d3_selection_cases.csv.gz.
  3. Perturbation code: d6's select and score at zero error reproduce d3's full-set choices and regrets.
Writes d9_check_summary.csv. Usage: python3 paper_analysis/decision/d9_check.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlib
import d6_perturb as d6

CONFIGS = ["main", "S3", "S4", "S5"]
MODEL = ["zero-run transfer", "one-run intercept", "one-run slope", "two-run", "own fit"]


def argmin_slowest(vals, T):
    """Row-wise argmin over candidates; exact ties go to the largest duration (slowest)."""
    m = vals.min(axis=-1, keepdims=True)
    tied = np.isclose(vals, m, rtol=1e-12, atol=0)
    return np.argmax(np.where(tied, T, -np.inf), axis=-1)


def main():
    I = pd.read_csv(f"{dlib.OUT}/d4_intervals.csv"); Z = pd.read_csv(f"{dlib.OUT}/d4_regret_by_zone.csv")
    d3 = pd.read_csv(f"{dlib.OUT}/d3_selection_cases.csv.gz")
    out = []
    grid_mis, grid_pts, share_diffs = 0, 0, []
    sel_rows = 0; sel_choice_mis = 0; sel_regret_diff = 0.0
    z_rows = 0; z_mis = 0; z_diff = 0.0
    for key in CONFIGS:
        df, P, meta = dlib.load(key); C = dlib.coefficient_sets(df, meta); states = {"none": 0.0, **P}
        Pas = P["active standby"]
        for win, g in df.groupby("window"):
            g = g.set_index("stride"); m = meta[win]
            full = [s for s in m["strides"] if s in set(m["train"]) | set(m["hold"])]
            q = g.loc[full]; E, T, N, L = (q[k].values.astype(float) for k in ["E", "T", "Ncmd", "read_lat"]); S = np.array(full)
            H = T.max()
            # --- 1. decision map by brute force ---
            Pg = np.linspace(0, 1.5 * Pas, 20001)
            EH = E[None, :] + (H - T)[None, :] * Pg[:, None]
            win_true = S[argmin_slowest(EH, np.broadcast_to(T, EH.shape))]
            iv = I[(I.config == key) & (I.window == win) & (I.candidate_set == "full") & (I.constraint == "none") & (I.source == "simulator")]
            bps = np.r_[iv.P_lo.values, iv.P_hi.values]
            ok = np.min(np.abs(Pg[:, None] - bps[None, :]), axis=1) > 1e-9 * Pas
            ivs = iv.sort_values("P_lo"); lo, hi, wst = ivs.P_lo.values, ivs.P_hi.values, ivs.winner_stride.values
            j = np.searchsorted(lo, Pg[ok], side="right") - 1                 # interval whose lower end is the last one <= P
            inside = (j >= 0) & (Pg[ok] < hi[np.clip(j, 0, None)])
            grid_pts += int(ok.sum()); grid_mis += int(np.sum(~inside | (wst[np.clip(j, 0, None)] != win_true[ok])))
            phys = (Pg >= P["self-refresh"]) & (Pg <= Pas)
            for meth in MODEL:
                a, b = C[win][meth]; pred = a * N + b * T
                EHp = pred[None, :] + (H - T)[None, :] * Pg[:, None]
                kp = argmin_slowest(EHp, np.broadcast_to(T, EHp.shape))
                reg = 100 * (EH[np.arange(len(Pg)), kp] / EH.min(axis=1) - 1)
                share = float(np.mean(reg[phys] > dlib.TOL))                   # same definition as d4: regret above the tolerance
                zz = Z[(Z.config == key) & (Z.window == win) & (Z.candidate_set == "full") & (Z.constraint == "none") & (Z.method == meth) & (Z.zone == "physical")]
                share_diffs.append(abs(share - float(zz.share_suboptimal.iloc[0])))
            # --- 2. selection recomputed ---
            for st, p in states.items():
                for con in ["none", "latency"]:
                    for cset, SS in [("full", full), ("hold", list(m["hold"])), ("common", m["common"])]:
                        qq = g.loc[SS]
                        if con == "latency":
                            qq = qq[qq.read_lat <= m["D_max"]]
                        rows = d3[(d3.config == key) & (d3.window == win) & (d3.state == st) & (d3.constraint == con) & (d3.candidate_set == cset) & (d3.method != "single-source")]
                        if len(qq) == 0:
                            sel_rows += len(rows); sel_choice_mis += int(rows.choice.notna().sum()); continue
                        Ec, Tc, Nc = qq.E.values, qq["T"].values, qq.Ncmd.values.astype(float); Sc = qq.index.values; Hc = Tc.max()
                        true = Ec + (Hc - Tc) * p; best = int(np.argmin(true))
                        for _, r in rows.iterrows():
                            if r.method in MODEL:
                                a, b = C[win][r.method]; k = argmin_slowest((a * Nc + b * Tc + (Hc - Tc) * p)[None, :], Tc[None, :])[0]
                            elif r.method == "race":
                                k = int(np.argmin(Tc))
                            elif r.method == "idle-state heuristic":
                                k = int(np.argmax(Tc)) if st == "active standby" else int(np.argmin(Tc))
                            else:                                              # default: nearest 8% of peak
                                k = int(np.argmin(np.abs(qq.offered_occupancy.values - 0.08)))
                            reg = 100 * (true[k] / true[best] - 1)
                            sel_rows += 1; sel_choice_mis += int(Sc[k] != r.choice); sel_regret_diff = max(sel_regret_diff, abs(reg - r.regret))
            # --- 3. perturbation code at zero error ---
            for st, p in states.items():
                for con in ["none", "latency"]:
                    feas_true = (L <= m["D_max"]) if con == "latency" else np.ones(len(full), bool)
                    Et = E + (T[feas_true].max() - T) * p
                    for meth in ["own fit", "two-run", "one-run intercept", "zero-run transfer", "idle-state heuristic"]:
                        ch = d6.select(meth, C[win].get(meth), T[None, :], N[None, :], np.array([[p]]), feas_true[None, :], st)
                        reg, viol, vs, nf = d6.score(ch, Et, feas_true, L, m["D_max"])
                        r3 = d3[(d3.config == key) & (d3.window == win) & (d3.state == st) & (d3.constraint == con) & (d3.candidate_set == "full") & (d3.method == meth)].iloc[0]
                        z_rows += 1; z_mis += int(S[ch[0]] != r3.choice); z_diff = max(z_diff, abs(reg[0] - r3.regret))
    out = [dict(check="decision map: brute-force winner disagrees with exact interval", compared=grid_pts, mismatches=grid_mis),
           dict(check="decision map: |grid share wrong (20,001 points) - d4 share| maximum", compared=len(share_diffs), mismatches=int(np.sum(np.array(share_diffs) > 0.005)), value=float(np.max(share_diffs))),
           dict(check="selection recomputed: choice differs from d3", compared=sel_rows, mismatches=sel_choice_mis, value=sel_regret_diff),
           dict(check="perturbation code at zero error: choice differs from d3", compared=z_rows, mismatches=z_mis, value=z_diff)]
    R = pd.DataFrame(out); R.to_csv(f"{dlib.OUT}/d9_check_summary.csv", index=False)
    return R


if __name__ == "__main__":
    print(main().to_string())
