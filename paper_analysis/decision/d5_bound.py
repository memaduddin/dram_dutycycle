"""d5_bound.py -- Experiment 3: when do coefficient errors change a decision?

For candidates i, j over a common horizon, E_H = a N + b T + (H - T) P, so the pairwise difference is
  Delta E_H = a Delta N + (b - P) Delta T,
and replacing reference coefficients (a, b) (each window's own fit) by (a', b') changes it by
  delta(Delta E) = delta_a Delta N + delta_b Delta T,   delta_a = a' - a, delta_b = b' - b   (P is not estimated).
Sufficient conditions (elementary triangle inequalities, not a new result):
  keeps the reference model's ordering of i and j if  |delta_a||Delta N| + |delta_b||Delta T| < |Delta E_ref|
  matches the simulator's ordering                  if  |delta_a||Delta N| + |delta_b||Delta T| + |Delta r| < |Delta E_true|,
where r_k = a N_k + b T_k - E_k is the reference fit's residual and Delta E_true = (E_i - E_j) - P Delta T uses
simulator-observed execution energy plus derived idle energy. The script counts how often each condition holds, checks
that no pair satisfying it flips (a consistency check), measures how conservative it is, and evaluates the selection-level
version (the condition for every pair formed by the true best and another feasible candidate).
Usage: python3 paper_analysis/decision/d5_bound.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlib

ALT = ["zero-run transfer", "one-run intercept", "one-run slope", "two-run"]


def run():
    prow, crow = [], []
    for key in ["main", "S3", "S4", "S5"]:
        df, P, meta = dlib.load(key); C = dlib.coefficient_sets(df, meta); states = {"none": 0.0, **P}
        for win, g in df.groupby("window"):
            g = g.set_index("stride").sort_index(ascending=False); m = meta[win]
            full = [s for s in m["strides"] if s in set(m["train"]) | set(m["hold"])]
            a0, b0 = C[win]["own fit"]
            for cset, S in [("full", full), ("hold", list(m["hold"])), ("common", m["common"])]:
                q = g.loc[S]; E, T, N = q.E.values, q["T"].values, q.Ncmd.values; r = a0 * N + b0 * T - E; n = len(q)
                I, J = np.triu_indices(n, 1)
                dN, dT, dr = N[I] - N[J], T[I] - T[J], r[I] - r[J]
                Escale = E.max()
                for st, p in states.items():
                    dEt = (E[I] - E[J]) - p * dT; dEr = a0 * dN + (b0 - p) * dT
                    H = T.max(); Et = E + (H - T) * p; best = int(np.argmin(Et))
                    for meth in ALT:
                        a1, b1 = C[win][meth]; da, db = a1 - a0, b1 - b0
                        term_a, term_b = np.abs(da * dN), np.abs(db * dT); dEa = dEr + da * dN + db * dT
                        cond_ref = term_a + term_b < np.abs(dEr); cond_true = term_a + term_b + np.abs(dr) < np.abs(dEt)
                        keep_ref = np.sign(dEa) == np.sign(dEr); match_true = np.sign(dEa) == np.sign(dEt)
                        prow.append(dict(config=key, family=m["family"], window=win, candidate_set=cset, state=st, method=meth, pairs=len(I),
                                         cond_ref=int(cond_ref.sum()), cond_ref_violations=int((cond_ref & ~keep_ref).sum()), flips_ref=int((~keep_ref).sum()),
                                         cond_true=int(cond_true.sum()), cond_true_violations=int((cond_true & ~match_true).sum()), wrong_true=int((~match_true).sum()),
                                         flips_when_cond_fails=int((~cond_true & ~match_true).sum()), cond_fails=int((~cond_true).sum()),
                                         median_intercept_term_rel=float(np.median(term_a / Escale)), median_slope_term_rel=float(np.median(term_b / Escale)),
                                         gemm_intercept_cancels=bool(np.all(dN == 0))))
                        # selection level: pairs (best, j)
                        Ehat = a1 * N + b1 * T + (H - T) * p
                        pred_best = int(np.argmin(np.where(np.isclose(Ehat, Ehat.min(), rtol=1e-12, atol=0), -T, np.inf)))
                        others = [k for k in range(n) if k != best]
                        dNb, dTb, drb = N[best] - N[others], T[best] - T[others], r[best] - r[others]
                        dEtb = (E[best] - E[others]) - p * dTb
                        margin = np.abs(dEtb); err = np.abs(da * dNb) + np.abs(db * dTb) + np.abs(drb)
                        crow.append(dict(config=key, family=m["family"], window=win, candidate_set=cset, state=st, method=meth,
                                         condition_holds=bool(np.all(err < margin)), correct=pred_best == best,
                                         regret=100 * (Et[pred_best] / Et[best] - 1),
                                         min_margin_rel=float(margin.min() / Et[best]), max_error_rel=float(err.max() / Et[best]),
                                         slope_term_rel=float(np.max(np.abs(db * dTb)) / Et[best]), intercept_term_rel=float(np.max(np.abs(da * dNb)) / Et[best]),
                                         residual_term_rel=float(np.max(np.abs(drb)) / Et[best])))
    Pp, Cc = pd.DataFrame(prow), pd.DataFrame(crow)
    Pp.to_csv(f"{dlib.OUT}/d5_pairs_summary.csv", index=False); Cc.to_csv(f"{dlib.OUT}/d5_selection_condition.csv", index=False)
    return Pp, Cc


if __name__ == "__main__":
    Pp, Cc = run()
    agg = Pp.groupby(["config", "method"])[["pairs", "cond_ref", "cond_ref_violations", "flips_ref", "cond_true", "cond_true_violations", "wrong_true", "cond_fails", "flips_when_cond_fails"]].sum()
    print(agg.to_string())
    s = Cc.groupby(["config", "method"]).apply(lambda q: pd.Series({"cases": len(q), "condition_holds": int(q.condition_holds.sum()),
                                                                     "correct": int(q.correct.sum()), "correct_without_condition": int((q.correct & ~q.condition_holds).sum()),
                                                                     "wrong_with_condition": int((~q.correct & q.condition_holds).sum())}))
    print(s.to_string())
