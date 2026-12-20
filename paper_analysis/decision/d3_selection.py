"""d3_selection.py -- Experiment 1 (and the selection part of Experiment 4): eight selection methods on identical cases.

Case: one window x idle case (none, self-refresh, precharge power-down, precharge standby, active standby) x constraint
(none; mean read latency at most D_max = 1.5 x the observed latency at the window's lowest-load calibration stride).
Candidate sets (see dlib):
  full    train + hold strides (the paper's Algorithm 1 candidates)
  hold    held-out strides only (the paper's "held-out candidates only"), identical for all methods; it still
          contains the one-run stride, so the one- and two-run methods have seen one of its candidates
  strict  full minus the strides that the method itself used for calibration (method-specific)
  common  every stride that no compared method calibrates on, extrapolated strides included (identical for all methods)
Inputs to every model-based choice: the candidate's simulator-observed command count N and duration T (perfect inputs);
predicted common-horizon energy a N + b T + (H - T) P_idle with H the longest candidate duration in the set; ties go to
the slowest candidate. Regret: simulator-observed energy E plus derived idle energy (H - T) P_idle of the choice,
relative to the lowest such energy among feasible candidates, in percent. Suboptimal: regret above TOL (0.01%);
the strict count uses 1e-9.
Usage: python3 paper_analysis/decision/d3_selection.py [configs...]   (default: main S3 S4 S5)
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlib
from dlib import TOL, STRICT

METHODS = ["default", "race", "idle-state heuristic", "zero-run transfer", "one-run intercept", "one-run slope", "two-run", "own fit"]


def calib_strides(method, m):
    return {"zero-run transfer": [], "one-run intercept": [m["one"]], "one-run slope": [m["one"]], "two-run": list(m["two"]),
            "own fit": m["train"]}.get(method, [])


def run_config(key):
    df, P, meta = dlib.load(key); C = dlib.coefficient_sets(df, meta); rows = []
    states = {"none": 0.0, **P}
    for win, g in df.groupby("window"):
        g = g.set_index("stride").sort_index(ascending=False); m = meta[win]
        full = [s for s in m["strides"] if s in set(m["train"]) | set(m["hold"])]
        for st, p in states.items():
            for cname in ("none", "latency"):
                for method in METHODS + ["single-source"]:
                    for cset in ("full", "hold", "strict", "common"):
                        if cset == "full":
                            S = full
                        elif cset == "hold":
                            S = list(m["hold"])
                        elif cset == "strict":
                            S = [s for s in full if s not in calib_strides(method, m)] if method != "single-source" else full
                        else:
                            S = m["common"]
                        cands = g.loc[S]
                        feas = cands if cname == "none" else cands[cands.read_lat <= m["D_max"]]
                        base = dict(config=key, family=m["family"], pattern=m["pattern"], window=win, state=st, P_idle=p,
                                    constraint=cname, candidate_set=cset, method=method, n_candidates=len(cands), n_feasible=len(feas))
                        if len(feas) == 0:
                            rows.append({**base, "choice": np.nan, "best": np.nan, "regret": np.nan, "source": ""}); continue
                        Et = dlib.true_energy(feas, p); best = Et.idxmin()
                        if method in dlib.STATIC:
                            picks = [("", dlib.static_choice(method, feas, st))]
                        elif method == "single-source":
                            picks = [(src, dlib.choose(feas, feas.Ncmd * a + feas["T"] * b, p)) for src, (a, b) in C[win]["single-source"]]
                        else:
                            a, b = C[win][method]; picks = [("", dlib.choose(feas, feas.Ncmd * a + feas["T"] * b, p))]
                        for src, ch in picks:
                            rows.append({**base, "choice": ch, "best": best, "regret": 100 * (Et.loc[ch] / Et.loc[best] - 1), "source": src,
                                         "best_is_extreme": best in (feas.index.max(), feas.index.min()),
                                         "runner_up_gap": 100 * (np.sort(Et.values)[1] / Et.min() - 1) if len(Et) > 1 else np.nan})
    return pd.DataFrame(rows)


def summarize(R, by):
    def agg(q):
        r = q.regret.dropna()
        return pd.Series({"cases": len(q), "no_feasible": int(q.regret.isna().sum()), "evaluated": len(r),
                          "optimal": int((r <= TOL).sum()), "optimal_pct": 100 * (r <= TOL).mean() if len(r) else np.nan,
                          "suboptimal": int((r > TOL).sum()), "suboptimal_strict": int((r > STRICT).sum()),
                          "mean_regret": r.mean(), "median_regret": r.median(), "p95_regret": r.quantile(0.95), "max_regret": r.max()})
    return R.groupby(by, sort=False).apply(agg).reset_index()


if __name__ == "__main__":
    keys = sys.argv[1:] or ["main", "S3", "S4", "S5"]
    R = pd.concat([run_config(k) for k in keys], ignore_index=True)
    R.to_csv(f"{dlib.OUT}/d3_selection_cases.csv.gz", index=False)
    S = summarize(R, ["config", "candidate_set", "method"]); S.to_csv(f"{dlib.OUT}/d3_selection_summary.csv", index=False)
    F = R[R.regret > TOL].groupby(["config", "candidate_set", "method", "family", "state"]).size().rename("suboptimal").reset_index()
    F.to_csv(f"{dlib.OUT}/d3_suboptimal_breakdown.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string())
