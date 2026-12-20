"""d6_perturb.py -- Experiment 5: how much input error do the selection methods tolerate?

What is perturbed: the inputs the selector sees at decision time for every candidate operating point (full candidate
set: calibrated plus held-out strides): execution time T, data-transfer command count N, idle power P (one value per
case) and read latency L (used only for the latency-bound feasibility test). Calibrated coefficients (a, b) stay fixed.
Selection then minimises a N^ + b T^ + (H^ - T^) P^ with H^ = max T^ over all candidates, among predicted-feasible ones (L^ <= D_max);
ties go to the slowest candidate. The idle-state heuristic uses only the idle-state label and L^.
What is scored: the chosen candidate's simulator-observed execution energy plus derived idle energy over the true
horizon (the longest truly feasible candidate, as in d3_selection.py), against the true best among truly feasible
candidates (regret, %); a chosen candidate whose observed latency exceeds D_max is a latency violation (reported
separately, with its size L/D_max - 1). The prediction horizon H^ = max T^ over all candidates is never shorter than
any candidate's predicted duration, so no predicted idle time is negative.

Error models (approved plan):
  systematic         one shared factor 1 + s*m for all candidates, s = +1 and -1, m = 1, 5, 10, 20 %
  candidate-specific independent factors 1 + m*z per candidate, z standard normal truncated at |z| <= 3, 1,000 trials;
                     idle power has no candidate-specific error: in combined trials it gets one shared factor 1 + m*z
  single input (T, N, P or L) or combined (all four at once; systematic combined = the 16 sign combinations)
Random numbers: numpy default_rng((20261219, configuration index, window index)); the same unit draws are reused for
every magnitude, idle case, constraint and method (common random numbers), so differences between methods are not noise.
Writes d6_perturb_cases.csv.gz (per case) and d6_perturb_summary.csv (per configuration, input, model, magnitude, method).
Usage: python3 paper_analysis/decision/d6_perturb.py
"""
import os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlib

SEED, TRIALS = 20261219, 1000
MAGS = [0.01, 0.05, 0.10, 0.20]
CONFIGS = ["main", "S3", "S4", "S5"]
METHODS = ["own fit", "two-run", "one-run intercept", "zero-run transfer", "idle-state heuristic"]
INPUTS = ["T", "N", "P", "L", "combined"]


def truncated_normal(rng, shape):
    z = rng.standard_normal(shape)
    bad = np.abs(z) > 3
    while bad.any():
        z[bad] = rng.standard_normal(int(bad.sum())); bad = np.abs(z) > 3
    return z


def select(method, coef, Th, Nh, Ph, feas_pred, state):
    """Th, Nh: (trials, n); Ph: (trials, 1); feas_pred: (trials, n) bool. Candidates ordered slowest first.
    Returns chosen index per trial, -1 where no candidate is predicted feasible."""
    any_f = feas_pred.any(axis=1)
    if method == "idle-state heuristic":
        n = feas_pred.shape[1]
        if state == "active standby":
            ch = np.argmax(feas_pred, axis=1)                               # first feasible = slowest
        else:
            ch = n - 1 - np.argmax(feas_pred[:, ::-1], axis=1)              # last feasible = fastest
    else:
        a, b = coef
        H = Th.max(axis=1, keepdims=True)
        pred = a * Nh + b * Th + (H - Th) * Ph
        pred = np.where(feas_pred, pred, np.inf)
        ch = np.argmin(pred, axis=1)                                        # first minimum = slowest on exact ties
    return np.where(any_f, ch, -1)


def score(ch, Et, feas_true, L, Dmax):
    """Regret (%) of truly feasible choices, violation flags and sizes."""
    best = int(np.argmin(np.where(feas_true, Et, np.inf)))
    valid = ch >= 0; c = np.where(valid, ch, 0)
    viol = valid & ~feas_true[c]
    ok = valid & ~viol
    reg = np.where(ok, 100 * (Et[c] / Et[best] - 1), np.nan)
    vsize = np.where(viol, 100 * (L[c] / Dmax - 1), np.nan)
    return reg, viol, vsize, ~valid


def run():
    rows = []
    for ci, key in enumerate(CONFIGS):
        df, P, meta = dlib.load(key); C = dlib.coefficient_sets(df, meta)
        states = {"none": 0.0, **P}
        for wi, (win, g) in enumerate(df.groupby("window")):
            m = meta[win]; g = g.set_index("stride")
            S = [s for s in m["strides"] if s in set(m["train"]) | set(m["hold"])]        # slowest first
            q = g.loc[S]; E, T, N, L = (q[k].values.astype(float) for k in ["E", "T", "Ncmd", "read_lat"]); n = len(S)
            Dmax = m["D_max"]
            rng = np.random.default_rng((SEED, ci, wi))
            Z = {k: truncated_normal(rng, (TRIALS, n)) for k in ["T", "N", "L"]}; Z["P"] = truncated_normal(rng, (TRIALS, 1))
            for st, p in states.items():
                for con in ["none", "latency"]:
                    feas_true = (L <= Dmax) if con == "latency" else np.ones(n, bool)
                    if not feas_true.any():
                        continue
                    Et = E + (T[feas_true].max() - T) * p          # scoring horizon: longest truly feasible candidate, as in d3
                    for inp in INPUTS:
                        if inp == "L" and con == "none":
                            continue
                        for mag in MAGS:
                            # --- error realisations: list of (model, sign label, factors) ---
                            real = []
                            keys = ["T", "N", "P", "L"] if inp == "combined" else [inp]
                            if inp == "combined":
                                for signs in itertools.product([1, -1], repeat=4):
                                    f = {k: 1 + s * mag for k, s in zip(["T", "N", "P", "L"], signs)}
                                    real.append(("systematic", "".join("+" if s > 0 else "-" for s in signs), f, 1))
                            else:
                                for s in [1, -1]:
                                    real.append(("systematic", "+" if s > 0 else "-", {inp: 1 + s * mag}, 1))
                            if inp != "P":                     # idle power: systematic only (one value per case)
                                fr = {k: 1 + mag * Z[k] for k in keys}
                                real.append(("candidate-specific", "random", fr, TRIALS))
                            for model, sign, f, nt in real:
                                fT = np.broadcast_to(f.get("T", 1.0), (nt, n)); fN = np.broadcast_to(f.get("N", 1.0), (nt, n))
                                fL = np.broadcast_to(f.get("L", 1.0), (nt, n)); fP = np.broadcast_to(f.get("P", 1.0), (nt, 1))
                                Th, Nh, Lh, Ph = T * fT, N * fN, L * fL, p * fP
                                feas_pred = (Lh <= Dmax) if con == "latency" else np.ones((nt, n), bool)
                                if con == "latency":
                                    fp = feas_pred & ~feas_true; fn = ~feas_pred & feas_true
                                for meth in METHODS:
                                    ch = select(meth, C[win].get(meth), Th, Nh, Ph, feas_pred, st)
                                    reg, viol, vsize, nofeas = score(ch, Et, feas_true, L, Dmax)
                                    okr = reg[~np.isnan(reg)]
                                    rows.append(dict(config=key, family=m["family"], window=win, state=st, constraint=con, input=inp, model=model,
                                                     sign=sign, magnitude=mag, method=meth, trials=nt, n_candidates=n,
                                                     scored=len(okr), suboptimal=int((okr > dlib.TOL).sum()),
                                                     mean_regret=float(okr.mean()) if len(okr) else np.nan,
                                                     p95_regret=float(np.percentile(okr, 95)) if len(okr) else np.nan,
                                                     max_regret=float(okr.max()) if len(okr) else np.nan,
                                                     violations=int(viol.sum()), max_violation=float(np.nanmax(vsize)) if viol.any() else 0.0,
                                                     mean_violation=float(np.nanmean(vsize)) if viol.any() else 0.0,
                                                     no_feasible_predicted=int(nofeas.sum()),
                                                     false_feasible=int(fp.sum()) if con == "latency" else 0,
                                                     false_infeasible=int(fn.sum()) if con == "latency" else 0,
                                                     regret_sum=float(okr.sum())))
    R = pd.DataFrame(rows)
    R.to_csv(f"{dlib.OUT}/d6_perturb_cases.csv.gz", index=False)
    return R


def summarise(R):
    def agg(q):
        sc = q.scored.sum()
        return pd.Series(dict(cases=len(q), decisions=int(q.trials.sum()), scored=int(sc), suboptimal=int(q.suboptimal.sum()),
                              suboptimal_pct=100 * q.suboptimal.sum() / sc if sc else np.nan,
                              mean_regret=q.regret_sum.sum() / sc if sc else np.nan, max_regret=q.max_regret.max(),
                              worst_case_p95_regret=q.p95_regret.max(),
                              violations=int(q.violations.sum()), violation_pct=100 * q.violations.sum() / q.trials.sum(),
                              max_violation=q.max_violation.max(), no_feasible_predicted=int(q.no_feasible_predicted.sum()),
                              false_feasible=int(q.false_feasible.sum()), false_infeasible=int(q.false_infeasible.sum()),
                              candidate_decisions=int((q.trials * q.n_candidates).sum())))
    S = R.groupby(["config", "constraint", "input", "model", "magnitude", "method"]).apply(agg).reset_index()
    S.to_csv(f"{dlib.OUT}/d6_perturb_summary.csv", index=False)
    return S


if __name__ == "__main__":
    R = run(); S = summarise(R)
    pd.set_option("display.width", 250)
    q = S[(S.constraint == "none")].pivot_table(index=["input", "model", "magnitude"], columns="method", values="max_regret", aggfunc="max")
    print("largest regret (%), no latency bound, all configurations:\n", q.round(3).to_string())
    q = S[(S.constraint == "latency") & S.input.isin(["L", "combined"])].groupby(["input", "model", "magnitude", "method"]).agg(
        violations=("violations", "sum"), decisions=("decisions", "sum"), max_violation=("max_violation", "max"), no_feasible=("no_feasible_predicted", "sum"))
    print(q.to_string())
