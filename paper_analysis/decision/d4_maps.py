"""d4_maps.py -- Experiment 2: exact decision maps over a continuous post-completion idle power P.

Analytically derived from simulator-observed execution energy E_k and duration T_k (not a simulation of idle-state
transitions). For candidate k, E_H,k(P) = E_k + (H - T_k) P. The term H P is common to all candidates, so the choice
minimizes E_k - T_k P and does not depend on H (H >= max T_k). The lower envelope of these lines is computed exactly:
starting at P = 0 with the lowest-energy candidate, the next winner is the slower candidate whose break-even power
P* = (E_j - E_i) / (T_j - T_i) is smallest (ties to the slower one). Model-based maps replace E_k by a N_k + b T_k.
Ranges: physical = [self-refresh, active-standby] idle power of each configuration, derived from its currents;
hypothetical = [0, 1.5 x active standby]. Regret of a model's choice at P: true common-horizon energy of the choice over
the best, minus one, with H the longest candidate duration in the set; evaluated on a uniform grid of 3,001 points over
the hypothetical range plus every breakpoint.
Usage: python3 paper_analysis/decision/d4_maps.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlib
from dlib import TOL

MODEL_METHODS = ["zero-run transfer", "one-run intercept", "one-run slope", "two-run", "own fit"]


def envelope(E, T, Pmax):
    """E, T: arrays over candidates (index = stride). Returns list of (P_lo, P_hi, winner position)."""
    order = np.arange(len(E)); P = 0.0
    v = E - T * P; m = v.min(); cand = order[np.isclose(v, m, rtol=1e-12, atol=0)]; cur = cand[np.argmax(T[cand])]
    out = []
    while True:
        slower = order[T > T[cur]]
        if len(slower) == 0:
            out.append((P, Pmax, cur)); break
        Ps = (E[slower] - E[cur]) / (T[slower] - T[cur])
        nxt = Ps.min()
        if nxt >= Pmax:
            out.append((P, Pmax, cur)); break
        nxt = max(nxt, P)
        ties = slower[np.isclose(Ps, Ps.min(), rtol=1e-12, atol=1e-12)]
        out.append((P, nxt, cur)); P = nxt; cur = ties[np.argmax(T[ties])]
    return [(lo, hi, w) for lo, hi, w in out if hi > lo or (lo == hi == Pmax)]


def kind(pos, T):
    return "fastest" if T[pos] == T.min() else ("slowest" if T[pos] == T.max() else "intermediate")


def regret_curve(E, T, Ehat, grid):
    H = T.max(); true = E[None, :] + (H - T[None, :]) * grid[:, None]
    pred = Ehat[None, :] + (H - T[None, :]) * grid[:, None]
    pm = pred.min(axis=1, keepdims=True); tied = np.isclose(pred, pm, rtol=1e-12, atol=0)
    choice = np.where(tied, T[None, :], -np.inf).argmax(axis=1)          # ties: slowest
    return 100 * (true[np.arange(len(grid)), choice] / true.min(axis=1) - 1)


def run():
    iv_rows, bd_rows, rg_rows = [], [], []
    for key in ["main", "S3", "S4", "S5"]:
        df, P, meta = dlib.load(key); C = dlib.coefficient_sets(df, meta)
        Psr, Pas = P["self-refresh"], P["active standby"]; Pmax = 1.5 * Pas
        for win, g in df.groupby("window"):
            g = g.set_index("stride").sort_index(ascending=False); m = meta[win]
            full = [s for s in m["strides"] if s in set(m["train"]) | set(m["hold"])]
            for cset, S in [("full", full), ("hold", list(m["hold"])), ("common", m["common"])]:
                for cname in ("none", "latency"):
                    q = g.loc[S]; q = q if cname == "none" else q[q.read_lat <= m["D_max"]]
                    if len(q) < 2:
                        continue
                    E, T, N, st = q.E.values, q["T"].values, q.Ncmd.values, q.index.values
                    tru = envelope(E, T, Pmax); bps = [hi for lo, hi, w in tru[:-1]]
                    for lo, hi, w in tru:
                        iv_rows.append(dict(config=key, family=m["family"], window=win, candidate_set=cset, constraint=cname, source="simulator",
                                            P_lo=lo, P_hi=hi, width=hi - lo, width_rel_Pas=(hi - lo) / Pas, winner_stride=st[w], winner_kind=kind(w, T),
                                            overlaps_physical=(hi > Psr) and (lo < Pas), n_candidates=len(q)))
                    grid = np.unique(np.r_[np.linspace(0, Pmax, 3001), bps])
                    dist = np.min(np.abs(grid[:, None] - np.array(bps)[None, :]), axis=1) / Pas if bps else np.full(len(grid), np.inf)
                    phys = (grid >= Psr) & (grid <= Pas)
                    for meth in MODEL_METHODS:
                        a, b = C[win][meth]; Eh = a * N + b * T
                        pe = envelope(Eh, T, Pmax)
                        for lo, hi, w in pe:
                            iv_rows.append(dict(config=key, family=m["family"], window=win, candidate_set=cset, constraint=cname, source=meth,
                                                P_lo=lo, P_hi=hi, width=hi - lo, width_rel_Pas=(hi - lo) / Pas, winner_stride=st[w], winner_kind=kind(w, T),
                                                overlaps_physical=(hi > Psr) and (lo < Pas), n_candidates=len(q)))
                        rc = regret_curve(E, T, Eh, grid)
                        for zone, mask in [("physical", phys), ("hypothetical", np.ones_like(phys)),
                                           ("within 1% of a true boundary", dist < 0.01), ("1% to 5% from a boundary", (dist >= 0.01) & (dist < 0.05)),
                                           ("more than 5% from a boundary", dist >= 0.05)]:
                            if mask.any():
                                rg_rows.append(dict(config=key, family=m["family"], window=win, candidate_set=cset, constraint=cname, method=meth, zone=zone,
                                                    grid_points=int(mask.sum()), share_suboptimal=float((rc[mask] > TOL).mean()), max_regret=float(rc[mask].max()),
                                                    mean_regret=float(rc[mask].mean())))
                        # boundary displacement: predicted against true fastest-to-slowest switch (first and last breakpoint)
                        pb = [hi for lo, hi, w in pe[:-1]]
                        bd_rows.append(dict(config=key, family=m["family"], window=win, candidate_set=cset, constraint=cname, method=meth,
                                            true_breakpoints=len(bps), pred_breakpoints=len(pb),
                                            true_first=bps[0] if bps else np.nan, pred_first=pb[0] if pb else np.nan,
                                            true_last=bps[-1] if bps else np.nan, pred_last=pb[-1] if pb else np.nan, P_as=Pas, P_ps=P["precharge standby"], P_sr=Psr))
    I, B, Rg = pd.DataFrame(iv_rows), pd.DataFrame(bd_rows), pd.DataFrame(rg_rows)
    I.to_csv(f"{dlib.OUT}/d4_intervals.csv", index=False); B.to_csv(f"{dlib.OUT}/d4_boundaries.csv", index=False); Rg.to_csv(f"{dlib.OUT}/d4_regret_by_zone.csv", index=False)
    return I, B, Rg


if __name__ == "__main__":
    I, B, Rg = run()
    sim = I[I.source == "simulator"]
    print(sim.groupby(["config", "candidate_set", "constraint", "winner_kind"]).size().unstack(fill_value=0))
    inter = sim[(sim.winner_kind == "intermediate")]
    print(inter.groupby(["config", "candidate_set", "constraint"]).agg(n=("width", "size"), max_width_rel=("width_rel_Pas", "max"), in_physical=("overlaps_physical", "sum")))
    print(Rg[Rg.candidate_set == "full"].groupby(["config", "method", "zone"]).agg(max_regret=("max_regret", "max"), share=("share_suboptimal", "mean")).round(4).to_string())
