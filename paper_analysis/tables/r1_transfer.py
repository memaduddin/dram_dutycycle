"""r1_transfer.py -- how much target calibration does an unseen workload need?

Every prediction uses the target run's observed physical command count N and elapsed cycles T:
E_hat = a N + b T; error = 100 (E_hat - E) / E (conditional estimation, not pre-execution prediction).
Each level is evaluated on every target stride it did not use for calibration.

Levels (target energy observations in brackets):
  own fit [4 or 5]                 the paper's per-window fit; evaluated on held-out and extrapolated strides
  cross-pattern [0]                one source window of the same application, other access pattern
  cross-application [0]            one source window of the other application
  pooled other application [0]     pooled fit over all windows of the other application(s) (leave one family out)
  pooled other windows [0]         pooled fit over all other windows (leave one window out)
  b transferred, a from one run [1]  b from the pooled other application; a = e_s - b c_s at target stride s
  a transferred, b from one run [1]  a from the pooled other application; b = (e_s - a) / c_s
  two target runs [2]              line through two target strides (all pairs are scored; (100, 8) is the protocol choice)
Pooled fits give every window equal weight and every calibration stride equal weight within a window.
"""
import itertools
import numpy as np, pandas as pd
from ilib import tlib, TRAIN, OUT


def prep(df):
    W = {}
    for (fam, pat, win), g in df.groupby(["family", "pattern", "window"]):
        W[win] = {"family": fam, "pattern": pat, "g": g.set_index("stride").sort_index(ascending=False)}
    return W


def calib_default(fam, g):
    return [s for s in TRAIN[fam] if s in g.index]


def pooled(W, wins, calib):
    c, e, wt = [], [], []
    for w in wins:
        g = W[w]["g"]; s = calib(W[w]["family"], g)
        c += list(g.loc[s].c); e += list(g.loc[s].e); wt += [1.0 / len(s)] * len(s)
    return tlib.relfit_pooled(c, e, wt)


def errs(a, b, g, exclude=()):
    p = g.drop([s for s in exclude if s in g.index])
    s = 100 * (a * p.Ncmd + b * p["T"] - p.E) / p.E
    return pd.DataFrame({"stride": p.index.values, "err": s.values, "offered_load": p.offered_occupancy.values,
                         "bus_occupancy": p.bus_occupancy.values, "saturated": p.saturated.values})


def run(df, config_label, calib=calib_default, hi_stride=8, pair=(100, 8)):
    W = prep(df); wins = list(W); fams = sorted({v["family"] for v in W.values()})
    own = {w: tlib.relfit(W[w]["g"].loc[calib(W[w]["family"], W[w]["g"])].c, W[w]["g"].loc[calib(W[w]["family"], W[w]["g"])].e) for w in wins}
    rows, pts = [], []

    def add(level, src, tgt, a, b, nobs, exclude=(), cal_stride=np.nan):
        pe = errs(a, b, W[tgt]["g"], exclude)
        r = {"config": config_label, "level": level, "source": src, "target": tgt, "target_family": W[tgt]["family"],
             "target_pattern": W[tgt]["pattern"], "a": a, "b": b, "target_obs": nobs, "cal_stride": cal_stride}
        r.update(tlib.summarize(pe.err)); rows.append(r)
        pts.append(pe.assign(config=config_label, level=level, source=src, target=tgt, target_family=W[tgt]["family"],
                             cal_stride=cal_stride))

    for w in wins:
        add("own fit", w, w, *own[w], len(calib(W[w]["family"], W[w]["g"])), exclude=calib(W[w]["family"], W[w]["g"]))
    for s_, t_ in itertools.permutations(wins, 2):
        if W[s_]["family"] == W[t_]["family"]:
            if W[s_]["pattern"] != W[t_]["pattern"]:
                add("cross-pattern", s_, t_, *own[s_], 0)
        else:
            add("cross-application", s_, t_, *own[s_], 0)
    for t_ in wins:
        others = [w for w in wins if W[w]["family"] != W[t_]["family"]]
        if others:
            a_p, b_p = pooled(W, others, calib)
            add("pooled other application", "pooled", t_, a_p, b_p, 0)
            g = W[t_]["g"]
            for s in g.index:
                a1 = g.loc[s].e - b_p * g.loc[s].c
                add("b transferred, a from one run", "pooled", t_, a1, b_p, 1, exclude=[s], cal_stride=s)
                b1 = (g.loc[s].e - a_p) / g.loc[s].c
                add("a transferred, b from one run", "pooled", t_, a_p, b1, 1, exclude=[s], cal_stride=s)
        add("pooled other windows", "pooled", t_, *pooled(W, [w for w in wins if w != t_], calib), 0)
        g = W[t_]["g"]
        for s1, s2 in itertools.combinations(sorted(g.index, reverse=True), 2):
            a2, b2 = tlib.relfit(g.loc[[s1, s2]].c, g.loc[[s1, s2]].e)
            add("two target runs", f"{s1:g},{s2:g}", t_, a2, b2, 2, exclude=[s1, s2], cal_stride=s2)
    R, P = pd.DataFrame(rows), pd.concat(pts, ignore_index=True)
    return R, P


def headline(P, hi_stride=8, pair="100,8"):
    """One row per level: errors pooled over target points, overall and per target family."""
    sel = {"own fit": P.level.eq("own fit"),
           "cross-pattern": P.level.eq("cross-pattern"),
           "cross-application": P.level.eq("cross-application"),
           "pooled other application": P.level.eq("pooled other application"),
           "pooled other windows": P.level.eq("pooled other windows"),
           f"b transferred, a from stride {hi_stride:g}": P.level.eq("b transferred, a from one run") & P.cal_stride.eq(hi_stride),
           f"a transferred, b from stride {hi_stride:g}": P.level.eq("a transferred, b from one run") & P.cal_stride.eq(hi_stride),
           f"two target runs ({pair})": P.level.eq("two target runs") & P.source.eq(pair)}
    out = []
    for lab, m in sel.items():
        q = P[m]
        if not len(q):
            continue
        for fam, qq in [("all", q)] + list(q.groupby("target_family")):
            out.append({"level": lab, "target_family": fam, **tlib.summarize(qq.err)})
    return pd.DataFrame(out)
