
"""Step 4: transfer experiments A to F.

Inputs to every prediction: the target run's observed physical command count N and elapsed cycles T.
Prediction E_hat = a N + b T; error = 100 (E_hat - E) / E. This is conditional energy estimation
with observed counters, not pre-execution prediction.

Main arena (stratum S1): DDR4-3200 single channel, evenly spaced arrivals, unfiltered traffic,
18 windows (the two long windows are excluded). Other strata are analyzed separately.
Source coefficients come from the paper's five calibration strides of each source window,
unless a pooled fit is stated. Pooled fits weight every window equally (each window's
points share one unit of weight), operating points equally within a window."""
import sys, os, itertools; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
from s3_coefficients import strata, multichannel_points

def prep(d):
    W = {}
    for (fam, pat, win), g in d[~d.long_window].groupby(["family", "pattern", "window"]):
        W[win] = {"family": fam, "pattern": pat, "g": g.set_index("stride").sort_index(ascending=False)}
    return W

def calib_strides(st, g):
    return multichannel_points(list(g.index))[0] if st.startswith(("S4", "S5")) else TRAIN

def own_fit(st, W):
    return {w: relfit(v["g"].loc[calib_strides(st, v["g"])].c, v["g"].loc[calib_strides(st, v["g"])].e) for w, v in W.items()}

def pooled_fit(st, W, wins):
    c, e, wt = [], [], []
    for w in wins:
        g = W[w]["g"]; s = calib_strides(st, g)
        c += list(g.loc[s].c); e += list(g.loc[s].e); wt += [1.0 / len(s)] * len(s)
    return relfit_pooled(c, e, wt)

def point_errors(a, b, g, exclude=()):
    p = g.drop([s for s in exclude if s in g.index])
    s = 100 * (a * p.Ncmd + b * p["T"] - p.E) / p.E
    return pd.DataFrame({"stride": p.index, "err": s.values, "saturated": p.saturated.values,
                         "bus_occupancy": p.bus_occupancy.values})

def run_stratum(st, d):
    W = prep(d); fits = own_fit(st, W); rows = []; pts = []
    def add(exp, src, tgt, a, b, n_target_obs, exclude=(), note=""):
        pe = point_errors(a, b, W[tgt]["g"], exclude)
        r = {"stratum": st, "experiment": exp, "source": src, "target": tgt, "target_family": W[tgt]["family"],
             "target_pattern": W[tgt]["pattern"], "a": a, "b": b, "target_energy_observations": n_target_obs, "note": note}
        for lab, q in [("all", pe), ("unsaturated", pe[~pe.saturated]),
                       ("non-calibration strides", pe[~pe.stride.isin(calib_strides(st, W[tgt]["g"]))])]:
            if len(q): r.update({f"{k}_{lab}": v for k, v in summarize(q.err).items()})
        rows.append(r)
        pts.append(pe.assign(stratum=st, experiment=exp, source=src, target=tgt, target_family=W[tgt]["family"]))
    wins = list(W)
    # baseline: application-specific (own five-point) calibration
    for w in wins: add("own calibration", w, w, *fits[w], 5 if not st.startswith(("S4", "S5")) else len(calib_strides(st, W[w]["g"])))
    for s_, t_ in itertools.permutations(wins, 2):
        fs, ft = W[s_]["family"], W[t_]["family"]
        if fs == ft:
            exp = "A cross-window, same pattern" if W[s_]["pattern"] == W[t_]["pattern"] else "B cross-pattern, same family"
        else:
            exp = "C cross-application"
        add(exp, s_, t_, *fits[s_], 0)
    # D: pooled over all other windows (leave one window out)
    for t_ in wins:
        a, b = pooled_fit(st, W, [w for w in wins if w != t_]); add("D pooled, leave one window out", "all other windows", t_, a, b, 0)
    # E: leave one family out, and F: partial transfer from that pooled fit
    fams = sorted({v["family"] for v in W.values()})
    if len(fams) >= 2:
        for fam in fams:
            src = [w for w in wins if W[w]["family"] != fam]; a, b = pooled_fit(st, W, src)
            label = "pooled " + "+".join(f for f in fams if f != fam)
            for t_ in [w for w in wins if W[w]["family"] == fam]:
                g = W[t_]["g"]
                add("E leave one family out", label, t_, a, b, 0)
                add("F1 transfer a and b", label, t_, a, b, 0)
                for s in g.index:
                    r = g.loc[s]
                    b1 = (r.E - a * r.Ncmd) / r["T"]; add("F2 transfer a, recalibrate b", label, t_, a, b1, 1, exclude=[s], note=f"target stride {s:g}")
                    a1 = (r.E - b * r["T"]) / r.Ncmd; add("F3 transfer b, recalibrate a", label, t_, a1, b, 1, exclude=[s], note=f"target stride {s:g}")
                S = list(g.index)
                for s1, s2 in itertools.combinations(S, 2):
                    a2, b2 = relfit(g.loc[[s1, s2]].c, g.loc[[s1, s2]].e)
                    add("F4 recalibrate a and b", "target only", t_, a2, b2, 2, exclude=[s1, s2], note=f"target strides {s1:g} and {s2:g}")
    return pd.DataFrame(rows), pd.concat(pts, ignore_index=True)

if __name__ == "__main__":
    df = pd.read_csv(f"{OUT}/runs_all.csv")
    R, P = [], []
    for st, d in strata(df).items():
        r, p = run_stratum(st, d); R.append(r); P.append(p)
    R = pd.concat(R, ignore_index=True); P = pd.concat(P, ignore_index=True)
    R.to_csv(f"{OUT}/transfer_pairs.csv", index=False)
    P.to_csv(f"{OUT}/transfer_points.csv.gz", index=False)
