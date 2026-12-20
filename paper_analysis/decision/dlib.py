"""dlib.py -- shared data, coefficient sets and selection rule for the decision study (Section VII).

Configurations (all simulated with DRAMsim3 and the fixed-work patch; evenly spaced arrivals):
  main  single-channel DDR4-3200, unfiltered: GEMM-AI (6), GROMACS (6, strides 8 and above), SpMV 48^3 (6)
  S3    single-channel DDR4-3200, traffic after a 2 MB 16-way cache: GEMM-AI (7), SpMV 64^3 (6)
  S4    four-channel DDR4-3200, line-interleaved: GEMM-AI (6), SpMV 64^3 stencil (3); unsaturated strides only
  S5    HBM2 8 Gb x128, eight channels: GEMM-AI (6), SpMV 64^3 stencil (3); unsaturated strides only
Calibration strides follow the paper (main, S3) and the transfer-study rule for the multichannel devices (S4, S5):
  train: main and S3 per family (100, 50, 25, 12, 6; GROMACS 100, 50, 25, 12); S4 and S5 every other stride after the
         slowest, plus the fastest (s3_coefficients.multichannel_points)
  hold:  the remaining non-extrapolated strides; extra: strides beyond the fitted range (200 and 5; S4/S5 the slowest)
  one-run stride: 8 (main, S3), the fastest unsaturated stride (S4, S5)
  two-run pair: (100, 8) (main, S3); (stride nearest 4% of aggregate peak, fastest unsaturated stride) (S4, S5)
Idle powers per configuration: derived from its currents (r3_configs.idle_powers; main uses ilib.P_IDLE), not measured.
Energy is simulator units (milliwatt-cycles) of that configuration's own clock; only percentages are compared across
configurations.
"""
import os, sys, itertools
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import paths  # noqa: E402
WD = paths.ROOT
sys.path.insert(0, os.path.join(paths.ROOT, "paper_analysis", "tables"))
sys.path.insert(0, os.path.join(paths.ROOT, "paper_analysis", "transfer"))
import ilib, r3_configs as r3, r_reproduce as rr          # noqa: E402
from ilib import tlib                                     # noqa: E402
from s3_coefficients import strata, multichannel_points   # noqa: E402
OUT = paths.OUT_DECISION
TOL = 0.01          # percent: a selection is suboptimal if its regret exceeds this (strict count uses 1e-9)
STRICT = 1e-9
CONFIG_NAMES = {"main": "Main DDR4", "S3": "Cache-filtered DDR4", "S4": "Four-channel DDR4", "S5": "HBM2"}


def load(key):
    if key == "main":
        df = ilib.main_runs(); P = dict(ilib.P_IDLE)
    else:
        allr = pd.read_csv(os.path.join(paths.OUT_TRANSFER, "runs_all.csv"))
        st = {k[:2]: v for k, v in strata(allr).items()}[key]
        df = ilib.derive(st[~st.long_window]); P = r3.idle_powers(df.config.iloc[0], df)[0]
    df = df.copy(); df["read_lat"] = df.run_dir.map(rr.read_latency)
    meta = {}
    for (fam, pat, win), g in df.groupby(["family", "pattern", "window"]):
        S = sorted(g.stride.unique(), reverse=True)
        if key in ("main", "S3"):
            train = [s for s in ilib.TRAIN[fam] if s in S]; hold = [s for s in ilib.HOLD[fam] if s in S]
            one = 8.0; two = (100.0, 8.0)
        else:
            train, hold, _ = multichannel_points(S)
            one = min(S); gi = g.set_index("stride"); lo = min(S, key=lambda s: abs(gi.loc[s].offered_occupancy - 0.04)); two = (max(lo, one), min(lo, one))
        extra = [s for s in S if s not in train and s not in hold]
        common = [s for s in S if s not in set(train) | {one} | set(two)]
        gi = g.set_index("stride")
        meta[win] = dict(family=fam, pattern=pat, strides=S, train=train, hold=hold, extra=extra, one=one, two=two, common=common,
                         D_max=1.5 * gi.loc[max(train)].read_lat)
    return df, P, meta


def coefficient_sets(df, meta):
    """Per target window: dict of method -> (a, b). Pooled fits weight windows equally and strides equally within a window."""
    G = {w: g.set_index("stride").sort_index(ascending=False) for w, g in df.groupby("window")}
    own = {w: tlib.relfit(G[w].loc[meta[w]["train"]].c, G[w].loc[meta[w]["train"]].e) for w in G}
    out = {}
    for t in G:
        others = [w for w in G if meta[w]["family"] != meta[t]["family"]]
        c, e, wt = [], [], []
        for w in others:
            s = meta[w]["train"]; c += list(G[w].loc[s].c); e += list(G[w].loc[s].e); wt += [1.0 / len(s)] * len(s)
        ap, bp = tlib.relfit_pooled(c, e, wt)
        g = G[t]; o = g.loc[meta[t]["one"]]; s1, s2 = meta[t]["two"]
        a2, b2 = tlib.relfit(g.loc[[s1, s2]].c, g.loc[[s1, s2]].e)
        out[t] = {"zero-run transfer": (ap, bp), "one-run intercept": (o.e - bp * o.c, bp), "one-run slope": (ap, (o.e - ap) / o.c),
                  "two-run": (a2, b2), "own fit": own[t],
                  "single-source": [(w, own[w]) for w in others]}
    return out


def choose(cands, pred_E, P):
    """Lowest predicted common-horizon energy; ties go to the slowest candidate (largest stride)."""
    H = cands["T"].max(); pr = pred_E + (H - cands["T"]) * P
    m = pr.min(); tied = cands[np.isclose(pr, m, rtol=1e-12, atol=0)]
    return tied.index.max()


def true_energy(cands, P):
    H = cands["T"].max(); return cands.E + (H - cands["T"]) * P


STATIC = ("default", "race", "idle-state heuristic")


def static_choice(rule, feas, state):
    if rule == "race":
        return feas.index.min()
    if rule == "idle-state heuristic":
        return feas.index.max() if state == "active standby" else feas.index.min()
    if rule == "default":   # the paper's default operating point: the candidate nearest 8% of (aggregate) peak
        return (feas.offered_occupancy - 0.08).abs().idxmin()
    raise ValueError(rule)
