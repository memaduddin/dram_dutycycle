"""r3_configs.py -- which conclusions survive other memory configurations and cache-filtered traffic.

Configurations (strata selected by paper_analysis/transfer/s3_coefficients.strata):
  S3  single-channel DDR4, traffic after a 2 MB 16-way cache, GEMM-AI (7 windows) and SpMV 64^3 (6 windows)
  S4  four-channel DDR4 (line-interleaved), GEMM-AI (6) and SpMV 64^3 stencil (3); unsaturated points, rerun preferred
  S5  HBM2 8 Gb x128, eight channels, GEMM-AI (6) and SpMV 64^3 stencil (3); unsaturated points, rerun preferred
Calibration: S3 as the main configuration (strides 100, 50, 25, 12, 6; one-run observation at stride 8; two runs 100 and 8).
S4 and S5 reach at most 33% and 18% of aggregate peak before a channel saturates, so their one-run observation is each
window's highest-load unsaturated stride, and their two runs are the stride nearest 4% of peak and that stride.
Idle powers come from each configuration's currents with DRAMsim3's increments (VDD x IDD x devices per rank, per rank)
plus the measured refresh energy per cycle for every state except self-refresh. They are derived, not measured.
"""
import numpy as np, pandas as pd
from ilib import tlib
import r1_transfer as r1

STATES = {"self-refresh": "IDD6x", "precharge power-down": "IDD2P", "precharge standby": "IDD2N", "active standby": "IDD3N"}


def ini_values(cfgname):
    vals = {}
    for line in open(tlib.CONFIGS[cfgname]):
        line = line.split(";")[0].split("#")[0].strip()
        if "=" in line:
            k, v = [x.strip() for x in line.split("=", 1)]
            try: vals[k] = float(v)
            except ValueError: pass
    return vals


def idle_powers(cfgname, runs):
    """Idle power of the whole configuration per cycle, by state."""
    v = ini_values(cfgname); dev = v["bus_width"] / v["device_width"]
    ranks = int(runs.ranks_total.iloc[0]); rho = ((runs.E_ref + runs.E_refb) / runs["T"]).mean()
    out = {}
    for st, idd in STATES.items():
        out[st] = ranks * v["VDD"] * v[idd] * dev + (0.0 if st == "self-refresh" else rho)
    return out, rho


def calib_multichannel(fam, g):
    return s3_train(list(g.index))


def s3_train(strides):
    S = sorted(strides, reverse=True); rest = S[1:]
    return sorted(set(rest[0::2] + rest[-1:]), reverse=True)


def dynamic_selection(P, df):
    """For S4 and S5: per target, the one-run stride is its highest-load stride; the pair adds the stride nearest 4%."""
    sel_one, sel_two = [], []
    for t, g in df.groupby("window"):
        g = g.set_index("stride"); hi = min(g.index)
        lo = min(g.index, key=lambda s: abs(g.loc[s].offered_occupancy - 0.04))
        sel_one.append(P.level.eq("b transferred, a from one run") & P.target.eq(t) & P.cal_stride.eq(hi))
        sel_one.append(P.level.eq("a transferred, b from one run") & P.target.eq(t) & P.cal_stride.eq(hi))
        sel_two.append(P.level.eq("two target runs") & P.target.eq(t) & P.source.eq(f"{max(lo, hi):g},{min(lo, hi):g}"))
    return np.logical_or.reduce(sel_one), np.logical_or.reduce(sel_two)


def summarize_config(P, df, multichannel):
    if multichannel:
        one, two = dynamic_selection(P, df)
        part = P[one]; tw = P[two]
    else:
        part = P[P.level.isin(["b transferred, a from one run", "a transferred, b from one run"]) & P.cal_stride.eq(8)]
        tw = P[P.level.eq("two target runs") & P.source.eq("100,8")]
    rows = []
    for lab, q in [("own fit", P[P.level.eq("own fit")]), ("cross-pattern", P[P.level.eq("cross-pattern")]),
                   ("cross-application", P[P.level.eq("cross-application")]),
                   ("pooled other application", P[P.level.eq("pooled other application")]),
                   ("b transferred, a from one high-load run", part[part.level.eq("b transferred, a from one run")]),
                   ("a transferred, b from one high-load run", part[part.level.eq("a transferred, b from one run")]),
                   ("two target runs", tw)]:
        if len(q):
            for fam, qq in [("all", q)] + list(q.groupby("target_family")):
                rows.append({"level": lab, "target_family": fam, **tlib.summarize(qq.err)})
    return pd.DataFrame(rows)


def race_to_idle(df, P_idle, multichannel):
    """Energy change finishing the same work at a high load instead of about 8% of peak, over the slow run's duration."""
    rows = []
    for (fam, pat, win), g in df.groupby(["family", "pattern", "window"]):
        g = g.set_index("stride")
        lo = min(g.index, key=lambda s: abs(g.loc[s].offered_occupancy - 0.08))
        hi = min(g.index) if multichannel else (8 if 8 in g.index else min(g.index))
        s, f = g.loc[lo], g.loc[hi]
        Pstar = (s.E - f.E) / (s["T"] - f["T"])
        r = {"family": fam, "pattern": pat, "window": win, "slow_load": s.offered_occupancy, "fast_load": f.offered_occupancy,
             "P_star": Pstar, "idle_blind_change_pct": 100 * (f.E / s.E - 1)}
        for st, p in P_idle.items():
            r[f"change_{st}"] = 100 * ((f.E + (s["T"] - f["T"]) * p) / s.E - 1)
        rows.append(r)
    return pd.DataFrame(rows)
