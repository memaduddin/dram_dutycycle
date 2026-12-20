"""r6_tables.py -- computes the paper's fixed-work tables over all 18 main-configuration windows,
with SpMV from the 48^3 runs (spmv48/).

Methods follow the paper:
  Table IV   fixed-work sweep per pattern (ranges across windows)                -> r6_fixedwork_by_window.csv
  Table V    model forms fitted on the same strides: Eq. 1 (least squares on relative error), power linear and
             quadratic in u = 4/c (ordinary least squares on power), constant power (mean power over the fitted
             strides), per byte (energy per request at stride 50); held-out MAPE, worst extrapolation error, error
             of the predicted energy change at stride 8 against stride 50 in precharge standby (horizon: the stride-50
             run), and offline selection over 180 cases                         -> r6_model_forms.csv, r6_selection_cases.csv
  Table VI   energy change at 50% instead of 8% of peak by idle state            -> r3_main_race_to_idle.csv (r_reproduce.py)
  Table VIII static policies (default stride 50, race) against model-guided selection -> r6_strategies.csv
  Text       break-even power over the repository's pairs (idle_criterion.py), standby-and-refresh spread between
             patterns (largest difference over window pairs), energy-latency minimum (energy per command times mean
             read latency)                                                    -> r6_break_even_pairs.csv, r6_share_spread.csv, r6_el_minimum.csv
All values are simulator output or arithmetic on it; idle powers are derived from the device currents.
Usage: python3 paper_analysis/tables/r6_tables.py (also called by r_reproduce.py)
"""
import os, sys
import numpy as np, pandas as pd
from numpy.linalg import lstsq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ilib, r_reproduce as rr
from ilib import tlib
OUT = ilib.OUT


def _ls(X, y):
    return lstsq(X, y, rcond=None)[0]


def eq1(tr, g):
    a, b = tlib.relfit(tr.c, tr.e); return lambda d: d.Ncmd * (a + b * d.c)


def lin_u(tr, g):
    u = 4 / tr.c; p = _ls(np.c_[np.ones(len(u)), u], (tr.e / tr.c).values)
    return lambda d: d.Ncmd * d.c * (p[0] + p[1] * 4 / d.c)


def quad_u(tr, g):
    u = 4 / tr.c; p = _ls(np.c_[np.ones(len(u)), u, u ** 2], (tr.e / tr.c).values)
    return lambda d: d.Ncmd * d.c * (p[0] + p[1] * 4 / d.c + p[2] * (4 / d.c) ** 2)


def const_power(tr, g):
    k = (tr.E / tr["T"]).mean(); return lambda d: k * d["T"]


def per_byte(tr, g):
    k = g.loc[50].E / g.loc[50].Nreq; return lambda d: k * d.Nreq


MODELS = {"Eq. 1": eq1, "Linear in u": lin_u, "Quadratic in u": quad_u, "Constant power": const_power, "Per byte": per_byte}


def model_forms(df):
    rows = []
    for (fam, win), g in df.groupby(["family", "window"]):
        g = g.set_index("stride", drop=False); tr = g.loc[ilib.TRAIN[fam]]
        held = g.loc[ilib.HOLD[fam]]; ex = g.loc[[s for s in ilib.USED[fam] if s not in ilib.TRAIN[fam] + ilib.HOLD[fam]]]
        p = ilib.P_IDLE["precharge standby"]; s8, s50 = g.loc[8], g.loc[50]; H = s50["T"]
        for lab, fn in MODELS.items():
            f = fn(tr, g)
            e8, e50 = f(g.loc[[8]]).iloc[0], f(g.loc[[50]]).iloc[0]
            sim = 100 * ((s8.E + (H - s8["T"]) * p) / s50.E - 1); mod = 100 * ((e8 + (H - s8["T"]) * p) / e50 - 1)
            rows.append(dict(model=lab, family=fam, window=win, held_mape=(100 * (f(held) / held.E - 1)).abs().mean(),
                             worst_extrapolation=(100 * (f(ex) / ex.E - 1)).abs().max(), decision_error_pp=mod - sim))
    return pd.DataFrame(rows)


def selection(df):
    rows = []
    for (fam, win), g in df.groupby(["family", "window"]):
        g = g.set_index("stride", drop=False); tr = g.loc[ilib.TRAIN[fam]]
        cands = g.loc[[s for s in ilib.TRAIN[fam] + ilib.HOLD[fam] if s in g.index]]; D = 1.5 * g.loc[100].read_lat; Hh = cands["T"].max()
        preds = {lab: fn(tr, g)(cands) for lab, fn in MODELS.items()}
        for st, p in rr.STATES5.items():
            for cname, Dmax in [("none", None), ("latency", D)]:
                feas = cands if Dmax is None else cands[cands.read_lat <= Dmax]
                true = feas.E + (Hh - feas["T"]) * p; best = true.min()
                rec = dict(family=fam, window=win, state=st, constraint=cname, feasible=len(feas))
                for lab, Ehat in preds.items():
                    pr = Ehat.loc[feas.index] + (Hh - feas["T"]) * p
                    ch = feas[np.isclose(pr, pr.min(), rtol=1e-12, atol=0)].stride.max()   # ties: slowest candidate
                    rec[f"regret {lab}"] = 100 * (true.loc[ch] / best - 1)
                    if lab == "Eq. 1":
                        rec["model_choice"] = ch; rec["model_pred_err"] = 100 * (Ehat.loc[ch] / feas.loc[ch].E - 1)
                rec["regret Default"] = 100 * (true.loc[50] / best - 1)
                rec["regret Race"] = 100 * (true.loc[feas.stride.min()] / best - 1)
                rec["model_vs_default"] = 100 * (true.loc[rec["model_choice"]] / true.loc[50] - 1)
                rec["race_vs_default"] = 100 * (true.loc[feas.stride.min()] / true.loc[50] - 1)
                rows.append(rec)
    return pd.DataFrame(rows)


def by_window(df):
    rows = []
    for (fam, pat, win), g in df.groupby(["family", "pattern", "window"]):
        d = g.set_index("stride"); a, b = ilib.fit_window(g, fam); err = lambda S: np.abs(ilib.ape_e(a, b, d.loc[S]))
        tr = d.loc[ilib.TRAIN[fam]]; loo = []
        for s in tr.index:
            t2 = tr.drop(s); a2, b2 = tlib.relfit(t2.c, t2.e); loo.append(100 * abs(a2 + b2 * tr.loc[s].c - tr.loc[s].e) / tr.loc[s].e)
        ex = [s for s in ilib.USED[fam] if s not in ilib.TRAIN[fam] + ilib.HOLD[fam]]
        hi = 6 if 6 in d.index else 8
        rows.append(dict(family=fam, pattern=pat, window=win, a=a, b=b, read_hit_50=100 * d.loc[50].read_hit_rate,
                         cmd_per_req_100=d.loc[100].cmd_per_req, cmd_per_req_hi=d.loc[hi].cmd_per_req, hi_stride=hi,
                         loo_mape=np.mean(loo), held_mape=err(ilib.HOLD[fam]).mean(), held_max=err(ilib.HOLD[fam]).max(),
                         extr_200=err([200]).iloc[0], extr_5=(err([5]).iloc[0] if 5 in ex else np.nan),
                         cyc_7_6_5=(", ".join(f"{d.loc[s].cycles_per_req:.1f}" for s in (7, 6, 5)) if 5 in d.index else ""),
                         read_share_100=100 * d.loc[100].read_share, read_share_hi=100 * d.loc[hi].read_share,
                         sr_share_100=100 * d.loc[100].standby_refresh_share, sr_share_hi=100 * d.loc[hi].standby_refresh_share,
                         act_share_hi=100 * d.loc[hi].act_share, acts_per_req_50=d.loc[50].acts / d.loc[50].Nreq,
                         cmd_per_req_min=d.cmd_per_req.min(), el_min_stride=d.loc[d.e.mul(d.read_lat).idxmin()].name))
    return pd.DataFrame(rows)


def break_even_pairs(both):
    PAIRS = [(200, 8), (50, 8), (200, 6), (50, 6), (200, 50), (8, 6)]   # as in the repository's idle_criterion.py
    rows = []
    for (fam, win, arr), g in both.groupby(["family", "window", "arrival"]):
        g = g.set_index("stride")
        for s, f in PAIRS:
            if s in g.index and f in g.index and s in ilib.USED[fam] and f in ilib.USED[fam]:
                rows.append(dict(family=fam, window=win, arrival=arr, slow=s, fast=f, commands_removed=g.loc[s].Ncmd - g.loc[f].Ncmd,
                                 P_star=(g.loc[s].E - g.loc[f].E) / (g.loc[s]["T"] - g.loc[f]["T"])))
    return pd.DataFrame(rows)


def share_spread(df):
    groups = {"GEMM-AI 85% vs 48%": (df.pattern == "GEMM-AI 85%", df.pattern == "GEMM-AI 48%"),
              "GROMACS vs GEMM-AI 85%": (df.family == "GROMACS", df.pattern == "GEMM-AI 85%"),
              "SpMV stencil vs random": (df.pattern == "SpMV stencil", df.pattern == "SpMV random")}
    rows = []
    for lab, (mA, mB) in groups.items():
        for s in sorted(df.stride.unique(), reverse=True):
            a_ = df[mA & (df.stride == s)].standby_refresh_share.values; b_ = df[mB & (df.stride == s)].standby_refresh_share.values
            if len(a_) and len(b_):
                rows.append(dict(comparison=lab, stride=s, offered_load=4 / s, max_pp=100 * np.abs(a_[:, None] - b_[None, :]).max()))
    return pd.DataFrame(rows)


def main():
    mm = ilib.main_runs(); mm["read_lat"] = mm.run_dir.map(rr.read_latency)
    W = by_window(mm); W.to_csv(f"{OUT}/r6_fixedwork_by_window.csv", index=False)
    model_forms(mm).to_csv(f"{OUT}/r6_model_forms.csv", index=False)
    S = selection(mm); S.to_csv(f"{OUT}/r6_selection_cases.csv", index=False)
    S.groupby("state", sort=False).agg(default=("regret Default", "max"), race=("regret Race", "max"), model=("regret Eq. 1", "max"),
                                         model_vs_default_min=("model_vs_default", "min"), model_vs_default_max=("model_vs_default", "max"),
                                         race_vs_default_max=("race_vs_default", "max")).to_csv(f"{OUT}/r6_strategies.csv")
    allr = pd.read_csv(os.path.join(ilib.paths.OUT_TRANSFER, "runs_all.csv"))
    base = ilib.derive(allr[(allr.config == "DDR4_8Gb_x8_3200.ini") & (allr.traffic == "unfiltered") & (~allr.long_window)
                            & allr.family.isin(["GEMM-AI", "GROMACS"])])
    break_even_pairs(pd.concat([base, ilib.load_spmv48()], ignore_index=True)).to_csv(f"{OUT}/r6_break_even_pairs.csv", index=False)
    share_spread(mm).to_csv(f"{OUT}/r6_share_spread.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
