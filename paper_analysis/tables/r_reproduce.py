"""r_reproduce.py -- computes the tables behind the paper's fixed-work, transfer, configuration and selection numbers.

Usage: python3 paper_analysis/tables/r_reproduce.py
Inputs (read only): paper_analysis/outputs/transfer/runs_all.csv (run table written by
paper_analysis/transfer/s1_build_runs.py), the SpMV 48^3 runs in spmv48/runs, and the raw dramsim3.json files
for read latency. Outputs: paper_analysis/outputs/tables/*.csv. All values are simulator output or arithmetic on it.
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ilib, r1_transfer as r1, r3_configs as r3
from ilib import tlib
W = ilib.WD; OUT = ilib.OUT
sys.path.insert(0, os.path.join(ilib.paths.ROOT, "paper_analysis", "transfer"))
import s3_coefficients as s3m  # noqa: E402

INC = dict(e_act=6720.0, e_rd=4454.4, e_wr=3763.2, P_act=499.2, P_pre=355.2)   # DDR4_8Gb_x8_3200.ini increments


def spmv_check():
    sp = ilib.load_spmv48(); rows = []
    for w, d in sp.groupby("window"):
        a, b = ilib.fit_window(d, "SpMV"); dd = d.set_index("stride")
        err = lambda S: np.abs(ilib.ape_e(a, b, dd.loc[S]))
        tr = dd.loc[ilib.TRAIN["SpMV"]]; loo = []
        for s in tr.index:
            t2 = tr.drop(s); a2, b2 = tlib.relfit(t2.c, t2.e); loo.append(100 * abs(a2 + b2 * tr.loc[s].c - tr.loc[s].e) / tr.loc[s].e)
        rows.append(dict(window=w, a=a, b=b, hit50=100 * dd.loc[50].read_hit_rate, cpr100=dd.loc[100].cmd_per_req, cpr6=dd.loc[6].cmd_per_req,
                         loo=np.mean(loo), held=err([10, 9, 8, 7]).mean(), heldmax=err([10, 9, 8, 7]).max(), ex200=err([200]).iloc[0], ex5=err([5]).iloc[0],
                         cpr_cyc=f"{dd.loc[7].cycles_per_req:.1f}, {dd.loc[6].cycles_per_req:.1f}, {dd.loc[5].cycles_per_req:.1f}",
                         rd100=100 * dd.loc[100].read_share, rd6=100 * dd.loc[6].read_share, sr100=100 * dd.loc[100].standby_refresh_share,
                         sr6=100 * dd.loc[6].standby_refresh_share, acts50=dd.loc[50].acts / dd.loc[50].Nreq))
    pd.DataFrame(rows).to_csv(f"{OUT}/spmv48_windows.csv", index=False)


def mech_table(df, calib):
    out = []
    for (cfg, fam, pat, win), g in df.groupby(["config", "family", "pattern", "window"]):
        g = g.set_index("stride"); c = g.loc[calib(fam, g)]
        a, b = tlib.relfit(c.c, c.e); rho = (c.E_ref + c.E_refb) / c["T"]
        A = INC["e_rd"] * (1 - c.write_frac_cmd) + INC["e_wr"] * c.write_frac_cmd + INC["e_act"] * c.acts_per_cmd
        B = c.ranks_total * INC["P_pre"] + c.ranks_total * (INC["P_act"] - INC["P_pre"]) * c.res_active + rho
        out.append(dict(config=cfg, family=fam, pattern=pat, window=win, a=a, b=b, acts_per_cmd=c.acts_per_cmd.mean(),
                        write_frac=c.write_frac_cmd.mean(), res_active=c.res_active.mean(), res_lo=g.res_active.min(), res_hi=g.res_active.max(),
                        A_mean=A.mean(), B_mean=B.mean(), rho=rho.mean()))
    return pd.DataFrame(out)


def audit_pairs(df, P_idle, calib):
    rows = []
    for (fam, win), g in df.groupby(["family", "window"]):
        g = g.set_index("stride").sort_index(ascending=False); tr = g.loc[calib(fam, g)]; a, b = tlib.relfit(tr.c, tr.e)
        for s, f in itertools.combinations(g.index, 2):
            S, F = g.loc[s], g.loc[f]
            if F["T"] >= S["T"]:
                continue
            dT = S["T"] - F["T"]; Pstar = (S.E - F.E) / dT; gen = b + a * (S.Ncmd - F.Ncmd) / dT
            for st, p in P_idle.items():
                rows.append(dict(family=fam, window=win, slow=s, fast=f, state=st, P_idle=p, P_star=Pstar, b=b, gen=gen,
                                 dN_frac=(S.Ncmd - F.Ncmd) / S.Ncmd, truth=p < Pstar, b_only=p < b, generalized=p < gen))
    return pd.DataFrame(rows)


def read_latency(run_dir):
    j = json.load(open(os.path.join(W, run_dir, "dramsim3.json"))); tot = n = 0.0
    for c in j.values():
        lat, nr = c.get("average_read_latency"), c.get("num_reads_done")
        if lat is not None and nr: tot += float(lat) * float(nr); n += float(nr)
    return tot / n if n else np.nan


STATES5 = {"none": 0.0, **ilib.P_IDLE}


def select(cands, a_, b_, P_idle, Dmax):
    H = cands["T"].max(); feas = cands[cands.read_lat <= Dmax] if Dmax is not None else cands
    if not len(feas):
        return np.nan, np.nan, np.nan, 0
    true = feas.E + (H - feas["T"]) * P_idle; pred = feas.Ncmd * (a_ + b_ * feas.c) + (H - feas["T"]) * P_idle
    choice = feas[np.isclose(pred, pred.min(), rtol=1e-12, atol=0)].stride.max()   # ties: slowest candidate
    return choice, feas.loc[true.idxmin()].stride, 100 * (true[feas.index[feas.stride == choice][0]] / true.min() - 1), len(feas)


def run_selection(df, coef_fn, cand_fn, label):
    rows = []
    for (fam, win), g in df.groupby(["family", "window"]):
        g = g.set_index("stride", drop=False); a_, b_ = coef_fn(fam, win, g); cands = cand_fn(fam, g); D = 1.5 * g.loc[100].read_lat
        for st, p in STATES5.items():
            for cname, Dmax in [("none", None), ("latency", D)]:
                ch, bs, reg, nf = select(cands, a_, b_, p, Dmax)
                rows.append(dict(variant=label, family=fam, window=win, state=st, constraint=cname, choice=ch, best=bs, regret=reg, feasible=nf,
                                 violates=(nf > 0 and Dmax is not None and g.loc[ch].read_lat > Dmax)))
    return pd.DataFrame(rows)


def selection_gaps(df):
    """Per case (own coefficients, fitted and held-out candidates): runner-up gap and whether the best point is an extreme."""
    rows = []
    for (fam, win), g in df.groupby(["family", "window"]):
        g = g.set_index("stride", drop=False); cands = g.loc[[s for s in ilib.TRAIN[fam] + ilib.HOLD[fam] if s in g.index]]
        D = 1.5 * g.loc[100].read_lat; H = cands["T"].max()
        for st, p in STATES5.items():
            for cname, Dmax in [("none", None), ("latency", D)]:
                feas = cands if Dmax is None else cands[cands.read_lat <= Dmax]
                true = (feas.E + (H - feas["T"]) * p).sort_values(); best = feas.loc[true.index[0]].stride
                rows.append(dict(family=fam, window=win, state=st, constraint=cname, gap_pct=100 * (true.iloc[1] / true.iloc[0] - 1),
                                 best_is_extreme=best in (feas.stride.max(), feas.stride.min())))
    return pd.DataFrame(rows)


def main():
    if os.path.isdir(ilib.SPMV48):
        spmv_check()
    mm = ilib.main_runs().copy()   # all three families: GEMM-AI, GROMACS and SpMV 48^3
    R, P = r1.run(mm, "DDR4 1ch")
    P.to_csv(f"{OUT}/r1_transfer_points.csv.gz", index=False); R.to_csv(f"{OUT}/r1_transfer_pairs.csv", index=False)
    r1.headline(P).to_csv(f"{OUT}/r1_transfer_headline.csv", index=False)
    pp = P[P.level.eq("b transferred, a from one run")]
    pp.groupby("cal_stride").err.agg(mape=lambda s: s.abs().mean(), max_ape=lambda s: s.abs().max(), n="size").sort_index(ascending=False).to_csv(f"{OUT}/r1_partial_by_calibration_stride.csv")
    P[P.level.eq("two target runs")].groupby("source").err.agg(mape=lambda s: s.abs().mean(), max_ape=lambda s: s.abs().max(), n="size").sort_values("mape").to_csv(f"{OUT}/r1_two_run_pairs.csv")
    lo = P[P.level.isin(["pooled other application", "cross-application"])]
    lo.groupby(["level", "stride"]).err.agg(mape=lambda s: s.abs().mean(), max_ape=lambda s: s.abs().max()).unstack(0).sort_index(ascending=False).to_csv(f"{OUT}/r1_error_by_load.csv")
    # mechanisms, main and cache-filtered
    allr = pd.read_csv(os.path.join(ilib.paths.OUT_TRANSFER, "runs_all.csv")); ST = s3m.strata(allr)
    cf = ilib.derive(allr[allr.traffic == "cache-filtered"])
    sc = lambda fam, g: [s for s in [100, 50, 25, 12, 6] if s in g.index]
    pd.concat([mech_table(mm.assign(config="DDR4 1ch"), r1.calib_default), mech_table(cf.assign(config="DDR4 1ch cache-filtered"), sc)],
              ignore_index=True).to_csv(f"{OUT}/r2_mechanism_by_window.csv", index=False)
    # other configurations
    cfgs = {"S3": ("S3 DDR4 1ch, uniform, cache-filtered", "DDR4_8Gb_x8_3200.ini", False),
            "S4": ("S4 DDR4 4ch, uniform, unfiltered", "DDR4_8Gb_x8_3200_4ch.ini", True),
            "S5": ("S5 HBM2 8ch, uniform, unfiltered", "HBM2_8Gb_x128.ini", True)}
    summ, races, coefs = [], [], []
    for key, (stname, ini, multi) in cfgs.items():
        d = ilib.derive(ST[stname]); calib = r3.calib_multichannel if multi else r1.calib_default
        Rk, Pk = r1.run(d, key, calib=calib); Pk.to_csv(f"{OUT}/r3_points_{key}.csv.gz", index=False)
        summ.append(r3.summarize_config(Pk, d, multi).assign(config=key))
        ip, rho = r3.idle_powers(ini, d); races.append(r3.race_to_idle(d, ip, multi).assign(config=key))
        own = Rk[Rk.level.eq("own fit")]
        coefs.append(dict(config=key, windows=d.window.nunique(), a_min=own.a.min(), a_max=own.a.max(), b_min=own.b.min(), b_max=own.b.max(),
                          b_lo=ip["precharge standby"], b_hi=ip["active standby"], rho=rho, max_load=d[~d.saturated].offered_occupancy.max()))
    pd.concat(summ).to_csv(f"{OUT}/r3_config_transfer.csv", index=False)
    pd.concat(races).to_csv(f"{OUT}/r3_config_race_to_idle.csv", index=False)
    pd.DataFrame(coefs).to_csv(f"{OUT}/r3_config_coefficients.csv", index=False)
    r3.race_to_idle(mm, ilib.P_IDLE, False).assign(config="main").to_csv(f"{OUT}/r3_main_race_to_idle.csv", index=False)
    # generalized race-to-idle threshold
    audit_pairs(mm, ilib.P_IDLE, r1.calib_default).to_csv(f"{OUT}/r4_race_to_idle_audit.csv.gz", index=False)
    # selection
    mm["read_lat"] = mm.run_dir.map(read_latency); Wd = r1.prep(mm)
    own_c = lambda fam, win, g: ilib.fit_window(g.reset_index(drop=True), fam)
    pooled_other = lambda fam, win, g: r1.pooled(Wd, [w for w in Wd if Wd[w]["family"] != fam], r1.calib_default)
    def partial8(fam, win, g):
        a_p, b_p = pooled_other(fam, win, g); return g.loc[8].e - b_p * g.loc[8].c, b_p
    cand_paper = lambda fam, g: g.loc[[s for s in ilib.TRAIN[fam] + ilib.HOLD[fam] if s in g.index]]
    cand_held = lambda fam, g: g.loc[[s for s in ilib.HOLD[fam] if s in g.index]]
    SEL = pd.concat([run_selection(mm, own_c, cand_paper, "own coefficients, fitted and held-out candidates"),
                     run_selection(mm, own_c, cand_held, "own coefficients, held-out candidates only"),
                     run_selection(mm, pooled_other, cand_paper, "other application coefficients"),
                     run_selection(mm, partial8, cand_paper, "b transferred, a from stride 8")], ignore_index=True)
    SEL["subopt"] = (SEL.choice != SEL.best) & SEL.feasible.gt(0)
    SEL.to_csv(f"{OUT}/r5_selection_cases.csv", index=False)
    selection_gaps(mm).to_csv(f"{OUT}/r5_selection_gaps.csv", index=False)
    import r6_tables; r6_tables.main()   # existing fixed-work tables over all 18 windows
    print("done")


if __name__ == "__main__":
    main()
