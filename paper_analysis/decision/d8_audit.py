"""d8_audit.py -- supporting numbers (break-even pairs, Fig. 1 shares, idle intervals).

Writes
  d8_a1_occupancy.csv        achieved bus occupancy against offered load, and commands per request, per family and stride
  d8_a2_intercept_parts.csv  how much of each window's own-fit intercept is activation energy (simulator counters)
  d8_a3_perbyte_term.csv     size of the term that the per-byte expression of Section V-F drops when command counts differ
  d8_a6_fig1_raw.csv         Table III / Fig. 1 shares recomputed from the raw matched-load simulator outputs (JSON)
  d8_a7_idle_intervals.csv   idle intervals behind the "at least 2.6 ms" statement and in the selections
  d8_a8_breakeven_pairs.csv  every candidate pair whose break-even power lies outside [precharge standby, active standby]
Usage: python3 paper_analysis/decision/d8_audit.py
"""
import os, sys, glob, json, itertools, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlib

CONFIGS = ["main", "S3", "S4", "S5"]


def a1(dfs):
    rows = []
    for key, df in dfs.items():
        for (fam, pat, s), g in df.groupby(["family", "pattern", "stride"]):
            r = g.bus_occupancy / g.offered_occupancy
            rows.append(dict(config=key, family=fam, pattern=pat, stride=s, windows=len(g), offered=g.offered_occupancy.iloc[0],
                             achieved_over_offered_min=r.min(), achieved_over_offered_max=r.max(),
                             cmd_per_req_min=g.cmd_per_req.min(), cmd_per_req_max=g.cmd_per_req.max(), saturated_windows=int(g.saturated.sum())))
    return pd.DataFrame(rows)


def a2(dfs, metas, coefs):
    rows = []
    for key, df in dfs.items():
        for win, g in df.groupby("window"):
            m = metas[key][win]; q = g.set_index("stride").loc[m["train"]]
            a, b = coefs[key][win]["own fit"]
            e_act = (q.E_act / q.acts).mean(); e_rd = (q.E_read / q.read_cmds.where(q.read_cmds > 0)).mean()
            alpha = q.acts_per_cmd.mean()
            rows.append(dict(config=key, family=m["family"], window=win, a=a, e_read_per_cmd=e_rd, e_act_per_act=e_act, acts_per_cmd=alpha,
                             activation_part=e_act * alpha, activation_share_of_a=e_act * alpha / a, write_share=q.write_frac_cmd.mean()))
    return pd.DataFrame(rows)


def a3(df, P, meta, coefs):
    rows = []
    for win, g in df[df.family == "GROMACS"].groupby("window"):
        g = g.set_index("stride"); a, b = coefs[win]["own fit"]; H = g.loc[200.0, "T"]
        for st in ["none", "precharge standby"]:
            p = 0.0 if st == "none" else P[st]
            EH = g.E + (H - g["T"]) * p
            for s in g.index:
                exact = EH.loc[50.0] - EH.loc[s]                                    # what a per-byte constant fitted at stride 50 misses
                c50, c = g.loc[50.0, "c"], g.loc[s, "c"]; N50, N = g.loc[50.0, "Ncmd"], g.loc[s, "Ncmd"]
                expr = N * (c50 - c) * (b - p)
                model_full = a * (N50 - N) + (b - p) * (N50 * c50 - N * c)
                rows.append(dict(window=win, state=st, stride=s, cmd_ratio_to_stride50=N / N50, exact_rel=exact / EH.loc[s],
                                 expression_rel=expr / EH.loc[s], model_with_dN_rel=model_full / EH.loc[s],
                                 dropped_term_rel=(model_full - expr) / EH.loc[s]))
    return pd.DataFrame(rows)


def a6():
    base = dlib.paths.MATCHED_LOAD
    rows = []
    for wl in ["stream", "blast", "gromacs"]:
        f = os.path.join(base, f"results_{wl}", f"baseline_{wl}.json")
        if not os.path.exists(f):
            continue
        j = json.load(open(f)); parts = {k: 0.0 for k in ["act_stb", "pre_stb", "ref", "read", "write", "act", "total"]}
        for ch in j.values():
            parts["act_stb"] += sum(ch["act_stb_energy"].values()); parts["pre_stb"] += sum(ch["pre_stb_energy"].values())
            parts["ref"] += ch["ref_energy"] + ch.get("refb_energy", 0.0); parts["read"] += ch["read_energy"]; parts["write"] += ch["write_energy"]
            parts["act"] += ch["act_energy"]; parts["total"] += ch["total_energy"]
        sh = {k: 100 * v / parts["total"] for k, v in parts.items() if k != "total"}
        rows.append(dict(workload=wl, total_1e12=parts["total"] / 1e12, **{f"share_{k}": v for k, v in sh.items()},
                         read_write_act=sh["read"] + sh["write"] + sh["act"], standby_refresh=sh["act_stb"] + sh["pre_stb"] + sh["ref"]))
    return pd.DataFrame(rows)


def a7(dfs, tck):
    rows = []
    for key, df in dfs.items():
        for win, g in df.groupby("window"):
            g = g.set_index("stride").sort_index(ascending=False)
            T = g["T"]; S = list(T.index)
            adj = [(S[i], S[i + 1], (T.iloc[i] - T.iloc[i + 1]) * tck[key] * 1e-3) for i in range(len(S) - 1)]   # microseconds
            rows.append(dict(config=key, window=win, tCK_ns=tck[key], T50_minus_T8_us=((T.loc[50.0] - T.loc[8.0]) * tck[key] * 1e-3) if {50.0, 8.0} <= set(S) else np.nan,
                             min_adjacent_gap_us=min(x[2] for x in adj), max_adjacent_gap_us=max(x[2] for x in adj)))
    return pd.DataFrame(rows)


def a7_selection(dfs, metas, tck):
    """Idle interval of the best (simulator-optimal) candidate in every full-set case with an idle state."""
    d3 = pd.read_csv(f"{dlib.OUT}/d3_selection_cases.csv.gz")
    q = d3[(d3.method == "own fit") & (d3.candidate_set == "full") & (d3.state != "none")]
    out = []
    for _, r in q.iterrows():
        df = dfs[r.config]; m = metas[r.config][r.window]; g = df[df.window == r.window].set_index("stride")
        S = [s for s in m["strides"] if s in set(m["train"]) | set(m["hold"])]
        if r.constraint == "latency":
            S = [s for s in S if g.loc[s, "read_lat"] <= m["D_max"]]
        H = g.loc[S, "T"].max()
        out.append(dict(config=r.config, window=r.window, state=r.state, constraint=r.constraint, best=r.best,
                        best_is_slowest=r.best == max(S), idle_us=(H - g.loc[r.best, "T"]) * tck[r.config] * 1e-3))
    return pd.DataFrame(out)


def a8(dfs, Ps, metas):
    rows = []
    for key, df in dfs.items():
        P = Ps[key]
        for win, g in df.groupby("window"):
            m = metas[key][win]; g = g.set_index("stride")
            S = [s for s in m["strides"] if s in set(m["train"]) | set(m["hold"])]
            for s_slow, s_fast in itertools.combinations(sorted(S, reverse=True), 2):
                Es, Ts, Ef, Tf = g.loc[s_slow, "E"], g.loc[s_slow, "T"], g.loc[s_fast, "E"], g.loc[s_fast, "T"]
                Pst = (Es - Ef) / (Ts - Tf)
                if Pst > P["active standby"] or Pst < P["precharge standby"]:
                    rows.append(dict(config=key, family=m["family"], window=win, slow=s_slow, fast=s_fast, Pstar=Pst,
                                     Pstar_over_Pas=Pst / P["active standby"], Pstar_over_Pps=Pst / P["precharge standby"],
                                     cmd_slow=g.loc[s_slow, "Ncmd"], cmd_fast=g.loc[s_fast, "Ncmd"],
                                     pair_in_hold_set=(s_slow in m["hold"]) and (s_fast in m["hold"])))
    return pd.DataFrame(rows)


def a8_parts(A8, dfs, Ps):
    """Split each such pair's energy difference into read/write command energy, activation energy, refresh beyond its
    pro-rata share, and the rest (background), and express the background part per cycle against active standby."""
    res = []
    for _, r in A8.iterrows():
        df = dfs[r.config]; P = Ps[r.config]; g = df[df.window == r.window].set_index("stride"); s, f = g.loc[r.slow], g.loc[r.fast]
        dT = s["T"] - f["T"]; dE = s.E - f.E
        Er_s, Er_f = s.E_ref + s.E_refb, f.E_ref + f.E_refb
        excess_ref = (Er_s - Er_f) - (Er_s + Er_f) / (s["T"] + f["T"]) * dT
        dcmd = (s.E_read + s.E_write) - (f.E_read + f.E_write); dact = s.E_act - f.E_act
        res.append(dict(config=r.config, family=r.family, window=r.window, slow=r.slow, fast=r.fast, ratio=r.Pstar_over_Pas,
                        cmd_part=dcmd / dE, act_part=dact / dE, refresh_excess_part=excess_ref / dE,
                        bg_ratio=(dE - dcmd - dact - excess_ref) / dT / P["active standby"]))
    return pd.DataFrame(res)


def main():
    dfs, Ps, metas, coefs = {}, {}, {}, {}
    for key in CONFIGS:
        dfs[key], Ps[key], metas[key] = dlib.load(key); coefs[key] = dlib.coefficient_sets(dfs[key], metas[key])
    tck = {k: float(dfs[k].tCK_ns.iloc[0]) for k in CONFIGS}
    tck = {k: (0.625 if abs(v - 0.63) < 0.01 else v) for k, v in tck.items()}
    A1 = a1(dfs); A1.to_csv(f"{dlib.OUT}/d8_a1_occupancy.csv", index=False)
    A2 = a2(dfs, metas, coefs); A2.to_csv(f"{dlib.OUT}/d8_a2_intercept_parts.csv", index=False)
    A3 = a3(dfs["main"], Ps["main"], metas["main"], coefs["main"]); A3.to_csv(f"{dlib.OUT}/d8_a3_perbyte_term.csv", index=False)
    A6 = a6(); A6.to_csv(f"{dlib.OUT}/d8_a6_fig1_raw.csv", index=False)
    A7 = a7(dfs, tck); A7s = a7_selection(dfs, metas, tck)
    A7.to_csv(f"{dlib.OUT}/d8_a7_idle_intervals.csv", index=False); A7s.to_csv(f"{dlib.OUT}/d8_a7_selection_idle.csv", index=False)
    A8 = a8(dfs, Ps, metas); A8.to_csv(f"{dlib.OUT}/d8_a8_breakeven_pairs.csv", index=False)
    a8_parts(A8, dfs, Ps).to_csv(f"{dlib.OUT}/d8_a8_breakeven_parts.csv", index=False)
    return A1, A2, A3, A6, A7, A7s, A8


if __name__ == "__main__":
    A1, A2, A3, A6, A7, A7s, A8 = main()
    pd.set_option("display.width", 250)
    print("A1 achieved/offered below 0.98:\n", A1[A1.achieved_over_offered_min < 0.98][["config", "pattern", "stride", "offered", "achieved_over_offered_min", "cmd_per_req_min", "saturated_windows"]].round(3).to_string())
    print("A2 activation share of intercept by config/family:\n", A2.groupby(["config", "family"]).activation_share_of_a.agg(["min", "max"]).round(3))
    print("A2 energy per activation:", A2.e_act_per_act.round(1).unique()[:6], "per read:", A2.e_read_per_cmd.round(1).unique()[:6])
    print("A3 dropped term (GROMACS), max |relative|:\n", A3.groupby("state").apply(lambda q: q.dropped_term_rel.abs().max()).round(4), "\n", A3.groupby("state").apply(lambda q: (q.exact_rel - q.expression_rel).abs().max()).round(4))
    print("A6 raw shares:\n", A6.round(2).to_string())
    print("A7 T50-T8 (us):", A7.T50_minus_T8_us.min(), A7.T50_minus_T8_us.max(), "| adjacent gaps (us) by config:\n", A7.groupby("config")[["min_adjacent_gap_us", "max_adjacent_gap_us"]].agg(["min", "max"]).round(1))
    q = A7s[~A7s.best_is_slowest]
    print("A7 selections whose best idles (best not slowest): min idle us by config:", q.groupby("config").idle_us.min().round(1).to_dict(), "| cases:", len(q), "of", len(A7s))
    print("A8 pairs outside [P_PS, P_AS]:", len(A8)); print(A8.groupby(["config", "family"]).agg(pairs=("Pstar", "size"), max_ratio_as=("Pstar_over_Pas", "max"), min_ratio_ps=("Pstar_over_Pps", "min")).round(4))
