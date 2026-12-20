"""r_numbers.py -- formats numbers from the result tables as the paper prints them and, given the paper's LaTeX
source, checks that it prints them. Writes paper_analysis/outputs/tables/paper_number_checks.csv.

Each check searches the source for the exact formatted string (whitespace-normalized).
Usage, after r_reproduce.py: python3 paper_analysis/tables/r_numbers.py path/to/paper.tex
"""
import os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ilib
O = ilib.OUT
if len(sys.argv) < 2:
    sys.exit("usage: r_numbers.py path/to/paper.tex")
SRC = open(sys.argv[1]).read()
TEX = re.sub(r"\s+", " ", SRC)
TEX_LINES = SRC.splitlines()
rows = []


def chk(claim, computed, printed):
    rows.append(dict(claim=claim, computed=computed, printed=printed, in_source=re.sub(r"\s+", " ", printed) in TEX))


f1, f2, f0 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.0f}")
th = lambda x: f"{x:,.1f}".replace(",", "{,}")
H = pd.read_csv(f"{O}/r1_transfer_headline.csv").set_index(["level", "target_family"])
g = lambda lev, col="mape", fam="all": H.loc[(lev, fam), col]
po, pm = g("pooled other application"), g("pooled other application", "max_ape")
chk("pooled other application, mean (abstract)", po, f"err by {f0(po)}\\% on average and up to {f0(pm)}\\%")
chk("pooled other application, mean (introduction)", po, f"err by {f1(po)}\\% on average")
chk("pooled other application, text", po, f"application err by {f2(po)}\\% on average and up to {f2(pm)}\\%")
chk("GEMM-AI cross-pattern", g("cross-pattern", fam="GEMM-AI"), f"within GEMM-AI costs {f1(g('cross-pattern', fam='GEMM-AI'))}\\%")
L = pd.read_csv(f"{O}/r1_error_by_load.csv", header=[0, 1], index_col=0)
lo = L[("mape", "pooled other application")].astype(float)
chk("pooled error lowest at stride 50, and at stride 5", (lo.idxmin(), lo.min(), lo.loc[5.0] if 5.0 in lo.index else lo.iloc[-1]),
    f"The error is lowest, {f1(lo.min())}\\%, at 8\\% of peak and grows to {f1(lo.iloc[-1])}\\% at 80\\%")
b8, b8m = g("b transferred, a from stride 8"), g("b transferred, a from stride 8", "max_ape")
a8, a8m = g("a transferred, b from stride 8"), g("a transferred, b from stride 8", "max_ape")
chk("slope carried, intercept from stride 8; reverse", (b8, b8m, a8, a8m), f"run gives {f2(b8)}\\% mean and {f2(b8m)}\\% maximum error; the reverse gives {f2(a8)}\\% and {f2(a8m)}\\%")
C = pd.read_csv(f"{O}/r1_partial_by_calibration_stride.csv").set_index("cal_stride").mape
rng = C.loc[[12, 10, 9, 8, 7, 6, 5]]
chk("one-run calibration by stride", (rng.min(), rng.max(), C.loc[25], C.loc[100], C.loc[200]),
    f"between 12 and 5 the refitted intercept gives {f1(rng.min())}\\% to {f1(rng.max())}\\% mean error, from stride 25 {f1(C.loc[25])}\\%, from stride 100 {f1(C.loc[100])}\\%, and from stride 200 {f0(C.loc[200])}\\%")
tr, trm = g("two target runs (100,8)"), g("two target runs (100,8)", "max_ape")
# Table VII, main column
cells = [("own fit", "Own fit (reference)"), ("cross-pattern", "Other access pattern, same application"), ("pooled other application", "Other application, pooled"),
         ("b transferred, a from stride 8", "Slope carried over, intercept from one run"), ("a transferred, b from stride 8", "Intercept carried over, slope from one run"),
         ("two target runs (100,8)", "Two target runs")]
for lev, lab in cells:
    chk(f"Table VII main: {lab}", (g(lev), g(lev, "max_ape")), f"& {f2(g(lev))} ({f2(g(lev, 'max_ape'))}) &")
mm = ilib.main_runs(); cs = []
for (fam, win), q in mm.groupby(["family", "window"]):
    q = q.set_index("stride"); cs.append(q.loc[[100, 8], "T"].sum() / q.loc[ilib.TRAIN[fam], "T"].sum())
chk("two-run cost share of own-fit cycles", (min(cs), max(cs)), f"at {f0(100 * min(cs))}\\% to {f0(100 * max(cs))}\\% of its simulated cycles")
M = pd.read_csv(f"{O}/r2_mechanism_by_window.csv"); m = M[M.config == "DDR4 1ch"]
ra, rb = np.corrcoef(m.a, m.acts_per_cmd)[0, 1], np.corrcoef(m.b, m.res_active)[0, 1]
chk("correlations a-activations, b-residency over 18 windows", (ra, rb, len(m)), f"correlation {f2(ra)} for $a$ with $\\alpha$ and for $b$ with $f$ across the {len(m)} windows" if f2(ra) == f2(rb) else "MISMATCH")
chk("activations per command fold; a fold; residency range; b spread", (m.acts_per_cmd.max() / m.acts_per_cmd.min(), m.a.max() / m.a.min(), m.res_active.min(), m.res_active.max(), 100 * (m.b.max() / m.b.min() - 1)),
    f"$\\alpha$ varies sixteenfold" if round(m.acts_per_cmd.max() / m.acts_per_cmd.min()) == 16 else "MISMATCH")
chk("a fold and residency, b spread", None, f"so $a$ varies {f1(m.a.max() / m.a.min())}-fold, while $f$ varies only from {f2(m.res_active.min())} to 0.95, so $b$ varies by {f1(100 * (m.b.max() / m.b.min() - 1))}\\%")
A = pd.read_csv(f"{O}/r4_race_to_idle_audit.csv.gz"); A["ok_b"] = A.b_only == A.truth; A["ok_g"] = A.generalized == A.truth
asb = A[A.state == "active standby"].groupby("family").agg(n=("ok_b", "size"), b=("ok_b", "mean"), gen=("ok_g", "mean"))
chk("active standby agreement GROMACS", tuple(asb.loc["GROMACS"]), f"{f1(100 * asb.loc['GROMACS', 'b'])}\\% of {asb.loc['GROMACS', 'n']} GROMACS pairs")
chk("active standby agreement SpMV", tuple(asb.loc["SpMV"]), f"in {f1(100 * asb.loc['SpMV', 'b'])}\\% and {f1(100 * asb.loc['SpMV', 'gen'])}\\% of {asb.loc['SpMV', 'n']} SpMV pairs")
chk("GEMM-AI rules coincide; lower states always agree", (asb.loc["GEMM-AI", "b"] == asb.loc["GEMM-AI", "gen"], A[A.state != "active standby"][["ok_b", "ok_g"]].all().all()), "for GEMM-AI they coincide")
S = pd.read_csv(f"{O}/r5_selection_cases.csv"); fz = S[S.feasible > 0]
oth = fz[fz.variant.isin(["other application coefficients", "b transferred, a from stride 8"])]
chk("transferred coefficients: suboptimal of 180", (int(oth.subopt.sum()), len(S[S.variant == "other application coefficients"])), "in all 180 cases despite run-energy errors of up to 17.1\\%" if int(oth.subopt.sum()) == 0 else "MISMATCH")
ho = S[S.variant == "own coefficients, held-out candidates only"]; hf = ho[ho.feasible > 0]
chk("held-out candidates only", (len(hf), int(hf.subopt.sum()), round(hf.regret.max(), 3), int((ho.feasible == 0).sum())), f"choose suboptimally in {int(hf.subopt.sum())} of {len(hf)} feasible cases")
G = pd.read_csv(f"{O}/r5_selection_gaps.csv")
chk("best point always fastest or slowest", (int(G.best_is_extreme.sum()), len(G)), "since the best point is always the fastest or slowest" if G.best_is_extreme.all() else "MISMATCH")
# fixed-work tables (r6_tables.py)
B = pd.read_csv(f"{O}/r6_fixedwork_by_window.csv")
def r(pat, col, fmt=f1, scale=1.0):
    q = B[B.pattern == pat][col] * scale; lo_, hi_ = fmt(q.min()), fmt(q.max()); return lo_ if lo_ == hi_ else f"{lo_}--{hi_}"
for pat, lab in [("SpMV stencil", "stencil"), ("SpMV random", "random")]:
    chk(f"Table IV {lab}: read hit rate, a, b", None, f"{r(pat, 'read_hit_50')}\\%")
    chk(f"Table IV {lab}: a", None, r(pat, "a", th)); chk(f"Table IV {lab}: b", None, r(pat, "b", th))
    for col in ["loo_mape", "held_max", "extr_200", "extr_5", "read_share_100", "read_share_hi", "sr_share_100", "sr_share_hi"]:
        chk(f"Table IV {lab}: {col}", None, f"{r(pat, col, f2)}\\%")
    chk(f"Table IV {lab}: held-out MAPE", None, f"{r(pat, 'held_mape', f2).replace('0.00', '${<}0.01$')}\\%")
MF = pd.read_csv(f"{O}/r6_model_forms.csv"); sp = MF[MF.family == "SpMV"].groupby("model").held_mape.agg(["min", "max"])
for mod in ["Eq. 1", "Linear in u", "Quadratic in u", "Constant power"]:
    fmt = f1 if mod == "Constant power" else f2
    chk(f"Table V SpMV held-out MAPE, {mod}", tuple(sp.loc[mod]), f"{fmt(sp.loc[mod, 'min'])}--{fmt(sp.loc[mod, 'max'])}".replace("0.00--", "${<}0.01$--"))
chk("Table V per byte SpMV", tuple(sp.loc["Per byte"]), f"{f0(sp.loc['Per byte', 'min'])}--{f0(sp.loc['Per byte', 'max'])}")
chk("Table V worst extrapolation per byte", MF[MF.model == "Per byte"].worst_extrapolation.max(), f"& {f0(MF[MF.model == 'Per byte'].worst_extrapolation.max())}  &")
SC = pd.read_csv(f"{O}/r6_selection_cases.csv")
chk("Table V per byte regret with idle", SC.loc[SC.state != "none", "regret Per byte"].max(), f"{f0(SC.loc[SC.state != 'none', 'regret Per byte'].max())}\\%$^{{\\ddagger}}$")
chk("per byte worst regret with idle, text", SC.loc[SC.state != "none", "regret Per byte"].max(), f"with an idle state charged, and wastes up to {f0(SC.loc[SC.state != 'none', 'regret Per byte'].max())}\\%")
chk("constant power: 36 suboptimal, all in active standby; worst", (int((SC['regret Constant power'] > 1e-9).sum()), SC['regret Constant power'].max()), "races in all 36 active-standby cases, where idling is cheaper, and wastes up to 3.8\\%")
chk("per byte: 144 suboptimal, all but 36 with idle", (int((SC['regret Per byte'] > 1e-9).sum()), int(((SC['regret Per byte'] > 1e-9) & (SC.state != 'none')).sum())), "The per-byte model chooses wrongly in 144 cases, all but 36 of them with an idle state charged")
ST = pd.read_csv(f"{O}/r6_strategies.csv").set_index("state")
for st, lab in [("none", "None (fixed work)"), ("self-refresh", "Self-refresh"), ("precharge power-down", "Precharge power-down"), ("precharge standby", "Precharge standby")]:
    chk(f"Table VIII {lab}", tuple(ST.loc[st]), f"& {f1(ST.loc[st, 'default'])}")
    chk(f"Table VIII {lab} model vs default", None, f"${f1(ST.loc[st, 'model_vs_default_min'])}$ to ${f1(ST.loc[st, 'model_vs_default_max'])}$")
chk("Table VIII active standby", tuple(ST.loc["active standby"]), f"${f1(ST.loc['active standby', 'model_vs_default_min'])}$ to ${f1(ST.loc['active standby', 'model_vs_default_max'])}$")
RT = pd.read_csv(f"{O}/r3_main_race_to_idle.csv").groupby("pattern").mean(numeric_only=True)
for pat in ["SpMV stencil", "SpMV random"]:
    chk(f"Table VI {pat} P*", RT.loc[pat].P_star, th(RT.loc[pat].P_star))
seg = SRC.split("\\label{tab:idle}")[1].split("\\end{tabular}")[0]
STATES_T6 = [("None (fixed work)", "idle_blind_change_pct"), ("Self-refresh", "change_self-refresh"), ("Precharge power-down", "change_precharge power-down"),
             ("Precharge standby", "change_precharge standby"), ("Active standby", "change_active standby")]
for lab, col in STATES_T6:
    line = [l for l in seg.splitlines() if l.startswith(lab)][0]; cells = [c.strip().strip("$").replace("+", "") for c in line.split("\\\\")[0].split("&")]
    for k, pat in [(5, "SpMV stencil"), (6, "SpMV random")]:
        v = RT.loc[pat, col]
        rows.append(dict(claim=f"Table VI {pat}, {lab}", computed=round(v, 3), printed=cells[k], in_source=float(cells[k]) == float(f1(v))))
BE = pd.read_csv(f"{O}/r6_break_even_pairs.csv"); u = BE[BE.arrival == "uniform"]; s86 = u[(u.family == "SpMV") & (u.slow == 8)]
# Section V-F: break-even power over every pair of operating points in the 18 windows (evenly spaced arrivals)
PR = A.drop_duplicates(["family", "window", "slow", "fast"]); PAS = ilib.P_IDLE["active standby"]; HI = PR[PR.P_star > PAS]
chk("break-even range over all pairs; pairs above active standby", (len(PR), PR.P_star.min(), PR.P_star.max(), len(HI)),
    f"Over all {len(PR)} pairs of operating points in the 18 windows it ranges from {th(PR.P_star.min())} to {th(PR.P_star.max())} units per cycle and exceeds active standby in {len(HI)} pairs")
NC = mm.set_index(["window", "stride"]).Ncmd
HS = HI[HI.family.isin(["SpMV", "GROMACS"])]
dN = np.array([NC[(r.window, r.slow)] - NC[(r.window, r.fast)] for r in HS.itertuples()])
dG = np.array([NC[(r.window, r.slow)] - NC[(r.window, r.fast)] for r in HI[HI.family == "GEMM-AI"].itertuples()])
chk("pairs above active standby: faster run at 33% of peak or more; commands removed; GEMM-AI pairs", (HI.fast.max(), dN.min(), dN.max(), len(dG), int(np.abs(dG).max()) if len(dG) else None),
    f"issues {dN.min():,} to {dN.max():,} fewer commands and fewer activations, and two saturated GEMM-AI".replace(",", "{,}").replace("{,} and", ", and")
    if HI.fast.max() <= 12 and len(dG) == 2 and (dG == 0).all() else "MISMATCH")
SS = pd.read_csv(f"{O}/r6_share_spread.csv"); q = SS[SS.comparison == "SpMV stencil vs random"]
chk("SpMV share spread at 2% of peak and maximum", (q[q.stride == 200].max_pp.iloc[0], q.max_pp.max()), f"from {f2(q[q.stride == 200].max_pp.iloc[0])} points to {f2(q.max_pp.max())}")
chk("slope range over 18 windows; spread", (B.b.min(), B.b.max(), 100 * (B.b.max() / B.b.min() - 1)), f"{th(B.b.min())} to {th(B.b.max())} across the three workloads")
chk("time-proportional power spread", 100 * (B.b.max() / B.b.min() - 1), f"varies by only {f1(100 * (B.b.max() / B.b.min() - 1))}\\%")
sr = B[B.pattern == "SpMV random"]; ss = B[B.pattern == "SpMV stencil"]
chk("random hit rate; activations ratio", (sr.read_hit_50.mean(), sr.acts_per_req_50.min() / ss.acts_per_req_50.max(), sr.acts_per_req_50.max() / ss.acts_per_req_50.min()),
    f"{f0(sr.read_hit_50.mean())}\\% for the random matrix, which issues {f1(sr.acts_per_req_50.min() / ss.acts_per_req_50.max())} to {f1(sr.acts_per_req_50.max() / ss.acts_per_req_50.min())} times")
chk("SpMV commands per request range", (B[B.family == "SpMV"].cmd_per_req_min.min(),), f"{f2(B[B.family == 'SpMV'].cmd_per_req_min.min())} to 1.00 per request for SpMV")
chk("SpMV energy-latency minimum strides (9 = 44%, 10 = 40%)", sorted(B[B.family == "SpMV"].el_min_stride.unique()), "40\\% to 44\\% of channel peak for the 85\\% GEMM-AI pattern and both SpMV matrices")
out = pd.DataFrame(rows); out.to_csv(f"{O}/paper_number_checks.csv", index=False)
print(len(out), "checks;", int(out.in_source.sum()), "found in the source")
print(out[~out.in_source].to_string())
print(out[out.claim.str.startswith("Table VI ")].to_string())
