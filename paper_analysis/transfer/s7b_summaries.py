
"""Step 3b and 5b: summary tables (coefficient_summary.csv, calibration_choices_summary.csv,
audit_race_to_idle_summary.csv, mechanism_by_window.csv) from the per-window outputs."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
from s3_coefficients import strata, multichannel_points
co = pd.read_csv(f"{OUT}/coefficients.csv"); f5 = co[(co.calibration != "full sweep") & (~co.long_window)]; fs = co[(co.calibration == "full sweep") & (~co.long_window)]
rows = []
for (st, fam), g in list(f5.groupby(["stratum", "family"])) + [((st, "all"), g) for st, g in f5.groupby("stratum")]:
    gf = fs[(fs.stratum == st) & ((fs.family == fam) if fam != "all" else True)]
    for coef in ["a", "b"]:
        x = g[coef]
        rows.append({"stratum": st, "family": fam, "coefficient": coef, "windows": len(x), "min": x.min(), "max": x.max(), "mean": x.mean(),
                     "sd_between_windows": x.std(ddof=1) if len(x) > 1 else np.nan, "max_over_min": x.max() / x.min(),
                     "median_se_full_sweep": gf[f"se_{coef}"].median(),
                     "median_jackknife_halfrange": ((gf[f"jack_{coef}_max"] - gf[f"jack_{coef}_min"]) / 2).median()})
cs = pd.DataFrame(rows); cs["spread_over_se"] = cs.sd_between_windows / cs.median_se_full_sweep; cs.to_csv(f"{OUT}/coefficient_summary.csv", index=False)
per = pd.read_csv(f"{OUT}/calibration_choices.csv"); lofo = pd.read_csv(f"{OUT}/calibration_choices_lofo.csv")
byc = per.groupby(["strides", "category"]).agg(within=("within_mape", "mean"), cross=("cross_mape", "mean"), cyc=("cost_cycle_fraction_of_sweep", "mean")).reset_index()
byc = byc.merge(lofo.groupby("strides").lofo_mape.mean().rename("lofo"), on="strides"); byc.to_csv(f"{OUT}/calibration_choices_summary.csv", index=False)
au = pd.read_csv(f"{OUT}/audit_race_to_idle.csv"); au = au[au.dT > 0]
u = au[(au.arrival == "uniform") & (~au.window.isin(list(LONG)))]
res = []
for fam, g in u.groupby("family"):
    for P in [576.0, 650.6, 881.0, 996.2, 1169.0]:
        res.append({"family": fam, "P_idle": P, "pairs": len(g), "agree_b_only_pct": 100 * ((P < g.threshold_b_only) == (P < g.breakeven_measured)).mean(),
                    "agree_generalized_pct": 100 * ((P < g.threshold_generalized) == (P < g.breakeven_measured)).mean()})
pd.DataFrame(res).to_csv(f"{OUT}/audit_race_to_idle_summary.csv", index=False)
dm = pd.read_csv(f"{OUT}/runs_mechanistic.csv"); rows = []
for st, d in strata(dm).items():
    for win, g in d[~d.long_window].groupby("window"):
        gi = g.set_index("stride").sort_index(ascending=False)
        cal = multichannel_points(list(gi.index))[0] if st.startswith(("S4", "S5")) else TRAIN; q = gi.loc[cal]
        cf = co[(co.stratum == st) & (co.window == win) & (co.calibration != "full sweep")].iloc[0]
        rows.append({"stratum": st, "family": g.family.iloc[0], "pattern": g.pattern.iloc[0], "window": win, "a_fit": cf.a, "b_fit": cf.b,
                     "A_mech_mean": q.A_mech.mean(), "B_mech_mean": q.B_mech.mean(), "A_mech_min": gi.A_mech.min(), "A_mech_max": gi.A_mech.max(),
                     "B_mech_min": gi.B_mech.min(), "B_mech_max": gi.B_mech.max(), "dA_dc": np.polyfit(q.c, q.A_mech, 1)[0], "dB_dc": np.polyfit(q.c, q.B_mech, 1)[0],
                     "alpha_mean": q.acts_per_cmd.mean(), "write_frac_mean": q.write_frac_cmd.mean(), "f_active_mean": q.res_active.mean(),
                     "cmd_per_req_min": gi.cmd_per_req.min(), "rho_mean": q.rho.mean(), "interarrival_cv_mean": q.interarrival_cv.mean()})
pd.DataFrame(rows).to_csv(f"{OUT}/mechanism_by_window.csv", index=False)
