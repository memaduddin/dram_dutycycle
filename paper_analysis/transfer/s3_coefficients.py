
"""Step 3: fitted coefficients for every comparable window, with estimation uncertainty.

Fit: e = a + b c, least squares on relative error (weights 1/e), as in the paper.
Calibrations: the paper's five points (100, 50, 25, 12, 6) and the full sweep.
Multi-channel strata: saturated points dropped; the step-2 protocol picks fit points.
Uncertainty: standard errors from the full-sweep residuals, the correlation of the a and b estimates,
the condition number of the column-normalized weighted design, and leave-one-stride-out jackknife ranges."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *

def wls(c, e):
    c = np.asarray(c, float); e = np.asarray(e, float)
    X = np.c_[np.ones_like(c), c] / e[:, None]; y = np.ones_like(c)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta; n = len(c)
    s2 = (r @ r) / (n - 2) if n > 2 else np.nan
    XtX_inv = np.linalg.inv(X.T @ X); cov = s2 * XtX_inv
    Xn = X / np.linalg.norm(X, axis=0)
    return {"a": beta[0], "b": beta[1], "se_a": np.sqrt(cov[0, 0]) if n > 2 else np.nan,
            "se_b": np.sqrt(cov[1, 1]) if n > 2 else np.nan,
            "corr_ab_est": XtX_inv[0, 1] / np.sqrt(XtX_inv[0, 0] * XtX_inv[1, 1]),
            "cond": np.linalg.cond(Xn), "rel_rmse_pct": 100 * np.sqrt((r @ r) / n)}

def strata(df):
    """Comparable groups. Each is one device, one controller configuration, one traffic kind, one arrival process."""
    one = df[df.config == "DDR4_8Gb_x8_3200.ini"]
    out = {"S1 DDR4 1ch, uniform, unfiltered": one[(one.traffic == "unfiltered") & (one.arrival == "uniform")],
           "S2 DDR4 1ch, poisson, unfiltered": one[(one.traffic == "unfiltered") & (one.arrival == "poisson")],
           "S3 DDR4 1ch, uniform, cache-filtered": one[one.traffic == "cache-filtered"]}
    for cfg, name in [("DDR4_8Gb_x8_3200_4ch.ini", "S4 DDR4 4ch, uniform, unfiltered"),
                      ("HBM2_8Gb_x128.ini", "S5 HBM2 8ch, uniform, unfiltered")]:
        m = df[df.config == cfg].sort_values("pass")              # "B first pass" < "B rerun"
        m = m.drop_duplicates(["window", "stride"], keep="last")  # prefer the rerun
        out[name] = m[~m.saturated]
    return out

def multichannel_points(strides):
    S = sorted(strides, reverse=True); extra = S[:1]; rest = S[1:]
    train = sorted(set(rest[0::2] + rest[-1:]), reverse=True); hold = [s for s in rest if s not in train]
    return train, hold, extra

def describe_counters(g):
    ref = g.loc[50] if 50 in g.index else g.iloc[len(g) // 2]
    return {"acts_per_cmd_s50": ref.acts_per_cmd, "acts_per_cmd_min": g.acts_per_cmd.min(), "acts_per_cmd_max": g.acts_per_cmd.max(),
            "write_frac_cmd_s50": ref.write_frac_cmd, "row_hit_rate_s50": ref.row_hit_rate,
            "cmd_per_req_min": g.cmd_per_req.min(), "cmd_per_req_max": g.cmd_per_req.max(),
            "res_active_s50": ref.res_active, "res_active_min": g.res_active.min(), "res_active_max": g.res_active.max(),
            "refresh_per_kcycle_s50": ref.refresh_per_kcycle, "interarrival_cv_s50": ref.get("interarrival_cv", np.nan),
            "bus_occupancy_max": g.bus_occupancy.max()}

def fit_all(df):
    rows = []
    for st, d in strata(df).items():
        for (fam, pat, win), g in d.groupby(["family", "pattern", "window"]):
            gi = g.set_index("stride").sort_index(ascending=False)
            if st.startswith(("S4", "S5")):
                train, hold, extra = multichannel_points(list(gi.index))
            else:
                train, hold, extra = TRAIN, HOLD, EXTRA
            meta = {"stratum": st, "family": fam, "pattern": pat, "window": win, "device": g.device.iloc[0],
                    "traffic": g.traffic.iloc[0], "arrival": g.arrival.iloc[0], "long_window": bool(g.long_window.iloc[0]),
                    "n_points": len(gi), "n_saturated_kept": int(gi.saturated.sum())}
            lo, hi = B_BOUNDS[g.config.iloc[0]]
            cnt = describe_counters(gi)
            for cal, pts in [("five-point (paper)" if not st.startswith(("S4", "S5")) else "step-2 protocol", train),
                             ("full sweep", list(gi.index))]:
                f = wls(gi.loc[pts].c, gi.loc[pts].e)
                jk = [relfit(gi.drop(s).c, gi.drop(s).e) for s in gi.index] if cal == "full sweep" else []
                ev = lambda ss: 100 * (pred_e(f["a"], f["b"], gi.loc[ss].c) - gi.loc[ss].e) / gi.loc[ss].e
                hold_e = ev(hold) if cal != "full sweep" else ev(list(gi.index))
                rows.append({**meta, "calibration": cal, "calibration_points": ",".join(f"{s:g}" for s in pts),
                             **f, "b_lower_bound": lo, "b_upper_bound": hi, "b_inside_bounds": lo <= f["b"] <= hi,
                             "jack_a_min": min(x[0] for x in jk) if jk else np.nan, "jack_a_max": max(x[0] for x in jk) if jk else np.nan,
                             "jack_b_min": min(x[1] for x in jk) if jk else np.nan, "jack_b_max": max(x[1] for x in jk) if jk else np.nan,
                             "eval_points": "held-out" if cal != "full sweep" else "all (in-sample)",
                             "eval_mape": hold_e.abs().mean(), "eval_max_ape": hold_e.abs().max(),
                             "extrapolation_max_ape": ev(extra).abs().max() if cal != "full sweep" else np.nan, **cnt})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = pd.read_csv(f"{OUT}/runs_all.csv")
    co = fit_all(df)
    co.to_csv(f"{OUT}/coefficients.csv", index=False)
