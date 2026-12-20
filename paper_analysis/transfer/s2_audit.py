
"""Step 2: audit of the constant-command-count assumption in the race-to-idle criterion.

For two operating points on a common horizon H (the slower run's duration):
    E_H(slow) - E_H(fast) = a dN + (b - P) dT,  dN = N_slow - N_fast, dT = T_slow - T_fast
so the faster point saves energy iff P < b + a dN / dT  (dT > 0).
Compares, per window and pair of strides: the measured break-even idle power
(E_slow - E_fast)/(T_slow - T_fast), the paper's first-order threshold b, and the generalized threshold.
Inputs are observed N and T of each run (simulator output)."""
import sys, os, itertools; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
df = pd.read_csv(f"{OUT}/runs_all.csv")
base = df[(df.config == "DDR4_8Gb_x8_3200.ini") & (df.traffic == "unfiltered")]
rows = []
for (fam, win, arr), g in base.groupby(["family", "window", "arrival"]):
    gi = g.set_index("stride").sort_index()
    if not set(TRAIN) <= set(gi.index): continue
    t = gi.loc[TRAIN]; a, b = relfit(t.c, t.e)
    S = sorted(gi.index, reverse=True)
    for slow, fast in itertools.combinations(S, 2):
        rs, rf = gi.loc[slow], gi.loc[fast]
        dN, dT = rs.Ncmd - rf.Ncmd, rs["T"] - rf["T"]
        meas = (rs.E - rf.E) / dT
        gen = b + a * dN / dT
        # identity check: model difference equals a dN + (b - P) dT for any P
        P = 881.0; H = rs["T"]
        lhs = (a * rs.Ncmd + b * rs["T"]) - (a * rf.Ncmd + b * rf["T"] + (H - rf["T"]) * P)
        rhs = a * dN + (b - P) * dT
        # the October script's model form holds N at the stride-50 count for every stride
        N50 = gi.loc[50].Ncmd
        old_s = N50 * a + H * P + N50 * rs.c * (b - P); old_f = N50 * a + H * P + N50 * rf.c * (b - P)
        meas_d = rs.E - (rf.E + (H - rf["T"]) * P)
        rows.append({"family": fam, "window": win, "arrival": arr, "slow": slow, "fast": fast, "a": a, "b": b,
                     "N_slow": rs.Ncmd, "N_fast": rf.Ncmd, "dN": dN, "dT": dT,
                     "breakeven_measured": meas, "threshold_b_only": b, "threshold_generalized": gen,
                     "a_dN_over_dT": a * dN / dT, "identity_residual": lhs - rhs,
                     "dE_measured_Pprecharge": meas_d, "dE_fixedN_model_Pprecharge": old_s - old_f,
                     "dE_generalized_model_Pprecharge": rhs, "fast_saturated": bool(rf.saturated)})
au = pd.DataFrame(rows)
au.to_csv(f"{OUT}/audit_race_to_idle.csv", index=False)
