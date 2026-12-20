
"""Step 6: operating-point decisions with transferred coefficients.

For every target window, candidate set = all eleven strides; horizon H = the slowest (stride-200) run's duration;
E_H(s) = E(s) + (H - T(s)) P_idle for the simulator, and a N(s) + b T(s) + (H - T(s)) P_idle for the model,
with each run's own observed N and T (the generalized expression, no fixed command count).
Reports pairwise ranking agreement (pairs closer than 0.5% of the slower run's horizon energy are ties and excluded)
and energy regret of the model's chosen stride against the simulator's best stride."""
import sys, os, itertools; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
from s3_coefficients import strata
from s4_transfer import prep
TIE = 0.5
EXPS = ["own calibration", "A cross-window, same pattern", "B cross-pattern, same family", "C cross-application",
        "D pooled, leave one window out", "E leave one family out", "F3 transfer b, recalibrate a"]

def decisions(st="S1 DDR4 1ch, uniform, unfiltered"):
    df = pd.read_csv(f"{OUT}/runs_all.csv"); W = prep(strata(df)[st])
    tp = pd.read_csv(f"{OUT}/transfer_pairs.csv"); tp = tp[(tp.stratum == st) & tp.experiment.isin(EXPS)]
    tp = tp[(tp.experiment != "F3 transfer b, recalibrate a") | (tp.note == "target stride 8")]
    rk, rg = [], []
    for r in tp.itertuples():
        g = W[r.target]["g"]; H = g["T"].max()
        for pname, P in P_IDLE.items():
            true = g.E + (H - g["T"]) * P
            pred = r.a * g.Ncmd + r.b * g["T"] + (H - g["T"]) * P
            best = true.idxmin(); pick = pred.idxmin()
            rg.append({"experiment": r.experiment, "source": r.source, "target": r.target, "target_family": r.target_family,
                       "idle": pname, "true_best_stride": best, "chosen_stride": pick, "regret_pct": 100 * (true[pick] - true[best]) / true[best]})
            agree = n = 0
            for s1, s2 in itertools.combinations(g.index, 2):
                slow, fast = (s1, s2) if s1 > s2 else (s2, s1)
                dt = true[fast] - true[slow]
                if abs(dt) < TIE / 100 * true[slow]: continue
                n += 1; agree += np.sign(pred[fast] - pred[slow]) == np.sign(dt)
            rk.append({"experiment": r.experiment, "source": r.source, "target": r.target, "target_family": r.target_family,
                       "idle": pname, "non_tie_pairs": n, "agree": agree})
    return pd.DataFrame(rk), pd.DataFrame(rg)

if __name__ == "__main__":
    rk, rg = decisions()
    rk.to_csv(f"{OUT}/decisions_ranking.csv", index=False); rg.to_csv(f"{OUT}/decisions_regret.csv", index=False)
