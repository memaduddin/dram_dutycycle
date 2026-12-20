
"""Step 5: every two- and three-point calibration choice in the main stratum, against the five-point and full-sweep fits.

For each choice of calibration strides and each source window:
  within-workload error: the source window's own non-calibration strides;
  cross-workload error: every stride of every window of the other two families (single-source transfer);
  leave-one-family-out error: pooled fit over the other families' windows with the same strides, evaluated on the held-out family;
  coefficient deviation from the source window's full-sweep fit; calibration cost in runs and simulated cycles."""
import sys, os, itertools; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
from s3_coefficients import strata
from s4_transfer import prep

def category(S):
    lo = [s >= 50 for s in S]; hi = [s <= 12 for s in S]
    if len(S) == 2:
        if all(lo): return "two low-load points"
        if all(hi): return "two high-load points"
        if any(lo) and any(hi): return "two widely separated points"
        return "two points, other"
    if len(S) == 3: return "three points"
    return "five points (paper)" if S == TRAIN else "full sweep"

def main():
    df = pd.read_csv(f"{OUT}/runs_all.csv")
    st = "S1 DDR4 1ch, uniform, unfiltered"
    W = prep(strata(df)[st]); wins = list(W); fams = sorted({v["family"] for v in W.values()})
    G = {w: W[w]["g"] for w in wins}
    full = {w: relfit(G[w].c, G[w].e) for w in wins}
    allE = pd.concat([G[w].assign(window=w, family=W[w]["family"]) for w in wins])
    choices = [list(c) for c in itertools.combinations(STRIDES, 2)] + [list(c) for c in itertools.combinations(STRIDES, 3)] + [TRAIN, STRIDES]
    rows = []
    for S in choices:
        cyc = {w: G[w].loc[S]["T"].sum() / G[w]["T"].sum() for w in wins}
        for w in wins:
            g = G[w]; a, b = relfit(g.loc[S].c, g.loc[S].e)
            rest = g.drop(S) if len(S) < len(g) else g
            within = (100 * (a * rest.Ncmd + b * rest["T"] - rest.E) / rest.E).abs()
            other = allE[allE.family != W[w]["family"]]
            cross = (100 * (a * other.Ncmd + b * other["T"] - other.E) / other.E).abs()
            rows.append({"strides": ",".join(f"{s:g}" for s in S), "n_points": len(S), "category": category(S),
                         "source": w, "source_family": W[w]["family"], "a": a, "b": b,
                         "a_dev_from_full_pct": 100 * (a - full[w][0]) / full[w][0], "b_dev_from_full_pct": 100 * (b - full[w][1]) / full[w][1],
                         "within_mape": within.mean(), "within_max": within.max(),
                         "cross_mape": cross.mean(), "cross_max": cross.max(),
                         "cost_runs": len(S), "cost_cycle_fraction_of_sweep": cyc[w]})
    per = pd.DataFrame(rows)
    lofo = []
    for S in choices:
        for fam in fams:
            src = [w for w in wins if W[w]["family"] != fam]
            c = np.concatenate([G[w].loc[S].c for w in src]); e = np.concatenate([G[w].loc[S].e for w in src])
            wt = np.concatenate([[1 / len(S)] * len(S) for _ in src]); a, b = relfit_pooled(c, e, wt)
            tg = allE[allE.family == fam]; err = (100 * (a * tg.Ncmd + b * tg["T"] - tg.E) / tg.E).abs()
            lofo.append({"strides": ",".join(f"{s:g}" for s in S), "category": category(S), "held_out_family": fam,
                         "a": a, "b": b, "lofo_mape": err.mean(), "lofo_max": err.max()})
    lofo = pd.DataFrame(lofo)
    return per, lofo

if __name__ == "__main__":
    per, lofo = main()
    per.to_csv(f"{OUT}/calibration_choices.csv", index=False)
    lofo.to_csv(f"{OUT}/calibration_choices_lofo.csv", index=False)
