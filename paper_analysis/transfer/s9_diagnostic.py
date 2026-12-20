
"""Step 9 (diagnostic): zero-target-calibration estimate with counter-derived command energy.
Command energy per run = e_rd (1 - w) + e_wr w + e_act alpha from the configuration file's increments and the run's counters;
time energy = background power per cycle pooled over the other two families' calibration runs (simulator component breakdown).
This is circular inside DRAMsim3, whose accounting is linear in exactly these counters; it bounds what a counter-conditioned
command term plus one transferred background power can do, and is not evidence about hardware."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
x = pd.read_csv(f"{OUT}/runs_mechanistic.csv")
x = x[(x.config == "DDR4_8Gb_x8_3200.ini") & (x.traffic == "unfiltered") & (x.arrival == "uniform") & (~x.long_window)]
rows = []
for fam in ["GEMM-AI", "GROMACS", "SpMV"]:
    src = x[(x.family != fam) & (x.stride.isin(TRAIN))]; Bp = src.groupby("window").B_mech.mean().mean()
    tg = x[x.family == fam]; err = 100 * (tg.A_mech * tg.Ncmd + Bp * tg["T"] - tg.E) / tg.E
    rows.append({"held_out": fam, "B_pooled": Bp, "mape": err.abs().mean(), "max": err.abs().max(), "bias": err.mean()})
pd.DataFrame(rows).to_csv(f"{OUT}/diagnostic_counter_conditioned_a.csv", index=False)
