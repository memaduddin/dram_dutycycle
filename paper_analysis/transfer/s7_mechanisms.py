
"""Step 7: physical causes of coefficient variability, checked against the simulator's own accounting.

DRAMsim3 (configuration.cc, simple_stats.cc) charges energy as
  E = e_act N_act + e_rd N_rd + e_wr N_wr + e_ref N_ref + e_refb N_refb
      + sum over ranks [P_act C_active + P_pre C_all_banks_idle + P_sref C_sref]
with increments from the configuration file's currents. Precharge energy is inside e_act (IDD0 over tRC);
there is no power-down state. Dividing by N = N_rd + N_wr and writing c = T/N gives, per run,
  e = A + B c,   A = e_rd (1 - w) + e_wr w + e_act alpha,   B = R P_pre + R (P_act - P_pre) f_active + rho,
with w the write share of commands, alpha activations per command, R ranks, f_active the rank-active
residency and rho refresh energy per cycle. A and B are mechanistic per-run values; the fitted a and b
are a straight-line summary of e(c) across a sweep in which alpha, w and f_active change with load."""
import sys, os, configparser; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
from s3_coefficients import strata

def increments(cfgname):
    cp = configparser.ConfigParser(inline_comment_prefixes=(";", "#")); cp.read(CONFIGS[cfgname])
    g = lambda s, k: float(cp[s][k].split()[0])
    dev = g("system", "bus_width") / g("dram_structure", "device_width") if g("dram_structure", "device_width") else 1
    VDD = g("power", "VDD"); BL = g("dram_structure", "BL"); burst = BL / 2
    tRC = g("timing", "tRAS") + g("timing", "tRP")
    return {"e_act": VDD * (g("power", "IDD0") * tRC - (g("power", "IDD3N") * g("timing", "tRAS") + g("power", "IDD2N") * g("timing", "tRP"))) * dev,
            "e_rd": VDD * (g("power", "IDD4R") - g("power", "IDD3N")) * burst * dev,
            "e_wr": VDD * (g("power", "IDD4W") - g("power", "IDD3N")) * burst * dev,
            "P_act": VDD * g("power", "IDD3N") * dev, "P_pre": VDD * g("power", "IDD2N") * dev, "devices_per_rank": dev}

def mech(df):
    out = []
    for cfg, d in df.groupby("config"):
        k = increments(cfg); d = d.copy()
        d["A_mech"] = k["e_rd"] * (1 - d.write_frac_cmd) + k["e_wr"] * d.write_frac_cmd + k["e_act"] * d.acts_per_cmd
        d["B_mech"] = (d.E_act_stb + d.E_pre_stb + d.E_sref + d.E_ref + d.E_refb) / d["T"]
        d["A_from_energy"] = (d.E_read + d.E_write + d.E_act) / d.Ncmd     # same quantity, from the simulator's components
        d["rho"] = (d.E_ref + d.E_refb) / d["T"]
        d["e_act_inc"], d["e_rd_inc"], d["e_wr_inc"], d["P_act_inc"], d["P_pre_inc"] = k["e_act"], k["e_rd"], k["e_wr"], k["P_act"], k["P_pre"]
        out.append(d)
    return pd.concat(out)

if __name__ == "__main__":
    df = mech(pd.read_csv(f"{OUT}/runs_all.csv"))
    df.to_csv(f"{OUT}/runs_mechanistic.csv", index=False)
