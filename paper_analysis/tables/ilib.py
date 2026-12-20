"""ilib.py -- the paper's protocol on top of the run loader (paper_analysis/transfer/tlib.py).

Protocol (paper, Section V-A):
  GEMM-AI and SpMV: fit strides 100, 50, 25, 12, 6; hold out 10, 9, 8, 7; extrapolate 200 and 5.
  GROMACS: fit 100, 50, 25, 12; hold out 10, 9, 8; extrapolate 200; strides 7, 6, 5 are not used.
  Fit: energy per command e = a + b c by least squares on relative error (tlib.relfit).
Main configuration: single-channel DDR4, evenly spaced arrivals, unfiltered traffic, 100,000-request windows.
SpMV in the main configuration is the 48^3 instance (spmv48/);
the 64^3 instance is used only by the other configurations (extended/).
"""
import os, sys, glob
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
WD = paths.ROOT
sys.path.insert(0, os.path.join(paths.ROOT, "paper_analysis", "transfer"))
import tlib  # noqa: E402

OUT = paths.OUT_TABLES
SPMV48 = paths.SPMV48_RUNS
STRIDES = [200, 100, 50, 25, 12, 10, 9, 8, 7, 6, 5]
TRAIN = {"GEMM-AI": [100, 50, 25, 12, 6], "SpMV": [100, 50, 25, 12, 6], "GROMACS": [100, 50, 25, 12]}
HOLD = {"GEMM-AI": [10, 9, 8, 7], "SpMV": [10, 9, 8, 7], "GROMACS": [10, 9, 8]}
USED = {"GEMM-AI": STRIDES, "SpMV": STRIDES, "GROMACS": [200, 100, 50, 25, 12, 10, 9, 8]}
P_IDLE = tlib.P_IDLE


def _family_pattern(win, traffic):
    if win.startswith("sp48_"):
        return "SpMV", ("SpMV stencil" if "sten" in win else "SpMV random")
    return tlib.family_pattern(win, traffic)


def load_spmv48(arrival="uniform"):
    """SpMV 48^3 runs; arrival 'uniform' (main configuration), 'poisson', or None for both."""
    cfgname = "DDR4_8Gb_x8_3200.ini"; cfg = tlib.config_params(cfgname); rows = []
    for d in sorted(glob.glob(f"{SPMV48}/*/{arrival or '*'}/s*")):
        if not os.path.exists(f"{d}/dramsim3.json"):
            continue
        win, arr = d.split("/")[-3:-1]; fam, pat = _family_pattern(win, "unfiltered")
        rows.append({"family": fam, "pattern": pat, "window": win, "arrival": arr, "traffic": "unfiltered",
                     "config": cfgname, "device": tlib.DEVICE[cfgname], "pass": "C", "long_window": False,
                     "channels": cfg["channels"], "burst_cycles": cfg["BL"] // 2, "tCK_ns": cfg["tCK"],
                     "run_dir": os.path.relpath(d, WD), **tlib.load_run(d, cfg)})
    return derive(pd.DataFrame(rows))


def derive(df):
    """Same derived columns as tlib.load_all, plus the read row-hit rate used by the paper."""
    df = df.copy()
    df["Nreq"] = df.reads_done + df.writes_done
    df["Ncmd"] = df.read_cmds + df.write_cmds
    df["E"] = df.E_total
    df["c"] = df["T"] / df.Ncmd
    df["e"] = df.E / df.Ncmd
    df["cycles_per_req"] = df["T"] / df.Nreq
    df["offered_occupancy"] = df.burst_cycles / (df.stride * df.channels)
    df["bus_occupancy"] = df.burst_cycles * df.Ncmd / (df["T"] * df.channels)
    df["saturated"] = df.cycles_per_req > 1.02 * df.stride
    df["complete"] = (df.Nreq == df.records) & (df.returncode == 0)
    rc = df.ranks_total * df["T"]
    df["res_active"] = df.rank_active_cycles / rc
    df["acts_per_cmd"] = df.acts / df.Ncmd
    df["write_frac_cmd"] = df.write_cmds / df.Ncmd
    df["cmd_per_req"] = df.Ncmd / df.Nreq
    df["read_hit_rate"] = df.read_row_hits / df.read_cmds
    df["read_share"] = df.E_read / df.E
    df["standby_refresh_share"] = (df.E_act_stb + df.E_pre_stb + df.E_ref + df.E_refb + df.E_sref) / df.E
    df["act_share"] = df.E_act / df.E
    return df


def main_runs():
    """Main configuration with the paper's SpMV (48^3), restricted to the strides the protocol uses."""
    allr = pd.read_csv(os.path.join(paths.OUT_TRANSFER, "runs_all.csv"))
    base = allr[(allr.config == "DDR4_8Gb_x8_3200.ini") & (allr.traffic == "unfiltered") & (allr.arrival == "uniform")
                & (~allr.long_window) & allr.family.isin(["GEMM-AI", "GROMACS"])]
    base = derive(base)
    sp = load_spmv48()
    df = pd.concat([base, sp], ignore_index=True)
    keep = df.apply(lambda r: r.stride in USED[r.family], axis=1)
    return df[keep].reset_index(drop=True)


def fit_window(d, fam, train=None):
    d = d.set_index("stride"); tr = d.loc[train or TRAIN[fam]]
    return tlib.relfit(tr.c, tr.e)


def ape_e(a, b, d):
    """Signed percent error of predicted total energy a N + b T against simulated E."""
    return 100 * (a * d.Ncmd + b * d["T"] - d.E) / d.E
