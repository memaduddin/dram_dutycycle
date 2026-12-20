"""Independent recomputation of the headline GROMACS numbers from raw
dramsim3.json files only (no shared code with the analysis pipeline):
per-command fit (the paper's model), held-out and extrapolation errors,
standby-and-refresh shares, and the energy change at stride 8 against
stride 50 for each idle power derived from the configuration's currents.
Usage: python3 verify.py <gromacs_results> <DDR4_8Gb_x8_3200.ini>"""
import json, sys
import numpy as np
RES = sys.argv[1]
def raw(w, s):
    c = json.load(open(f"{RES}/runs/{w}/uniform/s{s:03d}/dramsim3.json"))["0"]
    cmds = c["num_read_cmds"] + c["num_write_cmds"]
    resid = (sum(c["act_stb_energy"].values()) + sum(c["pre_stb_energy"].values())
             + sum(c["sref_energy"].values()) + c["ref_energy"] + c["refb_energy"])
    return cmds, c["num_cycles"], c["total_energy"], resid / c["total_energy"]
W = ["g1_nb25", "g2_nb50", "g3_nb75", "g4_spread", "g5_fft", "g6_gather", "g2_nb50_1M"]
import configparser
ini = configparser.ConfigParser(inline_comment_prefixes=(";", "#")); ini.read(sys.argv[2])
g = lambda sec, k: float(ini[sec][k].split()[0])
ranks, dev, vdd = 2, 8, g("power", "VDD")   # designed: two ranks of eight x8 devices
pc = lambda idd: ranks * vdd * idd * dev
REF = ranks * vdd * (g("power", "IDD5AB") - g("power", "IDD3N")) * g("timing", "tRFC") * dev / g("timing", "tREFI")
P = {"self-refresh": pc(g("power", "IDD6x")), "precharge power-down": pc(g("power", "IDD2P")) + REF,
     "precharge standby": pc(g("power", "IDD2N")) + REF, "active standby": pc(g("power", "IDD3N")) + REF}
print("idle powers (units per cycle):", {k: round(v, 1) for k, v in P.items()})
hold, bs, ext = [], [], []
for w in W:
    d = {s: raw(w, s) for s in [200, 100, 50, 25, 12, 10, 9, 8, 7, 6, 5]}
    x = {s: d[s][1] / d[s][0] for s in d}; y = {s: d[s][2] / d[s][0] for s in d}
    tr = [100, 50, 25, 12, 6]
    b, a = np.polyfit([x[s] for s in tr], [y[s] for s in tr], 1, w=[1 / y[s] for s in tr])
    e = {s: 100 * abs(a + b * x[s] - y[s]) / y[s] for s in d}
    h = np.mean([e[s] for s in (10, 9, 8, 7)]); hold.append(h); bs.append(b); ext += [e[200], e[5]]
    ch = {k: 100 * ((d[8][2] + (d[50][1] - d[8][1]) * p) / d[50][2] - 1) for k, p in P.items()}
    print(f"{w:12s} a={a:7.1f} b={b:7.1f} held-out MAPE={h:.2f}% stride200={e[200]:.2f}% stride5={e[5]:.2f}% "
          f"standby+refresh s50={100*d[50][3]:.2f}% s6={100*d[6][3]:.2f}%  "
          + " ".join(f"{k.split()[0]}:{v:+.1f}%" for k, v in ch.items()))
print(f"held-out MAPE {min(hold):.2f}% to {max(hold):.2f}%; b {min(bs):.1f} to {max(bs):.1f}; "
      f"largest error outside the fitted range {max(ext):.2f}%")
