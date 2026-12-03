"""Figure: total energy over a common horizon against cycles per request, for
several idle powers, for one window (query projection, evenly spaced arrivals),
relative to the slowest run. Markers are run energies (measured) plus the idle
tail (derived idle power times idle time); solid lines are the model
N*a + H*P + N*c*(b - P); dotted lines are a constant energy-per-byte model
calibrated at stride 50. Reads idle_criterion.json and the run directories.
Usage: python3 analysis/plot_idle.py [results_dir]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_run import load
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
IC = json.load(open(os.path.join(RES, "idle_criterion.json")))
WIN, ARR = "w1_q", "uniform"
G = IC["groups"][f"{WIN}/{ARR}"]
a, b, N, H = G["fit"]["a"], G["fit"]["b"], G["N"], G["H_cycles"]
P = IC["idle_power_units_per_cycle"]
STRIDES = [200, 100, 50, 25, 12, 10, 9, 8, 7, 6, 5]
runs = {s: load(os.path.join(RES, "runs", WIN, ARR, f"s{s:03d}")) for s in STRIDES}

SERIF = next(n for n in ("Times New Roman", "STIXGeneral") if n in {f.name for f in font_manager.fontManager.ttflist})
plt.rcParams.update({"font.family": "serif", "font.serif": [SERIF], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
# one blue ramp, light to dark in order of idle power (sequential encoding)
SERIES = [("No idle energy\n(fixed-work accounting)", 0.0, "#86b6ef"),
          ("Self-refresh", P["self-refresh"], "#3987e5"),
          ("Precharge standby", P["precharge standby"], "#1c5cab"),
          ("Active standby", P["active standby"], "#0d366b")]

fig, ax = plt.subplots(figsize=(3.5, 2.25))
cgrid = np.geomspace(5.5, 205, 200)
for label, p, col in SERIES:
    EH = lambda r: r["E_total"] + (H - r["cycles"]) * p
    ref = EH(runs[200])
    xs = [runs[s]["c_per_req"] for s in STRIDES]; ys = [EH(runs[s]) / ref for s in STRIDES]
    ax.plot(cgrid, (N * a + H * p + N * cgrid * (b - p)) / ref, "-", color=col, lw=1.0, zorder=2)
    ax.plot([5.5, 205], [EH(runs[50]) / ref] * 2, ":", color=col, lw=0.9, zorder=1)
    ax.scatter(xs, ys, s=16, color=col, edgecolor="white", lw=0.5, zorder=3)
    ax.text(5.0, ys[-1], label, ha="left", va="center", fontsize=6.3, color=ink, linespacing=1.0)
ax.plot([runs[50]["c_per_req"]] * 2, [0.30, 1.12], color=muted, lw=0.5, ls=(0, (1, 2)), zorder=0)
ax.set_xscale("log")
ax.set_xlim(230, 1.45); ax.set_ylim(0, 1.12)
ax.set_xticks([6, 8, 12, 25, 50, 100, 200]); ax.set_xticklabels(["6", "8", "12", "25", "50", "100", "200"])
ax.minorticks_off()
ax.set_xlabel("Cycles per completed request, $c$ (load increases to the right)", color=ink)
ax.set_ylabel("Energy over a common horizon,\nrelative to the stride-200 run", color=ink)
ax.grid(True, axis="y", color=grid, lw=0.5); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
from matplotlib.lines import Line2D
h = [Line2D([], [], ls="", marker="o", ms=4, color="#777", mec="white", label="run energy plus idle tail"),
     Line2D([], [], ls="-", lw=1.0, color="#777", label="model"),
     Line2D([], [], ls=":", lw=0.9, color="#777", label="per-byte model (stride 50)")]
ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=6.0, handlelength=1.6,
          labelspacing=0.2, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
os.makedirs(os.path.join(RES, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(RES, "figures", f"fig_idle_criterion.{ext}"), dpi=300,
                metadata={"Creator": None, "Producer": None} if ext == "pdf" else None)
print("saved", os.path.join(RES, "figures"), "in", SERIF)
