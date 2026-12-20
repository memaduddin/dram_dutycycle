"""Figure 1 (energy decomposition across the four workloads at a matched load), in a Times typeface.
The bars are drawn from the two-decimal shares printed in Table III; paper_analysis/decision/d8_audit.py
recomputes the STREAM, BLAST and GROMACS shares from the matched-load simulator outputs (d8_a6_fig1_raw.csv).
The right-hand bracket spans the read, write and activate bars ("Commands").
Usage: python3 make_fig_energy_decomp.py <output.pdf>"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Times New Roman when it is installed; otherwise STIX General, a Times-style
# typeface that ships with matplotlib. TrueType either way (pdf.fonttype 42).
SERIF = next(n for n in ("Times New Roman", "STIXGeneral") if n in {f.name for f in font_manager.fontManager.ttflist})
plt.rcParams.update({"font.family": "serif", "font.serif": [SERIF], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42})

# Table III, percent of total device energy
COMPONENTS = ["Active\nstandby", "Precharge\nstandby", "Refresh",
              "Read data\ntransfer", "Write data\ntransfer", "Activate"]
SHARES = {
    "STREAM":  [64.45, 13.98, 14.37, 4.60, 2.46, 0.15],
    "BLAST":   [63.18, 10.72, 13.37, 10.80, 1.22, 0.71],
    "GROMACS": [74.79, 4.53, 13.87, 4.03, 1.87, 0.92],
    "GEMM-AI": [70.99, 6.59, 13.71, 6.91, 0.22, 1.58],
}
COLORS = {"STREAM": "#2c5f73", "BLAST": "#b0561f", "GROMACS": "#5b6e2f", "GEMM-AI": "#6a3d9a"}
POS = [0, 1, 2, 4, 5, 6]          # one empty slot between the two blocks
WIDTH = 0.2

# Drawn at its printed size (one column). The original's sans-serif text was
# about 4.1 to 4.9 points; Times-style text is set 25% larger so that it fills
# the same space (it has a smaller x-height and narrower letters).
TICK, LEGEND, YLABEL, BRACKET = 5.4, 5.2, 6.1, 5.6
fig = plt.figure(figsize=(3.53, 1.74))
ax = fig.add_axes([0.091, 0.290, 0.893, 0.680])
names = list(SHARES)
for i, w in enumerate(names):
    ax.bar([p + (i - 1.5) * WIDTH for p in POS], SHARES[w], width=WIDTH, color=COLORS[w],
           edgecolor="white", linewidth=0.2, label=w, zorder=3)
ax.set_xticks(POS)
ax.set_xticklabels(COMPONENTS, fontsize=TICK, linespacing=0.95)
ax.tick_params(axis="both", labelsize=TICK, width=0.35, length=1.6, pad=1.5)
ax.set_xlim(-0.8, 6.8)
ax.set_ylim(0, 86)
ax.set_yticks(range(0, 81, 10))
ax.set_ylabel("Share of total device energy (%)", fontsize=YLABEL, labelpad=2)
ax.yaxis.grid(True, color="#e0e0e0", linewidth=0.25, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_linewidth(0.35)
    ax.spines[sp].set_zorder(4)          # axis line drawn over the bars, as in the original
ax.legend(ncol=2, frameon=False, loc="upper right", fontsize=LEGEND, handlelength=1.8, handleheight=0.7,
          columnspacing=1.2, labelspacing=0.25, borderaxespad=0.3)

residency = [sum(v[:3]) for v in SHARES.values()]
commands = [sum(v[3:]) for v in SHARES.values()]     # read + write + activate
groups = [((-0.56, 2.56), "Standby + refresh  \u2014  %.0f\u2013%.0f%%" % (min(residency), max(residency))),
          ((3.44, 6.56), "Commands  \u2014  %.0f\u2013%.0f%%" % (min(commands), max(commands)))]
ink = "#333333"
for (x0, x1), text in groups:
    ax.plot([x0, x0, x1, x1], [-0.163, -0.183, -0.183, -0.163], color=ink, lw=0.48,
            transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text((x0 + x1) / 2, -0.215, text, transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=BRACKET, color=ink)
fig.savefig(sys.argv[1], metadata={"Creator": None, "Producer": None})
print("font:", SERIF, "residency %.2f to %.2f, commands %.2f to %.2f"
      % (min(residency), max(residency), min(commands), max(commands)))
