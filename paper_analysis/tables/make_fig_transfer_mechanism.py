"""make_fig_transfer_mechanism.py -- draws fig_transfer_mechanism.pdf (Fig. 4 of the paper).

Usage: python3 make_fig_transfer_mechanism.py [mechanism_csv] [out_pdf]
Default input: paper_analysis/outputs/tables/r2_mechanism_by_window.csv (written by r_reproduce.py);
default output: paper_analysis/outputs/figures/fig_transfer_mechanism.pdf.
Points are simulated fits; dashed lines are derived from the DDR4_8Gb_x8_3200.ini increments, not fitted.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import paths  # noqa: E402
src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(paths.OUT_TABLES) / "r2_mechanism_by_window.csv"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(paths.FIGURES) / "fig_transfer_mechanism.pdf"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.titlelocation": "left", "savefig.bbox": "tight", "legend.frameon": False})
M = pd.read_csv(src)
M["group"] = np.where(M.config.str.contains("cache"), M.family + ", cache-filtered", M.family)
groups = [("GEMM-AI", "GEMM-AI", "#1f4e9a", "o", True), ("GROMACS", "GROMACS", "#c0392b", "s", True), ("SpMV", "SpMV", "#2e8b57", "^", True),
          ("GEMM-AI, cache-filtered", "GEMM-AI, filtered", "#1f4e9a", "o", False), ("SpMV, cache-filtered", "SpMV, filtered", "#2e8b57", "^", False)]
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.95))
for key, lab, col, mk, filled in groups:
    q = M[M.group == key]
    kw = dict(marker=mk, s=15, linewidths=0.8, edgecolors=col, facecolors=(col if filled else "white"), zorder=3, label=lab)
    axs[0].scatter(q.acts_per_cmd, q.a / 1000, **kw); axs[1].scatter(q.res_active, q.b, **kw)
x = np.linspace(0, 1.05, 50)
axs[0].plot(x, (4454.4 + 6720 * x) / 1000, ls="--", lw=0.8, color="#6B6B6B", zorder=2, label="Derived from currents")
f = np.linspace(0.83, 0.96, 50)
axs[1].plot(f, 710.4 + 288 * f + 170.3, ls="--", lw=0.8, color="#6B6B6B", zorder=2)
axs[0].set_xlabel("Activations per command"); axs[0].set_ylabel("Intercept $a$ (thousand units)")
axs[1].set_xlabel("Rank-active residency"); axs[1].set_ylabel("Slope $b$ (units/cycle)")
axs[0].set_title("$a$ follows activations"); axs[1].set_title("$b$ follows residency")
for ax, letter in zip(axs, "ab"):
    ax.margins(0.06)
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")
h, l = axs[0].get_legend_handles_labels()
order = [0, 3, 1, 4, 2, 5]   # rows: main-sweep groups, then cache-filtered groups and the derived line
h, l = [h[i] for i in order], [l[i] for i in order]
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), handletextpad=0.3, handlelength=1.5, columnspacing=0.6)
fig.subplots_adjust(wspace=0.55, bottom=0.44)
fig.savefig(out)
print("wrote", out)
