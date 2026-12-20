#!/usr/bin/env bash
# Recompute every analysis output of the paper from the raw simulator outputs in this repository.
# Usage (from the repository root): bash paper_analysis/reproduce.sh
# Needs Python 3 with numpy, pandas and matplotlib (requirements.txt). About five minutes on two cores.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
step() { echo "== $1"; shift; "$PY" "$@"; }

# 1. Transfer study: run table, coefficients, transfer and calibration levels, mechanisms (Section VI).
for s in s1_build_runs s2_audit s3_coefficients s4_transfer s5_calibration s6_decisions s7_mechanisms s7b_summaries s9_diagnostic; do
  step "transfer/$s" "paper_analysis/transfer/$s.py"
done
# 2. Fixed-work tables, other configurations and selection (Sections V to VII; Tables IV to VIII).
step "tables/r_reproduce" paper_analysis/tables/r_reproduce.py
# 3. Decision study (Section VII-B, Table IX).
step "decision/run_all" paper_analysis/decision/run_all.py
# 4. Figures 1 and 4 (Figures 2 and 3: make analysis figure criterion).
step "figure 1" paper_analysis/tables/make_fig_energy_decomp.py paper_analysis/outputs/figures/fig_energy_decomp.pdf
step "figure 4" paper_analysis/tables/make_fig_transfer_mechanism.py
echo "all outputs in paper_analysis/outputs/"
