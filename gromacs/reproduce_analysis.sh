#!/bin/bash
# Recompute every GROMACS number in the paper from the stored runs (seconds).
# Run from the repository root. Writes into gromacs/results/.
set -euo pipefail
export DUTYCYCLE_UNIT=command DUTYCYCLE_WINDOWS=g1_nb25,g2_nb50,g3_nb75,g4_spread,g5_fft,g6_gather
python3 analysis/analyze_sweep.py gromacs/results > /dev/null
python3 analysis/idle_criterion.py gromacs/results data/DDR4_8Gb_x8_3200.ini > /dev/null
python3 gromacs/analysis/gmx_report.py gromacs/results results analysis > gromacs/results/gmx_report.txt
python3 gromacs/analysis/mechanism.py gromacs/results results analysis > gromacs/results/mechanism.txt
python3 gromacs/analysis/percmd.py gromacs/results results analysis > gromacs/results/percmd.txt
python3 gromacs/analysis/verify.py gromacs/results data/DDR4_8Gb_x8_3200.ini > gromacs/results/verify.txt
echo "done: gromacs/results/{summary,idle_criterion,gmx_report,mechanism}.json and *.txt"
