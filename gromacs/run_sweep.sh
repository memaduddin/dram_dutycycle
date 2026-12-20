#!/bin/bash
# GROMACS fixed-work sweep: 6 windows, 11 strides, 2 arrival processes, plus the
# 1,000,000-record window with evenly spaced arrivals (143 runs, about 10 minutes
# on 2 cores). Run from the repository root after `make simulator`:
#   bash gromacs/run_sweep.sh [out_dir]      (default build/gromacs_runs)
set -euo pipefail
OUT=${1:-build/gromacs_runs}; JOBS=${JOBS:-$(nproc)}
python3 sweep/run_sweep.py --windows-dir gromacs/data/windows --out "$OUT" --jobs "$JOBS" \
  --windows g1_nb25,g2_nb50,g3_nb75,g4_spread,g5_fft,g6_gather
python3 sweep/run_sweep.py --windows-dir gromacs/data/windows --out "$OUT" --jobs "$JOBS" \
  --windows g2_nb50_1M --arrivals uniform
python3 analysis/compare_runs.py "$OUT" gromacs/results/runs
