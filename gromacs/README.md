# GROMACS fixed-work sweep

The second workload of the paper's fixed-work sweep (Section VI). Everything
the paper states about GROMACS is computed from `results/runs` by
`reproduce_analysis.sh`.

## Contents

| Path | What it is |
|---|---|
| `system/` | `topol.top` (31,720 SPC water molecules, OPLS-AA water parameters), `md.mdp` (two MD steps, particle-mesh Ewald, 1.0 nm cutoffs, Fourier spacing 0.125 nm), `conf.gro` (95,160 atoms, 9.865 nm cube), `grompp.log` |
| `build_gromacs.sh` | Builds GROMACS 2025.3 scalar (`GMX_SIMD=None`), single-threaded, static, with gcc `-O1 -fno-tree-vectorize`, fftpack |
| `trace_gromacs.sh` | Builds the system, traces setup and steps 0 and 1 under valgrind 3.22 Lackey, cuts the windows and the bridge segment (about 4.5 hours, about 20 GB scratch) |
| `tracing/gmx_filter.c` | Lackey output to per-function, per-step record counts plus every record of the target step in binary; step marker is the entry of `gmx::do_force` |
| `tracing/make_syms.py` | Symbol table for the filter (runtime addresses, base 0x108000) |
| `tracing/cut_windows.py`, `tracing/dump_range.c` | Window cutting (centred in a function's records) and bridge extraction |
| `tracing/profile.json` | Per-function record counts for setup, step 0 and step 1 of the reported trace |
| `tracing/syms.txt`, `tracing/marker.txt` | Symbol table and marker address of the reported build |
| `data/windows/` | The seven windows (gzip) and `windows_meta.json` (function, share, offset of each) |
| `data/SHA256SUMS` | Checksums of the uncompressed windows |
| `run_sweep.sh` | The 143-run sweep on the patched simulator, then a counter-for-counter comparison with `results/runs` |
| `reproduce_analysis.sh` | Every GROMACS number of the paper from `results/runs` (seconds) |
| `results/runs/` | Raw simulator output of all 143 runs |
| `results/summary.json`, `idle_criterion.json`, `all_runs.csv` | Fits, errors, EDP minima; criterion; per-run table (per command) |
| `results/gmx_report.json`, `mechanism.json` and `*.txt` | Cross-workload composition, criterion by window; slope decomposition, merge mechanism, stock-equivalent refit, arrival sensitivity |
| `results/stock_check/stock_check.json` | Stock simulator on every evenly spaced run, capped at the patched duration |
| `results/bridge/` | 40,000,050-record step-1 segment under the matched-load protocol |
| `analysis/` | `stock_check.py`, `mechanism.py`, `gmx_report.py`, `percmd.py`, `verify.py` (independent recomputation from raw JSON) |

## Windows

One 100,000-record window centred in the records of each function issuing at
least 1% of step 1's 1,211,292,238 records, plus two more in the dominant
kernel and one 1,000,000-record window:

| Window | Function | Share of step 1 | Position |
|---|---|---|---|
| `g1_nb25`, `g2_nb50`, `g3_nb75` | `nbnxn_kernel_4x4_ElecQSTab_VdwLJ_F_ref` (nonbonded, plain C) | 88.28% | 1/4, 1/2, 3/4 |
| `g4_spread` | `spread_on_grid` | 2.64% | 1/2 |
| `g5_fft` | `fftpack_cfftf1` | 2.49% | 1/2 |
| `g6_gather` | `gather_f_bsplines` | 1.85% | 1/2 |
| `g2_nb50_1M` | nonbonded kernel, 1,000,000 records | | 1/2 |

## Reproduce

```sh
# from the repository root
bash gromacs/reproduce_analysis.sh               # numbers, from stored runs
make simulator test && bash gromacs/run_sweep.sh # rerun all 143 runs and compare
bash gromacs/build_gromacs.sh                    # retrace from source (hours)
bash gromacs/trace_gromacs.sh build/gromacs/build/bin/gmx build/gmx_trace
```

## Integrity note

The patch's fourth change (a read scheduled where the stock scheduler stalls on
a write blocked by an older read to the same address) fires in 114 of 143 runs.
Up to 50% of channel peak (stride 8 and above) the stock simulator completes the
same work with total energy within 0.013% (`results/stock_check`); above 50% it
deadlocks in eight runs. GROMACS claims rest on loads up to 50% of peak.
