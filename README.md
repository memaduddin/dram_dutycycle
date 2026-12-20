# Device-level DRAM energy under a fixed-work protocol: code, traces and simulator outputs

This repository holds everything behind the paper's results: the workloads and tracing tools, the changes to the
DRAMsim3 simulator, the trace windows, the raw simulator output of every run, and the analysis code that turns those
outputs into every table, figure and in-text number.

All energies are DRAMsim3 output, in milliwatt-cycles of the configuration's own clock, or arithmetic on it. None is a
hardware measurement. Energy proportions are robust to the device model; absolute values depend on it.

## Quick start

| Starting point | Command | Time on two cores |
|---|---|---|
| Stored simulator outputs | `make paper` (runs `paper_analysis/reproduce.sh`) | about five minutes |
| Stored trace windows, GEMM-AI sweep | `make simulator test sweep compare` (see `docs/fixedwork_sweep.md`) | about four minutes |
| Stored trace windows, other sweeps | the commands in "How the runs were made" below | minutes per window |
| Workload sources only | `docs/fixedwork_sweep.md`, Section 9, and the tracing scripts below | about one hour per workload |

`make paper` needs Python 3 with numpy, pandas and matplotlib (`requirements.txt`). It writes every result table to
`paper_analysis/outputs/` (overwriting the stored copies, which it reproduces) and Figures 1 and 4 to
`paper_analysis/outputs/figures/`. Figures 2 and 3 come from `make analysis figure criterion`.

## Where each result comes from

| Paper element | Script | Output | Raw data |
|---|---|---|---|
| Table II, memory access characteristics | read from the simulator statistics | `matched_load/simulator-output/*/baseline_*.txt`, `results/bridge/comparison.txt` | STREAM, BLAST, GROMACS: `matched_load/`; GEMM-AI: `results/bridge/` (`matched_load/README.md`) |
| Table III and Fig. 1, energy decomposition at a matched load | `paper_analysis/decision/d8_audit.py`, `paper_analysis/tables/make_fig_energy_decomp.py` | `outputs/decision/d8_a6_fig1_raw.csv`, `outputs/figures/fig_energy_decomp.pdf` | as for Table II |
| Table IV, fixed-work sweep and model, 18 windows | `paper_analysis/tables/r6_tables.py` (called by `r_reproduce.py`) | `outputs/tables/r6_fixedwork_by_window.csv` | `results/runs/` (GEMM-AI), `gromacs/results/runs/` (GROMACS), `spmv48/runs/` (SpMV) |
| Fig. 2, energy per request against offered load | `analysis/plot_sweep.py` (`make figure`) | `results/figures/` | `results/runs/` |
| Table V, model forms | `paper_analysis/tables/r6_tables.py` | `outputs/tables/r6_model_forms.csv`, `r6_selection_cases.csv` | as for Table IV |
| Table VI and Section V-F, race-to-idle criterion and break-even power | `paper_analysis/tables/r_reproduce.py` | `outputs/tables/r3_main_race_to_idle.csv`, `r4_race_to_idle_audit.csv.gz`, `r6_break_even_pairs.csv` | as for Table IV |
| Fig. 3, common-horizon energy | `analysis/plot_idle.py` (`make criterion figure`) | `results/figures/` | `results/runs/` |
| Table VII, transfer by calibration level, four configurations | `paper_analysis/tables/r_reproduce.py` (with `r1_transfer.py`, `r3_configs.py`) | `outputs/tables/r1_transfer_headline.csv`, `r1_*.csv`, `r3_config_transfer.csv` | as for Table IV, plus `extended/` |
| Fig. 4, coefficients against simulator counters | `paper_analysis/tables/make_fig_transfer_mechanism.py` | `outputs/figures/fig_transfer_mechanism.pdf` from `outputs/tables/r2_mechanism_by_window.csv` | as for Table IV |
| Algorithm 1 and Table VIII, static and model-guided selection | `paper_analysis/tables/r6_tables.py`, `r_reproduce.py` | `outputs/tables/r6_strategies.csv`, `r5_selection_cases.csv`, `r5_selection_gaps.csv` | as for Table IV |
| Section VII-B and Table IX, decision margins | `paper_analysis/decision/run_all.py` (ends with `table_ix.py`) | `outputs/decision/table_ix.csv`, `d3_*`, `d4_*`, `d6_*`, `d7_*` | as for Table VII |
| Section VI, coefficient spread and mechanisms | `paper_analysis/transfer/s1_build_runs.py` to `s9_diagnostic.py` | `outputs/transfer/` | every run set |

`paper_analysis/tables/r_numbers.py path/to/paper.tex` formats the computed values as the paper prints them and checks
that the LaTeX source contains them.

## Repository layout

```
workload/          gemm_transformer.c (GEMM-AI), spmv.c (SpMV, 64^3 instance)
tracing/           Valgrind Lackey filter, trace scripts, cache_filter.c (2 MB, 16-way, write-back, LRU)
conversion/        trace-to-simulator converters: fixed stride, fractional stride, exponential gaps
simulator/         fixedwork.patch, the DRAMsim3 commit, build script
sweep/             run_sweep.py (GEMM-AI), run_sweep2.py (other sweeps, evenly spaced), run_sweep_poisson.py
tests/             checks of the simulator patch
data/              DDR4_8Gb_x8_3200.ini, GEMM-AI trace windows and seeds
results/           GEMM-AI sweep: raw outputs of every run, bridge run, summaries
gromacs/           GROMACS build, tracing, windows and raw sweep outputs
spmv48/            SpMV 48^3 (main configuration): matrix generator, traced kernel, windows, raw outputs
extended/          cache-filtered, four-channel DDR4 and HBM2 sets: device files, windows, raw outputs
matched_load/      matched-load simulator statistics for STREAM, BLAST and GROMACS (Tables II and III)
analysis/          analysis and figures of the GEMM-AI sweep (Figures 2 and 3)
paper_analysis/    analyses behind every table: transfer/, tables/, decision/, stored outputs/
docs/              fixedwork_sweep.md: simulator changes, trace windows, sweep design, energy accounting
```

Every run folder holds `dramsim3.json`, `dramsim3.txt` and `cpu_stats.json` from the simulator and `meta.json` with
the window, arrival process, stride, seed where random, and configuration.

## How the runs were made

**Designed artifacts.**
- `simulator/fixedwork.patch` makes a run end when every request in the trace is served and every buffered write has
  reached the device, so that every operating point completes the same work (`docs/fixedwork_sweep.md`, Section 4;
  `tests/test_patch.sh`).
- The converters impose the offered load: one request every `stride` memory cycles, evenly spaced or with exponential
  gaps of the same mean.
- `extended/configs/DDR4_8Gb_x8_3200_4ch.ini` changes two lines of DRAMsim3's single-channel file (see `NOTICE`).

**Asserted methodology.**
- Trace windows have 100,000 records.
  - GEMM-AI: six windows (`data/windows/`; tracing in `tracing/trace_gemm.sh`).
  - GROMACS: six windows (`gromacs/`).
  - SpMV 48^3: three windows per matrix, at one quarter, one half and three quarters of one kernel call
    (`spmv48/README.md`).
  - SpMV 64^3 and cache-filtered traffic: `extended/README.md`.
- Strides: 200, 100, 50, 25, 12, 10, 9, 8, 7, 6 and 5 memory cycles per request on single-channel DDR4. The
  multi-channel sets use per-channel equivalents and drop saturated points (`extended/README.md`).
- Idle powers are derived from each device file's currents, not measured
  (`paper_analysis/tables/r3_configs.py`).
- Run-set labels in `outputs/transfer/runs_all.csv` (column `pass`):
  - `A`: GEMM-AI and GROMACS sweeps;
  - `B`: the `extended/` sets (`B first pass` kept saturated points; the analyses use `B rerun`);
  - `C`: SpMV 48^3.

**Measured results.** Everything in `results/`, `gromacs/results/`, `spmv48/runs/`, `extended/runs_*/` and
`matched_load/` is simulator output. Everything in `paper_analysis/outputs/` is computed from it by the scripts above.

## Verification

Measured on a fresh copy of this repository:
- **Analysis outputs.** `make paper` recomputed every stored table in `paper_analysis/outputs/` identically, and
  `table_ix.csv` reproduces every value of Table IX. `r_numbers.py` found all 86 formatted numbers in
  the paper's LaTeX source. The internal cross-checks in `d9_check_summary.csv` report no mismatch.
- **Simulator.** `make simulator test` built DRAMsim3 at the pinned commit, with and without the patch, and all
  patch checks passed.
- **Trace windows.** `spmv48/trace_spmv48.sh` regenerated all six SpMV 48^3 windows. Each agrees with the stored
  window record for record except stack addresses (4,724 of 100,000 records), and the call's record count and the
  kernel's checksum are identical.
- **Re-simulation.** 26 runs sampled from `spmv48/` and from every `extended/` set gave `dramsim3.json` output
  identical to the stored output in every field, under both arrival processes.
- **GEMM-AI and GROMACS sweeps:** see `docs/fixedwork_sweep.md`, Section 9.

## Limitations

- All results are simulated. Nothing here is calibrated against hardware.
- The matched-load STREAM, BLAST and GROMACS statistics in `matched_load/` are simulator outputs whose input traces
  are not part of this repository. Table II and Table III can be recomputed from these statistics, but not
  re-simulated from the traces.
- Trace regeneration is not bit-exact across environments, because stack addresses depend on the environment.
  `tracing/compare_traces.py` checks record-level agreement except stack addresses.

## License

`NOTICE` gives the DRAMsim3 license that covers `simulator/fixedwork.patch` and the copied device files.
