# SpMV on 48^3 matrices (main configuration)

Two compressed-sparse-row matrices, each with 110,592 rows and 2,863,288 nonzeros:
- the 27-point stencil of a 48 x 48 x 48 grid;
- a random matrix with the same row lengths and uniformly random column indices.

`*_stdout.txt` holds the kernel's printed row count, nonzero count and checksum. `*_summary.json` holds the trace
filter's counts: 9,364,014 records in the traced call for the stencil.

**Files**
- `gen_csr.c`: matrix generator. Build with `gcc -O2`; run `gen_csr <stencil|random> 48 <out.bin>`.
- `spmv_load.c`: loads a matrix and runs one SpMV call. Build with `gcc -O1 -fno-tree-vectorize`; run
  `spmv_load <matrix.bin>`.
- `windows/sp48_{sten,rand}{25,50,75}.pin.gz`: 100,000-record windows centered at one quarter, one half and three
  quarters of the traced call.
- `runs/<window>/{uniform,poisson}/s<stride>/`: raw DRAMsim3 output at the eleven strides. Seeds for exponential
  arrivals are in each `meta.json`.

**How the windows and runs were made** (asserted methodology)
1. `spmv48/trace_spmv48.sh` builds both programs, writes both matrices, traces one `spmv` call of `spmv_load` with
   Valgrind Lackey and `tracing/lackey_filter.c` restricted to the `spmv` function, and cuts the windows: start =
   N q / 100 - 50,000 + 1 for q = 25, 50, 75, where N is the number of records in the call. The matrices (about
   34 MB each) and full traces (about 216 MB each) are not stored.
2. Check regenerated windows with `python3 tracing/compare_traces.py <new.pin.gz> spmv48/windows/<same>.pin.gz`.
   Records agree except stack addresses, which depend on the environment.
3. Run the sweeps with the patched simulator on `data/DDR4_8Gb_x8_3200.ini`:
   - evenly spaced: `python3 sweep/run_sweep2.py --windows-dir spmv48/windows --windows sp48_sten25,... --config data/DDR4_8Gb_x8_3200.ini --strides 200,100,50,25,12,10,9,8,7,6,5 --out spmv48/runs`;
   - exponential gaps: `python3 sweep/run_sweep_poisson.py --windows-dir spmv48/windows --config data/DDR4_8Gb_x8_3200.ini --repo . --out spmv48/runs`.
