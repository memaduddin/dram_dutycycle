# Matched-load characterization (Tables II and III, Fig. 1)

`simulator-output/results_{stream,blast,gromacs}/baseline_*.{json,txt}` are DRAMsim3 statistics on
`data/DDR4_8Gb_x8_3200.ini`:
- STREAM and GROMACS traces converted at one request every 50 memory cycles;
- BLAST converted at a higher load, 79% of peak, as the paper states.

The GEMM-AI column of Tables II and III is the original matched-load run's statistics. They are listed in
`results/bridge/comparison.txt` beside the bridge run, which regenerates that trace from the workload source and
re-simulates it. The two agree to within 0.1 percentage point in the hit rate and every energy share
(`docs/fixedwork_sweep.md`, Section 5).

The STREAM, BLAST and GROMACS statistics are simulator output, but their input traces are not part of this
repository. The shares in Table III and Fig. 1 can be recomputed from them (`paper_analysis/decision/d8_audit.py`,
output `d8_a6_fig1_raw.csv`). The runs themselves cannot be repeated from here.
