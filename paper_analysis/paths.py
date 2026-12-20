"""Repository locations used by the paper analyses. Everything is relative to the repository root."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXTENDED = os.path.join(ROOT, "extended")                           # cache-filtered, four-channel, HBM2 and SpMV 64^3 runs
SPMV48_RUNS = os.path.join(ROOT, "spmv48", "runs")                  # SpMV 48^3 runs, main configuration
MATCHED_LOAD = os.path.join(ROOT, "matched_load", "simulator-output")
OUT = os.path.join(ROOT, "paper_analysis", "outputs")
OUT_TRANSFER = os.path.join(OUT, "transfer")
OUT_TABLES = os.path.join(OUT, "tables")
OUT_DECISION = os.path.join(OUT, "decision")
FIGURES = os.path.join(OUT, "figures")
for _d in (OUT_TRANSFER, OUT_TABLES, OUT_DECISION, FIGURES):
    os.makedirs(_d, exist_ok=True)
