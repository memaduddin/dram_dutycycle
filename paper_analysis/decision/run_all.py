"""run_all.py -- reproduces every number of the decision study (Section VII-B, Table IX) in order.

Usage: python3 paper_analysis/decision/run_all.py   (after the transfer and tables stages)
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["d3_selection.py", "d4_maps.py", "d5_bound.py", "d6_perturb.py", "d7_configs.py", "d8_audit.py",
         "d9_check.py", "table_ix.py"]

if __name__ == "__main__":
    for s in STEPS:
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(HERE, s)], capture_output=True, text=True)
        print(f"{s}: exit {r.returncode}, {time.time() - t0:.1f} s")
        if r.returncode != 0:
            print(r.stderr[-2000:]); sys.exit(r.returncode)
    print(open(os.path.join(HERE, "..", "outputs", "decision", "d9_check_summary.csv")).read())
