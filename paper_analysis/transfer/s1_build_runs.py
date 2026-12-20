
"""Step 1: one table of every run, with logical requests, physical commands, offered load,
actual bus occupancy, cycles, state residency and simulator energy kept distinct."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from tlib import *
df = load_all()
# multi-channel sets were run twice (first pass, rerun); keep every run but mark duplicates
key = ["config", "traffic", "window", "arrival", "stride"]
df["duplicate_of_other_pass"] = df.duplicated(key, keep="last")
df.to_csv(f"{OUT}/runs_all.csv", index=False)
print(len(df), "runs;", (~df.complete).sum(), "incomplete")
