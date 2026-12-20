"""run_sweep_poisson.py -- exponential-arrival fixed-work sweep for the 48^3 SpMV windows.

Same protocol as run_sweep2.py (patched simulator, -f, one run per window and stride), but each trace is
converted with conversion/convert_poisson.py: exponentially distributed gaps whose mean equals the stride.
Seed for window w and stride s: BASE[w] + s (the convention of data/poisson_seeds.json; SpMV bases are new).

Usage: python3 run_sweep_poisson.py --windows-dir D --config INI --repo REPO --out OUT [--jobs 2]
"""
import argparse, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor

BASE = {"sp48_sten25": 21000, "sp48_sten50": 22000, "sp48_sten75": 23000,
        "sp48_rand25": 24000, "sp48_rand50": 25000, "sp48_rand75": 26000}
STRIDES = [200, 100, 50, 25, 12, 10, 9, 8, 7, 6, 5]

ap = argparse.ArgumentParser()
ap.add_argument("--windows-dir", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--jobs", type=int, default=2)
a = ap.parse_args()
sim = os.path.join(a.repo, "build", "bin", "dramsim3main")
conv = os.path.join(a.repo, "conversion", "convert_poisson.py")


def one(job):
    w, s = job
    d = os.path.join(a.out, w, "poisson", f"s{s:08.4f}".replace(".", "p"))
    if os.path.exists(os.path.join(d, "meta.json")):
        return d + " (exists)"
    os.makedirs(d, exist_ok=True)
    seed = BASE[w] + s
    trace = os.path.join(d, "trace.txt")
    with open(trace, "w") as f:
        subprocess.run(["python3", "-I", conv, os.path.join(a.windows_dir, f"{w}.pin.gz"), str(s), str(seed)], stdout=f, check=True)
    n = sum(1 for _ in open(trace))
    cap = int(40 * n * max(s, 1) + 10_000_000)
    r = subprocess.run([sim, a.config, "-c", str(cap), "-f", "-t", trace, "-o", d], capture_output=True, text=True)
    os.remove(trace)
    json.dump({"window": w, "arrival": "poisson", "stride": float(s), "seed": seed, "records": n,
               "converter": f"convert_poisson.py {w}.pin.gz {s} {seed}", "config": os.path.basename(a.config),
               "returncode": r.returncode, "stderr_tail": r.stderr[-500:]}, open(os.path.join(d, "meta.json"), "w"), indent=1)
    return d


jobs = [(w, s) for w in BASE for s in STRIDES]
with ThreadPoolExecutor(max_workers=a.jobs) as ex:
    for d in ex.map(one, jobs):
        print("done", d, flush=True)
