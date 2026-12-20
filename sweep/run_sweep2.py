"""Fixed-work sweep driver for the SpMV, cache-filtered, four-channel and HBM2 runs (evenly spaced arrivals).

Same protocol as sweep/run_sweep.py (patched simulator, -f, one run per
window and stride, evenly spaced arrivals), with fractional strides allowed
through conversion/convert_fractional.awk.

Usage: python3 run_sweep2.py --windows-dir D --windows a,b --config INI
                             --strides s1,s2,... --out OUT [--jobs 2]
"""
import argparse, gzip, json, os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)   # repository root

ap = argparse.ArgumentParser()
ap.add_argument("--windows-dir", required=True)
ap.add_argument("--windows", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--strides", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sim", default=os.path.join(REPO, "build", "bin", "dramsim3main"))
ap.add_argument("--jobs", type=int, default=2)
a = ap.parse_args()
awk = os.path.join(REPO, "conversion", "convert_fractional.awk")

def tag(s):
    return f"s{s:08.4f}".replace(".", "p")

def one(job):
    w, s = job
    d = os.path.join(a.out, w, "uniform", tag(s))
    if os.path.exists(os.path.join(d, "meta.json")):
        return d + " (exists)"
    os.makedirs(d, exist_ok=True)
    src = None
    for name in (f"{w}.pin", f"{w}.pin.gz"):
        p = os.path.join(a.windows_dir, name)
        if os.path.exists(p):
            src = p
    plain = os.path.join(d, "window.pin")
    if src.endswith(".gz"):
        with gzip.open(src, "rb") as fi, open(plain, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    else:
        shutil.copy(src, plain)
    trace = os.path.join(d, "trace.txt")
    with open(trace, "w") as f:
        subprocess.run(["awk", "-f", awk, "-v", f"stride={s}", plain], stdout=f, check=True)
    n = sum(1 for _ in open(trace))
    cap = int(40 * n * max(s, 1) + 10_000_000)
    r = subprocess.run([a.sim, a.config, "-c", str(cap), "-f", "-t", trace, "-o", d], capture_output=True, text=True)
    for tmp in (trace, plain):
        os.remove(tmp)
    json.dump({"window": w, "arrival": "uniform", "stride": s, "records": n, "config": os.path.basename(a.config),
               "returncode": r.returncode, "stderr_tail": r.stderr[-500:]}, open(os.path.join(d, "meta.json"), "w"), indent=1)
    return d

jobs = [(w, float(s)) for w in a.windows.split(",") for s in a.strides.split(",")]
with ThreadPoolExecutor(max_workers=a.jobs) as ex:
    for d in ex.map(one, jobs):
        print("done", d, flush=True)
