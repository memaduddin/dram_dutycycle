"""Symbol table for gmx_filter: 'start_hex size name' per function, with
runtime addresses (valgrind maps this position-independent executable at
0x108000) and overlapping ranges trimmed so they are disjoint.
Usage: nm -n -S --defined-only gmx | python3 make_syms.py > syms.txt"""
import sys
BASE = 0x108000
best = {}
for line in sys.stdin:
    p = line.split()
    if len(p) != 4 or p[2] not in "tTwWi":
        continue
    a = int(p[0], 16) + BASE; s = int(p[1], 16)
    if s > best.get(a, (-1, ""))[0]:
        best[a] = (s, p[3])
out = [(a, *best[a]) for a in sorted(best)]
for i in range(len(out) - 1):
    a, s, n = out[i]
    if a + s > out[i + 1][0]:
        out[i] = (a, out[i + 1][0] - a, n)
for a, s, n in out:
    print(f"{a:x} {s} {n}")
