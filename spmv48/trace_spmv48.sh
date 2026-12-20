#!/usr/bin/env bash
# Regenerate the SpMV 48^3 trace windows: build the matrix generator, the loader and the trace filter, write
# both matrices, trace one spmv() call with valgrind lackey, and cut three 100,000-record windows centered at
# one quarter, one half and three quarters of the call.
# Usage: spmv48/trace_spmv48.sh [out_dir]   (default build/traces_spmv48)
# Writes sp48_{sten,rand}{25,50,75}.pin.gz, <mode>_summary.json and <mode>_stdout.txt.
# Compare with the stored windows: python3 tracing/compare_traces.py <new.pin.gz> spmv48/windows/<same>.pin.gz
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/build/traces_spmv48}"; mkdir -p "$OUT" "$ROOT/build/bin"
B="$ROOT/build/bin"; WIN=100000
gcc -O2 -o "$B/gen_csr" "$ROOT/spmv48/gen_csr.c"
gcc -O1 -fno-tree-vectorize -o "$B/spmv_load" "$ROOT/spmv48/spmv_load.c"
gcc -O2 -Wall -o "$B/lackey_filter" "$ROOT/tracing/lackey_filter.c"
BASE=$((0x108000))   # load address of a position-independent executable under valgrind on amd64
read -r OFF_LO OFF_HI < <(nm -n "$B/spmv_load" | awk '$2 ~ /^[tT]$/ {a[n]=$1; s[n]=$3; n++}
    END {for (i = 0; i < n; i++) if (s[i] == "spmv") {print a[i], a[i+1]; exit}}')
LO=$(printf '%x' $((BASE + 0x$OFF_LO))); HI=$(printf '%x' $((BASE + 0x$OFF_HI)))
echo "spmv kernel at 0x$LO to 0x$HI"
for MODE in stencil random; do
  P=$([ "$MODE" = stencil ] && echo sten || echo rand)
  "$B/gen_csr" "$MODE" 48 "$OUT/$MODE.bin" > /dev/null
  FULL="$OUT/${MODE}_call1.pin"
  valgrind --tool=lackey --trace-mem=yes --log-fd=9 "$B/spmv_load" "$OUT/$MODE.bin" 9>&1 1>"$OUT/${MODE}_stdout.txt" 2>/dev/null | \
    "$B/lackey_filter" "$LO" "$HI" "$LO" 0 /dev/null "$OUT/${MODE}_summary.json" 1 0 1000000000 "$FULL"
  N=$(wc -l < "$FULL")
  for q in 25 50 75; do
    start=$(( N * q / 100 - WIN / 2 + 1 ))
    sed -n "${start},$((start + WIN - 1))p;$((start + WIN))q" "$FULL" | gzip -n > "$OUT/sp48_${P}${q}.pin.gz"
  done
  rm -f "$FULL" "$OUT/$MODE.bin"
  echo "$MODE: $N records in the traced call"
done
