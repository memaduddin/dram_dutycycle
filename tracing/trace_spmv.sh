#!/usr/bin/env bash
# Trace one call of the CSR SpMV kernel (workload/spmv.c) with valgrind lackey,
# keep every record issued by spmv(), and cut three 100,000-record windows at
# 1/4, 1/2 and 3/4 of the call.
# Usage: tracing/trace_spmv.sh <stencil|random> <prefix> [edge=64]
# Writes $TRACE_OUT/<prefix>25.pin.gz, <prefix>50.pin.gz, <prefix>75.pin.gz and
# <mode>_summary.json.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="$1"; PREFIX="$2"; EDGE="${3:-64}"
OUT="${TRACE_OUT:-$ROOT/build/traces_spmv}"; mkdir -p "$OUT" "$ROOT/build/bin"
BIN="$ROOT/build/bin/spmv"; FILTER="$ROOT/build/bin/lackey_filter"; WIN=100000
gcc -O1 -fno-tree-vectorize -o "$BIN" "$ROOT/workload/spmv.c"
gcc -O2 -Wall -o "$FILTER" "$ROOT/tracing/lackey_filter.c"
BASE=$((0x108000))
read -r OFF_LO OFF_HI < <(nm -n "$BIN" | awk '$2 ~ /^[tT]$/ {a[n]=$1; s[n]=$3; n++}
    END {for (i = 0; i < n; i++) if (s[i] == "spmv") {print a[i], a[i+1]; exit}}')
LO=$(printf '%x' $((BASE + 0x$OFF_LO))); HI=$(printf '%x' $((BASE + 0x$OFF_HI)))
echo "spmv kernel at 0x$LO to 0x$HI"
FULL="$OUT/${MODE}_call1.pin"
valgrind --tool=lackey --trace-mem=yes --log-fd=9 "$BIN" "$MODE" "$EDGE" 1 9>&1 1>"$OUT/${MODE}_stdout.txt" 2>/dev/null | \
  "$FILTER" "$LO" "$HI" "$LO" 0 /dev/null "$OUT/${MODE}_summary.json" 1 0 1000000000 "$FULL"
N=$(wc -l < "$FULL")
for q in 25 50 75; do
    start=$(( N * q / 100 - WIN / 2 + 1 ))
    sed -n "${start},$((start + WIN - 1))p;$((start + WIN))q" "$FULL" | gzip -n > "$OUT/${PREFIX}${q}.pin.gz"
done
rm -f "$FULL"
echo "$MODE: $N records in call 1; windows written to $OUT"
