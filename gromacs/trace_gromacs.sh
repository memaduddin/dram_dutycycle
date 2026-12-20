#!/bin/bash
# Regenerate the GROMACS sweep windows and bridge segment (Section VI-A).
# Takes about 4.5 hours under valgrind Lackey and about 20 GB of scratch disk
# for the binary step file. Run from the repository root:
#   bash gromacs/trace_gromacs.sh build/gromacs/build/bin/gmx build/gmx_trace
set -euo pipefail
GMX=$(readlink -f "$1"); OUT=${2:-build/gmx_trace}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT" && cd "$OUT"
export GMXLIB=${GMXLIB:-$(dirname "$GMX")/../../src/share/top}
# 1. System: SPC water box (31,720 molecules, 95,160 atoms), two MD steps
cp "$HERE/system/md.mdp" . ; cp "$HERE/system/topol.top" topol.top
"$GMX" -quiet solvate -cs spc216.gro -box 9.865 9.865 9.865 -o conf.gro > solvate.log 2>&1
grep -q "^SOL" topol.top || echo "SOL $(grep -c OW conf.gro)" >> topol.top
"$GMX" -quiet grompp -f md.mdp -c conf.gro -p topol.top -o md.tpr -maxwarn 2 > grompp.log 2>&1
# 2. Filter and symbol table; the step marker is the entry of gmx::do_force
gcc -O2 -o gmx_filter "$HERE/tracing/gmx_filter.c"; gcc -O2 -o dump_range "$HERE/tracing/dump_range.c"
nm -n -S --defined-only "$GMX" | python3 "$HERE/tracing/make_syms.py" > syms.txt
MARK=$(awk '$3 ~ /^_ZN3gmx8do_forceEP8_IO_FILE/ {print $1}' syms.txt)
# 3. Trace setup, step 0 and step 1; keep step 1 in binary (stops at the third do_force entry)
set +e
valgrind --tool=lackey --trace-mem=yes --log-fd=9 "$GMX" -quiet mdrun -s md.tpr -deffnm traced \
  9>&1 1>mdrun_stdout.txt 2>mdrun_stderr.txt | ./gmx_filter syms.txt "$MARK" 1 0 none step1.bin profile.json
echo "status ${PIPESTATUS[*]} (valgrind 141 = broken pipe when the filter stops, expected)"
set -e
# 4. Rank functions, then cut windows. The function indices (fid) below are those of
#    the 2026 build; confirm them against the --list output for a new build.
python3 -I "$HERE/tracing/cut_windows.py" profile.json step1.bin windows --list | c++filt | head -12
python3 -I "$HERE/tracing/cut_windows.py" profile.json step1.bin windows \
  g1_nb25=365:100000:0.25 g2_nb50=365:100000:0.5 g3_nb75=365:100000:0.75 \
  g4_spread=3892 g5_fft=3918 g6_gather=3857 g2_nb50_1M=365:1000000:0.5
# 5. Bridge segment: 40,000,050 contiguous records centred in step 1
N=$(python3 -c "import json;print(json.load(open('windows/windows_meta.json'))['step_records'])")
./dump_range step1.bin 108000 $(( N/2 - 20000025 )) 40000050 > bridge.pin
(cd windows && sha256sum *.pin) > windows/SHA256SUMS
echo "compare windows/SHA256SUMS with gromacs/data/SHA256SUMS"
