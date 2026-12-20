#!/bin/bash
# Build the scalar, single-threaded, static GROMACS 2025.3 used for the trace
# (Section VI-A). gcc 13.3.0 was used; the flags match the GEMM-AI workload.
# Usage: bash gromacs/build_gromacs.sh [workdir]   (default build/gromacs)
set -euo pipefail
W=${1:-build/gromacs}
mkdir -p "$W" && cd "$W"
[ -d src ] || git clone -q --depth 1 --branch v2025.3 https://github.com/gromacs/gromacs.git src
mkdir -p build && cd build
F="-O1 -fno-tree-vectorize -g0 -DNDEBUG"
cmake ../src -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS_RELEASE="$F" -DCMAKE_CXX_FLAGS_RELEASE="$F" \
  -DGMX_SIMD=None -DGMX_GPU=OFF -DGMX_MPI=OFF -DGMX_THREAD_MPI=OFF -DGMX_OPENMP=OFF \
  -DGMX_FFT_LIBRARY=fftpack -DGMX_HWLOC=OFF -DGMX_INSTALL_LEGACY_API=OFF -DBUILD_TESTING=OFF \
  -DGMX_BUILD_HELP=OFF -DGMXAPI=OFF -DGMX_USE_RDTSCP=OFF -DBUILD_SHARED_LIBS=OFF \
  -DGMX_PREFER_STATIC_LIBS=ON -DGMX_INSTALL_NBLIB_API=OFF -DGMX_USE_PLUMED=OFF > cmake.log
make -j"$(nproc)" gmx > make.log
echo "built: $PWD/bin/gmx"
