#!/usr/bin/env bash
# Build PINCH (GPU and CPU builds of one source) and the TABI / Chameleon baseline into bin/.
#   ./build.sh            needs nvcc (CUDA 12.4 was used) and g++ with OpenMP
#   ARCH=sm_90 ./build.sh another GPU architecture (default sm_86; that build also runs on newer GPUs,
#                         whose driver compiles the embedded PTX at the first run)
# -fmad=false: no fused multiply-add, so the packings do not depend on the GPU or the compiler version.
set -euo pipefail
cd "$(dirname "$0")"
ARCH=${ARCH:-sm_86}
command -v nvcc > /dev/null || { echo "build.sh: nvcc not found (CUDA toolkit 12.x)" >&2; exit 2; }
mkdir -p bin
nvcc -O2 -std=c++17 -arch="$ARCH" -fmad=false -x cu -DPAIR_GPU -Xcompiler -fopenmp -o bin/pinch src/pinch.cpp -lgomp
nvcc -O3 -std=c++17 -arch="$ARCH" -fmad=false -o bin/tabi_gpu src/tabi_gpu.cu
g++ -O2 -std=c++17 -fopenmp -o bin/pinch_cpu src/pinch.cpp
echo "built: bin/pinch bin/tabi_gpu bin/pinch_cpu (arch $ARCH)"
