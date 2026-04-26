#!/bin/bash
# Build and run the Halide GPU Jacobi benchmark
#
# Requires: halide (pip install halide), CUDA toolkit, g++
#
# The pip-installed halide puts headers and libs in the Python site-packages.
# We need to find them.

set -e

HALIDE_DIR=$(python3 -c "import halide; import os; print(os.path.dirname(halide.__file__))")
echo "Halide directory: $HALIDE_DIR"

# Find headers and libs
HALIDE_INCLUDE="$HALIDE_DIR"
HALIDE_LIB="$HALIDE_DIR"

echo "Looking for Halide.h..."
find "$HALIDE_DIR" -name "Halide.h" 2>/dev/null | head -3

echo "Looking for libHalide..."
find "$HALIDE_DIR" -name "libHalide*" 2>/dev/null | head -3

# Try to find CUDA
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
if [ ! -d "$CUDA_PATH" ]; then
    CUDA_PATH=$(dirname $(dirname $(which nvcc 2>/dev/null || echo "/usr/local/cuda/bin/nvcc")))
fi
echo "CUDA path: $CUDA_PATH"

# Compile
HALIDE_H=$(find "$HALIDE_DIR" -name "Halide.h" | head -1)
HALIDE_SO=$(find "$HALIDE_DIR" -name "libHalide.so" | head -1)

if [ -z "$HALIDE_H" ] || [ -z "$HALIDE_SO" ]; then
    echo "ERROR: Could not find Halide headers or libraries"
    echo "Trying alternative: use Halide's Python API with ctypes sync"

    # Fallback: Python with ctypes cudaDeviceSynchronize
    python3 -u << 'PYEOF'
import halide as hl
import numpy as np
import time
import ctypes

# Load CUDA runtime for sync
try:
    cudart = ctypes.CDLL("libcudart.so")
    def cuda_sync():
        cudart.cudaDeviceSynchronize()
    print("CUDA sync via ctypes: OK")
except:
    print("WARNING: Could not load libcudart.so, trying torch")
    import torch
    def cuda_sync():
        torch.cuda.synchronize()
    print("CUDA sync via torch: OK")

sizes = [256, 512, 1024, 2048]
iters = 50
warmup = 10

print()
print("=" * 60)
print("HALIDE GPU JACOBI (Python + ctypes cudaDeviceSynchronize)")
print("=" * 60)
print()
print(f"{'N':<8} {'Halide GPU ms':<16} {'Correct':<10}")
print("-" * 34)

for N in sizes:
    x, y = hl.Var("x"), hl.Var("y")
    input_buf = hl.Buffer(hl.Float(32), [N, N])
    np.random.seed(42)
    np_input = np.random.choice([-1, 1], (N, N)).astype(np.float32)
    for i in range(N):
        for j in range(N):
            input_buf[i, j] = np_input[i, j]

    clamped = hl.BoundaryConditions.repeat_edge(input_buf)
    jacobi = hl.Func("jacobi")
    jacobi[x, y] = (clamped[x-1, y] + clamped[x+1, y] +
                     clamped[x, y-1] + clamped[x, y+1]) / 4.0

    target = hl.Target("x86-64-linux-cuda")
    xo, yo, xi, yi = hl.Var("xo"), hl.Var("yo"), hl.Var("xi"), hl.Var("yi")
    jacobi.gpu_tile(x, y, xo, yo, xi, yi, 32, 32, hl.TailStrategy.GuardWithIf)

    output_buf = hl.Buffer(hl.Float(32), [N, N])

    # Warmup with sync
    for _ in range(warmup):
        jacobi.realize(output_buf, target)
        cuda_sync()

    # Benchmark with sync
    start = time.perf_counter()
    for _ in range(iters):
        jacobi.realize(output_buf, target)
        cuda_sync()
    elapsed = (time.perf_counter() - start) / iters * 1000

    # Correctness
    correct = "n/a"
    if N <= 512:
        result = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            for j in range(N):
                result[i, j] = output_buf[i, j]
        ref = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            for j in range(N):
                ref[i,j] = (np_input[max(i-1,0),j] + np_input[min(i+1,N-1),j] +
                            np_input[i,max(j-1,0)] + np_input[i,min(j+1,N-1)]) / 4.0
        correct = "OK" if np.allclose(result, ref, atol=1e-5) else "FAIL"

    print(f"{N:<8} {elapsed:<16.4f} {correct:<10}")

print()
print("=" * 60)
PYEOF
    exit 0
fi

HALIDE_INCLUDE_DIR=$(dirname "$HALIDE_H")
HALIDE_LIB_DIR=$(dirname "$HALIDE_SO")

echo "Compiling..."
g++ -std=c++17 -O2 \
    -I"$HALIDE_INCLUDE_DIR" \
    -L"$HALIDE_LIB_DIR" \
    -L"$CUDA_PATH/lib64" \
    jacobi_halide.cpp \
    -o jacobi_halide \
    -lHalide -lpthread -ldl -lcuda -lcudart \
    -Wl,-rpath,"$HALIDE_LIB_DIR"

echo "Running..."
LD_LIBRARY_PATH="$HALIDE_LIB_DIR:$CUDA_PATH/lib64:$LD_LIBRARY_PATH" \
    CUDA_VISIBLE_DEVICES=0 ./jacobi_halide
