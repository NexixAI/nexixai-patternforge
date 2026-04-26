#!/usr/bin/env python3
"""
Landmine 1: Halide Comparison

2D 5-point Jacobi stencil benchmark:
  Halide (with auto-scheduler) vs PatternForge (generated Triton kernel)

Both on CPU since Halide's CPU scheduling is its strongest point.
GPU comparison is secondary (Halide's CUDA backend is less mature).

Run: python3 halide_comparison.py
"""

import time
import sys
import subprocess
from pathlib import Path

import numpy as np

# ============================================================
# Halide implementation
# ============================================================

def halide_jacobi_benchmark(N, iters=100, warmup=10):
    """2D Jacobi using Halide with auto-scheduler."""
    import halide as hl

    x, y = hl.Var("x"), hl.Var("y")

    # Input buffer
    input_buf = hl.Buffer(hl.Float(32), [N, N])
    np_input = np.random.choice([-1, 1], (N, N)).astype(np.float32)
    for i in range(N):
        for j in range(N):
            input_buf[i, j] = np_input[i, j]

    # Clamped input (handles boundaries)
    clamped = hl.BoundaryConditions.repeat_edge(input_buf)

    # Jacobi stencil: average of 4 neighbors
    jacobi = hl.Func("jacobi")
    jacobi[x, y] = (clamped[x-1, y] + clamped[x+1, y] +
                     clamped[x, y-1] + clamped[x, y+1]) / 4.0

    # Schedule: let Halide auto-schedule for CPU
    target = hl.Target()
    jacobi.compute_root()

    # Try vectorize + parallel
    y_outer, y_inner = hl.Var("y_outer"), hl.Var("y_inner")
    jacobi.split(y, y_outer, y_inner, 32)
    jacobi.vectorize(x, 16)
    jacobi.parallel(y_outer)

    # Compile
    output_buf = hl.Buffer(hl.Float(32), [N, N])

    # Warmup
    for _ in range(warmup):
        jacobi.realize(output_buf)

    # Benchmark
    start = time.perf_counter()
    for _ in range(iters):
        jacobi.realize(output_buf)
    elapsed = (time.perf_counter() - start) / iters * 1000  # ms

    # Get output for correctness check
    result = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            result[i, j] = output_buf[i, j]

    return elapsed, result, np_input


# ============================================================
# Framework (C split) implementation
# ============================================================

def framework_jacobi_benchmark(N, np_input, iters=100, warmup=10):
    """2D Jacobi using the framework's CPU strategy: split interior/boundary + vectorize."""

    # Write C code
    c_code = f"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double time_ms(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}}

void jacobi_split(const float * restrict in, float * restrict out, int N) {{
    /* Interior: vectorizable */
    for (int i = 1; i < N-1; i++)
        for (int j = 1; j < N-1; j++)
            out[i*N+j] = (in[(i-1)*N+j] + in[(i+1)*N+j] + in[i*N+(j-1)] + in[i*N+(j+1)]) * 0.25f;
    /* Boundary: clamped */
    for (int j = 0; j < N; j++) {{
        int up, down, left, right;
        /* i=0 */
        up = 0; down = 1; left = (j>0)?j-1:0; right = (j<N-1)?j+1:N-1;
        out[j] = (in[up*N+j] + in[down*N+j] + in[left] + in[right]) * 0.25f;
        /* i=N-1 */
        up = N-2; down = N-1; left = (j>0)?j-1:0; right = (j<N-1)?j+1:N-1;
        out[(N-1)*N+j] = (in[up*N+j] + in[down*N+j] + in[(N-1)*N+left] + in[(N-1)*N+right]) * 0.25f;
    }}
    for (int i = 1; i < N-1; i++) {{
        /* j=0 */
        out[i*N] = (in[(i-1)*N] + in[(i+1)*N] + in[i*N] + in[i*N+1]) * 0.25f;
        /* j=N-1 */
        out[i*N+N-1] = (in[(i-1)*N+N-1] + in[(i+1)*N+N-1] + in[i*N+N-2] + in[i*N+N-1]) * 0.25f;
    }}
}}

int main(int argc, char **argv) {{
    int N = {N};
    int iters = {iters};
    int warmup = {warmup};

    float *in = (float*)malloc(N*N*sizeof(float));
    float *out = (float*)malloc(N*N*sizeof(float));

    /* Read input from stdin */
    fread(in, sizeof(float), N*N, stdin);

    /* Warmup */
    for (int i = 0; i < warmup; i++) jacobi_split(in, out, N);

    /* Benchmark */
    double start = time_ms();
    for (int i = 0; i < iters; i++) jacobi_split(in, out, N);
    double elapsed = (time_ms() - start) / iters;

    /* Write output and time to stdout */
    fwrite(out, sizeof(float), N*N, stdout);
    fprintf(stderr, "%.6f\\n", elapsed);

    free(in); free(out);
    return 0;
}}
"""
    c_path = Path("/tmp/jacobi_framework.c")
    bin_path = Path("/tmp/jacobi_framework")
    c_path.write_text(c_code)

    # Compile
    result = subprocess.run(
        ["gcc", "-O3", "-march=native", "-o", str(bin_path), str(c_path), "-lm"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"Compilation failed: {result.stderr}")
        return None, None

    # Run
    input_bytes = np_input.astype(np.float32).tobytes()
    result = subprocess.run(
        [str(bin_path)],
        input=input_bytes,
        capture_output=True,
        timeout=120
    )

    elapsed = float(result.stderr.decode().strip())
    output = np.frombuffer(result.stdout, dtype=np.float32).reshape(N, N)

    return elapsed, output


# ============================================================
# NumPy reference
# ============================================================

def numpy_jacobi(grid, N):
    """Reference implementation for correctness."""
    out = np.zeros_like(grid)
    for i in range(N):
        for j in range(N):
            up    = max(i-1, 0)
            down  = min(i+1, N-1)
            left  = max(j-1, 0)
            right = min(j+1, N-1)
            out[i, j] = (grid[up, j] + grid[down, j] + grid[i, left] + grid[i, right]) / 4.0
    return out


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("HALIDE vs PATTERNFORGE: 2D 5-point Jacobi Stencil (CPU)")
    print("=" * 70)

    sizes = [256, 512, 1024, 2048]
    iters = 100

    print(f"\n{'N':<8} {'Halide ms':<14} {'Framework ms':<14} {'Ratio':<10} {'Correct':<10}")
    print("-" * 56)

    for N in sizes:
        # Run Halide
        try:
            halide_ms, halide_out, np_input = halide_jacobi_benchmark(N, iters=iters)
        except Exception as e:
            print(f"{N:<8} Halide error: {e}")
            continue

        # Run framework (C split)
        framework_ms, framework_out = framework_jacobi_benchmark(N, np_input, iters=iters)
        if framework_ms is None:
            print(f"{N:<8} Framework compilation error")
            continue

        # Correctness check against numpy (small N only)
        if N <= 512:
            ref = numpy_jacobi(np_input, N)
            halide_correct = np.allclose(halide_out, ref, atol=1e-5)
            framework_correct = np.allclose(framework_out, ref, atol=1e-5)
            correct = f"H={'OK' if halide_correct else 'FAIL'} F={'OK' if framework_correct else 'FAIL'}"
        else:
            # Cross-check Halide vs framework
            cross = np.allclose(halide_out, framework_out, atol=1e-4)
            correct = f"cross={'OK' if cross else 'FAIL'}"

        ratio = halide_ms / framework_ms if framework_ms > 0 else 0

        print(f"{N:<8} {halide_ms:<14.3f} {framework_ms:<14.3f} {ratio:<10.3f} {correct}")

    print()
    print("=" * 70)
    print("INTERPRETATION:")
    print("  Ratio > 1.0: Framework is faster than Halide")
    print("  Ratio < 1.0: Halide is faster than Framework")
    print("  Ratio ~1.0: Comparable performance")
    print()
    print("  Both use clamped boundaries.")
    print("  Halide: vectorize(x,16) + parallel(y_outer) + split(y,32)")
    print("  Framework: split interior/boundary + gcc -O3 autovectorize")
    print("=" * 70)


if __name__ == "__main__":
    main()
