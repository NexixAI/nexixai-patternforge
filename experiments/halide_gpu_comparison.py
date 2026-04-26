#!/usr/bin/env python3
"""
Halide GPU Comparison: 2D Jacobi on GPU

Halide (CUDA backend) vs PatternForge (Triton kernel) on GPU.
Both produce the same 2D 5-point Jacobi stencil with clamped boundaries.

Run: python3 halide_gpu_comparison.py
"""

import time
import sys
import numpy as np

import torch
import triton
import triton.language as tl


# ============================================================
# Halide GPU implementation
# ============================================================

def halide_gpu_jacobi(N, iters=50, warmup=10):
    """2D Jacobi using Halide with CUDA backend."""
    import halide as hl

    x, y = hl.Var("x"), hl.Var("y")

    input_buf = hl.Buffer(hl.Float(32), [N, N])
    np_input = np.random.choice([-1, 1], (N, N)).astype(np.float32)
    for i in range(N):
        for j in range(N):
            input_buf[i, j] = np_input[i, j]

    clamped = hl.BoundaryConditions.repeat_edge(input_buf)

    jacobi = hl.Func("jacobi")
    jacobi[x, y] = (clamped[x-1, y] + clamped[x+1, y] +
                     clamped[x, y-1] + clamped[x, y+1]) / 4.0

    # GPU schedule
    target = hl.Target("x86-64-linux-cuda")
    xo, yo, xi, yi = hl.Var("xo"), hl.Var("yo"), hl.Var("xi"), hl.Var("yi")
    jacobi.gpu_tile(x, y, xo, yo, xi, yi, 32, 32, hl.TailStrategy.GuardWithIf)

    # Compile for GPU
    output_buf = hl.Buffer(hl.Float(32), [N, N])

    # Warmup
    for _ in range(warmup):
        jacobi.realize(output_buf, target)

    # Benchmark
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        jacobi.realize(output_buf, target)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters * 1000

    result = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            result[i, j] = output_buf[i, j]

    return elapsed, result, np_input


# ============================================================
# Framework GPU implementation (Triton)
# ============================================================

@triton.jit
def triton_jacobi_ji(g, o, N: tl.constexpr, B: tl.constexpr):
    """2D Jacobi, ji layout (i fastest, optimal per modeler)."""
    i = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    j = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    m = (i < N) & (j < N)

    up    = tl.maximum(i - 1, 0)
    down  = tl.minimum(i + 1, N - 1)
    left  = tl.maximum(j - 1, 0)
    right = tl.minimum(j + 1, N - 1)

    # ji layout: index = j * N + i (i fastest)
    r = (tl.load(g + j*N + up, mask=m) + tl.load(g + j*N + down, mask=m) +
         tl.load(g + left*N + i, mask=m) + tl.load(g + right*N + i, mask=m)) * 0.25
    tl.store(o + j*N + i, r, mask=m)


@triton.jit
def triton_jacobi_ij(g, o, N: tl.constexpr, B: tl.constexpr):
    """2D Jacobi, ij layout (standard, j fastest)."""
    i = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    j = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    m = (i < N) & (j < N)

    up    = tl.maximum(i - 1, 0)
    down  = tl.minimum(i + 1, N - 1)
    left  = tl.maximum(j - 1, 0)
    right = tl.minimum(j + 1, N - 1)

    r = (tl.load(g + up*N + j, mask=m) + tl.load(g + down*N + j, mask=m) +
         tl.load(g + i*N + left, mask=m) + tl.load(g + i*N + right, mask=m)) * 0.25
    tl.store(o + i*N + j, r, mask=m)


def flush_l2():
    buf = torch.empty(8*1024*1024, dtype=torch.float32, device='cuda')
    buf.fill_(0)
    torch.cuda.synchronize()
    del buf


def triton_jacobi_benchmark(N, kernel_fn, iters=50, warmup=10):
    """Benchmark a Triton Jacobi kernel."""
    B = 32
    gc = N // B
    grid = torch.randint(0, 2, (N*N,), device='cuda', dtype=torch.float32) * 2 - 1
    out = torch.empty_like(grid)

    for _ in range(warmup):
        kernel_fn[(gc, gc)](grid, out, N=N, B=B)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(iters):
        flush_l2()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        kernel_fn[(gc, gc)](grid, out, N=N, B=B)
        e.record()
        torch.cuda.synchronize()
        latencies.append(s.elapsed_time(e))

    mean_ms = np.mean(latencies)

    # Get output for verification
    result = out.cpu().numpy().reshape(N, N)
    input_np = grid.cpu().numpy().reshape(N, N)

    del grid, out
    torch.cuda.empty_cache()

    return mean_ms, result, input_np


def numpy_jacobi(grid, N):
    """Reference."""
    out = np.zeros_like(grid)
    for i in range(N):
        for j in range(N):
            out[i, j] = (grid[max(i-1,0), j] + grid[min(i+1,N-1), j] +
                         grid[i, max(j-1,0)] + grid[i, min(j+1,N-1)]) / 4.0
    return out


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    gpu_name = torch.cuda.get_device_name(0)
    print("=" * 70)
    print("HALIDE GPU vs PATTERNFORGE GPU: 2D Jacobi Stencil")
    print(f"GPU: {gpu_name}")
    print("=" * 70)

    sizes = [256, 512, 1024, 2048]

    print(f"\n{'N':<8} {'Halide GPU ms':<16} {'Triton ji ms':<16} {'Triton ij ms':<16} {'H vs T(ji)':<12}")
    print("-" * 68)

    for N in sizes:
        # Halide GPU
        try:
            h_ms, h_out, h_input = halide_gpu_jacobi(N, iters=50, warmup=10)
        except Exception as e:
            print(f"{N:<8} Halide error: {e}")
            continue

        # Triton ji (optimal layout)
        t_ji_ms, t_ji_out, t_ji_input = triton_jacobi_benchmark(N, triton_jacobi_ji, iters=50, warmup=10)

        # Triton ij (default layout)
        t_ij_ms, t_ij_out, t_ij_input = triton_jacobi_benchmark(N, triton_jacobi_ij, iters=50, warmup=10)

        # Correctness (small N only)
        if N <= 512:
            ref = numpy_jacobi(h_input, N)
            h_ok = np.allclose(h_out, ref, atol=1e-5)
            correct = f"H={'OK' if h_ok else 'FAIL'}"
        else:
            correct = ""

        ratio = h_ms / t_ji_ms if t_ji_ms > 0 else 0

        print(f"{N:<8} {h_ms:<16.4f} {t_ji_ms:<16.4f} {t_ij_ms:<16.4f} {ratio:<12.3f} {correct}")

    print()
    print("=" * 70)
    print("H vs T(ji) > 1.0: Triton (framework) is faster")
    print("H vs T(ji) < 1.0: Halide CUDA is faster")
    print("=" * 70)


if __name__ == "__main__":
    main()
