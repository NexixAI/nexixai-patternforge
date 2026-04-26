#!/usr/bin/env python3
"""
Interior Tile Optimization Benchmark

Tests whether skipping boundary handling for interior tiles
(tiles that don't touch the grid boundary) closes the Halide gap.

Interior tiles: direct i+1/i-1/j+1/j-1 indexing, no modulo/clamp.
Boundary tiles: full boundary handling (modulo or clamp).

Run: CUDA_VISIBLE_DEVICES=0 python3 interior_tile_benchmark.py
"""

import time
import numpy as np
import torch
import triton
import triton.language as tl


# ============================================================
# Original kernel (modulo on every element)
# ============================================================

@triton.jit
def jacobi_original(g, o, N: tl.constexpr, B: tl.constexpr):
    """Original: modulo boundary on every element."""
    i = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    j = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    m = (i < N) & (j < N)

    up    = (i - 1 + N) % N
    down  = (i + 1) % N
    left  = (j - 1 + N) % N
    right = (j + 1) % N

    # ji layout (i fastest)
    r = (tl.load(g + j*N + up, mask=m) + tl.load(g + j*N + down, mask=m) +
         tl.load(g + left*N + i, mask=m) + tl.load(g + right*N + i, mask=m))
    tl.store(o + j*N + i, r, mask=m)


# ============================================================
# Optimized: interior tiles skip boundary handling
# ============================================================

@triton.jit
def jacobi_interior_opt(g, o, N: tl.constexpr, B: tl.constexpr):
    """Interior tiles use direct indexing. Boundary tiles use modulo."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i = pid_i * B + tl.arange(0, B)
    j = pid_j * B + tl.arange(0, B)
    ii = i[:, None]
    jj = j[None, :]
    m = (ii < N) & (jj < N)

    # Check if this tile is entirely interior (no boundary elements)
    tiles_per_dim = N // B
    is_interior = (pid_i > 0) & (pid_i < tiles_per_dim - 1) & \
                  (pid_j > 0) & (pid_j < tiles_per_dim - 1)

    if is_interior:
        # Fast path: direct indexing, no modulo
        up    = ii - 1
        down  = ii + 1
        left  = jj - 1
        right = jj + 1
    else:
        # Slow path: modulo boundary handling
        up    = (ii - 1 + N) % N
        down  = (ii + 1) % N
        left  = (jj - 1 + N) % N
        right = (jj + 1) % N

    # ji layout
    r = (tl.load(g + jj*N + up, mask=m) + tl.load(g + jj*N + down, mask=m) +
         tl.load(g + left*N + ii, mask=m) + tl.load(g + right*N + ii, mask=m))
    tl.store(o + jj*N + ii, r, mask=m)


# ============================================================
# Further optimized: precompute indices to avoid branching
# ============================================================

@triton.jit
def jacobi_direct(g, o, N: tl.constexpr, B: tl.constexpr):
    """All tiles use direct i+/-1 indexing with tl.where for boundaries only.
    Avoids the if/else branch entirely. The tl.where compiles to selp."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i = pid_i * B + tl.arange(0, B)
    j = pid_j * B + tl.arange(0, B)
    ii = i[:, None]
    jj = j[None, :]
    m = (ii < N) & (jj < N)

    # Direct +/- 1 with boundary wrap via tl.where (single selp instruction)
    up    = tl.where(ii > 0, ii - 1, N - 1)
    down  = tl.where(ii < N - 1, ii + 1, 0)
    left  = tl.where(jj > 0, jj - 1, N - 1)
    right = tl.where(jj < N - 1, jj + 1, 0)

    # ji layout
    r = (tl.load(g + jj*N + up, mask=m) + tl.load(g + jj*N + down, mask=m) +
         tl.load(g + left*N + ii, mask=m) + tl.load(g + right*N + ii, mask=m))
    tl.store(o + jj*N + ii, r, mask=m)


def flush_l2():
    buf = torch.empty(8*1024*1024, dtype=torch.float32, device='cuda')
    buf.fill_(0)
    torch.cuda.synchronize()
    del buf


def bench(name, kernel, N, B=32, warmup=50, iters=200):
    gc = N // B
    grid = torch.randint(0, 2, (N*N,), device='cuda', dtype=torch.float32) * 2 - 1
    out = torch.empty_like(grid)

    for _ in range(warmup):
        kernel[(gc, gc)](grid, out, N=N, B=B)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(iters):
        flush_l2()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        kernel[(gc, gc)](grid, out, N=N, B=B)
        e.record()
        torch.cuda.synchronize()
        latencies.append(s.elapsed_time(e))

    mean = np.mean(latencies)
    std = np.std(latencies)

    # Correctness check
    ref_out = torch.empty_like(grid)
    jacobi_original[(gc, gc)](grid, ref_out, N=N, B=B)
    torch.cuda.synchronize()
    correct = torch.allclose(out, ref_out, atol=1e-5)

    del grid, out, ref_out
    torch.cuda.empty_cache()
    return mean, std, correct


def main():
    torch.manual_seed(42)
    gpu = torch.cuda.get_device_name(0)

    print("=" * 70)
    print(f"INTERIOR TILE OPTIMIZATION BENCHMARK")
    print(f"GPU: {gpu}")
    print("=" * 70)
    print()
    print(f"{'N':<8} {'Original ms':<14} {'Interior ms':<14} {'Direct ms':<14} {'Speedup':<10} {'Correct'}")
    print("-" * 74)

    for N in [256, 512, 1024, 2048]:
        orig_ms, _, _ = bench("original", jacobi_original, N)
        intr_ms, _, intr_ok = bench("interior", jacobi_interior_opt, N)
        direct_ms, _, direct_ok = bench("direct", jacobi_direct, N)

        best = min(orig_ms, intr_ms, direct_ms)
        speedup = orig_ms / best

        print(f"{N:<8} {orig_ms:<14.4f} {intr_ms:<14.4f} {direct_ms:<14.4f} {speedup:<10.3f} I={'OK' if intr_ok else 'FAIL'} D={'OK' if direct_ok else 'FAIL'}")

    print()
    print("Speedup = original / best of three")
    print("'Interior' = if/else tile-level branch (interior uses direct, boundary uses modulo)")
    print("'Direct' = tl.where for all elements (compiles to selp, no modulo)")
    print("=" * 70)


if __name__ == "__main__":
    main()
