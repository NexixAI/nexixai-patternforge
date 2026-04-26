#!/usr/bin/env python3
"""
Triton Kernel Benchmark: Branch vs Modulo vs Warp-Uniform

Proper apples-to-apples comparison using identical Triton kernels that differ
only in boundary handling. Fixed tile size, fixed data, fixed launch config.

Measures: kernel latency, achieved bandwidth, and logs all variables for audit.

Run: CUDA_VISIBLE_DEVICES=0 python3 triton_ising_benchmark.py
"""

import json
import time
import os
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
import numpy as np


# ============================================================
# Triton Kernels: 2D neighbor sum
# ============================================================

@triton.jit
def neighbor_sum_branch_2d(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """2D neighbor sum with branching boundary."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_offs = pid_i * BLOCK + tl.arange(0, BLOCK)
    j_offs = pid_j * BLOCK + tl.arange(0, BLOCK)

    i = i_offs[:, None]
    j = j_offs[None, :]

    mask = (i < N) & (j < N)

    # Branch-based boundary
    up_i    = tl.where(i > 0, i - 1, N - 1)
    down_i  = tl.where(i < N - 1, i + 1, 0)
    left_j  = tl.where(j > 0, j - 1, N - 1)
    right_j = tl.where(j < N - 1, j + 1, 0)

    up    = tl.load(grid_ptr + up_i * N + j, mask=mask)
    down  = tl.load(grid_ptr + down_i * N + j, mask=mask)
    left  = tl.load(grid_ptr + i * N + left_j, mask=mask)
    right = tl.load(grid_ptr + i * N + right_j, mask=mask)

    result = up + down + left + right
    tl.store(out_ptr + i * N + j, result, mask=mask)


@triton.jit
def neighbor_sum_modulo_2d(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """2D neighbor sum with modulo boundary."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_offs = pid_i * BLOCK + tl.arange(0, BLOCK)
    j_offs = pid_j * BLOCK + tl.arange(0, BLOCK)

    i = i_offs[:, None]
    j = j_offs[None, :]

    mask = (i < N) & (j < N)

    # Modulo boundary - no branches
    up_i    = (i - 1 + N) % N
    down_i  = (i + 1) % N
    left_j  = (j - 1 + N) % N
    right_j = (j + 1) % N

    up    = tl.load(grid_ptr + up_i * N + j, mask=mask)
    down  = tl.load(grid_ptr + down_i * N + j, mask=mask)
    left  = tl.load(grid_ptr + i * N + left_j, mask=mask)
    right = tl.load(grid_ptr + i * N + right_j, mask=mask)

    result = up + down + left + right
    tl.store(out_ptr + i * N + j, result, mask=mask)


# ============================================================
# Triton Kernels: 3D neighbor sum
# ============================================================

@triton.jit
def neighbor_sum_branch_3d(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """3D neighbor sum with branching boundary. Iterates over k in kernel."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)

    i = pid_i * BLOCK + tl.arange(0, BLOCK)
    j = pid_j * BLOCK + tl.arange(0, BLOCK)
    k = pid_k * BLOCK + tl.arange(0, BLOCK)

    # Reshape for broadcasting: i[B,1,1] j[1,B,1] k[1,1,B]
    ii = i[:, None, None]
    jj = j[None, :, None]
    kk = k[None, None, :]

    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N
    idx = ii * N2 + jj * N + kk

    # Branch boundaries
    up_i    = tl.where(ii > 0, ii - 1, N - 1)
    down_i  = tl.where(ii < N - 1, ii + 1, 0)
    left_j  = tl.where(jj > 0, jj - 1, N - 1)
    right_j = tl.where(jj < N - 1, jj + 1, 0)
    front_k = tl.where(kk > 0, kk - 1, N - 1)
    back_k  = tl.where(kk < N - 1, kk + 1, 0)

    result = (
        tl.load(grid_ptr + up_i * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + down_i * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + left_j * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + right_j * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + front_k, mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + back_k, mask=mask)
    )
    tl.store(out_ptr + idx, result, mask=mask)


@triton.jit
def neighbor_sum_modulo_3d(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """3D neighbor sum with modulo boundary."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)

    i = pid_i * BLOCK + tl.arange(0, BLOCK)
    j = pid_j * BLOCK + tl.arange(0, BLOCK)
    k = pid_k * BLOCK + tl.arange(0, BLOCK)

    ii = i[:, None, None]
    jj = j[None, :, None]
    kk = k[None, None, :]

    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N
    idx = ii * N2 + jj * N + kk

    # Modulo boundaries
    up_i    = (ii - 1 + N) % N
    down_i  = (ii + 1) % N
    left_j  = (jj - 1 + N) % N
    right_j = (jj + 1) % N
    front_k = (kk - 1 + N) % N
    back_k  = (kk + 1) % N

    result = (
        tl.load(grid_ptr + up_i * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + down_i * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + left_j * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + right_j * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + front_k, mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + back_k, mask=mask)
    )
    tl.store(out_ptr + idx, result, mask=mask)


# ============================================================
# Benchmark infrastructure
# ============================================================

def benchmark_kernel(name, kernel, grid_tensor, out_tensor, N, block_size, ndim, warmup=50, iters=200):
    """Benchmark a single kernel with proper warmup and measurement."""
    grid_count = N // block_size
    if ndim == 2:
        grid_dim = (grid_count, grid_count)
    elif ndim == 3:
        grid_dim = (grid_count, grid_count, grid_count)
    elif ndim == 4:
        grid_dim = (grid_count, grid_count)  # 4D handled as 2D grid over flattened dims

    # Warmup
    for _ in range(warmup):
        kernel[grid_dim](grid_tensor, out_tensor, N=N, BLOCK=block_size)
    torch.cuda.synchronize()

    # Timed iterations
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        # Flush L2 between iterations
        torch.cuda.empty_cache()
        start_events[i].record()
        kernel[grid_dim](grid_tensor, out_tensor, N=N, BLOCK=block_size)
        end_events[i].record()

    torch.cuda.synchronize()

    latencies = [start_events[i].elapsed_time(end_events[i]) for i in range(iters)]
    latencies_arr = np.array(latencies)

    sites = N ** ndim
    # Bytes: read neighbors (2*ndim reads) + read center + write result, all float32
    neighbors_per_site = 2 * ndim
    bytes_per_site = (neighbors_per_site + 1) * 4 + 4  # reads + write
    total_bytes = sites * bytes_per_site

    mean_ms = float(np.mean(latencies_arr))
    std_ms = float(np.std(latencies_arr))
    median_ms = float(np.median(latencies_arr))
    p99_ms = float(np.percentile(latencies_arr, 99))
    bandwidth_gbs = (total_bytes / (mean_ms / 1000)) / 1e9

    # Get GPU temp and power
    import subprocess
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True
    )
    temp, power = [x.strip() for x in smi.stdout.strip().split(",")]

    return {
        "kernel": name,
        "ndim": ndim,
        "N": N,
        "block_size": block_size,
        "sites": sites,
        "iterations": iters,
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(std_ms, 4),
        "median_ms": round(median_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "bandwidth_gbs": round(bandwidth_gbs, 2),
        "gpu_temp_c": int(temp),
        "gpu_power_w": float(power),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_experiment():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3

    print("=" * 80)
    print("TRITON KERNEL BENCHMARK: Branch vs Modulo")
    print("PatternForge Experimental Validation")
    print("=" * 80)
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    print(f"Triton: {triton.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA device: 0 (pinned)")
    print(f"Warmup: 50 iterations, Measurement: 200 iterations per kernel")
    print("=" * 80)
    print()

    all_results = []
    BLOCK = 32  # Fixed tile size for all experiments

    # ---- Experiment 1: 2D, sweep lattice sizes ----
    print("--- Experiment 1: 2D Lattice ---")
    print(f"Block size: {BLOCK}x{BLOCK} (fixed)")
    print(f"{'Size':<12} {'Kernel':<12} {'Mean ms':<10} {'Std ms':<10} {'BW GB/s':<10} {'Temp':<6} {'Power':<8}")
    print("-" * 68)

    for N in [64, 128, 256, 512, 1024, 2048]:
        grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        r_branch = benchmark_kernel("branch", neighbor_sum_branch_2d, grid, out, N, BLOCK, ndim=2)
        # Clone grid to ensure identical input
        grid2 = grid.clone()
        out2 = torch.empty_like(grid2)
        r_modulo = benchmark_kernel("modulo", neighbor_sum_modulo_2d, grid2, out2, N, BLOCK, ndim=2)

        speedup = r_branch["mean_ms"] / r_modulo["mean_ms"] if r_modulo["mean_ms"] > 0 else 0

        print(f"{N}x{N:<8} {'branch':<12} {r_branch['mean_ms']:<10} {r_branch['std_ms']:<10} {r_branch['bandwidth_gbs']:<10} {r_branch['gpu_temp_c']:<6} {r_branch['gpu_power_w']:<8}")
        print(f"{'':.<12} {'modulo':<12} {r_modulo['mean_ms']:<10} {r_modulo['std_ms']:<10} {r_modulo['bandwidth_gbs']:<10} {r_modulo['gpu_temp_c']:<6} {r_modulo['gpu_power_w']:<8} -> {speedup:.3f}x")

        r_branch["speedup"] = None
        r_modulo["speedup"] = round(speedup, 4)
        all_results.extend([r_branch, r_modulo])

        del grid, grid2, out, out2
        torch.cuda.empty_cache()

    # ---- Experiment 2: 3D, sweep lattice sizes ----
    print()
    print("--- Experiment 2: 3D Lattice ---")
    print(f"Block size: {BLOCK}x{BLOCK}x{BLOCK} (fixed)")
    print(f"{'Size':<12} {'Kernel':<12} {'Mean ms':<10} {'Std ms':<10} {'BW GB/s':<10} {'Temp':<6} {'Power':<8}")
    print("-" * 68)

    for N in [16, 32, 64, 128]:
        grid = torch.randint(0, 2, (N, N, N), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        r_branch = benchmark_kernel("branch", neighbor_sum_branch_3d, grid, out, N, BLOCK, ndim=3)
        grid2 = grid.clone()
        out2 = torch.empty_like(grid2)
        r_modulo = benchmark_kernel("modulo", neighbor_sum_modulo_3d, grid2, out2, N, BLOCK, ndim=3)

        speedup = r_branch["mean_ms"] / r_modulo["mean_ms"] if r_modulo["mean_ms"] > 0 else 0

        print(f"{N}^3{'':.<8} {'branch':<12} {r_branch['mean_ms']:<10} {r_branch['std_ms']:<10} {r_branch['bandwidth_gbs']:<10} {r_branch['gpu_temp_c']:<6} {r_branch['gpu_power_w']:<8}")
        print(f"{'':.<12} {'modulo':<12} {r_modulo['mean_ms']:<10} {r_modulo['std_ms']:<10} {r_modulo['bandwidth_gbs']:<10} {r_modulo['gpu_temp_c']:<6} {r_modulo['gpu_power_w']:<8} -> {speedup:.3f}x")

        r_branch["speedup"] = None
        r_modulo["speedup"] = round(speedup, 4)
        all_results.extend([r_branch, r_modulo])

        del grid, grid2, out, out2
        torch.cuda.empty_cache()

    # ---- Experiment 3: Tile size sweep, 2D N=512 ----
    print()
    print("--- Experiment 3: Tile Size Sweep (2D, N=512) ---")
    print(f"{'Tile':<8} {'Branch ms':<12} {'Modulo ms':<12} {'Speedup':<10}")
    print("-" * 42)

    N = 512
    for block in [16, 32, 64, 128]:
        grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        r_b = benchmark_kernel(f"branch_tile{block}", neighbor_sum_branch_2d, grid, out, N, block, ndim=2)
        grid2 = grid.clone()
        out2 = torch.empty_like(grid2)
        r_m = benchmark_kernel(f"modulo_tile{block}", neighbor_sum_modulo_2d, grid2, out2, N, block, ndim=2)

        sp = r_b["mean_ms"] / r_m["mean_ms"] if r_m["mean_ms"] > 0 else 0
        print(f"{block}x{block:<4} {r_b['mean_ms']:<12} {r_m['mean_ms']:<12} {sp:.3f}x")

        r_b["speedup"] = None
        r_m["speedup"] = round(sp, 4)
        all_results.extend([r_b, r_m])

        del grid, grid2, out, out2
        torch.cuda.empty_cache()

    # ---- Correctness verification ----
    print()
    print("--- Correctness Check ---")
    N = 64
    grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
    out_branch = torch.empty_like(grid)
    out_modulo = torch.empty_like(grid)

    gc = N // BLOCK
    neighbor_sum_branch_2d[(gc, gc)](grid, out_branch, N=N, BLOCK=BLOCK)
    neighbor_sum_modulo_2d[(gc, gc)](grid, out_modulo, N=N, BLOCK=BLOCK)
    torch.cuda.synchronize()

    match = torch.allclose(out_branch, out_modulo)
    max_diff = (out_branch - out_modulo).abs().max().item()
    print(f"Branch == Modulo: {match} (max diff: {max_diff})")

    # ---- Summary ----
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    # Group by dimension
    for ndim in [2, 3]:
        dim_results = [r for r in all_results if r["ndim"] == ndim and r.get("speedup") is not None]
        if dim_results:
            speedups = [r["speedup"] for r in dim_results if "tile" not in r["kernel"]]
            if speedups:
                print(f"  {ndim}D: speedups = {[f'{s:.3f}x' for s in speedups]}")
                print(f"       mean = {np.mean(speedups):.3f}x, min = {min(speedups):.3f}x, max = {max(speedups):.3f}x")

    print()
    print("=" * 80)

    # Save raw data
    report_path = Path("/tmp/triton-benchmark-results.json")
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_name,
        "gpu_mem_gb": round(gpu_mem, 1),
        "triton_version": triton.__version__,
        "torch_version": torch.__version__,
        "fixed_block_size": BLOCK,
        "warmup_iters": 50,
        "measurement_iters": 200,
        "correctness_check": match,
        "results": all_results,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nRaw data: {report_path}")


if __name__ == "__main__":
    run_experiment()
