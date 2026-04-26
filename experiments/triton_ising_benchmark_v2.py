#!/usr/bin/env python3
"""
Triton Kernel Benchmark v2: Branch vs Modulo vs Warp-Uniform

Extends v1 with:
  - 4D kernels
  - Kernel C: warp-uniform branch (predicate entire warp)
  - Proper L2 cache flushing between runs
  - Structured JSONL output with all variables

Run: CUDA_VISIBLE_DEVICES=0 python3 triton_ising_benchmark_v2.py
"""

import json
import time
import os
import subprocess
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
import numpy as np


# ============================================================
# 2D Kernels
# ============================================================

@triton.jit
def neighbor_2d_branch(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    up_i    = tl.where(i > 0, i - 1, N - 1)
    down_i  = tl.where(i < N - 1, i + 1, 0)
    left_j  = tl.where(j > 0, j - 1, N - 1)
    right_j = tl.where(j < N - 1, j + 1, 0)

    result = (tl.load(grid_ptr + up_i * N + j, mask=mask) +
              tl.load(grid_ptr + down_i * N + j, mask=mask) +
              tl.load(grid_ptr + i * N + left_j, mask=mask) +
              tl.load(grid_ptr + i * N + right_j, mask=mask))
    tl.store(out_ptr + i * N + j, result, mask=mask)


@triton.jit
def neighbor_2d_modulo(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    up_i    = (i - 1 + N) % N
    down_i  = (i + 1) % N
    left_j  = (j - 1 + N) % N
    right_j = (j + 1) % N

    result = (tl.load(grid_ptr + up_i * N + j, mask=mask) +
              tl.load(grid_ptr + down_i * N + j, mask=mask) +
              tl.load(grid_ptr + i * N + left_j, mask=mask) +
              tl.load(grid_ptr + i * N + right_j, mask=mask))
    tl.store(out_ptr + i * N + j, result, mask=mask)


@triton.jit
def neighbor_2d_warp_uniform(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """Kernel C: warp-uniform boundary handling.
    Check if the entire tile touches a boundary. If not, skip boundary logic entirely.
    If it does, use modulo (uniform across the tile)."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    # Tile boundary check: is this tile entirely interior?
    tile_i_start = pid_i * BLOCK
    tile_i_end = tile_i_start + BLOCK - 1
    tile_j_start = pid_j * BLOCK
    tile_j_end = tile_j_start + BLOCK - 1

    is_interior = (tile_i_start > 0) & (tile_i_end < N - 1) & (tile_j_start > 0) & (tile_j_end < N - 1)

    if is_interior:
        # Fast path: no boundary handling needed, direct index arithmetic
        up_i = i - 1
        down_i = i + 1
        left_j = j - 1
        right_j = j + 1
    else:
        # Boundary path: use modulo (still uniform across warp)
        up_i    = (i - 1 + N) % N
        down_i  = (i + 1) % N
        left_j  = (j - 1 + N) % N
        right_j = (j + 1) % N

    result = (tl.load(grid_ptr + up_i * N + j, mask=mask) +
              tl.load(grid_ptr + down_i * N + j, mask=mask) +
              tl.load(grid_ptr + i * N + left_j, mask=mask) +
              tl.load(grid_ptr + i * N + right_j, mask=mask))
    tl.store(out_ptr + i * N + j, result, mask=mask)


# ============================================================
# 3D Kernels
# ============================================================

@triton.jit
def neighbor_3d_branch(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N
    idx = ii * N2 + jj * N + kk

    result = (
        tl.load(grid_ptr + tl.where(ii > 0, ii - 1, N - 1) * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + tl.where(ii < N-1, ii + 1, 0) * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + tl.where(jj > 0, jj - 1, N - 1) * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + tl.where(jj < N-1, jj + 1, 0) * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + tl.where(kk > 0, kk - 1, N - 1), mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + tl.where(kk < N-1, kk + 1, 0), mask=mask)
    )
    tl.store(out_ptr + idx, result, mask=mask)


@triton.jit
def neighbor_3d_modulo(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N
    idx = ii * N2 + jj * N + kk

    result = (
        tl.load(grid_ptr + ((ii - 1 + N) % N) * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + ((ii + 1) % N) * N2 + jj * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + ((jj - 1 + N) % N) * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + ((jj + 1) % N) * N + kk, mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + ((kk - 1 + N) % N), mask=mask) +
        tl.load(grid_ptr + ii * N2 + jj * N + ((kk + 1) % N), mask=mask)
    )
    tl.store(out_ptr + idx, result, mask=mask)


# ============================================================
# 4D Kernels (2D grid launch, iterate inner 2 dims in kernel)
# ============================================================

@triton.jit
def neighbor_4d_branch(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """4D neighbor sum. Launch as 2D grid over (i,j), iterate (k,l) in blocks."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    N2 = N * N
    N3 = N2 * N

    i_offs = pid_i * BLOCK + tl.arange(0, BLOCK)
    j_offs = pid_j * BLOCK + tl.arange(0, BLOCK)

    for k_block in range(0, N, BLOCK):
        for l_block in range(0, N, BLOCK):
            k_offs = k_block + tl.arange(0, BLOCK)
            l_offs = l_block + tl.arange(0, BLOCK)

            # Process each (i,j,k,l) point
            for ii_local in range(BLOCK):
                i_val = pid_i * BLOCK + ii_local
                if i_val >= N:
                    continue
                for jj_local in range(BLOCK):
                    j_val = pid_j * BLOCK + jj_local
                    if j_val >= N:
                        continue

                    k = k_offs
                    l = l_offs
                    k_mask = k < N
                    l_mask = l < N

                    for kk_local in range(BLOCK):
                        k_val = k_block + kk_local
                        if k_val >= N:
                            continue

                        l = l_offs
                        l_mask = l < N
                        idx = i_val * N3 + j_val * N2 + k_val * N + l

                        # 8 neighbors with branches
                        ip = i_val + 1 if i_val < N-1 else 0
                        im = i_val - 1 if i_val > 0 else N-1
                        jp = j_val + 1 if j_val < N-1 else 0
                        jm = j_val - 1 if j_val > 0 else N-1
                        kp = k_val + 1 if k_val < N-1 else 0
                        km = k_val - 1 if k_val > 0 else N-1
                        lp = tl.where(l < N-1, l + 1, 0)
                        lm = tl.where(l > 0, l - 1, N - 1)

                        result = (
                            tl.load(grid_ptr + ip * N3 + j_val * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + im * N3 + j_val * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + jp * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + jm * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + kp * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + km * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + k_val * N + lp, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + k_val * N + lm, mask=l_mask)
                        )
                        tl.store(out_ptr + idx, result, mask=l_mask)


@triton.jit
def neighbor_4d_modulo(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """4D neighbor sum with modulo. Same structure, modulo boundaries."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    N2 = N * N
    N3 = N2 * N

    for k_block in range(0, N, BLOCK):
        for l_block in range(0, N, BLOCK):
            for ii_local in range(BLOCK):
                i_val = pid_i * BLOCK + ii_local
                if i_val >= N:
                    continue
                for jj_local in range(BLOCK):
                    j_val = pid_j * BLOCK + jj_local
                    if j_val >= N:
                        continue
                    for kk_local in range(BLOCK):
                        k_val = k_block + kk_local
                        if k_val >= N:
                            continue

                        l = l_block + tl.arange(0, BLOCK)
                        l_mask = l < N
                        idx = i_val * N3 + j_val * N2 + k_val * N + l

                        ip = (i_val + 1) % N
                        im = (i_val - 1 + N) % N
                        jp = (j_val + 1) % N
                        jm = (j_val - 1 + N) % N
                        kp = (k_val + 1) % N
                        km = (k_val - 1 + N) % N
                        lp = (l + 1) % N
                        lm = (l - 1 + N) % N

                        result = (
                            tl.load(grid_ptr + ip * N3 + j_val * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + im * N3 + j_val * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + jp * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + jm * N2 + k_val * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + kp * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + km * N + l, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + k_val * N + lp, mask=l_mask) +
                            tl.load(grid_ptr + i_val * N3 + j_val * N2 + k_val * N + lm, mask=l_mask)
                        )
                        tl.store(out_ptr + idx, result, mask=l_mask)


# ============================================================
# L2 cache flusher
# ============================================================

def flush_l2(device):
    """Flush GPU L2 cache by writing a large buffer."""
    # RTX 3090 has 6MB L2. Write 32MB to be safe.
    buf = torch.empty(8 * 1024 * 1024, dtype=torch.float32, device=device)
    buf.fill_(0)
    torch.cuda.synchronize()
    del buf


# ============================================================
# Benchmark runner
# ============================================================

def get_gpu_state():
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.current.sm",
         "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True
    )
    parts = [x.strip() for x in smi.stdout.strip().split(",")]
    return {"temp_c": int(parts[0]), "power_w": float(parts[1]), "sm_clock_mhz": int(parts[2])}


def benchmark_kernel_v2(name, kernel, grid_tensor, out_tensor, N, block_size, ndim,
                        device, warmup=50, iters=200):
    grid_count = N // block_size

    if ndim == 2:
        grid_dim = (grid_count, grid_count)
    elif ndim == 3:
        grid_dim = (grid_count, grid_count, grid_count)
    elif ndim == 4:
        grid_dim = (grid_count, grid_count)  # 4D uses 2D launch

    # Warmup
    for _ in range(warmup):
        kernel[grid_dim](grid_tensor, out_tensor, N=N, BLOCK=block_size)
    torch.cuda.synchronize()

    # Timed iterations with L2 flush between each
    latencies = []
    for i in range(iters):
        flush_l2(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        kernel[grid_dim](grid_tensor, out_tensor, N=N, BLOCK=block_size)
        end.record()
        torch.cuda.synchronize()
        latencies.append(start.elapsed_time(end))

    arr = np.array(latencies)
    sites = N ** ndim
    neighbors = 2 * ndim
    bytes_total = sites * ((neighbors + 1) * 4 + 4)
    mean_ms = float(np.mean(arr))
    bandwidth = (bytes_total / (mean_ms / 1000)) / 1e9 if mean_ms > 0 else 0

    gpu = get_gpu_state()

    return {
        "kernel": name,
        "ndim": ndim,
        "N": N,
        "sites": sites,
        "block_size": block_size,
        "iterations": iters,
        "mean_ms": round(mean_ms, 5),
        "std_ms": round(float(np.std(arr)), 5),
        "median_ms": round(float(np.median(arr)), 5),
        "p5_ms": round(float(np.percentile(arr, 5)), 5),
        "p95_ms": round(float(np.percentile(arr, 95)), 5),
        "p99_ms": round(float(np.percentile(arr, 99)), 5),
        "bandwidth_gbs": round(bandwidth, 2),
        "gpu_temp_c": gpu["temp_c"],
        "gpu_power_w": gpu["power_w"],
        "gpu_sm_clock_mhz": gpu["sm_clock_mhz"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def run_pair(name_a, kern_a, name_b, kern_b, N, block, ndim, device, name_c=None, kern_c=None):
    """Run a pair (or triple) of kernels on identical data."""
    shape = tuple([N] * ndim)
    grid = torch.randint(0, 2, shape, device=device, dtype=torch.float32) * 2 - 1
    out = torch.empty_like(grid)

    r_a = benchmark_kernel_v2(name_a, kern_a, grid.clone(), out.clone(), N, block, ndim, device)
    r_b = benchmark_kernel_v2(name_b, kern_b, grid.clone(), out.clone(), N, block, ndim, device)

    speedup_ab = r_a["mean_ms"] / r_b["mean_ms"] if r_b["mean_ms"] > 0 else 0
    r_b["speedup_vs_branch"] = round(speedup_ab, 4)

    results = [r_a, r_b]

    if kern_c is not None:
        r_c = benchmark_kernel_v2(name_c, kern_c, grid.clone(), out.clone(), N, block, ndim, device)
        speedup_ac = r_a["mean_ms"] / r_c["mean_ms"] if r_c["mean_ms"] > 0 else 0
        r_c["speedup_vs_branch"] = round(speedup_ac, 4)
        results.append(r_c)

    del grid, out
    torch.cuda.empty_cache()
    return results


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3

    print("=" * 80)
    print("TRITON KERNEL BENCHMARK v2")
    print("Branch vs Modulo vs Warp-Uniform")
    print("=" * 80)
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    print(f"Triton: {triton.__version__}, PyTorch: {torch.__version__}")
    print(f"CUDA device: 0 (pinned), L2 flushed between iterations")
    print(f"Warmup: 50, Measurement: 200 per kernel")
    print("=" * 80)

    all_results = []
    BLOCK = 32

    # ---- 2D: branch vs modulo vs warp-uniform ----
    print("\n--- 2D: Branch vs Modulo vs Warp-Uniform ---")
    print(f"{'Size':<12} {'Kernel':<15} {'Mean ms':<12} {'Std':<10} {'BW GB/s':<10} {'Speedup':<10}")
    print("-" * 69)

    for N in [64, 128, 256, 512, 1024, 2048]:
        results = run_pair("branch", neighbor_2d_branch,
                          "modulo", neighbor_2d_modulo,
                          N, BLOCK, 2, device,
                          "warp_uniform", neighbor_2d_warp_uniform)
        for r in results:
            sp = f"{r.get('speedup_vs_branch', '')}" if r.get('speedup_vs_branch') else ""
            print(f"{N}x{N if r['kernel']=='branch' else '':<8} {r['kernel']:<15} {r['mean_ms']:<12} {r['std_ms']:<10} {r['bandwidth_gbs']:<10} {sp}")
        all_results.extend(results)
        print()

    # ---- 3D: branch vs modulo ----
    print("--- 3D: Branch vs Modulo ---")
    print(f"{'Size':<12} {'Kernel':<15} {'Mean ms':<12} {'Std':<10} {'BW GB/s':<10} {'Speedup':<10}")
    print("-" * 69)

    for N in [16, 32, 64, 128]:
        results = run_pair("branch", neighbor_3d_branch,
                          "modulo", neighbor_3d_modulo,
                          N, BLOCK, 3, device)
        for r in results:
            sp = f"{r.get('speedup_vs_branch', '')}" if r.get('speedup_vs_branch') else ""
            print(f"{N}^3{'' if r['kernel']=='branch' else '':<8} {r['kernel']:<15} {r['mean_ms']:<12} {r['std_ms']:<10} {r['bandwidth_gbs']:<10} {sp}")
        all_results.extend(results)
        print()

    # ---- 4D: branch vs modulo ----
    print("--- 4D: Branch vs Modulo ---")
    print(f"{'Size':<12} {'Kernel':<15} {'Mean ms':<12} {'Std':<10} {'BW GB/s':<10} {'Speedup':<10}")
    print("-" * 69)

    for N in [8, 16, 32]:
        try:
            results = run_pair("branch", neighbor_4d_branch,
                              "modulo", neighbor_4d_modulo,
                              N, min(BLOCK, N), 4, device)
            for r in results:
                sp = f"{r.get('speedup_vs_branch', '')}" if r.get('speedup_vs_branch') else ""
                print(f"{N}^4{'' if r['kernel']=='branch' else '':<8} {r['kernel']:<15} {r['mean_ms']:<12} {r['std_ms']:<10} {r['bandwidth_gbs']:<10} {sp}")
            all_results.extend(results)
            print()
        except Exception as e:
            print(f"{N}^4 SKIPPED: {e}")

    # ---- Correctness ----
    print("--- Correctness ---")
    N = 64
    grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
    gc = N // BLOCK
    out_b = torch.empty_like(grid)
    out_m = torch.empty_like(grid)
    out_w = torch.empty_like(grid)
    neighbor_2d_branch[(gc,gc)](grid, out_b, N=N, BLOCK=BLOCK)
    neighbor_2d_modulo[(gc,gc)](grid, out_m, N=N, BLOCK=BLOCK)
    neighbor_2d_warp_uniform[(gc,gc)](grid, out_w, N=N, BLOCK=BLOCK)
    torch.cuda.synchronize()
    print(f"Branch == Modulo: {torch.allclose(out_b, out_m)} (diff: {(out_b-out_m).abs().max().item()})")
    print(f"Branch == WarpUni: {torch.allclose(out_b, out_w)} (diff: {(out_b-out_w).abs().max().item()})")

    # ---- Summary ----
    print()
    print("=" * 80)
    print("DIMENSIONALITY SUMMARY")
    print("=" * 80)
    for ndim in [2, 3, 4]:
        modulo_results = [r for r in all_results if r["ndim"] == ndim and r["kernel"] == "modulo"]
        if modulo_results:
            speedups = [r["speedup_vs_branch"] for r in modulo_results]
            print(f"  {ndim}D modulo speedups: {[f'{s:.3f}x' for s in speedups]}")
            print(f"     mean={np.mean(speedups):.3f}x min={min(speedups):.3f}x max={max(speedups):.3f}x")

    warp_results = [r for r in all_results if r["kernel"] == "warp_uniform"]
    if warp_results:
        speedups = [r["speedup_vs_branch"] for r in warp_results]
        print(f"\n  Warp-uniform speedups: {[f'{s:.3f}x' for s in speedups]}")
        print(f"     mean={np.mean(speedups):.3f}x min={min(speedups):.3f}x max={max(speedups):.3f}x")

    print("=" * 80)

    # ---- Save JSONL ----
    jsonl_path = Path("/tmp/triton-benchmark-v2.jsonl")
    with open(jsonl_path, "w") as f:
        for r in all_results:
            f.write(json.dumps(r) + "\n")
    print(f"\nRaw data (JSONL): {jsonl_path}")

    # JSON summary
    json_path = Path("/tmp/triton-benchmark-v2-summary.json")
    with open(json_path, "w") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": gpu_name,
            "triton": triton.__version__,
            "torch": torch.__version__,
            "block_size": BLOCK,
            "l2_flush": True,
            "results": all_results,
        }, f, indent=2)
    print(f"Summary (JSON): {json_path}")


if __name__ == "__main__":
    main()
