#!/usr/bin/env python3
"""
Clamped Boundary Validation

All previous experiments used periodic boundaries. The code generator
claims to support clamped boundaries. This validates:
1. Correctness: clamped kernel matches numpy reference
2. Performance: does the layout effect hold for clamped boundaries?

Run: CUDA_VISIBLE_DEVICES=0 python3 clamped_boundary_benchmark.py
"""

import json
import time
import subprocess
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
import numpy as np


# ============================================================
# Clamped boundary kernels
# ============================================================

@triton.jit
def neighbor_2d_clamped_ij(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """2D clamped boundary, ij layout (i slowest, j fastest)."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    # Clamped: clamp to [0, N-1]
    up_i    = tl.maximum(i - 1, 0)
    down_i  = tl.minimum(i + 1, N - 1)
    left_j  = tl.maximum(j - 1, 0)
    right_j = tl.minimum(j + 1, N - 1)

    # ij layout: index = i * N + j
    result = (tl.load(grid_ptr + up_i * N + j, mask=mask) +
              tl.load(grid_ptr + down_i * N + j, mask=mask) +
              tl.load(grid_ptr + i * N + left_j, mask=mask) +
              tl.load(grid_ptr + i * N + right_j, mask=mask))
    tl.store(out_ptr + i * N + j, result, mask=mask)


@triton.jit
def neighbor_2d_clamped_ji(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """2D clamped boundary, ji layout (j slowest, i fastest)."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    up_i    = tl.maximum(i - 1, 0)
    down_i  = tl.minimum(i + 1, N - 1)
    left_j  = tl.maximum(j - 1, 0)
    right_j = tl.minimum(j + 1, N - 1)

    # ji layout: index = j * N + i
    result = (tl.load(grid_ptr + j * N + up_i, mask=mask) +
              tl.load(grid_ptr + j * N + down_i, mask=mask) +
              tl.load(grid_ptr + left_j * N + i, mask=mask) +
              tl.load(grid_ptr + right_j * N + i, mask=mask))
    tl.store(out_ptr + j * N + i, result, mask=mask)


# 3D clamped

@triton.jit
def neighbor_3d_clamped_ijk(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """3D clamped, ijk layout."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N

    result = (
        tl.load(grid_ptr + tl.maximum(ii-1, 0)*N2 + jj*N + kk, mask=mask) +
        tl.load(grid_ptr + tl.minimum(ii+1, N-1)*N2 + jj*N + kk, mask=mask) +
        tl.load(grid_ptr + ii*N2 + tl.maximum(jj-1, 0)*N + kk, mask=mask) +
        tl.load(grid_ptr + ii*N2 + tl.minimum(jj+1, N-1)*N + kk, mask=mask) +
        tl.load(grid_ptr + ii*N2 + jj*N + tl.maximum(kk-1, 0), mask=mask) +
        tl.load(grid_ptr + ii*N2 + jj*N + tl.minimum(kk+1, N-1), mask=mask)
    )
    tl.store(out_ptr + ii*N2 + jj*N + kk, result, mask=mask)


@triton.jit
def neighbor_3d_clamped_kji(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """3D clamped, kji layout (i fastest)."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N

    # kji: index = k * N^2 + j * N + i
    center = kk * N2 + jj * N + ii
    result = (
        tl.load(grid_ptr + kk*N2 + jj*N + tl.maximum(ii-1, 0), mask=mask) +
        tl.load(grid_ptr + kk*N2 + jj*N + tl.minimum(ii+1, N-1), mask=mask) +
        tl.load(grid_ptr + kk*N2 + tl.maximum(jj-1, 0)*N + ii, mask=mask) +
        tl.load(grid_ptr + kk*N2 + tl.minimum(jj+1, N-1)*N + ii, mask=mask) +
        tl.load(grid_ptr + tl.maximum(kk-1, 0)*N2 + jj*N + ii, mask=mask) +
        tl.load(grid_ptr + tl.minimum(kk+1, N-1)*N2 + jj*N + ii, mask=mask)
    )
    tl.store(out_ptr + center, result, mask=mask)


# ============================================================
# Reference implementation for correctness
# ============================================================

def numpy_clamped_2d(grid, N):
    out = np.zeros_like(grid)
    for i in range(N):
        for j in range(N):
            up    = max(i-1, 0)
            down  = min(i+1, N-1)
            left  = max(j-1, 0)
            right = min(j+1, N-1)
            out[i, j] = grid[up, j] + grid[down, j] + grid[i, left] + grid[i, right]
    return out


def numpy_clamped_3d(grid, N):
    out = np.zeros_like(grid)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                out[i,j,k] = (grid[max(i-1,0),j,k] + grid[min(i+1,N-1),j,k] +
                               grid[i,max(j-1,0),k] + grid[i,min(j+1,N-1),k] +
                               grid[i,j,max(k-1,0)] + grid[i,j,min(k+1,N-1)])
    return out


# ============================================================
# Benchmark
# ============================================================

def flush_l2(device):
    buf = torch.empty(8 * 1024 * 1024, dtype=torch.float32, device=device)
    buf.fill_(0)
    torch.cuda.synchronize()
    del buf


def get_gpu_state():
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw",
         "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True
    )
    parts = [x.strip() for x in smi.stdout.strip().split(",")]
    return {"temp_c": int(parts[0]), "power_w": float(parts[1])}


def bench(name, kernel, grid, out, N, block, ndim, device, warmup=30, iters=200):
    if ndim == 2:
        gc = N // block
        grid_dim = (gc, gc)
    else:
        gc = N // block
        grid_dim = (gc, gc, gc)

    for _ in range(warmup):
        kernel[grid_dim](grid, out, N=N, BLOCK=block)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(iters):
        flush_l2(device)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        kernel[grid_dim](grid, out, N=N, BLOCK=block)
        e.record()
        torch.cuda.synchronize()
        latencies.append(s.elapsed_time(e))

    arr = np.array(latencies)
    gpu = get_gpu_state()

    return {
        "name": name,
        "mean_ms": round(float(np.mean(arr)), 5),
        "std_ms": round(float(np.std(arr)), 5),
        "gpu_temp_c": gpu["temp_c"],
        "gpu_power_w": gpu["power_w"],
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    BLOCK = 32

    print("=" * 70)
    print("CLAMPED BOUNDARY VALIDATION")
    print(f"GPU: {gpu_name}")
    print("=" * 70)

    # ---- Correctness ----
    print("\n--- Correctness Check ---")

    # 2D
    N = 32
    grid_np = np.random.choice([-1, 1], (N, N)).astype(np.float32)
    ref_2d = numpy_clamped_2d(grid_np, N)

    grid_t = torch.from_numpy(grid_np.copy()).to(device)
    out_ij = torch.empty(N*N, device=device, dtype=torch.float32)
    gc = N // BLOCK
    neighbor_2d_clamped_ij[(gc,gc)](grid_t.reshape(-1), out_ij, N=N, BLOCK=BLOCK)
    torch.cuda.synchronize()
    match_2d = np.allclose(ref_2d.ravel(), out_ij.cpu().numpy(), atol=1e-5)
    print(f"2D clamped ij correctness: {match_2d} (max diff: {np.max(np.abs(ref_2d.ravel() - out_ij.cpu().numpy())):.6f})")

    # 2D ji layout
    grid_ji = grid_np.T.copy()  # transpose for ji layout
    grid_t_ji = torch.from_numpy(grid_ji).reshape(-1).to(device)
    out_ji = torch.empty(N*N, device=device, dtype=torch.float32)
    neighbor_2d_clamped_ji[(gc,gc)](grid_t_ji, out_ji, N=N, BLOCK=BLOCK)
    torch.cuda.synchronize()
    # Output is in ji layout, transpose back
    out_ji_np = out_ji.cpu().numpy().reshape(N, N).T
    match_2d_ji = np.allclose(ref_2d, out_ji_np, atol=1e-5)
    print(f"2D clamped ji correctness: {match_2d_ji}")

    # 3D
    N3 = 16
    grid_3d_np = np.random.choice([-1, 1], (N3, N3, N3)).astype(np.float32)
    ref_3d = numpy_clamped_3d(grid_3d_np, N3)

    grid_3d_t = torch.from_numpy(grid_3d_np.copy()).reshape(-1).to(device)
    out_3d_ijk = torch.empty(N3**3, device=device, dtype=torch.float32)
    gc3 = N3 // min(BLOCK, N3)
    BK = min(BLOCK, N3)
    neighbor_3d_clamped_ijk[(gc3,gc3,gc3)](grid_3d_t, out_3d_ijk, N=N3, BLOCK=BK)
    torch.cuda.synchronize()
    match_3d = np.allclose(ref_3d.ravel(), out_3d_ijk.cpu().numpy(), atol=1e-5)
    print(f"3D clamped ijk correctness: {match_3d}")

    # 3D kji
    grid_3d_kji = grid_3d_np.transpose(2, 1, 0).copy()
    grid_3d_kji_t = torch.from_numpy(grid_3d_kji).reshape(-1).to(device)
    out_3d_kji = torch.empty(N3**3, device=device, dtype=torch.float32)
    neighbor_3d_clamped_kji[(gc3,gc3,gc3)](grid_3d_kji_t, out_3d_kji, N=N3, BLOCK=BK)
    torch.cuda.synchronize()
    out_3d_kji_np = out_3d_kji.cpu().numpy().reshape(N3, N3, N3).transpose(2, 1, 0)
    match_3d_kji = np.allclose(ref_3d, out_3d_kji_np, atol=1e-5)
    print(f"3D clamped kji correctness: {match_3d_kji}")

    # ---- Performance: layout effect with clamped ----
    print("\n--- 2D Clamped: Layout Effect ---")
    print(f"{'N':<8} {'ij (default)':<14} {'ji (optimal)':<14} {'Speedup':<10}")
    print("-" * 46)

    all_results = []
    for N in [256, 512, 1024, 2048]:
        gc = N // BLOCK
        grid = torch.randint(0, 2, (N*N,), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        r_ij = bench("ij", neighbor_2d_clamped_ij, grid.clone(), out.clone(), N, BLOCK, 2, device)
        r_ji = bench("ji", neighbor_2d_clamped_ji, grid.clone(), out.clone(), N, BLOCK, 2, device)
        sp = r_ij["mean_ms"] / r_ji["mean_ms"]
        print(f"{N:<8} {r_ij['mean_ms']:<14} {r_ji['mean_ms']:<14} {sp:.3f}x")
        r_ji["speedup"] = round(sp, 4)
        r_ij["N"] = N; r_ij["ndim"] = 2; r_ij["boundary"] = "clamped"
        r_ji["N"] = N; r_ji["ndim"] = 2; r_ji["boundary"] = "clamped"
        all_results.extend([r_ij, r_ji])
        del grid, out; torch.cuda.empty_cache()

    print("\n--- 3D Clamped: Layout Effect ---")
    print(f"{'N':<8} {'ijk (default)':<14} {'kji (optimal)':<14} {'Speedup':<10}")
    print("-" * 46)

    for N in [32, 64, 128]:
        BK = min(BLOCK, N)
        gc = N // BK
        grid = torch.randint(0, 2, (N**3,), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        r_ijk = bench("ijk", neighbor_3d_clamped_ijk, grid.clone(), out.clone(), N, BK, 3, device)
        r_kji = bench("kji", neighbor_3d_clamped_kji, grid.clone(), out.clone(), N, BK, 3, device)
        sp = r_ijk["mean_ms"] / r_kji["mean_ms"]
        print(f"{N}^3{'':.<4} {r_ijk['mean_ms']:<14} {r_kji['mean_ms']:<14} {sp:.3f}x")
        r_kji["speedup"] = round(sp, 4)
        r_ijk["N"] = N; r_ijk["ndim"] = 3; r_ijk["boundary"] = "clamped"
        r_kji["N"] = N; r_kji["ndim"] = 3; r_kji["boundary"] = "clamped"
        all_results.extend([r_ijk, r_kji])
        del grid, out; torch.cuda.empty_cache()

    # Summary
    print()
    print("=" * 70)
    print("SUMMARY: Clamped vs Periodic layout effect")
    print("=" * 70)
    print("If clamped speedups are similar to periodic, the layout optimization")
    print("is robust across boundary types. If different, boundary type affects")
    print("the optimization and the framework needs to account for it.")
    print("=" * 70)

    path = Path("/tmp/clamped-benchmark-results.json")
    with open(path, "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "gpu": gpu_name, "results": all_results,
                    "correctness": {"2d_ij": match_2d, "2d_ji": match_2d_ji,
                                    "3d_ijk": match_3d, "3d_kji": match_3d_kji}}, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
