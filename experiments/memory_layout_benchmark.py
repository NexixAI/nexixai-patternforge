#!/usr/bin/env python3
"""
Memory Layout Benchmark: Core Theory Test

Same neighbor sum computation, same kernel logic, different data layouts.
Tests whether knowing the access pattern topology enables choosing a
memory layout that produces measurable speedup.

This is the first test of the geometric modeler's value proposition:
the compiler can't choose the optimal layout because it doesn't
understand the access pattern topology. The framework can.

Layouts tested:
  1. Row-major (standard)
  2. Column-major (transposed)
  3. Tiled/blocked (32x32 blocks contiguous in memory)
  4. Z-order / Morton curve (space-filling curve preserving 2D locality)

Run: CUDA_VISIBLE_DEVICES=0 python3 memory_layout_benchmark.py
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
# Layout conversion utilities
# ============================================================

def to_row_major(grid_2d):
    """Standard row-major. Already the default."""
    return grid_2d.contiguous()


def to_col_major(grid_2d):
    """Column-major: transpose so columns are contiguous."""
    return grid_2d.t().contiguous().t()


def morton_encode_2d(x, y):
    """Interleave bits of x and y for Z-order curve."""
    def spread(v):
        v = np.int64(v)
        v = (v | (v << 16)) & 0x0000FFFF0000FFFF
        v = (v | (v << 8))  & 0x00FF00FF00FF00FF
        v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0F
        v = (v | (v << 2))  & 0x3333333333333333
        v = (v | (v << 1))  & 0x5555555555555555
        return v
    return spread(x) | (spread(y) << 1)


def to_morton(grid_2d):
    """Z-order (Morton curve) layout. Preserves 2D locality in 1D memory."""
    N = grid_2d.shape[0]
    device = grid_2d.device
    # Build Morton index mapping on CPU
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    morton_idx = morton_encode_2d(ii.ravel(), jj.ravel())
    # Sort by Morton index to get the permutation
    perm = np.argsort(morton_idx)
    inv_perm = np.argsort(perm)
    # Flatten, reorder, store
    flat = grid_2d.reshape(-1)
    reordered = flat[torch.from_numpy(inv_perm.copy()).to(device).long()]
    return reordered, torch.from_numpy(perm.copy()).to(device).long(), torch.from_numpy(inv_perm.copy()).to(device).long()


def to_tiled(grid_2d, tile_size=32):
    """Tiled layout: store TxT blocks contiguously."""
    N = grid_2d.shape[0]
    device = grid_2d.device
    assert N % tile_size == 0
    tiles_per_dim = N // tile_size
    # Reshape into tiles: (tiles_i, tile_h, tiles_j, tile_w) -> (tiles_i, tiles_j, tile_h, tile_w)
    tiled = grid_2d.reshape(tiles_per_dim, tile_size, tiles_per_dim, tile_size)
    tiled = tiled.permute(0, 2, 1, 3).contiguous()
    return tiled.reshape(-1)


def tiled_index(i, j, N, T):
    """Convert (i,j) to tiled layout flat index."""
    tile_i = i // T
    tile_j = j // T
    local_i = i % T
    local_j = j % T
    tiles_per_row = N // T
    return (tile_i * tiles_per_row + tile_j) * (T * T) + local_i * T + local_j


# ============================================================
# Triton Kernels for each layout
# ============================================================

@triton.jit
def neighbor_row_major(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """Standard row-major neighbor sum with modulo boundaries."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    up_i    = (i - 1 + N) % N
    down_i  = (i + 1) % N
    left_j  = (j - 1 + N) % N
    right_j = (j + 1) % N

    # Row-major: index = i * N + j
    result = (tl.load(grid_ptr + up_i * N + j, mask=mask) +
              tl.load(grid_ptr + down_i * N + j, mask=mask) +
              tl.load(grid_ptr + i * N + left_j, mask=mask) +
              tl.load(grid_ptr + i * N + right_j, mask=mask))
    tl.store(out_ptr + i * N + j, result, mask=mask)


@triton.jit
def neighbor_col_major(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """Column-major neighbor sum."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    up_i    = (i - 1 + N) % N
    down_i  = (i + 1) % N
    left_j  = (j - 1 + N) % N
    right_j = (j + 1) % N

    # Column-major: index = j * N + i
    result = (tl.load(grid_ptr + j * N + up_i, mask=mask) +
              tl.load(grid_ptr + j * N + down_i, mask=mask) +
              tl.load(grid_ptr + left_j * N + i, mask=mask) +
              tl.load(grid_ptr + right_j * N + i, mask=mask))
    tl.store(out_ptr + j * N + i, result, mask=mask)


@triton.jit
def neighbor_tiled_layout(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr,
):
    """Tiled layout neighbor sum. Data stored as TILExTILE blocks contiguous."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    tpr = N // TILE
    T2 = TILE * TILE

    up_i    = (i - 1 + N) % N
    down_i  = (i + 1) % N
    left_j  = (j - 1 + N) % N
    right_j = (j + 1) % N

    # Inline tiled index computation
    center = (i // TILE * tpr + j // TILE) * T2 + (i % TILE) * TILE + (j % TILE)
    idx_up = (up_i // TILE * tpr + j // TILE) * T2 + (up_i % TILE) * TILE + (j % TILE)
    idx_dn = (down_i // TILE * tpr + j // TILE) * T2 + (down_i % TILE) * TILE + (j % TILE)
    idx_lt = (i // TILE * tpr + left_j // TILE) * T2 + (i % TILE) * TILE + (left_j % TILE)
    idx_rt = (i // TILE * tpr + right_j // TILE) * T2 + (i % TILE) * TILE + (right_j % TILE)

    result = (tl.load(grid_ptr + idx_up, mask=mask) +
              tl.load(grid_ptr + idx_dn, mask=mask) +
              tl.load(grid_ptr + idx_lt, mask=mask) +
              tl.load(grid_ptr + idx_rt, mask=mask))
    tl.store(out_ptr + center, result, mask=mask)


@triton.jit
def neighbor_morton(
    grid_ptr, out_ptr, perm_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """Morton/Z-order layout via precomputed permutation table."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    i = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None]
    j = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :]
    mask = (i < N) & (j < N)

    up_i    = (i - 1 + N) % N
    down_i  = (i + 1) % N
    left_j  = (j - 1 + N) % N
    right_j = (j + 1) % N

    # Morton index via inline lookup
    idx_center = tl.load(perm_ptr + i * N + j, mask=mask)
    idx_up = tl.load(perm_ptr + up_i * N + j, mask=mask)
    idx_dn = tl.load(perm_ptr + down_i * N + j, mask=mask)
    idx_lt = tl.load(perm_ptr + i * N + left_j, mask=mask)
    idx_rt = tl.load(perm_ptr + i * N + right_j, mask=mask)

    result = (tl.load(grid_ptr + idx_up, mask=mask) +
              tl.load(grid_ptr + idx_dn, mask=mask) +
              tl.load(grid_ptr + idx_lt, mask=mask) +
              tl.load(grid_ptr + idx_rt, mask=mask))
    tl.store(out_ptr + idx_center, result, mask=mask)


# ============================================================
# 3D layouts and kernels
# ============================================================

@triton.jit
def neighbor_3d_row_major(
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

    result = (
        tl.load(grid_ptr + ((ii-1+N)%N)*N2 + jj*N + kk, mask=mask) +
        tl.load(grid_ptr + ((ii+1)%N)*N2 + jj*N + kk, mask=mask) +
        tl.load(grid_ptr + ii*N2 + ((jj-1+N)%N)*N + kk, mask=mask) +
        tl.load(grid_ptr + ii*N2 + ((jj+1)%N)*N + kk, mask=mask) +
        tl.load(grid_ptr + ii*N2 + jj*N + ((kk-1+N)%N), mask=mask) +
        tl.load(grid_ptr + ii*N2 + jj*N + ((kk+1)%N), mask=mask)
    )
    tl.store(out_ptr + ii*N2 + jj*N + kk, result, mask=mask)


@triton.jit
def neighbor_3d_kji_order(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """3D neighbor sum with data stored in k-j-i order (reversed)."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N

    # k-j-i order inline: index = k * N^2 + j * N + i
    center = kk * N2 + jj * N + ii
    result = (
        tl.load(grid_ptr + kk * N2 + jj * N + ((ii-1+N)%N), mask=mask) +
        tl.load(grid_ptr + kk * N2 + jj * N + ((ii+1)%N), mask=mask) +
        tl.load(grid_ptr + kk * N2 + ((jj-1+N)%N) * N + ii, mask=mask) +
        tl.load(grid_ptr + kk * N2 + ((jj+1)%N) * N + ii, mask=mask) +
        tl.load(grid_ptr + ((kk-1+N)%N) * N2 + jj * N + ii, mask=mask) +
        tl.load(grid_ptr + ((kk+1)%N) * N2 + jj * N + ii, mask=mask)
    )
    tl.store(out_ptr + center, result, mask=mask)


@triton.jit
def neighbor_3d_ikj_order(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """3D neighbor sum with data stored in i-k-j order."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N

    # i-k-j order: index = i * N^2 + k * N + j
    center = ii * N2 + kk * N + jj
    result = (
        tl.load(grid_ptr + ((ii-1+N)%N) * N2 + kk * N + jj, mask=mask) +
        tl.load(grid_ptr + ((ii+1)%N) * N2 + kk * N + jj, mask=mask) +
        tl.load(grid_ptr + ii * N2 + kk * N + ((jj-1+N)%N), mask=mask) +
        tl.load(grid_ptr + ii * N2 + kk * N + ((jj+1)%N), mask=mask) +
        tl.load(grid_ptr + ii * N2 + ((kk-1+N)%N) * N + jj, mask=mask) +
        tl.load(grid_ptr + ii * N2 + ((kk+1)%N) * N + jj, mask=mask)
    )
    tl.store(out_ptr + center, result, mask=mask)


@triton.jit
def neighbor_3d_jki_order(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """3D neighbor sum with data stored in j-k-i order."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N

    # j-k-i order: index = j * N^2 + k * N + i
    center = jj * N2 + kk * N + ii
    result = (
        tl.load(grid_ptr + jj * N2 + kk * N + ((ii-1+N)%N), mask=mask) +
        tl.load(grid_ptr + jj * N2 + kk * N + ((ii+1)%N), mask=mask) +
        tl.load(grid_ptr + ((jj-1+N)%N) * N2 + kk * N + ii, mask=mask) +
        tl.load(grid_ptr + ((jj+1)%N) * N2 + kk * N + ii, mask=mask) +
        tl.load(grid_ptr + jj * N2 + ((kk-1+N)%N) * N + ii, mask=mask) +
        tl.load(grid_ptr + jj * N2 + ((kk+1)%N) * N + ii, mask=mask)
    )
    tl.store(out_ptr + center, result, mask=mask)


@triton.jit
def neighbor_3d_tiled(
    grid_ptr, out_ptr,
    N: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr,
):
    """3D neighbor sum with tiled layout: TxTxT blocks contiguous."""
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_k = tl.program_id(2)
    ii = (pid_i * BLOCK + tl.arange(0, BLOCK))[:, None, None]
    jj = (pid_j * BLOCK + tl.arange(0, BLOCK))[None, :, None]
    kk = (pid_k * BLOCK + tl.arange(0, BLOCK))[None, None, :]
    mask = (ii < N) & (jj < N) & (kk < N)

    tpr = N // TILE
    T2 = TILE * TILE
    T3 = T2 * TILE

    tpr2 = tpr * tpr

    up = (ii-1+N)%N
    dn = (ii+1)%N
    lt = (jj-1+N)%N
    rt = (jj+1)%N
    fr = (kk-1+N)%N
    bk = (kk+1)%N

    # Inline 3D tiled index
    center = (ii//TILE*tpr2 + jj//TILE*tpr + kk//TILE)*T3 + (ii%TILE)*T2 + (jj%TILE)*TILE + (kk%TILE)

    result = (
        tl.load(grid_ptr + (up//TILE*tpr2 + jj//TILE*tpr + kk//TILE)*T3 + (up%TILE)*T2 + (jj%TILE)*TILE + (kk%TILE), mask=mask) +
        tl.load(grid_ptr + (dn//TILE*tpr2 + jj//TILE*tpr + kk//TILE)*T3 + (dn%TILE)*T2 + (jj%TILE)*TILE + (kk%TILE), mask=mask) +
        tl.load(grid_ptr + (ii//TILE*tpr2 + lt//TILE*tpr + kk//TILE)*T3 + (ii%TILE)*T2 + (lt%TILE)*TILE + (kk%TILE), mask=mask) +
        tl.load(grid_ptr + (ii//TILE*tpr2 + rt//TILE*tpr + kk//TILE)*T3 + (ii%TILE)*T2 + (rt%TILE)*TILE + (kk%TILE), mask=mask) +
        tl.load(grid_ptr + (ii//TILE*tpr2 + jj//TILE*tpr + fr//TILE)*T3 + (ii%TILE)*T2 + (jj%TILE)*TILE + (fr%TILE), mask=mask) +
        tl.load(grid_ptr + (ii//TILE*tpr2 + jj//TILE*tpr + bk//TILE)*T3 + (ii%TILE)*T2 + (jj%TILE)*TILE + (bk%TILE), mask=mask)
    )
    tl.store(out_ptr + center, result, mask=mask)


# ============================================================
# Benchmark infrastructure
# ============================================================

def flush_l2(device):
    buf = torch.empty(8 * 1024 * 1024, dtype=torch.float32, device=device)
    buf.fill_(0)
    torch.cuda.synchronize()
    del buf


def get_gpu_state():
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.current.sm",
         "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True
    )
    parts = [x.strip() for x in smi.stdout.strip().split(",")]
    return {"temp_c": int(parts[0]), "power_w": float(parts[1]), "sm_mhz": int(parts[2])}


def bench(name, launch_fn, warmup=50, iters=300):
    """Generic benchmark. launch_fn() runs one kernel invocation."""
    for _ in range(warmup):
        launch_fn()
    torch.cuda.synchronize()

    latencies = []
    device = torch.device("cuda:0")
    for _ in range(iters):
        flush_l2(device)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        launch_fn()
        e.record()
        torch.cuda.synchronize()
        latencies.append(s.elapsed_time(e))

    arr = np.array(latencies)
    gpu = get_gpu_state()

    return {
        "layout": name,
        "mean_ms": round(float(np.mean(arr)), 5),
        "std_ms": round(float(np.std(arr)), 5),
        "median_ms": round(float(np.median(arr)), 5),
        "p5_ms": round(float(np.percentile(arr, 5)), 5),
        "p95_ms": round(float(np.percentile(arr, 95)), 5),
        "gpu_temp_c": gpu["temp_c"],
        "gpu_power_w": gpu["power_w"],
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    print("=" * 80)
    print("MEMORY LAYOUT BENCHMARK")
    print("Core Theory Test: Does topology-aware layout beat default layout?")
    print("=" * 80)
    print(f"GPU: {gpu_name}")
    print(f"Triton: {triton.__version__}")
    print(f"300 iters per measurement, L2 flush between each")
    print("=" * 80)

    all_results = []
    BLOCK = 32
    TILE = 32

    # ============ 2D ============
    print("\n--- 2D Memory Layout Comparison ---")
    print(f"{'N':<8} {'Layout':<20} {'Mean ms':<12} {'Std':<10} {'vs Row-Major':<12}")
    print("-" * 62)

    for N in [256, 512, 1024, 2048]:
        grid_2d = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
        gc = N // BLOCK

        # Row-major (baseline)
        rm_data = to_row_major(grid_2d)
        rm_out = torch.empty_like(rm_data)
        r_rm = bench("row_major", lambda: neighbor_row_major[(gc,gc)](rm_data, rm_out, N=N, BLOCK=BLOCK))
        r_rm["N"] = N
        r_rm["ndim"] = 2
        print(f"{N:<8} {'row_major':<20} {r_rm['mean_ms']:<12} {r_rm['std_ms']:<10} {'(baseline)':<12}")

        # Column-major
        cm_flat = grid_2d.t().contiguous().reshape(-1)
        cm_out = torch.empty(N*N, device=device, dtype=torch.float32)
        r_cm = bench("col_major", lambda: neighbor_col_major[(gc,gc)](cm_flat, cm_out, N=N, BLOCK=BLOCK))
        r_cm["N"] = N
        r_cm["ndim"] = 2
        sp_cm = r_rm["mean_ms"] / r_cm["mean_ms"]
        print(f"{'':.<8} {'col_major':<20} {r_cm['mean_ms']:<12} {r_cm['std_ms']:<10} {sp_cm:.3f}x")

        # Tiled layout
        tiled_data = to_tiled(grid_2d, TILE)
        tiled_out = torch.empty_like(tiled_data)
        r_tiled = bench("tiled_32x32", lambda: neighbor_tiled_layout[(gc,gc)](tiled_data, tiled_out, N=N, BLOCK=BLOCK, TILE=TILE))
        r_tiled["N"] = N
        r_tiled["ndim"] = 2
        sp_tiled = r_rm["mean_ms"] / r_tiled["mean_ms"]
        print(f"{'':.<8} {'tiled_32x32':<20} {r_tiled['mean_ms']:<12} {r_tiled['std_ms']:<10} {sp_tiled:.3f}x")

        # Morton/Z-order
        morton_data, perm, inv_perm = to_morton(grid_2d)
        morton_out = torch.empty_like(morton_data)
        r_morton = bench("morton_z", lambda: neighbor_morton[(gc,gc)](morton_data, morton_out, inv_perm, N=N, BLOCK=BLOCK))
        r_morton["N"] = N
        r_morton["ndim"] = 2
        sp_morton = r_rm["mean_ms"] / r_morton["mean_ms"]
        print(f"{'':.<8} {'morton_z':<20} {r_morton['mean_ms']:<12} {r_morton['std_ms']:<10} {sp_morton:.3f}x")

        all_results.extend([r_rm, r_cm, r_tiled, r_morton])

        del grid_2d, rm_data, rm_out, cm_flat, cm_out, tiled_data, tiled_out
        del morton_data, morton_out, perm, inv_perm
        torch.cuda.empty_cache()
        print()

    # ============ 3D ============
    print("--- 3D Memory Layout Comparison ---")
    print(f"6 possible dimension orderings for 3D face-adjacent access")
    print(f"{'N':<8} {'Layout':<20} {'Mean ms':<12} {'Std':<10} {'vs ijk':<12}")
    print("-" * 62)

    for N in [32, 64, 128]:
        grid_3d = torch.randint(0, 2, (N, N, N), device=device, dtype=torch.float32) * 2 - 1
        gc = N // BLOCK
        if gc == 0:
            gc = 1
        BK = min(BLOCK, N)

        # Standard i-j-k order (baseline)
        ijk_data = grid_3d.contiguous().reshape(-1)
        ijk_out = torch.empty_like(ijk_data)
        r_ijk = bench("ijk_order", lambda: neighbor_3d_row_major[(gc,gc,gc)](ijk_data, ijk_out, N=N, BLOCK=BK))
        r_ijk["N"] = N
        r_ijk["ndim"] = 3
        print(f"{N}^3{'':.<4} {'ijk (baseline)':<20} {r_ijk['mean_ms']:<12} {r_ijk['std_ms']:<10} {'1.000x':<12}")

        # k-j-i order (fully reversed)
        kji_data = grid_3d.permute(2, 1, 0).contiguous().reshape(-1)
        kji_out = torch.empty_like(kji_data)
        r_kji = bench("kji_order", lambda: neighbor_3d_kji_order[(gc,gc,gc)](kji_data, kji_out, N=N, BLOCK=BK))
        r_kji["N"] = N
        r_kji["ndim"] = 3
        sp_kji = r_ijk["mean_ms"] / r_kji["mean_ms"]
        print(f"{'':.<8} {'kji_order':<20} {r_kji['mean_ms']:<12} {r_kji['std_ms']:<10} {sp_kji:.3f}x")

        # i-k-j order (swap j and k)
        ikj_data = grid_3d.permute(0, 2, 1).contiguous().reshape(-1)
        ikj_out = torch.empty_like(ikj_data)
        r_ikj = bench("ikj_order", lambda: neighbor_3d_ikj_order[(gc,gc,gc)](ikj_data, ikj_out, N=N, BLOCK=BK))
        r_ikj["N"] = N
        r_ikj["ndim"] = 3
        sp_ikj = r_ijk["mean_ms"] / r_ikj["mean_ms"]
        print(f"{'':.<8} {'ikj_order':<20} {r_ikj['mean_ms']:<12} {r_ikj['std_ms']:<10} {sp_ikj:.3f}x")

        # j-k-i order
        jki_data = grid_3d.permute(1, 2, 0).contiguous().reshape(-1)
        jki_out = torch.empty_like(jki_data)
        r_jki = bench("jki_order", lambda: neighbor_3d_jki_order[(gc,gc,gc)](jki_data, jki_out, N=N, BLOCK=BK))
        r_jki["N"] = N
        r_jki["ndim"] = 3
        sp_jki = r_ijk["mean_ms"] / r_jki["mean_ms"]
        print(f"{'':.<8} {'jki_order':<20} {r_jki['mean_ms']:<12} {r_jki['std_ms']:<10} {sp_jki:.3f}x")

        # 3D tiled
        if N >= TILE:
            tiled_3d = grid_3d.reshape(N//TILE, TILE, N//TILE, TILE, N//TILE, TILE)
            tiled_3d = tiled_3d.permute(0, 2, 4, 1, 3, 5).contiguous().reshape(-1)
            tiled_3d_out = torch.empty_like(tiled_3d)
            r_t3d = bench("tiled_32^3", lambda: neighbor_3d_tiled[(gc,gc,gc)](tiled_3d, tiled_3d_out, N=N, BLOCK=BK, TILE=TILE))
            r_t3d["N"] = N
            r_t3d["ndim"] = 3
            sp_t3d = r_ijk["mean_ms"] / r_t3d["mean_ms"]
            print(f"{'':.<8} {'tiled_32^3':<20} {r_t3d['mean_ms']:<12} {r_t3d['std_ms']:<10} {sp_t3d:.3f}x")
            all_results.append(r_t3d)

        all_results.extend([r_ijk, r_kji, r_ikj, r_jki])

        del grid_3d, ijk_data, ijk_out, kji_data, kji_out, ikj_data, ikj_out, jki_data, jki_out
        torch.cuda.empty_cache()
        print()

    # ============ Summary ============
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print()
    print("If layout choice produces meaningful speedup (>1.1x), it validates")
    print("the core theory: knowing the access pattern topology enables memory")
    print("layout optimization that the compiler cannot derive on its own.")
    print()
    print("If all layouts perform similarly, the GPU memory subsystem is")
    print("insensitive to layout at these sizes (L2 cache absorbs the")
    print("access pattern differences).")
    print("=" * 80)

    path = Path("/tmp/memory-layout-results.json")
    with open(path, "w") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": gpu_name,
            "results": all_results,
        }, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
