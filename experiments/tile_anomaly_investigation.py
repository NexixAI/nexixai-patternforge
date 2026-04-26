#!/usr/bin/env python3
"""
Tile Size Anomaly Investigation

v1 showed 2.472x speedup at tile size 128x128 on 2D N=512.
This experiment investigates why.

Hypotheses:
  H1: Register pressure - branch kernel uses more registers at large tiles,
      reducing occupancy. Modulo has simpler expression, fewer registers.
  H2: Launch config - 512/128 = 4 blocks. Severe SM underutilization.
      Maybe one kernel handles underutilization better.
  H3: Memory coalescing - at large tiles, boundary access patterns differ
      in how well they coalesce.
  H4: It was noise in v1 and doesn't reproduce.

Experiments:
  1. Reproduce: tile 128 on N=512, many iterations
  2. Tile sweep: 16 to 256 on N=512 (fine-grained)
  3. Lattice size sweep at tile 128: N=128,256,512,1024,2048
  4. Register/occupancy comparison via kernel attributes

Run: CUDA_VISIBLE_DEVICES=0 python3 tile_anomaly_investigation.py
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


# Same kernels as v1/v2 for consistency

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


def bench(name, kernel, grid, out, N, block, device, warmup=50, iters=500):
    gc = N // block
    grid_dim = (gc, gc)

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
    sites = N * N
    bw = (sites * 5 * 4 / (np.mean(arr) / 1000)) / 1e9

    return {
        "kernel": name, "N": N, "block": block,
        "blocks_launched": gc * gc,
        "tile_bytes": block * block * 4,
        "mean_ms": round(float(np.mean(arr)), 5),
        "std_ms": round(float(np.std(arr)), 5),
        "median_ms": round(float(np.median(arr)), 5),
        "p5_ms": round(float(np.percentile(arr, 5)), 5),
        "p95_ms": round(float(np.percentile(arr, 95)), 5),
        "bandwidth_gbs": round(bw, 2),
        "gpu_temp_c": gpu["temp_c"],
        "gpu_power_w": gpu["power_w"],
        "gpu_sm_mhz": gpu["sm_mhz"],
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    print("=" * 80)
    print("TILE SIZE ANOMALY INVESTIGATION")
    print(f"GPU: {gpu_name}")
    print(f"Investigating v1 result: 2.472x speedup at tile=128, N=512")
    print(f"500 iterations per measurement, L2 flush between each")
    print("=" * 80)

    all_results = []

    # ---- Experiment 1: Reproduce at tile=128, N=512 ----
    print("\n--- Exp 1: Reproduce (tile=128, N=512, 500 iters) ---")
    N = 512
    block = 128
    grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
    out = torch.empty_like(grid)

    r_b = bench("branch", neighbor_2d_branch, grid.clone(), out.clone(), N, block, device)
    r_m = bench("modulo", neighbor_2d_modulo, grid.clone(), out.clone(), N, block, device)
    sp = r_b["mean_ms"] / r_m["mean_ms"]
    print(f"  Branch: {r_b['mean_ms']:.5f}ms (std={r_b['std_ms']:.5f})")
    print(f"  Modulo: {r_m['mean_ms']:.5f}ms (std={r_m['std_ms']:.5f})")
    print(f"  Speedup: {sp:.3f}x")
    print(f"  Blocks launched: {r_b['blocks_launched']} ({N//block}x{N//block})")
    print(f"  Tile bytes: {r_b['tile_bytes']} ({block}x{block}x4)")
    r_m["speedup"] = round(sp, 4)
    all_results.extend([r_b, r_m])

    del grid, out
    torch.cuda.empty_cache()

    # ---- Experiment 2: Fine-grained tile sweep, N=512 ----
    print("\n--- Exp 2: Tile Sweep (N=512) ---")
    print(f"{'Tile':<8} {'Blocks':<8} {'Branch ms':<12} {'Modulo ms':<12} {'Speedup':<10} {'BW br':<10} {'BW mod':<10}")
    print("-" * 70)

    N = 512
    for block in [16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256]:
        if N % block != 0:
            continue
        grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        r_b = bench("branch", neighbor_2d_branch, grid.clone(), out.clone(), N, block, device, iters=300)
        r_m = bench("modulo", neighbor_2d_modulo, grid.clone(), out.clone(), N, block, device, iters=300)
        sp = r_b["mean_ms"] / r_m["mean_ms"]
        gc = N // block

        print(f"{block}x{block:<4} {gc*gc:<8} {r_b['mean_ms']:<12.5f} {r_m['mean_ms']:<12.5f} {sp:<10.3f} {r_b['bandwidth_gbs']:<10} {r_m['bandwidth_gbs']:<10}")

        r_m["speedup"] = round(sp, 4)
        all_results.extend([r_b, r_m])

        del grid, out
        torch.cuda.empty_cache()

    # ---- Experiment 3: Lattice size sweep at tile=128 ----
    print("\n--- Exp 3: Lattice Size Sweep (tile=128) ---")
    print(f"{'N':<8} {'Blocks':<8} {'Branch ms':<12} {'Modulo ms':<12} {'Speedup':<10}")
    print("-" * 50)

    block = 128
    for N in [128, 256, 512, 1024, 2048, 4096]:
        grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        r_b = bench("branch", neighbor_2d_branch, grid.clone(), out.clone(), N, block, device, iters=200)
        r_m = bench("modulo", neighbor_2d_modulo, grid.clone(), out.clone(), N, block, device, iters=200)
        sp = r_b["mean_ms"] / r_m["mean_ms"]
        gc = N // block

        print(f"{N:<8} {gc*gc:<8} {r_b['mean_ms']:<12.5f} {r_m['mean_ms']:<12.5f} {sp:<10.3f}")

        r_m["speedup"] = round(sp, 4)
        all_results.extend([r_b, r_m])

        del grid, out
        torch.cuda.empty_cache()

    # ---- Experiment 4: Compare at tile=128 vs tile=32, same N ----
    print("\n--- Exp 4: Tile 32 vs 128 Side by Side (N=512) ---")
    N = 512
    grid = torch.randint(0, 2, (N, N), device=device, dtype=torch.float32) * 2 - 1

    for block in [32, 128]:
        out = torch.empty_like(grid)
        r_b = bench("branch", neighbor_2d_branch, grid.clone(), out.clone(), N, block, device, iters=300)
        r_m = bench("modulo", neighbor_2d_modulo, grid.clone(), out.clone(), N, block, device, iters=300)
        sp = r_b["mean_ms"] / r_m["mean_ms"]
        gc = N // block
        print(f"  Tile {block}x{block} ({gc*gc} blocks):")
        print(f"    Branch: {r_b['mean_ms']:.5f}ms  BW={r_b['bandwidth_gbs']} GB/s")
        print(f"    Modulo: {r_m['mean_ms']:.5f}ms  BW={r_m['bandwidth_gbs']} GB/s")
        print(f"    Speedup: {sp:.3f}x")
        print(f"    Power: branch={r_b['gpu_power_w']}W modulo={r_m['gpu_power_w']}W")
        all_results.extend([r_b, r_m])

    print()
    print("=" * 80)
    print("ANALYSIS")
    print("=" * 80)

    # Find the anomaly pattern
    tile128_results = [(r["N"], r["speedup"]) for r in all_results
                       if r.get("speedup") and r["block"] == 128]
    print(f"\nTile=128 speedups across lattice sizes:")
    for n, sp in tile128_results:
        blocks = (n // 128) ** 2
        print(f"  N={n} ({blocks} blocks): {sp:.3f}x")

    print("\nTile sweep speedups (N=512):")
    tile_sweep = [(r["block"], r["speedup"], r["blocks_launched"])
                  for r in all_results
                  if r.get("speedup") and r["N"] == 512]
    for b, sp, bl in tile_sweep:
        print(f"  Tile={b}x{b} ({bl} blocks): {sp:.3f}x")

    print("=" * 80)

    # Save
    path = Path("/tmp/tile-anomaly-results.json")
    with open(path, "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "results": all_results}, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
