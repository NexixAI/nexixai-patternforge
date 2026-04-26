#!/usr/bin/env python3
"""
Clean Layout Benchmark

Re-runs the 3D layout experiment (ijk vs kji) with the clean harness:
- Triton JIT cache cleared between kernel variants
- GPU at idle temp before each kernel
- Per-iteration GPU state recorded
- L2 flushed between iterations

Compares results against the original benchmark to check if
environmental artifacts affected the original numbers.

Run: CUDA_VISIBLE_DEVICES=0 python3 clean_layout_benchmark.py
"""

import json
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from patternforge.bench_harness import CleanBench


@triton.jit
def neighbor_3d_ijk(g, o, N: tl.constexpr, B: tl.constexpr):
    ii = (tl.program_id(0)*B + tl.arange(0, B))[:, None, None]
    jj = (tl.program_id(1)*B + tl.arange(0, B))[None, :, None]
    kk = (tl.program_id(2)*B + tl.arange(0, B))[None, None, :]
    m = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N
    r = (tl.load(g + ((ii-1+N)%N)*N2 + jj*N + kk, mask=m) +
         tl.load(g + ((ii+1)%N)*N2 + jj*N + kk, mask=m) +
         tl.load(g + ii*N2 + ((jj-1+N)%N)*N + kk, mask=m) +
         tl.load(g + ii*N2 + ((jj+1)%N)*N + kk, mask=m) +
         tl.load(g + ii*N2 + jj*N + ((kk-1+N)%N), mask=m) +
         tl.load(g + ii*N2 + jj*N + ((kk+1)%N), mask=m))
    tl.store(o + ii*N2 + jj*N + kk, r, mask=m)


@triton.jit
def neighbor_3d_kji(g, o, N: tl.constexpr, B: tl.constexpr):
    ii = (tl.program_id(0)*B + tl.arange(0, B))[:, None, None]
    jj = (tl.program_id(1)*B + tl.arange(0, B))[None, :, None]
    kk = (tl.program_id(2)*B + tl.arange(0, B))[None, None, :]
    m = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N
    c = kk*N2 + jj*N + ii
    r = (tl.load(g + kk*N2 + jj*N + ((ii-1+N)%N), mask=m) +
         tl.load(g + kk*N2 + jj*N + ((ii+1)%N), mask=m) +
         tl.load(g + kk*N2 + ((jj-1+N)%N)*N + ii, mask=m) +
         tl.load(g + kk*N2 + ((jj+1)%N)*N + ii, mask=m) +
         tl.load(g + ((kk-1+N)%N)*N2 + jj*N + ii, mask=m) +
         tl.load(g + ((kk+1)%N)*N2 + jj*N + ii, mask=m))
    tl.store(o + c, r, mask=m)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    BLOCK = 32

    print("=" * 70)
    print("CLEAN LAYOUT BENCHMARK")
    print("3D ijk vs kji with full environmental isolation")
    print("=" * 70)

    all_results = []

    with CleanBench(device=0, target_idle_temp=45, idle_wait_timeout=120) as bench:

        for N in [32, 64, 128]:
            gc = N // BLOCK

            print(f"\n--- N={N}^3 ---")

            # Create data
            grid_ijk = torch.randint(0, 2, (N**3,), device=device, dtype=torch.float32) * 2 - 1
            grid_kji = grid_ijk.clone()  # same data, different interpretation
            out = torch.empty_like(grid_ijk)

            # Run ijk
            def run_ijk():
                neighbor_3d_ijk[(gc,gc,gc)](grid_ijk, out, N=N, B=BLOCK)

            r_ijk = bench.run("ijk", run_ijk, warmup=50, iters=200)
            print(f"  {r_ijk.summary()}")

            # Cool down and clear cache before kji
            print("  [cooling between variants...]")
            bench._wait_idle_temp()
            bench._clear_triton_cache()

            def run_kji():
                neighbor_3d_kji[(gc,gc,gc)](grid_kji, out, N=N, B=BLOCK)

            r_kji = bench.run("kji", run_kji, warmup=50, iters=200)
            print(f"  {r_kji.summary()}")

            speedup = r_ijk.mean_ms / r_kji.mean_ms
            print(f"  Speedup (kji vs ijk): {speedup:.3f}x")

            # Temperature stability check
            ijk_temp_drift = max(r_ijk.gpu_temps) - min(r_ijk.gpu_temps)
            kji_temp_drift = max(r_kji.gpu_temps) - min(r_kji.gpu_temps)
            print(f"  Temp drift: ijk={ijk_temp_drift}C, kji={kji_temp_drift}C")

            # Clock stability check
            ijk_clock_drift = max(r_ijk.gpu_clocks) - min(r_ijk.gpu_clocks)
            kji_clock_drift = max(r_kji.gpu_clocks) - min(r_kji.gpu_clocks)
            print(f"  Clock drift: ijk={ijk_clock_drift}MHz, kji={kji_clock_drift}MHz")

            all_results.append({
                "N": N,
                "ijk_ms": r_ijk.mean_ms,
                "kji_ms": r_kji.mean_ms,
                "speedup": round(speedup, 4),
                "ijk_temp_range": [min(r_ijk.gpu_temps), max(r_ijk.gpu_temps)],
                "kji_temp_range": [min(r_kji.gpu_temps), max(r_kji.gpu_temps)],
                "ijk_clock_range": [min(r_ijk.gpu_clocks), max(r_ijk.gpu_clocks)],
                "kji_clock_range": [min(r_kji.gpu_clocks), max(r_kji.gpu_clocks)],
            })

            del grid_ijk, grid_kji, out
            torch.cuda.empty_cache()

    # Summary
    print()
    print("=" * 70)
    print("COMPARISON: Clean vs Original")
    print("=" * 70)
    print(f"{'N':8} {'Clean kji/ijk':15} {'Original kji/ijk':18} {'Delta':10}")
    print("-" * 51)

    # Original results (from memory_layout_benchmark)
    originals = {32: 1.600, 64: 1.578, 128: 1.592}

    for r in all_results:
        N = r["N"]
        orig = originals.get(N, 0)
        delta = r["speedup"] - orig
        print(f"{N}^3{'':5} {r['speedup']:<15.3f} {orig:<18.3f} {delta:+.3f}")

    print()
    print("If delta is small (<0.1), the original results are robust.")
    print("If delta is large, environmental artifacts affected originals.")
    print("=" * 70)

    path = Path("/tmp/clean-layout-results.json")
    with open(path, "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "results": all_results}, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
