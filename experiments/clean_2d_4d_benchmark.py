#!/usr/bin/env python3
"""
Clean 2D and 4D Layout Benchmark

Re-runs 2D (ij vs ji) and 4D (modeler top vs bottom) with the clean harness.
Completes the clean benchmark set across all validated dimensions.

Run: CUDA_VISIBLE_DEVICES=0 python3 clean_2d_4d_benchmark.py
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


# ============================================================
# 2D kernels
# ============================================================

@triton.jit
def n2d_ij(g, o, N: tl.constexpr, B: tl.constexpr):
    i = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    j = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    m = (i < N) & (j < N)
    r = (tl.load(g + ((i-1+N)%N)*N + j, mask=m) + tl.load(g + ((i+1)%N)*N + j, mask=m) +
         tl.load(g + i*N + ((j-1+N)%N), mask=m) + tl.load(g + i*N + ((j+1)%N), mask=m))
    tl.store(o + i*N + j, r, mask=m)

@triton.jit
def n2d_ji(g, o, N: tl.constexpr, B: tl.constexpr):
    i = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    j = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    m = (i < N) & (j < N)
    r = (tl.load(g + j*N + ((i-1+N)%N), mask=m) + tl.load(g + j*N + ((i+1)%N), mask=m) +
         tl.load(g + ((j-1+N)%N)*N + i, mask=m) + tl.load(g + ((j+1)%N)*N + i, mask=m))
    tl.store(o + j*N + i, r, mask=m)


# ============================================================
# 4D kernels (generic stride-based, same as validate_4d)
# ============================================================

@triton.jit
def n4d_generic(g, o, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
                N: tl.constexpr, B: tl.constexpr):
    ii = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    jj = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    i_mask = ii < N
    j_mask = jj < N
    for k in range(N):
        for l in range(N):
            mask = i_mask & j_mask
            center = ii*S0 + jj*S1 + k*S2 + l*S3
            kp = (k+1)%N; km = (k-1+N)%N
            lp = (l+1)%N; lm = (l-1+N)%N
            r = (tl.load(g + ((ii+1)%N)*S0 + jj*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ((ii-1+N)%N)*S0 + jj*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + ((jj+1)%N)*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + ((jj-1+N)%N)*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + kp*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + km*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + k*S2 + lp*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + k*S2 + lm*S3, mask=mask))
            tl.store(o + center, r, mask=mask)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    BLOCK = 32

    print("=" * 70)
    print("CLEAN 2D AND 4D LAYOUT BENCHMARK")
    print("=" * 70)

    all_results = []

    with CleanBench(device=0, target_idle_temp=45) as bench:

        # ---- 2D ----
        print("\n--- 2D: ij vs ji ---")
        originals_2d = {512: 1.346, 1024: 1.721, 2048: 1.682}

        for N in [512, 1024, 2048]:
            gc = N // BLOCK
            grid = torch.randint(0, 2, (N*N,), device=device, dtype=torch.float32) * 2 - 1
            out = torch.empty_like(grid)

            def run_ij():
                n2d_ij[(gc,gc)](grid, out, N=N, B=BLOCK)

            r_ij = bench.run("ij", run_ij, warmup=50, iters=200)
            print(f"  {r_ij.summary()}")

            bench._wait_idle_temp()
            bench._clear_triton_cache()

            def run_ji():
                n2d_ji[(gc,gc)](grid, out, N=N, B=BLOCK)

            r_ji = bench.run("ji", run_ji, warmup=50, iters=200)
            print(f"  {r_ji.summary()}")

            sp = r_ij.mean_ms / r_ji.mean_ms
            orig = originals_2d.get(N, 0)
            delta = sp - orig
            print(f"  N={N}: clean={sp:.3f}x, original={orig:.3f}x, delta={delta:+.3f}")

            all_results.append({"dim": "2D", "N": N, "clean": round(sp, 3),
                               "original": orig, "delta": round(delta, 3)})

            del grid, out
            torch.cuda.empty_cache()
            bench._wait_idle_temp()

        # ---- 4D ----
        print("\n--- 4D: lkji (best) vs ijkl (worst) ---")
        N = 16
        gc = N // BLOCK

        grid = torch.randint(0, 2, (N**4,), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        # ijkl strides: i=N^3, j=N^2, k=N, l=1
        S_ijkl = (N**3, N**2, N, 1)
        # lkji strides: l=N^3, k=N^2, j=N, i=1
        S_lkji = (1, N, N**2, N**3)

        bench._clear_triton_cache()

        def run_ijkl():
            n4d_generic[(gc,gc)](grid, out, S0=S_ijkl[0], S1=S_ijkl[1], S2=S_ijkl[2], S3=S_ijkl[3], N=N, B=BLOCK)

        r_ijkl = bench.run("ijkl", run_ijkl, warmup=30, iters=100)
        print(f"  {r_ijkl.summary()}")

        bench._wait_idle_temp()
        bench._clear_triton_cache()

        def run_lkji():
            n4d_generic[(gc,gc)](grid, out, S0=S_lkji[0], S1=S_lkji[1], S2=S_lkji[2], S3=S_lkji[3], N=N, B=BLOCK)

        r_lkji = bench.run("lkji", run_lkji, warmup=30, iters=100)
        print(f"  {r_lkji.summary()}")

        sp_4d = r_ijkl.mean_ms / r_lkji.mean_ms
        orig_4d = 2.706
        delta_4d = sp_4d - orig_4d
        print(f"  4D N=16: clean={sp_4d:.3f}x, original={orig_4d:.3f}x, delta={delta_4d:+.3f}")

        all_results.append({"dim": "4D", "N": N, "clean": round(sp_4d, 3),
                           "original": orig_4d, "delta": round(delta_4d, 3)})

    # Summary
    print()
    print("=" * 70)
    print("SUMMARY: Clean vs Original")
    print("=" * 70)
    print(f"{'Dim':6} {'N':6} {'Clean':10} {'Original':10} {'Delta':10}")
    print("-" * 42)
    for r in all_results:
        print(f"{r['dim']:6} {r['N']:6} {r['clean']:<10.3f} {r['original']:<10.3f} {r['delta']:+.3f}")
    print("=" * 70)

    path = Path("/tmp/clean-2d-4d-results.json")
    with open(path, "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "results": all_results}, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
