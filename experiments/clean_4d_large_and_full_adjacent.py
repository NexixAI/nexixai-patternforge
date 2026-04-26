#!/usr/bin/env python3
"""
4D Large Lattice + Full-Adjacent Neighbor Benchmark (Clean Harness)

Two experiments:
1. 4D at N=32 (1M elements, exceeds L2) - does layout effect appear at larger size?
2. 3D full-adjacent (26 neighbors) - does neighbor density change the layout effect?

Run: CUDA_VISIBLE_DEVICES=0 python3 clean_4d_large_and_full_adjacent.py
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
# 4D kernels (stride-based for layout comparison)
# ============================================================

@triton.jit
def n4d(g, o, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
        N: tl.constexpr, B: tl.constexpr):
    ii = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    jj = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    i_mask = ii < N
    j_mask = jj < N
    for k in range(N):
        for l in range(N):
            mask = i_mask & j_mask
            center = ii*S0 + jj*S1 + k*S2 + l*S3
            kp = (k+1) % N; km = (k-1+N) % N
            lp = (l+1) % N; lm = (l-1+N) % N
            r = (tl.load(g + ((ii+1)%N)*S0 + jj*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ((ii-1+N)%N)*S0 + jj*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + ((jj+1)%N)*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + ((jj-1+N)%N)*S1 + k*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + kp*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + km*S2 + l*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + k*S2 + lp*S3, mask=mask) +
                 tl.load(g + ii*S0 + jj*S1 + k*S2 + lm*S3, mask=mask))
            tl.store(o + center, r, mask=mask)


# ============================================================
# 3D full-adjacent kernels (26 neighbors)
# ============================================================

@triton.jit
def n3d_full_ijk(g, o, N: tl.constexpr, B: tl.constexpr):
    """3D full-adjacent (26 neighbors), ijk layout."""
    ii = (tl.program_id(0)*B + tl.arange(0, B))[:, None, None]
    jj = (tl.program_id(1)*B + tl.arange(0, B))[None, :, None]
    kk = (tl.program_id(2)*B + tl.arange(0, B))[None, None, :]
    m = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N

    # All 26 neighbors: offsets in {-1,0,1}^3 minus (0,0,0)
    r = tl.zeros_like(tl.load(g + ii*N2 + jj*N + kk, mask=m))
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                if di == 0 and dj == 0 and dk == 0:
                    pass  # skip center
                else:
                    ni = (ii + di + N) % N
                    nj = (jj + dj + N) % N
                    nk = (kk + dk + N) % N
                    r += tl.load(g + ni*N2 + nj*N + nk, mask=m)
    tl.store(o + ii*N2 + jj*N + kk, r, mask=m)


@triton.jit
def n3d_full_kji(g, o, N: tl.constexpr, B: tl.constexpr):
    """3D full-adjacent (26 neighbors), kji layout."""
    ii = (tl.program_id(0)*B + tl.arange(0, B))[:, None, None]
    jj = (tl.program_id(1)*B + tl.arange(0, B))[None, :, None]
    kk = (tl.program_id(2)*B + tl.arange(0, B))[None, None, :]
    m = (ii < N) & (jj < N) & (kk < N)
    N2 = N * N

    r = tl.zeros_like(tl.load(g + kk*N2 + jj*N + ii, mask=m))
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                if di == 0 and dj == 0 and dk == 0:
                    pass
                else:
                    ni = (ii + di + N) % N
                    nj = (jj + dj + N) % N
                    nk = (kk + dk + N) % N
                    r += tl.load(g + nk*N2 + nj*N + ni, mask=m)
    tl.store(o + kk*N2 + jj*N + ii, r, mask=m)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    BLOCK = 32

    print("=" * 70)
    print("4D LARGE LATTICE + FULL-ADJACENT BENCHMARK (CLEAN)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    with CleanBench(device=0, target_idle_temp=45) as bench:

        # ---- Experiment 1: 4D at N=32 (1M elements) ----
        print("\n--- 4D N=32 (1,048,576 elements = 4MB, exceeds L2) ---")

        N = 32
        gc = N // BLOCK
        total = N**4
        print(f"  Elements: {total:,} ({total*4/1024/1024:.1f} MB)")

        grid = torch.randint(0, 2, (total,), device=device, dtype=torch.float32) * 2 - 1
        out = torch.empty_like(grid)

        # ijkl strides
        S_ijkl = (N**3, N**2, N, 1)
        S_lkji = (1, N, N**2, N**3)

        bench._clear_triton_cache()

        def run_ijkl():
            n4d[(gc, gc)](grid, out, S0=S_ijkl[0], S1=S_ijkl[1], S2=S_ijkl[2], S3=S_ijkl[3], N=N, B=BLOCK)

        r_ijkl = bench.run("4d_ijkl", run_ijkl, warmup=10, iters=50)
        print(f"  {r_ijkl.summary()}")

        bench._wait_idle_temp()
        bench._clear_triton_cache()

        def run_lkji():
            n4d[(gc, gc)](grid, out, S0=S_lkji[0], S1=S_lkji[1], S2=S_lkji[2], S3=S_lkji[3], N=N, B=BLOCK)

        r_lkji = bench.run("4d_lkji", run_lkji, warmup=10, iters=50)
        print(f"  {r_lkji.summary()}")

        sp_4d = r_ijkl.mean_ms / r_lkji.mean_ms
        print(f"  Speedup (lkji vs ijkl): {sp_4d:.3f}x")
        print(f"  (N=16 was ~1.0x, N=32 is {'DIFFERENT' if abs(sp_4d - 1.0) > 0.1 else 'SAME'})")

        del grid, out
        torch.cuda.empty_cache()

        # ---- Experiment 2: 3D full-adjacent (26 neighbors) ----
        print("\n--- 3D Full-Adjacent (26 neighbors) vs Face-Adjacent (6 neighbors) ---")

        bench._wait_idle_temp()

        for N in [32, 64]:
            gc = N // BLOCK

            grid = torch.randint(0, 2, (N**3,), device=device, dtype=torch.float32) * 2 - 1
            out = torch.empty_like(grid)

            bench._clear_triton_cache()

            def run_ijk():
                n3d_full_ijk[(gc,gc,gc)](grid, out, N=N, B=BLOCK)

            r_ijk = bench.run(f"full_ijk_{N}", run_ijk, warmup=20, iters=100)
            print(f"  N={N}^3 ijk: {r_ijk.summary()}")

            bench._wait_idle_temp()
            bench._clear_triton_cache()

            def run_kji():
                n3d_full_kji[(gc,gc,gc)](grid, out, N=N, B=BLOCK)

            r_kji = bench.run(f"full_kji_{N}", run_kji, warmup=20, iters=100)
            print(f"  N={N}^3 kji: {r_kji.summary()}")

            sp = r_ijk.mean_ms / r_kji.mean_ms
            print(f"  Full-adjacent speedup (kji vs ijk): {sp:.3f}x")
            print(f"  (Face-adjacent was ~1.4-1.5x at this size)")
            print()

            del grid, out
            torch.cuda.empty_cache()
            bench._wait_idle_temp()

    print("=" * 70)


if __name__ == "__main__":
    main()
