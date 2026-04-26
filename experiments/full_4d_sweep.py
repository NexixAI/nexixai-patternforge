#!/usr/bin/env python3
"""
Full 4D Layout Sweep: All 24 orderings at N=32

Benchmarks every possible dimension ordering for 4D face-adjacent
neighbor reference at N=32 (where the layout effect is 6.35x between
best and worst). Computes Spearman rank correlation between the
geometric modeler's predicted ranking and measured performance.

Run: CUDA_VISIBLE_DEVICES=0 python3 full_4d_sweep.py
"""

import json
import sys
import time
from itertools import permutations
from pathlib import Path

import torch
import triton
import triton.language as tl
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from patternforge.bench_harness import CleanBench
from patternforge.pattern import AccessPattern, Dimension, NeighborType
from patternforge.modeler import GeometricModeler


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


def ordering_to_strides(ordering, N):
    dim_names = ['i', 'j', 'k', 'l']
    strides = {}
    for pos, dim in enumerate(ordering):
        faster_count = len(ordering) - 1 - pos
        strides[dim] = N ** faster_count
    return tuple(strides[d] for d in dim_names)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    N = 32
    BLOCK = 32
    gc = N // BLOCK

    # Get modeler predictions
    pattern = AccessPattern(
        dimensions=[Dimension('i', N), Dimension('j', N),
                    Dimension('k', N), Dimension('l', N)],
        neighbor_type=NeighborType.FACE_ADJACENT,
        execution_mapping={0: 'i', 1: 'j', 2: 'k', 3: 'l'},
    )
    modeler = GeometricModeler()
    rec = modeler.recommend(pattern)

    predicted = [(o, s) for o, s in rec.all_rankings]
    all_orderings = [o for o, s in predicted]

    print("=" * 70)
    print(f"FULL 4D SWEEP: All 24 orderings at N={N}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Elements: {N**4:,} ({N**4 * 4 / 1024 / 1024:.1f} MB)")
    print("=" * 70)

    grid = torch.randint(0, 2, (N**4,), device=device, dtype=torch.float32) * 2 - 1
    out = torch.empty_like(grid)

    results = []

    with CleanBench(device=0, target_idle_temp=45) as bench:
        for idx, (ordering, pred_score) in enumerate(predicted):
            strides = ordering_to_strides(ordering, N)

            bench._clear_triton_cache()
            if idx > 0:
                bench._wait_idle_temp()

            def run_kernel():
                n4d[(gc, gc)](grid, out, S0=strides[0], S1=strides[1],
                             S2=strides[2], S3=strides[3], N=N, B=BLOCK)

            r = bench.run(str(ordering), run_kernel, warmup=10, iters=30)

            results.append({
                "ordering": ordering,
                "predicted_score": pred_score,
                "predicted_rank": idx + 1,
                "mean_ms": r.mean_ms,
                "std_ms": r.std_ms,
            })

            print(f"  #{idx+1:2d} {str(ordering):30s} score={pred_score:<6} {r.mean_ms:.4f}ms")

    # Sort by measured time to get measured rank
    by_time = sorted(results, key=lambda x: x["mean_ms"])
    for mrank, r in enumerate(by_time):
        r["measured_rank"] = mrank + 1

    # Spearman rank correlation
    pred_ranks = [r["predicted_rank"] for r in sorted(results, key=lambda x: x["predicted_rank"])]
    meas_ranks = [r["measured_rank"] for r in sorted(results, key=lambda x: x["predicted_rank"])]

    n = len(pred_ranks)
    d_sq = sum((p - m) ** 2 for p, m in zip(pred_ranks, meas_ranks))
    spearman = 1 - 6 * d_sq / (n * (n**2 - 1))

    best = by_time[0]
    worst = by_time[-1]
    ratio = worst["mean_ms"] / best["mean_ms"]

    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Best:  {best['ordering']} = {best['mean_ms']:.4f}ms (predicted rank {best['predicted_rank']})")
    print(f"Worst: {worst['ordering']} = {worst['mean_ms']:.4f}ms (predicted rank {worst['predicted_rank']})")
    print(f"Ratio: {ratio:.2f}x")
    print(f"Spearman rank correlation: {spearman:.4f}")
    print()

    print("Full ranking (by measured time):")
    print(f"{'Meas':>5} {'Pred':>5} {'Ordering':30s} {'Score':>6} {'Time ms':>10}")
    print("-" * 60)
    for r in by_time:
        match = "=" if r["measured_rank"] == r["predicted_rank"] else ""
        print(f"{r['measured_rank']:>5} {r['predicted_rank']:>5} {str(r['ordering']):30s} {r['predicted_score']:>6} {r['mean_ms']:>10.4f} {match}")

    print()
    print(f"Spearman rho = {spearman:.4f}")
    if spearman > 0.9:
        print("Strong correlation. Modeler ranking generalizes to 4D.")
    elif spearman > 0.7:
        print("Moderate correlation. Modeler captures the trend but not fine detail.")
    elif spearman > 0.5:
        print("Weak correlation. Modeler needs refinement for 4D.")
    else:
        print("Poor correlation. Scoring function does not generalize to 4D.")

    print("=" * 70)

    path = Path("/tmp/full-4d-sweep-results.json")
    with open(path, "w") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "N": N, "spearman": round(spearman, 4),
            "best_worst_ratio": round(ratio, 2),
            "results": results,
        }, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
