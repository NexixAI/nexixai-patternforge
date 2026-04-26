#!/usr/bin/env python3
"""
4D Modeler Validation

Tests whether the geometric modeler's predicted ranking of 24 orderings
matches measured performance in 4D. Benchmarks 5 orderings sampled from
the ranking (top, bottom, and 3 middle) to check monotonicity.

Run: CUDA_VISIBLE_DEVICES=0 python3 validate_4d_modeler.py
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

sys.path.insert(0, str(Path(__file__).parent.parent))
from patternforge.pattern import AccessPattern, Dimension, NeighborType
from patternforge.modeler import GeometricModeler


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


# ============================================================
# Generic 4D kernel that takes an ordering as stride multipliers
# ============================================================

# We can't generate different Triton kernels at runtime for each ordering,
# but we CAN store the data in different layouts and use one kernel that
# reads with the corresponding strides. The kernel always iterates
# (pid_0=i, pid_1=j, pid_2=k) and handles l in the inner dimension.
#
# Instead, we pre-layout the data so that the kernel's access pattern
# matches the layout. Same kernel, different data arrangement.

@triton.jit
def neighbor_4d_generic(
    grid_ptr, out_ptr,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
    N: tl.constexpr, BLOCK: tl.constexpr,
):
    """4D neighbor sum with parameterized strides.
    S0, S1, S2, S3 are the strides for dimensions i, j, k, l.
    """
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    i_offs = pid_i * BLOCK + tl.arange(0, BLOCK)
    j_offs = pid_j * BLOCK + tl.arange(0, BLOCK)

    ii = i_offs[:, None]
    jj = j_offs[None, :]

    i_mask = ii < N
    j_mask = jj < N

    for k_val in range(N):
        for l_val in range(N):
            mask = i_mask & j_mask

            center = ii * S0 + jj * S1 + k_val * S2 + l_val * S3

            ip = ((ii + 1) % N) * S0 + jj * S1 + k_val * S2 + l_val * S3
            im = ((ii - 1 + N) % N) * S0 + jj * S1 + k_val * S2 + l_val * S3
            jp = ii * S0 + ((jj + 1) % N) * S1 + k_val * S2 + l_val * S3
            jm = ii * S0 + ((jj - 1 + N) % N) * S1 + k_val * S2 + l_val * S3

            kp = (k_val + 1) % N
            km = (k_val - 1 + N) % N
            ikp = ii * S0 + jj * S1 + kp * S2 + l_val * S3
            ikm = ii * S0 + jj * S1 + km * S2 + l_val * S3

            lp = (l_val + 1) % N
            lm = (l_val - 1 + N) % N
            ilp = ii * S0 + jj * S1 + k_val * S2 + lp * S3
            ilm = ii * S0 + jj * S1 + k_val * S2 + lm * S3

            result = (
                tl.load(grid_ptr + ip, mask=mask) +
                tl.load(grid_ptr + im, mask=mask) +
                tl.load(grid_ptr + jp, mask=mask) +
                tl.load(grid_ptr + jm, mask=mask) +
                tl.load(grid_ptr + ikp, mask=mask) +
                tl.load(grid_ptr + ikm, mask=mask) +
                tl.load(grid_ptr + ilp, mask=mask) +
                tl.load(grid_ptr + ilm, mask=mask)
            )
            tl.store(out_ptr + center, result, mask=mask)


def ordering_to_strides(ordering, N):
    """Convert a dimension ordering to strides.
    ordering = ('l', 'k', 'j', 'i') means l is slowest, i is fastest.
    Returns strides for (i, j, k, l).
    """
    dim_names = ['i', 'j', 'k', 'l']
    strides = {}
    for pos, dim in enumerate(ordering):
        # stride = product of sizes of all dimensions faster than this one
        faster_count = len(ordering) - 1 - pos
        strides[dim] = N ** faster_count
    return tuple(strides[d] for d in dim_names)


def bench_ordering(ordering, N, device, BLOCK=16, warmup=20, iters=100):
    """Benchmark a 4D ordering."""
    S0, S1, S2, S3 = ordering_to_strides(ordering, N)

    # Create data in the specified layout
    total = N ** 4
    grid = torch.randint(0, 2, (total,), device=device, dtype=torch.float32) * 2 - 1
    out = torch.empty_like(grid)

    gc = N // BLOCK
    grid_dim = (gc, gc)

    # Warmup
    for _ in range(warmup):
        neighbor_4d_generic[grid_dim](grid, out, S0=S0, S1=S1, S2=S2, S3=S3, N=N, BLOCK=BLOCK)
    torch.cuda.synchronize()

    # Timed
    latencies = []
    for _ in range(iters):
        flush_l2(device)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        neighbor_4d_generic[grid_dim](grid, out, S0=S0, S1=S1, S2=S2, S3=S3, N=N, BLOCK=BLOCK)
        e.record()
        torch.cuda.synchronize()
        latencies.append(s.elapsed_time(e))

    arr = np.array(latencies)
    gpu = get_gpu_state()

    del grid, out
    torch.cuda.empty_cache()

    return {
        "ordering": ordering,
        "strides": (S0, S1, S2, S3),
        "N": N,
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "gpu_temp_c": gpu["temp_c"],
        "gpu_power_w": gpu["power_w"],
    }


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    # Get modeler predictions
    pattern = AccessPattern(
        dimensions=[Dimension('i', 16), Dimension('j', 16),
                    Dimension('k', 16), Dimension('l', 16)],
        neighbor_type=NeighborType.FACE_ADJACENT,
        execution_mapping={0: 'i', 1: 'j', 2: 'k', 3: 'l'},
    )
    modeler = GeometricModeler()
    rec = modeler.recommend(pattern)

    # Select 5 orderings: rank 1, 6, 12, 18, 24
    picks = [0, 5, 11, 17, 23]
    selected = [(rec.all_rankings[i][0], rec.all_rankings[i][1], i+1)
                for i in picks]

    print("=" * 70)
    print("4D MODELER VALIDATION")
    print(f"GPU: {gpu_name}")
    print(f"N=16, 8 neighbors per site, 100 iters, L2 flush")
    print("=" * 70)
    print()
    print("Modeler predictions (5 of 24 orderings):")
    for ordering, score, rank in selected:
        print(f"  Rank #{rank:2d}: {str(ordering):30s} score={score}")
    print()

    # Benchmark each
    print(f"{'Rank':<6} {'Ordering':<30} {'Score':<8} {'Mean ms':<12} {'Std':<10} {'vs Best':<10}")
    print("-" * 76)

    results = []
    best_ms = None

    for ordering, score, rank in selected:
        r = bench_ordering(ordering, N=16, device=device)
        r["predicted_rank"] = rank
        r["predicted_score"] = score

        if best_ms is None:
            best_ms = r["mean_ms"]

        speedup = r["mean_ms"] / best_ms if best_ms > 0 else 0
        r["relative"] = round(speedup, 3)

        print(f"#{rank:<5} {str(ordering):30s} {score:<8} {r['mean_ms']:<12} {r['std_ms']:<10} {speedup:.3f}x")
        results.append(r)

    # Check monotonicity
    print()
    print("=" * 70)
    print("MONOTONICITY CHECK")
    print("=" * 70)

    measured_times = [r["mean_ms"] for r in results]
    predicted_ranks = [r["predicted_rank"] for r in results]

    # Is measured time monotonically increasing with predicted rank?
    # (Higher rank = worse = should be slower)
    monotonic = all(measured_times[i] <= measured_times[i+1]
                    for i in range(len(measured_times)-1))

    print(f"Predicted rank order: {predicted_ranks}")
    print(f"Measured times (ms):  {[r['mean_ms'] for r in results]}")
    print(f"Strictly monotonic:   {monotonic}")

    # Compute rank correlation
    from scipy.stats import spearmanr
    try:
        corr, pval = spearmanr(predicted_ranks, measured_times)
        print(f"Spearman correlation: {corr:.3f} (p={pval:.4f})")
    except ImportError:
        # Manual Spearman
        n = len(predicted_ranks)
        d_sq = sum((a - b) ** 2 for a, b in
                   zip(range(n), sorted(range(n), key=lambda x: measured_times[x])))
        corr = 1 - 6 * d_sq / (n * (n**2 - 1))
        print(f"Spearman correlation (manual): {corr:.3f}")

    best_worst_ratio = results[-1]["mean_ms"] / results[0]["mean_ms"]
    print(f"Best vs worst ratio:  {best_worst_ratio:.3f}x")

    # Verdict
    print()
    if monotonic and best_worst_ratio > 1.1:
        print("VERDICT: CONFIRMED. Modeler ranking generalizes to 4D.")
    elif best_worst_ratio > 1.1:
        print("VERDICT: PARTIALLY CONFIRMED. Extremes match but middle orderings deviate.")
    elif best_worst_ratio < 1.05:
        print("VERDICT: LAYOUT INSENSITIVE. 4D at N=16 may be too small to show effect.")
    else:
        print("VERDICT: INCONCLUSIVE. Need investigation.")

    print("=" * 70)

    path = Path("/tmp/4d-validation-results.json")
    with open(path, "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "gpu": gpu_name, "results": results,
                    "monotonic": monotonic,
                    "best_worst_ratio": round(best_worst_ratio, 3)}, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
