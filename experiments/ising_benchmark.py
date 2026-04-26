#!/usr/bin/env python3
"""
Ising Model Neighbor Reference Benchmark

Compares three boundary handling strategies across 2D, 3D, and 4D lattices:
  1. Branching (conditional boundary checks)
  2. Modulo (algebraic substitution)
  3. Bitwise AND (power-of-2 optimization)

Measures the core thesis: algebraic substitution of boundary conditions
enables significant speedup by eliminating branches that defeat
vectorization, pipelining, and cache optimization.

Run on GPU:
    PYTHONPATH=. python3 experiments/ising_benchmark.py

Run on CPU only:
    PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python3 experiments/ising_benchmark.py
"""

import time
import sys
import os
import json
from pathlib import Path

import numpy as np

try:
    import torch
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    HAS_CUDA = False


# Ising model parameters
J = 1.0          # coupling constant
BETA = 0.4       # inverse temperature (near critical point for 2D)
SWEEPS = 20      # number of full lattice sweeps per benchmark
WARMUP = 3       # warmup sweeps (not timed)


# ============================================================
# NumPy implementations (CPU)
# ============================================================

def ising_sweep_branch_2d(grid, beta=BETA):
    """2D Ising sweep with branching boundary conditions."""
    N = grid.shape[0]
    for i in range(N):
        for j in range(N):
            # Branch-heavy neighbor access
            if i > 0:
                up = grid[i-1, j]
            else:
                up = grid[N-1, j]
            if i < N-1:
                down = grid[i+1, j]
            else:
                down = grid[0, j]
            if j > 0:
                left = grid[i, j-1]
            else:
                left = grid[i, N-1]
            if j < N-1:
                right = grid[i, j+1]
            else:
                right = grid[i, 0]

            dE = 2.0 * J * grid[i, j] * (up + down + left + right)
            if dE <= 0 or np.random.random() < np.exp(-beta * dE):
                grid[i, j] *= -1
    return grid


def ising_sweep_modulo_2d(grid, beta=BETA):
    """2D Ising sweep with modulo boundary substitution."""
    N = grid.shape[0]
    for i in range(N):
        for j in range(N):
            up    = grid[(i - 1 + N) % N, j]
            down  = grid[(i + 1) % N, j]
            left  = grid[i, (j - 1 + N) % N]
            right = grid[i, (j + 1) % N]

            dE = 2.0 * J * grid[i, j] * (up + down + left + right)
            if dE <= 0 or np.random.random() < np.exp(-beta * dE):
                grid[i, j] *= -1
    return grid


def ising_sweep_bitwise_2d(grid, beta=BETA):
    """2D Ising sweep with bitwise AND boundary (power-of-2 dimensions)."""
    N = grid.shape[0]
    mask = N - 1  # only valid when N is power of 2
    for i in range(N):
        for j in range(N):
            up    = grid[(i - 1) & mask, j]
            down  = grid[(i + 1) & mask, j]
            left  = grid[i, (j - 1) & mask]
            right = grid[i, (j + 1) & mask]

            dE = 2.0 * J * grid[i, j] * (up + down + left + right)
            if dE <= 0 or np.random.random() < np.exp(-beta * dE):
                grid[i, j] *= -1
    return grid


# Vectorized versions (the real benchmark -- shows compiler/numpy optimization)

def ising_energy_branch_2d_vec(grid):
    """Vectorized 2D neighbor energy with explicit boundary handling."""
    N = grid.shape[0]
    # Roll-based (numpy handles boundaries internally with branches)
    up = np.empty_like(grid)
    down = np.empty_like(grid)
    left = np.empty_like(grid)
    right = np.empty_like(grid)

    # Interior
    up[1:, :] = grid[:-1, :]
    down[:-1, :] = grid[1:, :]
    left[:, 1:] = grid[:, :-1]
    right[:, :-1] = grid[:, 1:]

    # Boundaries (explicit)
    up[0, :] = grid[N-1, :]
    down[N-1, :] = grid[0, :]
    left[:, 0] = grid[:, N-1]
    right[:, N-1] = grid[:, 0]

    return up + down + left + right


def ising_energy_modulo_2d_vec(grid):
    """Vectorized 2D neighbor energy with np.roll (modulo internally)."""
    return (np.roll(grid, 1, axis=0) +
            np.roll(grid, -1, axis=0) +
            np.roll(grid, 1, axis=1) +
            np.roll(grid, -1, axis=1))


def ising_sweep_vec(grid, energy_fn, beta=BETA):
    """Vectorized checkerboard Metropolis sweep using given energy function."""
    neighbors = energy_fn(grid)
    dE = 2.0 * J * grid * neighbors
    accept = (dE <= 0) | (np.random.random(grid.shape) < np.exp(-beta * np.clip(dE, None, 20)))
    # Checkerboard update (even sites)
    mask = np.zeros_like(grid, dtype=bool)
    mask[0::2, 0::2] = True
    mask[1::2, 1::2] = True
    grid[mask & accept] *= -1

    # Odd sites
    neighbors = energy_fn(grid)
    dE = 2.0 * J * grid * neighbors
    accept = (dE <= 0) | (np.random.random(grid.shape) < np.exp(-beta * np.clip(dE, None, 20)))
    mask = ~mask
    grid[mask & accept] *= -1
    return grid


# ============================================================
# 3D implementations (vectorized)
# ============================================================

def ising_energy_branch_3d_vec(grid):
    """3D neighbor sum with explicit boundary slicing."""
    N = grid.shape[0]
    result = np.empty_like(grid)

    # Use slicing with explicit boundary assignment
    # This creates temporary arrays and handles boundaries explicitly
    up = np.empty_like(grid)
    up[1:, :, :] = grid[:-1, :, :]
    up[0, :, :] = grid[N-1, :, :]

    down = np.empty_like(grid)
    down[:-1, :, :] = grid[1:, :, :]
    down[N-1, :, :] = grid[0, :, :]

    left = np.empty_like(grid)
    left[:, 1:, :] = grid[:, :-1, :]
    left[:, 0, :] = grid[:, N-1, :]

    right = np.empty_like(grid)
    right[:, :-1, :] = grid[:, 1:, :]
    right[:, N-1, :] = grid[:, 0, :]

    front = np.empty_like(grid)
    front[:, :, 1:] = grid[:, :, :-1]
    front[:, :, 0] = grid[:, :, N-1]

    back = np.empty_like(grid)
    back[:, :, :-1] = grid[:, :, 1:]
    back[:, :, N-1] = grid[:, :, 0]

    return up + down + left + right + front + back


def ising_energy_modulo_3d_vec(grid):
    """3D neighbor sum with np.roll (modulo)."""
    return (np.roll(grid, 1, axis=0) + np.roll(grid, -1, axis=0) +
            np.roll(grid, 1, axis=1) + np.roll(grid, -1, axis=1) +
            np.roll(grid, 1, axis=2) + np.roll(grid, -1, axis=2))


def ising_sweep_3d_vec(grid, energy_fn, beta=BETA):
    """Vectorized 3D checkerboard sweep."""
    for parity in [0, 1]:
        neighbors = energy_fn(grid)
        dE = 2.0 * J * grid * neighbors
        accept = (dE <= 0) | (np.random.random(grid.shape) < np.exp(-beta * np.clip(dE, None, 20)))
        mask = np.zeros_like(grid, dtype=bool)
        n = grid.shape[0]
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    if (i + j + k) % 2 == parity:
                        mask[i, j, k] = True
        grid[mask & accept] *= -1
    return grid


# ============================================================
# 4D implementations (vectorized)
# ============================================================

def ising_energy_branch_4d_vec(grid):
    """4D neighbor sum with explicit boundary slicing. 8 neighbors."""
    N = grid.shape[0]
    result = np.zeros_like(grid, dtype=np.float64)
    for axis in range(4):
        fwd = np.empty_like(grid)
        bwd = np.empty_like(grid)

        # Forward neighbor
        slc_src = [slice(None)] * 4
        slc_dst = [slice(None)] * 4
        slc_src[axis] = slice(1, None)
        slc_dst[axis] = slice(None, -1)
        fwd[tuple(slc_dst)] = grid[tuple(slc_src)]
        # Boundary
        slc_bnd_dst = [slice(None)] * 4
        slc_bnd_src = [slice(None)] * 4
        slc_bnd_dst[axis] = N - 1
        slc_bnd_src[axis] = 0
        fwd[tuple(slc_bnd_dst)] = grid[tuple(slc_bnd_src)]

        # Backward neighbor
        slc_src2 = [slice(None)] * 4
        slc_dst2 = [slice(None)] * 4
        slc_src2[axis] = slice(None, -1)
        slc_dst2[axis] = slice(1, None)
        bwd[tuple(slc_dst2)] = grid[tuple(slc_src2)]
        # Boundary
        slc_bnd_dst2 = [slice(None)] * 4
        slc_bnd_src2 = [slice(None)] * 4
        slc_bnd_dst2[axis] = 0
        slc_bnd_src2[axis] = N - 1
        bwd[tuple(slc_bnd_dst2)] = grid[tuple(slc_bnd_src2)]

        result += fwd + bwd
    return result


def ising_energy_modulo_4d_vec(grid):
    """4D neighbor sum with np.roll (modulo). 8 neighbors."""
    result = np.zeros_like(grid, dtype=np.float64)
    for axis in range(4):
        result += np.roll(grid, 1, axis=axis) + np.roll(grid, -1, axis=axis)
    return result


def ising_sweep_nd_vec(grid, energy_fn, ndim, beta=BETA):
    """Vectorized nD checkerboard sweep."""
    for parity in [0, 1]:
        neighbors = energy_fn(grid)
        dE = 2.0 * J * grid * neighbors
        accept = (dE <= 0) | (np.random.random(grid.shape) < np.exp(-beta * np.clip(dE, None, 20)))
        # Checkerboard mask
        indices = np.indices(grid.shape)
        parity_mask = (sum(indices[d] for d in range(ndim)) % 2 == parity)
        grid[parity_mask & accept] *= -1
    return grid


# ============================================================
# PyTorch GPU implementations
# ============================================================

def ising_energy_branch_2d_gpu(grid):
    """GPU 2D neighbor sum with explicit boundary (torch)."""
    N = grid.shape[0]
    up = torch.empty_like(grid)
    up[1:, :] = grid[:-1, :]
    up[0, :] = grid[N-1, :]

    down = torch.empty_like(grid)
    down[:-1, :] = grid[1:, :]
    down[N-1, :] = grid[0, :]

    left = torch.empty_like(grid)
    left[:, 1:] = grid[:, :-1]
    left[:, 0] = grid[:, N-1]

    right = torch.empty_like(grid)
    right[:, :-1] = grid[:, 1:]
    right[:, N-1] = grid[:, 0]

    return up + down + left + right


def ising_energy_modulo_2d_gpu(grid):
    """GPU 2D neighbor sum with torch.roll (modulo)."""
    return (torch.roll(grid, 1, dims=0) + torch.roll(grid, -1, dims=0) +
            torch.roll(grid, 1, dims=1) + torch.roll(grid, -1, dims=1))


def ising_energy_branch_3d_gpu(grid):
    """GPU 3D neighbor sum with explicit boundary."""
    N = grid.shape[0]
    result = torch.zeros_like(grid)
    for axis in range(3):
        fwd = torch.empty_like(grid)
        bwd = torch.empty_like(grid)
        slices_src = [slice(None)] * 3
        slices_dst = [slice(None)] * 3

        slices_src[axis] = slice(1, None)
        slices_dst[axis] = slice(None, -1)
        fwd[slices_dst] = grid[slices_src]
        bnd_dst = [slice(None)] * 3
        bnd_src = [slice(None)] * 3
        bnd_dst[axis] = N - 1
        bnd_src[axis] = 0
        fwd[bnd_dst] = grid[bnd_src]

        slices_src[axis] = slice(None, -1)
        slices_dst[axis] = slice(1, None)
        bwd[slices_dst] = grid[slices_src]
        bnd_dst[axis] = 0
        bnd_src[axis] = N - 1
        bwd[bnd_dst] = grid[bnd_src]

        result += fwd + bwd
    return result


def ising_energy_modulo_3d_gpu(grid):
    """GPU 3D neighbor sum with torch.roll (modulo)."""
    result = torch.zeros_like(grid)
    for axis in range(3):
        result += torch.roll(grid, 1, dims=axis) + torch.roll(grid, -1, dims=axis)
    return result


def ising_energy_branch_4d_gpu(grid):
    """GPU 4D neighbor sum with explicit boundary."""
    N = grid.shape[0]
    result = torch.zeros_like(grid)
    for axis in range(4):
        fwd = torch.empty_like(grid)
        bwd = torch.empty_like(grid)
        s_src = [slice(None)] * 4
        s_dst = [slice(None)] * 4

        s_src[axis] = slice(1, None)
        s_dst[axis] = slice(None, -1)
        fwd[s_dst] = grid[s_src]
        b_dst = [slice(None)] * 4
        b_src = [slice(None)] * 4
        b_dst[axis] = N - 1
        b_src[axis] = 0
        fwd[b_dst] = grid[b_src]

        s_src[axis] = slice(None, -1)
        s_dst[axis] = slice(1, None)
        bwd[s_dst] = grid[s_src]
        b_dst[axis] = 0
        b_src[axis] = N - 1
        bwd[b_dst] = grid[b_src]

        result += fwd + bwd
    return result


def ising_energy_modulo_4d_gpu(grid):
    """GPU 4D neighbor sum with torch.roll (modulo)."""
    result = torch.zeros_like(grid)
    for axis in range(4):
        result += torch.roll(grid, 1, dims=axis) + torch.roll(grid, -1, dims=axis)
    return result


def gpu_sweep(grid, energy_fn, ndim, beta=BETA):
    """GPU vectorized sweep."""
    for parity in [0, 1]:
        neighbors = energy_fn(grid)
        dE = 2.0 * J * grid * neighbors
        accept = (dE <= 0) | (torch.rand_like(grid) < torch.exp(-beta * torch.clamp(dE, max=20)))
        indices = [torch.arange(grid.shape[d], device=grid.device) for d in range(ndim)]
        mesh = torch.meshgrid(*indices, indexing='ij')
        parity_mask = (sum(mesh) % 2 == parity)
        grid[parity_mask & accept] *= -1
    return grid


# ============================================================
# Benchmark runner
# ============================================================

def benchmark_energy_fn(name, fn, grid, sweeps, warmup):
    """Benchmark an energy function over multiple sweeps."""
    # Warmup
    for _ in range(warmup):
        fn(grid)

    if HAS_CUDA and isinstance(grid, torch.Tensor) and grid.is_cuda:
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(sweeps):
        fn(grid)
    if HAS_CUDA and isinstance(grid, torch.Tensor) and grid.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    sites = grid.numel() if HAS_TORCH and isinstance(grid, torch.Tensor) else grid.size
    sites_per_sec = sites * sweeps / elapsed

    return {
        "name": name,
        "elapsed_s": round(elapsed, 4),
        "sweeps": sweeps,
        "sites_per_sweep": int(sites),
        "sites_per_sec": round(sites_per_sec),
        "ms_per_sweep": round(elapsed / sweeps * 1000, 3),
    }


def run_benchmarks():
    results = []

    print("=" * 80)
    print("ISING MODEL NEIGHBOR REFERENCE BENCHMARK")
    print("Symbolic Substitution for N-Dimensional Lattice Access Patterns")
    print("=" * 80)

    if HAS_CUDA:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    print(f"CPU: NumPy {np.__version__}")
    if HAS_TORCH:
        print(f"PyTorch: {torch.__version__}")
    print(f"Sweeps: {SWEEPS} (+ {WARMUP} warmup)")
    print("=" * 80)

    # ---- CPU Benchmarks (vectorized NumPy) ----
    print("\n--- CPU Vectorized (NumPy) ---\n")

    # 2D
    sizes_2d = [64, 128, 256, 512]
    print(f"{'Dim':<6} {'Size':<10} {'Method':<20} {'ms/sweep':<12} {'Sites/s':<15} {'Speedup':<10}")
    print("-" * 73)

    for N in sizes_2d:
        grid = np.random.choice([-1, 1], size=(N, N)).astype(np.float64)
        r_branch = benchmark_energy_fn(f"branch_{N}", ising_energy_branch_2d_vec, grid.copy(), SWEEPS, WARMUP)
        r_modulo = benchmark_energy_fn(f"modulo_{N}", ising_energy_modulo_2d_vec, grid.copy(), SWEEPS, WARMUP)

        speedup = r_branch["ms_per_sweep"] / r_modulo["ms_per_sweep"] if r_modulo["ms_per_sweep"] > 0 else 0
        print(f"{'2D':<6} {N}x{N:<8} {'branch':<20} {r_branch['ms_per_sweep']:<12} {r_branch['sites_per_sec']:<15}")
        print(f"{'':.<6} {'':.<10} {'modulo (np.roll)':<20} {r_modulo['ms_per_sweep']:<12} {r_modulo['sites_per_sec']:<15} {speedup:.2f}x")
        results.extend([r_branch, r_modulo])

    # 3D
    print()
    sizes_3d = [16, 32, 64, 128]
    for N in sizes_3d:
        grid = np.random.choice([-1, 1], size=(N, N, N)).astype(np.float64)
        r_branch = benchmark_energy_fn(f"branch_3d_{N}", ising_energy_branch_3d_vec, grid.copy(), SWEEPS, WARMUP)
        r_modulo = benchmark_energy_fn(f"modulo_3d_{N}", ising_energy_modulo_3d_vec, grid.copy(), SWEEPS, WARMUP)

        speedup = r_branch["ms_per_sweep"] / r_modulo["ms_per_sweep"] if r_modulo["ms_per_sweep"] > 0 else 0
        sites = f"{N}^3"
        print(f"{'3D':<6} {sites:<10} {'branch':<20} {r_branch['ms_per_sweep']:<12} {r_branch['sites_per_sec']:<15}")
        print(f"{'':.<6} {'':.<10} {'modulo (np.roll)':<20} {r_modulo['ms_per_sweep']:<12} {r_modulo['sites_per_sec']:<15} {speedup:.2f}x")
        results.extend([r_branch, r_modulo])

    # 4D
    print()
    sizes_4d = [8, 16, 32]
    for N in sizes_4d:
        grid = np.random.choice([-1, 1], size=(N, N, N, N)).astype(np.float64)
        r_branch = benchmark_energy_fn(f"branch_4d_{N}", ising_energy_branch_4d_vec, grid.copy(), SWEEPS, WARMUP)
        r_modulo = benchmark_energy_fn(f"modulo_4d_{N}", ising_energy_modulo_4d_vec, grid.copy(), SWEEPS, WARMUP)

        speedup = r_branch["ms_per_sweep"] / r_modulo["ms_per_sweep"] if r_modulo["ms_per_sweep"] > 0 else 0
        sites = f"{N}^4"
        print(f"{'4D':<6} {sites:<10} {'branch':<20} {r_branch['ms_per_sweep']:<12} {r_branch['sites_per_sec']:<15}")
        print(f"{'':.<6} {'':.<10} {'modulo (np.roll)':<20} {r_modulo['ms_per_sweep']:<12} {r_modulo['sites_per_sec']:<15} {speedup:.2f}x")
        results.extend([r_branch, r_modulo])

    # ---- GPU Benchmarks ----
    if HAS_CUDA:
        print("\n--- GPU (PyTorch CUDA) ---\n")
        print(f"{'Dim':<6} {'Size':<10} {'Method':<20} {'ms/sweep':<12} {'Sites/s':<15} {'Speedup':<10}")
        print("-" * 73)

        # 2D GPU
        for N in [256, 512, 1024, 2048, 4096]:
            grid = torch.randint(0, 2, (N, N), device='cuda', dtype=torch.float32) * 2 - 1
            r_branch = benchmark_energy_fn(f"gpu_branch_2d_{N}", ising_energy_branch_2d_gpu, grid.clone(), SWEEPS, WARMUP)
            r_modulo = benchmark_energy_fn(f"gpu_modulo_2d_{N}", ising_energy_modulo_2d_gpu, grid.clone(), SWEEPS, WARMUP)

            speedup = r_branch["ms_per_sweep"] / r_modulo["ms_per_sweep"] if r_modulo["ms_per_sweep"] > 0 else 0
            print(f"{'2D':<6} {N}x{N:<8} {'branch':<20} {r_branch['ms_per_sweep']:<12} {r_branch['sites_per_sec']:<15}")
            print(f"{'':.<6} {'':.<10} {'modulo (roll)':<20} {r_modulo['ms_per_sweep']:<12} {r_modulo['sites_per_sec']:<15} {speedup:.2f}x")
            results.extend([r_branch, r_modulo])

        # 3D GPU
        print()
        for N in [32, 64, 128, 256]:
            grid = torch.randint(0, 2, (N, N, N), device='cuda', dtype=torch.float32) * 2 - 1
            r_branch = benchmark_energy_fn(f"gpu_branch_3d_{N}", ising_energy_branch_3d_gpu, grid.clone(), SWEEPS, WARMUP)
            r_modulo = benchmark_energy_fn(f"gpu_modulo_3d_{N}", ising_energy_modulo_3d_gpu, grid.clone(), SWEEPS, WARMUP)

            speedup = r_branch["ms_per_sweep"] / r_modulo["ms_per_sweep"] if r_modulo["ms_per_sweep"] > 0 else 0
            sites = f"{N}^3"
            print(f"{'3D':<6} {sites:<10} {'branch':<20} {r_branch['ms_per_sweep']:<12} {r_branch['sites_per_sec']:<15}")
            print(f"{'':.<6} {'':.<10} {'modulo (roll)':<20} {r_modulo['ms_per_sweep']:<12} {r_modulo['sites_per_sec']:<15} {speedup:.2f}x")
            results.extend([r_branch, r_modulo])

        # 4D GPU
        print()
        for N in [16, 32, 64]:
            try:
                grid = torch.randint(0, 2, (N, N, N, N), device='cuda', dtype=torch.float32) * 2 - 1
                r_branch = benchmark_energy_fn(f"gpu_branch_4d_{N}", ising_energy_branch_4d_gpu, grid.clone(), SWEEPS, WARMUP)
                r_modulo = benchmark_energy_fn(f"gpu_modulo_4d_{N}", ising_energy_modulo_4d_gpu, grid.clone(), SWEEPS, WARMUP)

                speedup = r_branch["ms_per_sweep"] / r_modulo["ms_per_sweep"] if r_modulo["ms_per_sweep"] > 0 else 0
                sites = f"{N}^4"
                print(f"{'4D':<6} {sites:<10} {'branch':<20} {r_branch['ms_per_sweep']:<12} {r_branch['sites_per_sec']:<15}")
                print(f"{'':.<6} {'':.<10} {'modulo (roll)':<20} {r_modulo['ms_per_sweep']:<12} {r_modulo['sites_per_sec']:<15} {speedup:.2f}x")
                results.extend([r_branch, r_modulo])
            except RuntimeError as e:
                print(f"{'4D':<6} {N}^4{'':.<5} SKIPPED (OOM: {e})")

    print()
    print("=" * 80)
    print("NOTES:")
    print("  'branch' = explicit boundary slicing (interior copy + boundary assignment)")
    print("  'modulo' = np.roll / torch.roll (algebraic periodic boundary)")
    print("  Speedup = branch_time / modulo_time (>1.0 means modulo is faster)")
    print("  All lattices use periodic (toroidal) boundary conditions")
    print("  Vectorized implementations; scalar loop versions omitted (too slow to compare)")
    print("=" * 80)

    # Save results
    report_path = Path(__file__).parent.parent / "ising-benchmark-results.json"
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if HAS_CUDA else "none",
        "numpy_version": np.__version__,
        "torch_version": torch.__version__ if HAS_TORCH else "none",
        "sweeps": SWEEPS,
        "results": results,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nResults: {report_path}")


if __name__ == "__main__":
    run_benchmarks()
