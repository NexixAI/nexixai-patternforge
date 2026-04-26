#!/usr/bin/env python3
"""
Halide GPU vs Triton with proper CUDA synchronization.
Uses ctypes to call cudaDeviceSynchronize() after Halide realize().

Run: CUDA_VISIBLE_DEVICES=0 python3 halide_gpu_synced.py
"""

import halide as hl
import numpy as np
import time
import ctypes

import torch
import triton
import triton.language as tl

# CUDA sync via ctypes
cudart = ctypes.CDLL("libcudart.so")
def cuda_sync():
    cudart.cudaDeviceSynchronize()


@triton.jit
def triton_jacobi_ij(g, o, N: tl.constexpr, B: tl.constexpr):
    i = (tl.program_id(0)*B + tl.arange(0, B))[:, None]
    j = (tl.program_id(1)*B + tl.arange(0, B))[None, :]
    m = (i < N) & (j < N)
    r = (tl.load(g + tl.maximum(i-1, 0)*N + j, mask=m) +
         tl.load(g + tl.minimum(i+1, N-1)*N + j, mask=m) +
         tl.load(g + i*N + tl.maximum(j-1, 0), mask=m) +
         tl.load(g + i*N + tl.minimum(j+1, N-1), mask=m)) * 0.25
    tl.store(o + i*N + j, r, mask=m)


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    gpu = torch.cuda.get_device_name(0)

    print("=" * 70)
    print("HALIDE GPU (synced) vs TRITON: 2D Jacobi")
    print(f"GPU: {gpu}")
    print("Halide: gpu_tile(32,32), ctypes cudaDeviceSynchronize()")
    print("Triton: BLOCK=32, CUDA events")
    print("=" * 70)
    print()
    print(f"{'N':<8} {'Halide ms':<14} {'Triton ms':<14} {'Ratio':<10} {'Correct':<10}")
    print("-" * 56)

    for N in [256, 512, 1024, 2048]:
        # ---- Halide GPU ----
        x, y = hl.Var("x"), hl.Var("y")
        input_buf = hl.Buffer(hl.Float(32), [N, N])
        np_input = np.random.choice([-1, 1], (N, N)).astype(np.float32)
        for ii in range(N):
            for jj in range(N):
                input_buf[ii, jj] = np_input[ii, jj]

        clamped = hl.BoundaryConditions.repeat_edge(input_buf)
        jacobi = hl.Func("jacobi")
        jacobi[x, y] = (clamped[x-1, y] + clamped[x+1, y] +
                         clamped[x, y-1] + clamped[x, y+1]) / 4.0

        target = hl.Target("x86-64-linux-cuda")
        xo, yo, xi, yi = hl.Var("xo"), hl.Var("yo"), hl.Var("xi"), hl.Var("yi")
        jacobi.gpu_tile(x, y, xo, yo, xi, yi, 32, 32, hl.TailStrategy.GuardWithIf)

        output_buf = hl.Buffer(hl.Float(32), [N, N])

        # Warmup with sync
        for _ in range(10):
            jacobi.realize(output_buf, target)
            cuda_sync()

        # Benchmark with sync
        t0 = time.perf_counter()
        for _ in range(50):
            jacobi.realize(output_buf, target)
            cuda_sync()
        h_ms = (time.perf_counter() - t0) / 50 * 1000

        # Read Halide output
        h_out = np.zeros((N, N), dtype=np.float32)
        for ii in range(N):
            for jj in range(N):
                h_out[ii, jj] = output_buf[ii, jj]

        # ---- Triton ----
        B = 32
        gc = N // B
        grid = torch.from_numpy(np_input.copy()).reshape(-1).cuda()
        out = torch.empty_like(grid)

        for _ in range(10):
            triton_jacobi_ij[(gc, gc)](grid, out, N=N, B=B)
        torch.cuda.synchronize()

        events = [(torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True)) for _ in range(50)]
        for s, e in events:
            s.record()
            triton_jacobi_ij[(gc, gc)](grid, out, N=N, B=B)
            e.record()
        torch.cuda.synchronize()
        t_ms = np.mean([s.elapsed_time(e) for s, e in events])

        t_out = out.cpu().numpy().reshape(N, N)

        # Correctness
        correct = ""
        if N <= 512:
            ref = np.zeros((N, N), dtype=np.float32)
            for ii in range(N):
                for jj in range(N):
                    ref[ii, jj] = (np_input[max(ii-1,0), jj] + np_input[min(ii+1,N-1), jj] +
                                   np_input[ii, max(jj-1,0)] + np_input[ii, min(jj+1,N-1)]) / 4.0
            h_ok = np.allclose(h_out, ref, atol=1e-5)
            t_ok = np.allclose(t_out, ref, atol=1e-5)
            correct = f"H={'OK' if h_ok else 'FAIL'} T={'OK' if t_ok else 'FAIL'}"
        else:
            cross = np.allclose(h_out, t_out, atol=1e-4)
            correct = f"cross={'OK' if cross else 'FAIL'}"

        ratio = h_ms / t_ms if t_ms > 0 else 0
        print(f"{N:<8} {h_ms:<14.4f} {t_ms:<14.4f} {ratio:<10.3f} {correct}")

        del grid, out
        torch.cuda.empty_cache()

    print()
    print("ratio > 1.0: Triton faster. ratio < 1.0: Halide faster.")
    print("=" * 70)


if __name__ == "__main__":
    main()
