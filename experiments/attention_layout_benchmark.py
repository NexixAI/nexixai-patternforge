#!/usr/bin/env python3
"""
Phase 2: Attention Kernel Layout Benchmark

Tests whether the layout optimization insight (execution-memory alignment)
applies to attention computation. Simple causal attention in Triton with
different KV cache memory layouts.

This is the bridge between Ising model and the commercial application.

Run: CUDA_VISIBLE_DEVICES=0 python3 attention_layout_benchmark.py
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
# Attention kernels with different KV layouts
# ============================================================

# Layout A: Standard (batch, heads, seq, dim) - "bhsd"
# K/V stored as [B, H, S, D] - dim is fastest-varying

@triton.jit
def attention_bhsd(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    B: tl.constexpr, H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Causal dot-product attention with K/V in (batch, heads, seq, dim) layout."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_sq = tl.program_id(2)  # query sequence block

    q_start = pid_sq * BLOCK_S

    # Base offsets for this (batch, head)
    bh_offset = pid_b * H * S * D + pid_h * S * D

    # Load query block: [BLOCK_S, D]
    q_offs_s = q_start + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)
    q_mask = q_offs_s[:, None] < S
    Q_block = tl.load(Q_ptr + bh_offset + q_offs_s[:, None] * D + d_offs[None, :], mask=q_mask)

    # Accumulator for output
    acc = tl.zeros((BLOCK_S, D), dtype=tl.float32)
    row_max = tl.full((BLOCK_S,), float('-inf'), dtype=tl.float32)
    row_sum = tl.zeros((BLOCK_S,), dtype=tl.float32)

    # Iterate over key/value blocks
    for kv_start in range(0, S, BLOCK_S):
        kv_offs = kv_start + tl.arange(0, BLOCK_S)
        kv_mask = kv_offs[None, :] < S

        # Causal mask: query position must be >= key position
        causal = q_offs_s[:, None] >= kv_offs[None, :]

        # Load K block: [BLOCK_S, D] -> need [D, BLOCK_S] for matmul
        # bhsd layout: K[b, h, s, d] = K_ptr + b*H*S*D + h*S*D + s*D + d
        K_block = tl.load(K_ptr + bh_offset + kv_offs[:, None] * D + d_offs[None, :],
                         mask=(kv_offs[:, None] < S))

        # QK^T: [BLOCK_S, D] x [D, BLOCK_S] -> [BLOCK_S, BLOCK_S]
        qk = tl.dot(Q_block, tl.trans(K_block))

        # Apply causal mask
        qk = tl.where(causal & kv_mask, qk, float('-inf'))

        # Online softmax
        block_max = tl.max(qk, axis=1)
        new_max = tl.maximum(row_max, block_max)
        exp_old = tl.exp(row_max - new_max)
        exp_new = tl.exp(qk - new_max[:, None])
        exp_new = tl.where(causal & kv_mask, exp_new, 0.0)

        new_sum = row_sum * exp_old + tl.sum(exp_new, axis=1)
        acc = acc * exp_old[:, None]

        # Load V block and accumulate
        V_block = tl.load(V_ptr + bh_offset + kv_offs[:, None] * D + d_offs[None, :],
                         mask=(kv_offs[:, None] < S))
        acc += tl.dot(exp_new.to(V_block.dtype), V_block)

        row_max = new_max
        row_sum = new_sum

    # Normalize
    acc = acc / row_sum[:, None]
    tl.store(Out_ptr + bh_offset + q_offs_s[:, None] * D + d_offs[None, :], acc, mask=q_mask)


# Layout B: Sequence-first (batch, seq, heads, dim) - "bshd"
# K/V stored as [B, S, H, D] - dim is fastest, then heads, then seq

@triton.jit
def attention_bshd(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    B: tl.constexpr, H: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Causal attention with K/V in (batch, seq, heads, dim) layout."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_sq = tl.program_id(2)

    q_start = pid_sq * BLOCK_S
    q_offs_s = q_start + tl.arange(0, BLOCK_S)
    d_offs = tl.arange(0, D)

    # bshd layout: X[b, s, h, d] = X_ptr + b*S*H*D + s*H*D + h*D + d
    q_base = pid_b * S * H * D + pid_h * D
    q_mask = q_offs_s[:, None] < S
    Q_block = tl.load(Q_ptr + q_base + q_offs_s[:, None] * H * D + d_offs[None, :], mask=q_mask)

    acc = tl.zeros((BLOCK_S, D), dtype=tl.float32)
    row_max = tl.full((BLOCK_S,), float('-inf'), dtype=tl.float32)
    row_sum = tl.zeros((BLOCK_S,), dtype=tl.float32)

    for kv_start in range(0, S, BLOCK_S):
        kv_offs = kv_start + tl.arange(0, BLOCK_S)
        kv_mask = kv_offs[None, :] < S
        causal = q_offs_s[:, None] >= kv_offs[None, :]

        # bshd: K[b, s, h, d] stride is s*H*D for sequence dim
        K_block = tl.load(K_ptr + q_base + kv_offs[:, None] * H * D + d_offs[None, :],
                         mask=(kv_offs[:, None] < S))

        qk = tl.dot(Q_block, tl.trans(K_block))
        qk = tl.where(causal & kv_mask, qk, float('-inf'))

        block_max = tl.max(qk, axis=1)
        new_max = tl.maximum(row_max, block_max)
        exp_old = tl.exp(row_max - new_max)
        exp_new = tl.exp(qk - new_max[:, None])
        exp_new = tl.where(causal & kv_mask, exp_new, 0.0)
        new_sum = row_sum * exp_old + tl.sum(exp_new, axis=1)
        acc = acc * exp_old[:, None]

        V_block = tl.load(V_ptr + q_base + kv_offs[:, None] * H * D + d_offs[None, :],
                         mask=(kv_offs[:, None] < S))
        acc += tl.dot(exp_new.to(V_block.dtype), V_block)

        row_max = new_max
        row_sum = new_sum

    acc = acc / row_sum[:, None]
    tl.store(Out_ptr + q_base + q_offs_s[:, None] * H * D + d_offs[None, :], acc, mask=q_mask)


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


def bench_attention(name, kernel, Q, K, V, Out, B, H, S, D, BLOCK_S, warmup=20, iters=100):
    device = Q.device
    grid = (B, H, S // BLOCK_S)

    for _ in range(warmup):
        kernel[grid](Q, K, V, Out, B=B, H=H, S=S, D=D, BLOCK_S=BLOCK_S)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(iters):
        flush_l2(device)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        kernel[grid](Q, K, V, Out, B=B, H=H, S=S, D=D, BLOCK_S=BLOCK_S)
        e.record()
        torch.cuda.synchronize()
        latencies.append(s.elapsed_time(e))

    arr = np.array(latencies)
    gpu = get_gpu_state()

    return {
        "layout": name,
        "B": B, "H": H, "S": S, "D": D,
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "gpu_temp_c": gpu["temp_c"],
        "gpu_power_w": gpu["power_w"],
    }


def main():
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    print("=" * 80)
    print("ATTENTION LAYOUT BENCHMARK")
    print("Phase 2: Does layout optimization apply to attention?")
    print("=" * 80)
    print(f"GPU: {gpu_name}")
    print(f"Layouts: bhsd (standard) vs bshd (seq-first)")
    print(f"100 iters per measurement, L2 flush, 20 warmup")
    print("=" * 80)

    all_results = []
    BLOCK_S = 32

    configs = [
        # (B, H, S, D)
        (1, 8, 256, 64),
        (1, 8, 512, 64),
        (1, 8, 1024, 64),
        (1, 16, 512, 64),
        (1, 32, 512, 64),
        (4, 8, 256, 64),
        (4, 8, 512, 64),
        (4, 16, 512, 64),
        (1, 8, 512, 128),
        (1, 8, 1024, 128),
    ]

    print(f"\n{'Config':<25} {'Layout':<10} {'Mean ms':<12} {'Std':<10} {'Speedup':<10}")
    print("-" * 67)

    for B, H, S, D in configs:
        config_str = f"B={B} H={H} S={S} D={D}"

        # bhsd layout
        Q_bhsd = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        K_bhsd = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        V_bhsd = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
        O_bhsd = torch.empty_like(Q_bhsd)

        try:
            r_bhsd = bench_attention("bhsd", attention_bhsd,
                                    Q_bhsd, K_bhsd, V_bhsd, O_bhsd,
                                    B, H, S, D, BLOCK_S)
        except Exception as e:
            print(f"{config_str:<25} bhsd       ERROR: {e}")
            del Q_bhsd, K_bhsd, V_bhsd, O_bhsd
            torch.cuda.empty_cache()
            continue

        # bshd layout (same data, different memory order)
        Q_bshd = Q_bhsd.permute(0, 2, 1, 3).contiguous()
        K_bshd = K_bhsd.permute(0, 2, 1, 3).contiguous()
        V_bshd = V_bhsd.permute(0, 2, 1, 3).contiguous()
        O_bshd = torch.empty_like(Q_bshd)

        try:
            r_bshd = bench_attention("bshd", attention_bshd,
                                    Q_bshd, K_bshd, V_bshd, O_bshd,
                                    B, H, S, D, BLOCK_S)
        except Exception as e:
            print(f"{config_str:<25} bshd       ERROR: {e}")
            del Q_bhsd, K_bhsd, V_bhsd, O_bhsd, Q_bshd, K_bshd, V_bshd, O_bshd
            torch.cuda.empty_cache()
            continue

        speedup = r_bhsd["mean_ms"] / r_bshd["mean_ms"] if r_bshd["mean_ms"] > 0 else 0
        r_bshd["speedup_vs_bhsd"] = round(speedup, 4)

        print(f"{config_str:<25} {'bhsd':<10} {r_bhsd['mean_ms']:<12} {r_bhsd['std_ms']:<10}")
        print(f"{'':.<25} {'bshd':<10} {r_bshd['mean_ms']:<12} {r_bshd['std_ms']:<10} {speedup:.3f}x")

        all_results.extend([r_bhsd, r_bshd])

        del Q_bhsd, K_bhsd, V_bhsd, O_bhsd, Q_bshd, K_bshd, V_bshd, O_bshd
        torch.cuda.empty_cache()

    # Summary
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    bshd_speedups = [r["speedup_vs_bhsd"] for r in all_results if r.get("speedup_vs_bhsd")]
    if bshd_speedups:
        print(f"  bshd vs bhsd speedups: {[f'{s:.3f}x' for s in bshd_speedups]}")
        print(f"  mean={np.mean(bshd_speedups):.3f}x min={min(bshd_speedups):.3f}x max={max(bshd_speedups):.3f}x")
    print()
    print("  >1.0 means bshd (seq-first) is faster than bhsd (standard)")
    print("  <1.0 means bhsd (standard) is faster")
    print("=" * 80)

    path = Path("/tmp/attention-layout-results.json")
    with open(path, "w") as f:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "results": all_results}, f, indent=2)
    print(f"\nData: {path}")


if __name__ == "__main__":
    main()
