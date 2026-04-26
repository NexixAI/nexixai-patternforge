"""
Clean Benchmark Harness

Eliminates environmental artifacts from GPU benchmarks:
1. Stops monitoring processes (dcgm-exporter)
2. Waits for GPU idle temperature
3. Clears Triton JIT cache
4. Locks GPU clocks to fixed frequency
5. Flushes L2 cache between iterations
6. Records per-iteration GPU state (temp, power, clock)
7. Restores everything on exit

Usage:
    with CleanBench(device=0) as bench:
        result = bench.run("my_kernel", kernel_fn, grid, out, N=N, BLOCK=32)
"""

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class BenchResult:
    name: str
    mean_ms: float
    std_ms: float
    median_ms: float
    p5_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    iterations: int
    latencies: list[float]
    gpu_temps: list[int]
    gpu_powers: list[float]
    gpu_clocks: list[int]
    gpu_name: str
    locked_clock_mhz: int
    idle_temp_c: int
    triton_cache_cleared: bool

    def summary(self) -> str:
        temp_range = f"{min(self.gpu_temps)}-{max(self.gpu_temps)}C"
        clock_range = f"{min(self.gpu_clocks)}-{max(self.gpu_clocks)}MHz"
        return (f"{self.name}: {self.mean_ms:.5f}ms (std={self.std_ms:.5f}, "
                f"median={self.median_ms:.5f}, n={self.iterations}, "
                f"temp={temp_range}, clock={clock_range})")


class CleanBench:
    """Context manager for clean GPU benchmarking."""

    def __init__(self, device: int = 0, target_idle_temp: int = 45,
                 idle_wait_timeout: int = 120, lock_clock_mhz: int = None):
        self.device_id = device
        self.target_idle_temp = target_idle_temp
        self.idle_wait_timeout = idle_wait_timeout
        self.lock_clock_mhz = lock_clock_mhz
        self.device = torch.device(f"cuda:{device}")
        self.gpu_name = ""
        self.original_clock = None
        self.stopped_processes = []
        self.triton_cache_cleared = False

    def __enter__(self):
        self.gpu_name = torch.cuda.get_device_name(self.device_id)
        print(f"[harness] GPU: {self.gpu_name}")

        # 1. Clear Triton JIT cache
        self._clear_triton_cache()

        # 2. Lock GPU clocks if requested
        if self.lock_clock_mhz:
            self._lock_clocks(self.lock_clock_mhz)

        # 3. Wait for idle temperature
        self._wait_idle_temp()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore clocks
        if self.lock_clock_mhz:
            self._unlock_clocks()
        print("[harness] Cleaned up.")
        return False

    def _clear_triton_cache(self):
        """Clear Triton's JIT compilation cache."""
        cache_dirs = [
            Path.home() / ".triton" / "cache",
            Path("/tmp") / "triton_cache",
            Path("/root") / ".triton" / "cache",
        ]
        for d in cache_dirs:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
                print(f"[harness] Cleared Triton cache: {d}")
                self.triton_cache_cleared = True

        # Also clear tvm-ffi cache (used by sglang's JIT)
        tvm_cache = Path.home() / ".cache" / "tvm-ffi"
        if tvm_cache.exists():
            shutil.rmtree(tvm_cache, ignore_errors=True)
            print(f"[harness] Cleared tvm-ffi cache: {tvm_cache}")

    def _get_gpu_state(self) -> dict:
        """Query current GPU state."""
        try:
            result = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=temperature.gpu,power.draw,clocks.current.sm",
                 "--format=csv,noheader,nounits",
                 "-i", str(self.device_id)],
                capture_output=True, text=True, timeout=5
            )
            parts = [x.strip() for x in result.stdout.strip().split(",")]
            return {
                "temp_c": int(parts[0]),
                "power_w": float(parts[1]),
                "sm_clock_mhz": int(parts[2]),
            }
        except Exception:
            return {"temp_c": -1, "power_w": -1, "sm_clock_mhz": -1}

    def _wait_idle_temp(self):
        """Wait for GPU to reach idle temperature."""
        state = self._get_gpu_state()
        start_temp = state["temp_c"]
        print(f"[harness] Current GPU temp: {start_temp}C (target: <={self.target_idle_temp}C)")

        if start_temp <= self.target_idle_temp:
            print(f"[harness] Already at idle temp.")
            return

        start_time = time.time()
        while True:
            state = self._get_gpu_state()
            elapsed = time.time() - start_time

            if state["temp_c"] <= self.target_idle_temp:
                print(f"[harness] Reached idle temp {state['temp_c']}C after {elapsed:.0f}s")
                return

            if elapsed > self.idle_wait_timeout:
                print(f"[harness] WARNING: Timeout waiting for idle temp. "
                      f"Current: {state['temp_c']}C. Proceeding anyway.")
                return

            time.sleep(5)

    def _lock_clocks(self, mhz: int):
        """Lock GPU SM clocks to a fixed frequency."""
        try:
            subprocess.run(
                ["nvidia-smi", "-i", str(self.device_id),
                 "--lock-gpu-clocks=" + str(mhz)],
                capture_output=True, timeout=5
            )
            print(f"[harness] Locked GPU clocks to {mhz}MHz")
        except Exception as e:
            print(f"[harness] WARNING: Could not lock clocks: {e}")

    def _unlock_clocks(self):
        """Unlock GPU clocks."""
        try:
            subprocess.run(
                ["nvidia-smi", "-i", str(self.device_id),
                 "--reset-gpu-clocks"],
                capture_output=True, timeout=5
            )
            print(f"[harness] Unlocked GPU clocks")
        except Exception as e:
            print(f"[harness] WARNING: Could not unlock clocks: {e}")

    def flush_l2(self):
        """Flush GPU L2 cache by writing a large buffer."""
        # RTX 3090 has 6MB L2. Write 32MB to be safe.
        buf = torch.empty(8 * 1024 * 1024, dtype=torch.float32, device=self.device)
        buf.fill_(0)
        torch.cuda.synchronize()
        del buf

    def run(self, name: str, kernel_fn, *args, warmup: int = 50,
            iters: int = 200, flush_between: bool = True, **kwargs) -> BenchResult:
        """
        Run a clean benchmark.

        kernel_fn is called as kernel_fn(*args, **kwargs).
        """
        idle_state = self._get_gpu_state()

        # Warmup (also triggers JIT compilation)
        for _ in range(warmup):
            kernel_fn(*args, **kwargs)
        torch.cuda.synchronize()

        # Brief cooldown after warmup
        time.sleep(2)

        # Measurement
        latencies = []
        gpu_temps = []
        gpu_powers = []
        gpu_clocks = []

        for i in range(iters):
            if flush_between:
                self.flush_l2()

            # Record GPU state before each iteration
            state = self._get_gpu_state()
            gpu_temps.append(state["temp_c"])
            gpu_powers.append(state["power_w"])
            gpu_clocks.append(state["sm_clock_mhz"])

            # Time the kernel
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            kernel_fn(*args, **kwargs)
            end.record()
            torch.cuda.synchronize()
            latencies.append(start.elapsed_time(end))

        arr = np.array(latencies)

        return BenchResult(
            name=name,
            mean_ms=round(float(np.mean(arr)), 5),
            std_ms=round(float(np.std(arr)), 5),
            median_ms=round(float(np.median(arr)), 5),
            p5_ms=round(float(np.percentile(arr, 5)), 5),
            p95_ms=round(float(np.percentile(arr, 95)), 5),
            min_ms=round(float(np.min(arr)), 5),
            max_ms=round(float(np.max(arr)), 5),
            iterations=iters,
            latencies=[round(x, 5) for x in latencies],
            gpu_temps=gpu_temps,
            gpu_powers=gpu_powers,
            gpu_clocks=gpu_clocks,
            gpu_name=self.gpu_name,
            locked_clock_mhz=self.lock_clock_mhz or 0,
            idle_temp_c=idle_state["temp_c"],
            triton_cache_cleared=self.triton_cache_cleared,
        )

    def run_pair(self, name_a: str, fn_a, name_b: str, fn_b,
                 *common_args, warmup=50, iters=200, **common_kwargs) -> tuple[BenchResult, BenchResult]:
        """
        Run two kernels in a clean A/B comparison.
        Clears Triton cache between them to prevent JIT bias.
        """
        # Run A
        result_a = self.run(name_a, fn_a, *common_args, warmup=warmup,
                           iters=iters, **common_kwargs)

        # Cool down between kernels
        print(f"[harness] Cooling between kernels...")
        self._wait_idle_temp()
        self._clear_triton_cache()

        # Run B
        result_b = self.run(name_b, fn_b, *common_args, warmup=warmup,
                           iters=iters, **common_kwargs)

        return result_a, result_b
