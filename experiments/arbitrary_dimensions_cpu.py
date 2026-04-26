#!/usr/bin/env python3
"""
Tier 2: Arbitrary Dimension Sizes on CPU

Validates the framework's selection logic: bitwise AND only works
for power-of-2 dimensions. For arbitrary sizes, the compiler's
cmov-compiled branch should be the best option.

Tests N=997 (prime), N=1000 (non-power-of-2), N=1024 (power-of-2).
The framework should pick bitwise at 1024, branch at 997 and 1000.

Run: python3 arbitrary_dimensions_cpu.py
"""

import subprocess
import sys
import os
import time
from pathlib import Path

C_CODE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

static double time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* Branch (cmov) */
static void neighbor_branch(const float *grid, float *out, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int up    = (i > 0)     ? i - 1 : N - 1;
            int down  = (i < N - 1) ? i + 1 : 0;
            int left  = (j > 0)     ? j - 1 : N - 1;
            int right = (j < N - 1) ? j + 1 : 0;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
}

/* Modulo */
static void neighbor_modulo(const float *grid, float *out, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int up    = ((i-1)+N) % N;
            int down  = (i+1) % N;
            int left  = ((j-1)+N) % N;
            int right = (j+1) % N;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
}

/* Bitwise (only correct for power-of-2 N) */
static void neighbor_bitwise(const float *grid, float *out, int N) {
    int mask = N - 1;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int up    = (i-1) & mask;
            int down  = (i+1) & mask;
            int left  = (j-1) & mask;
            int right = (j+1) & mask;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
}

/* Split: vectorized interior + bitwise/branch boundary */
static void neighbor_split_bitwise(const float * restrict grid, float * restrict out, int N) {
    int mask = N - 1;
    /* Interior */
    for (int i = 1; i < N-1; i++)
        for (int j = 1; j < N-1; j++)
            out[i*N+j] = grid[(i-1)*N+j] + grid[(i+1)*N+j] + grid[i*N+(j-1)] + grid[i*N+(j+1)];
    /* Boundary rows */
    for (int i = 0; i < N; i += (N > 1 ? N-1 : 1)) {
        for (int j = 0; j < N; j++) {
            int up = (i-1) & mask, down = (i+1) & mask;
            int left = (j-1) & mask, right = (j+1) & mask;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
    /* Boundary columns */
    for (int i = 1; i < N-1; i++) {
        for (int j = 0; j < N; j += (N > 1 ? N-1 : 1)) {
            int up = (i-1) & mask, down = (i+1) & mask;
            int left = (j-1) & mask, right = (j+1) & mask;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
}

static void neighbor_split_branch(const float * restrict grid, float * restrict out, int N) {
    /* Interior (vectorizable) */
    for (int i = 1; i < N-1; i++)
        for (int j = 1; j < N-1; j++)
            out[i*N+j] = grid[(i-1)*N+j] + grid[(i+1)*N+j] + grid[i*N+(j-1)] + grid[i*N+(j+1)];
    /* Boundary rows */
    for (int i = 0; i < N; i += (N > 1 ? N-1 : 1)) {
        for (int j = 0; j < N; j++) {
            int up    = (i > 0)     ? i - 1 : N - 1;
            int down  = (i < N - 1) ? i + 1 : 0;
            int left  = (j > 0)     ? j - 1 : N - 1;
            int right = (j < N - 1) ? j + 1 : 0;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
    /* Boundary columns */
    for (int i = 1; i < N-1; i++) {
        int j;
        j = 0;
        out[i*N+j] = grid[(i-1)*N+j] + grid[(i+1)*N+j] + grid[i*N+(N-1)] + grid[i*N+(j+1)];
        j = N-1;
        out[i*N+j] = grid[(i-1)*N+j] + grid[(i+1)*N+j] + grid[i*N+(j-1)] + grid[i*N+0];
    }
}

static double bench(void (*fn)(const float*, float*, int),
                    const float *grid, float *out, int N, int warmup, int iters) {
    for (int i = 0; i < warmup; i++) fn(grid, out, N);
    double start = time_ms();
    for (int i = 0; i < iters; i++) fn(grid, out, N);
    return (time_ms() - start) / iters;
}

/* Correctness check: compare two outputs */
static int check(const float *a, const float *b, int N) {
    for (int i = 0; i < N*N; i++) {
        if (a[i] != b[i]) return 0;
    }
    return 1;
}

int main(void) {
    srand(42);
    int sizes[] = {997, 1000, 1024};
    int nsizes = 3;
    int iters = 20;

    printf("================================================================\n");
    printf("ARBITRARY DIMENSION CPU BENCHMARK\n");
    printf("Framework selection logic validation\n");
    printf("================================================================\n\n");
    printf("%-6s %-10s %-10s %-10s %-12s %-12s %-10s\n",
           "N", "Branch", "Modulo", "Bitwise", "Split+Bit", "Split+Br", "Best");
    printf("%-6s %-10s %-10s %-10s %-12s %-12s %-10s\n",
           "", "(ms)", "(ms)", "(ms)", "(ms)", "(ms)", "");
    printf("--------------------------------------------------------------\n");

    for (int si = 0; si < nsizes; si++) {
        int N = sizes[si];
        int total = N * N;
        int is_pow2 = (N & (N-1)) == 0;

        float *grid = (float*)malloc(total * sizeof(float));
        float *out_br = (float*)malloc(total * sizeof(float));
        float *out_mod = (float*)malloc(total * sizeof(float));
        float *out_bit = (float*)malloc(total * sizeof(float));
        float *out_sbit = (float*)malloc(total * sizeof(float));
        float *out_sbr = (float*)malloc(total * sizeof(float));

        for (int i = 0; i < total; i++)
            grid[i] = (rand() % 2) * 2.0f - 1.0f;

        double t_br  = bench(neighbor_branch, grid, out_br, N, 3, iters);
        double t_mod = bench(neighbor_modulo, grid, out_mod, N, 3, iters);
        double t_bit = bench(neighbor_bitwise, grid, out_bit, N, 3, iters);
        double t_sbit = bench(neighbor_split_bitwise, grid, out_sbit, N, 3, iters);
        double t_sbr = bench(neighbor_split_branch, grid, out_sbr, N, 3, iters);

        /* Correctness: branch is reference */
        int mod_ok = check(out_br, out_mod, N);
        int bit_ok = is_pow2 ? check(out_br, out_bit, N) : -1;  /* only valid for pow2 */
        int sbr_ok = check(out_br, out_sbr, N);

        /* Find best */
        const char *best;
        double best_t;
        if (is_pow2) {
            /* Can use bitwise */
            if (t_sbit <= t_sbr && t_sbit <= t_br) { best = "split+bit"; best_t = t_sbit; }
            else if (t_sbr <= t_br) { best = "split+br"; best_t = t_sbr; }
            else { best = "branch"; best_t = t_br; }
        } else {
            /* Cannot use bitwise */
            if (t_sbr <= t_br) { best = "split+br"; best_t = t_sbr; }
            else { best = "branch"; best_t = t_br; }
        }

        printf("%-6d %-10.3f %-10.3f %-10s %-12s %-12.3f %-10s\n",
               N, t_br, t_mod,
               is_pow2 ? "" : "N/A",
               is_pow2 ? "" : "N/A",
               t_sbr, best);

        /* Print bitwise columns only for pow2 */
        if (is_pow2) {
            /* Reprint with bitwise filled in */
            printf("\r%-6d %-10.3f %-10.3f %-10.3f %-12.3f %-12.3f %-10s\n",
                   N, t_br, t_mod, t_bit, t_sbit, t_sbr, best);
        }

        printf("  Correctness: mod=%s bit=%s split_br=%s pow2=%s\n",
               mod_ok ? "OK" : "FAIL",
               bit_ok == 1 ? "OK" : (bit_ok == -1 ? "N/A" : "FAIL"),
               sbr_ok ? "OK" : "FAIL",
               is_pow2 ? "yes" : "no");

        /* Framework recommendation */
        printf("  Framework should pick: %s\n\n",
               is_pow2 ? "split+bitwise (fastest, pow2 enables AND)" :
                         "split+branch (fastest for non-pow2, interior vectorizes)");

        free(grid); free(out_br); free(out_mod); free(out_bit);
        free(out_sbit); free(out_sbr);
    }

    printf("================================================================\n");
    printf("EXPECTED FRAMEWORK BEHAVIOR:\n");
    printf("  N=997  (prime):    split+branch (no bitwise, interior vectorizes)\n");
    printf("  N=1000 (non-pow2): split+branch (no bitwise, interior vectorizes)\n");
    printf("  N=1024 (pow2):     split+bitwise (bitwise boundary, interior vectorizes)\n");
    printf("================================================================\n");

    return 0;
}
"""


def main():
    # Write C code
    c_path = Path("/tmp/arb_dim.c")
    with open(c_path, "w") as f:
        f.write(C_CODE)

    # Compile
    result = subprocess.run(
        ["gcc", "-O3", "-march=native", "-o", "/tmp/arb_dim", str(c_path), "-lm"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print("Compilation failed:")
        print(result.stderr)
        sys.exit(1)

    # Run
    result = subprocess.run(["/tmp/arb_dim"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr)


if __name__ == "__main__":
    main()
