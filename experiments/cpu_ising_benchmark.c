/*
 * Phase 3: CPU Ising Model Benchmark
 *
 * Branch vs modulo boundary handling in scalar C code.
 * Validates the original thesis: on CPU, branch elimination
 * via algebraic substitution enables vectorization and reduces
 * branch misprediction penalties.
 *
 * Compile: gcc -O3 -march=native -o cpu_ising cpu_ising_benchmark.c -lm
 * Run:     ./cpu_ising
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

/* ============================================================
 * 2D implementations
 * ============================================================ */

/* Branch-based boundary */
static void neighbor_sum_2d_branch(const float *grid, float *out, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int up    = (i > 0)     ? i - 1 : N - 1;
            int down  = (i < N - 1) ? i + 1 : 0;
            int left  = (j > 0)     ? j - 1 : N - 1;
            int right = (j < N - 1) ? j + 1 : 0;

            out[i * N + j] = grid[up * N + j]
                           + grid[down * N + j]
                           + grid[i * N + left]
                           + grid[i * N + right];
        }
    }
}

/* Modulo boundary */
static void neighbor_sum_2d_modulo(const float *grid, float *out, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int up    = ((i - 1) + N) % N;
            int down  = (i + 1) % N;
            int left  = ((j - 1) + N) % N;
            int right = (j + 1) % N;

            out[i * N + j] = grid[up * N + j]
                           + grid[down * N + j]
                           + grid[i * N + left]
                           + grid[i * N + right];
        }
    }
}

/* Bitwise AND boundary (power-of-2 N only) */
static void neighbor_sum_2d_bitwise(const float *grid, float *out, int N) {
    int mask = N - 1;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            int up    = (i - 1) & mask;
            int down  = (i + 1) & mask;
            int left  = (j - 1) & mask;
            int right = (j + 1) & mask;

            out[i * N + j] = grid[up * N + j]
                           + grid[down * N + j]
                           + grid[i * N + left]
                           + grid[i * N + right];
        }
    }
}

/* ============================================================
 * 3D implementations
 * ============================================================ */

static void neighbor_sum_3d_branch(const float *grid, float *out, int N) {
    int N2 = N * N;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                int ip = (i < N - 1) ? i + 1 : 0;
                int im = (i > 0)     ? i - 1 : N - 1;
                int jp = (j < N - 1) ? j + 1 : 0;
                int jm = (j > 0)     ? j - 1 : N - 1;
                int kp = (k < N - 1) ? k + 1 : 0;
                int km = (k > 0)     ? k - 1 : N - 1;

                out[i*N2 + j*N + k] = grid[im*N2 + j*N + k]
                                    + grid[ip*N2 + j*N + k]
                                    + grid[i*N2 + jm*N + k]
                                    + grid[i*N2 + jp*N + k]
                                    + grid[i*N2 + j*N + km]
                                    + grid[i*N2 + j*N + kp];
            }
        }
    }
}

static void neighbor_sum_3d_modulo(const float *grid, float *out, int N) {
    int N2 = N * N;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                int ip = (i + 1) % N;
                int im = ((i - 1) + N) % N;
                int jp = (j + 1) % N;
                int jm = ((j - 1) + N) % N;
                int kp = (k + 1) % N;
                int km = ((k - 1) + N) % N;

                out[i*N2 + j*N + k] = grid[im*N2 + j*N + k]
                                    + grid[ip*N2 + j*N + k]
                                    + grid[i*N2 + jm*N + k]
                                    + grid[i*N2 + jp*N + k]
                                    + grid[i*N2 + j*N + km]
                                    + grid[i*N2 + j*N + kp];
            }
        }
    }
}

static void neighbor_sum_3d_bitwise(const float *grid, float *out, int N) {
    int N2 = N * N;
    int mask = N - 1;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                int ip = (i + 1) & mask;
                int im = (i - 1) & mask;
                int jp = (j + 1) & mask;
                int jm = (j - 1) & mask;
                int kp = (k + 1) & mask;
                int km = (k - 1) & mask;

                out[i*N2 + j*N + k] = grid[im*N2 + j*N + k]
                                    + grid[ip*N2 + j*N + k]
                                    + grid[i*N2 + jm*N + k]
                                    + grid[i*N2 + jp*N + k]
                                    + grid[i*N2 + j*N + km]
                                    + grid[i*N2 + j*N + kp];
            }
        }
    }
}

/* ============================================================
 * 4D implementations
 * ============================================================ */

static void neighbor_sum_4d_branch(const float *grid, float *out, int N) {
    int N2 = N * N, N3 = N2 * N;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                for (int l = 0; l < N; l++) {
                    int idx = i*N3 + j*N2 + k*N + l;
                    int ip = (i < N-1) ? i+1 : 0;
                    int im = (i > 0)   ? i-1 : N-1;
                    int jp = (j < N-1) ? j+1 : 0;
                    int jm = (j > 0)   ? j-1 : N-1;
                    int kp = (k < N-1) ? k+1 : 0;
                    int km = (k > 0)   ? k-1 : N-1;
                    int lp = (l < N-1) ? l+1 : 0;
                    int lm = (l > 0)   ? l-1 : N-1;

                    out[idx] = grid[im*N3 + j*N2 + k*N + l]
                             + grid[ip*N3 + j*N2 + k*N + l]
                             + grid[i*N3 + jm*N2 + k*N + l]
                             + grid[i*N3 + jp*N2 + k*N + l]
                             + grid[i*N3 + j*N2 + km*N + l]
                             + grid[i*N3 + j*N2 + kp*N + l]
                             + grid[i*N3 + j*N2 + k*N + lm]
                             + grid[i*N3 + j*N2 + k*N + lp];
                }
            }
        }
    }
}

static void neighbor_sum_4d_modulo(const float *grid, float *out, int N) {
    int N2 = N * N, N3 = N2 * N;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                for (int l = 0; l < N; l++) {
                    int idx = i*N3 + j*N2 + k*N + l;
                    int ip = (i+1)%N;     int im = ((i-1)+N)%N;
                    int jp = (j+1)%N;     int jm = ((j-1)+N)%N;
                    int kp = (k+1)%N;     int km = ((k-1)+N)%N;
                    int lp = (l+1)%N;     int lm = ((l-1)+N)%N;

                    out[idx] = grid[im*N3 + j*N2 + k*N + l]
                             + grid[ip*N3 + j*N2 + k*N + l]
                             + grid[i*N3 + jm*N2 + k*N + l]
                             + grid[i*N3 + jp*N2 + k*N + l]
                             + grid[i*N3 + j*N2 + km*N + l]
                             + grid[i*N3 + j*N2 + kp*N + l]
                             + grid[i*N3 + j*N2 + k*N + lm]
                             + grid[i*N3 + j*N2 + k*N + lp];
                }
            }
        }
    }
}

static void neighbor_sum_4d_bitwise(const float *grid, float *out, int N) {
    int N2 = N * N, N3 = N2 * N;
    int mask = N - 1;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                for (int l = 0; l < N; l++) {
                    int idx = i*N3 + j*N2 + k*N + l;
                    int ip = (i+1)&mask;  int im = (i-1)&mask;
                    int jp = (j+1)&mask;  int jm = (j-1)&mask;
                    int kp = (k+1)&mask;  int km = (k-1)&mask;
                    int lp = (l+1)&mask;  int lm = (l-1)&mask;

                    out[idx] = grid[im*N3 + j*N2 + k*N + l]
                             + grid[ip*N3 + j*N2 + k*N + l]
                             + grid[i*N3 + jm*N2 + k*N + l]
                             + grid[i*N3 + jp*N2 + k*N + l]
                             + grid[i*N3 + j*N2 + km*N + l]
                             + grid[i*N3 + j*N2 + kp*N + l]
                             + grid[i*N3 + j*N2 + k*N + lm]
                             + grid[i*N3 + j*N2 + k*N + lp];
                }
            }
        }
    }
}

/* ============================================================
 * Benchmark infrastructure
 * ============================================================ */

static double time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void init_grid(float *grid, int size) {
    for (int i = 0; i < size; i++)
        grid[i] = (rand() % 2) * 2.0f - 1.0f;
}

typedef void (*bench_fn_2d)(const float*, float*, int);
typedef void (*bench_fn_3d)(const float*, float*, int);
typedef void (*bench_fn_4d)(const float*, float*, int);

static double benchmark(void (*fn)(const float*, float*, int),
                        const float *grid, float *out, int N,
                        int warmup, int iters) {
    for (int i = 0; i < warmup; i++) fn(grid, out, N);

    double start = time_ms();
    for (int i = 0; i < iters; i++) fn(grid, out, N);
    double end = time_ms();

    return (end - start) / iters;
}

int main(void) {
    srand(42);

    printf("================================================================\n");
    printf("CPU ISING MODEL BENCHMARK\n");
    printf("Branch vs Modulo vs Bitwise on scalar C code\n");
    printf("Compiled with: gcc -O3 -march=native\n");
    printf("================================================================\n\n");

    /* 2D benchmarks */
    printf("--- 2D ---\n");
    printf("%-10s %-10s %-12s %-12s %-12s %-10s %-10s\n",
           "Size", "Sites", "Branch ms", "Modulo ms", "Bitwise ms", "Mod spd", "Bit spd");
    printf("-----------------------------------------------------------------------\n");

    int sizes_2d[] = {64, 128, 256, 512, 1024, 2048};
    int n2d = sizeof(sizes_2d) / sizeof(sizes_2d[0]);
    for (int si = 0; si < n2d; si++) {
        int N = sizes_2d[si];
        int total = N * N;
        float *grid = (float*)malloc(total * sizeof(float));
        float *out  = (float*)malloc(total * sizeof(float));
        init_grid(grid, total);

        int iters = (N <= 256) ? 200 : (N <= 512) ? 50 : 10;
        int warmup = 3;

        double t_branch  = benchmark(neighbor_sum_2d_branch,  grid, out, N, warmup, iters);
        double t_modulo  = benchmark(neighbor_sum_2d_modulo,  grid, out, N, warmup, iters);
        double t_bitwise = benchmark(neighbor_sum_2d_bitwise, grid, out, N, warmup, iters);

        printf("%-10d %-10d %-12.3f %-12.3f %-12.3f %-10.3f %-10.3f\n",
               N, total, t_branch, t_modulo, t_bitwise,
               t_branch / t_modulo, t_branch / t_bitwise);

        free(grid);
        free(out);
    }

    /* 3D benchmarks */
    printf("\n--- 3D ---\n");
    printf("%-10s %-10s %-12s %-12s %-12s %-10s %-10s\n",
           "Size", "Sites", "Branch ms", "Modulo ms", "Bitwise ms", "Mod spd", "Bit spd");
    printf("-----------------------------------------------------------------------\n");

    int sizes_3d[] = {16, 32, 64, 128};
    int n3d = sizeof(sizes_3d) / sizeof(sizes_3d[0]);
    for (int si = 0; si < n3d; si++) {
        int N = sizes_3d[si];
        int total = N * N * N;
        float *grid = (float*)malloc(total * sizeof(float));
        float *out  = (float*)malloc(total * sizeof(float));
        init_grid(grid, total);

        int iters = (N <= 32) ? 200 : (N <= 64) ? 20 : 5;
        int warmup = 2;

        double t_branch  = benchmark(neighbor_sum_3d_branch,  grid, out, N, warmup, iters);
        double t_modulo  = benchmark(neighbor_sum_3d_modulo,  grid, out, N, warmup, iters);
        double t_bitwise = benchmark(neighbor_sum_3d_bitwise, grid, out, N, warmup, iters);

        printf("%-10d %-10d %-12.3f %-12.3f %-12.3f %-10.3f %-10.3f\n",
               N, total, t_branch, t_modulo, t_bitwise,
               t_branch / t_modulo, t_branch / t_bitwise);

        free(grid);
        free(out);
    }

    /* 4D benchmarks */
    printf("\n--- 4D ---\n");
    printf("%-10s %-10s %-12s %-12s %-12s %-10s %-10s\n",
           "Size", "Sites", "Branch ms", "Modulo ms", "Bitwise ms", "Mod spd", "Bit spd");
    printf("-----------------------------------------------------------------------\n");

    int sizes_4d[] = {8, 16, 32};
    int n4d = sizeof(sizes_4d) / sizeof(sizes_4d[0]);
    for (int si = 0; si < n4d; si++) {
        int N = sizes_4d[si];
        int total = N * N * N * N;
        float *grid = (float*)malloc(total * sizeof(float));
        float *out  = (float*)malloc(total * sizeof(float));
        init_grid(grid, total);

        int iters = (N <= 16) ? 100 : 5;
        int warmup = 2;

        double t_branch  = benchmark(neighbor_sum_4d_branch,  grid, out, N, warmup, iters);
        double t_modulo  = benchmark(neighbor_sum_4d_modulo,  grid, out, N, warmup, iters);
        double t_bitwise = benchmark(neighbor_sum_4d_bitwise, grid, out, N, warmup, iters);

        printf("%-10d %-10d %-12.3f %-12.3f %-12.3f %-10.3f %-10.3f\n",
               N, total, t_branch, t_modulo, t_bitwise,
               t_branch / t_modulo, t_branch / t_bitwise);

        free(grid);
        free(out);
    }

    printf("\n================================================================\n");
    printf("NOTES:\n");
    printf("  Mod spd = branch_time / modulo_time (>1 = modulo faster)\n");
    printf("  Bit spd = branch_time / bitwise_time (>1 = bitwise faster)\n");
    printf("  Compiled with -O3 -march=native (autovectorization enabled)\n");
    printf("  If modulo/bitwise are faster, gcc vectorized them but not branch\n");
    printf("================================================================\n");

    return 0;
}
