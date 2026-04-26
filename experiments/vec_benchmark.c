#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

void neighbor_branch(const float *grid, float *out, int N) {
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

void neighbor_bitwise(const float *grid, float *out, int N) {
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

void neighbor_split(const float * restrict grid, float * restrict out, int N) {
    int mask = N - 1;
    /* Interior: vectorizable */
    for (int i = 1; i < N-1; i++) {
        for (int j = 1; j < N-1; j++) {
            out[i*N+j] = grid[(i-1)*N+j] + grid[(i+1)*N+j] + grid[i*N+(j-1)] + grid[i*N+(j+1)];
        }
    }
    /* Boundary rows (i=0 and i=N-1): bitwise */
    for (int i = 0; i < N; i += (N-1)) {
        for (int j = 0; j < N; j++) {
            int up    = (i-1) & mask;
            int down  = (i+1) & mask;
            int left  = (j-1) & mask;
            int right = (j+1) & mask;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
    /* Boundary columns (j=0 and j=N-1, interior rows already done) */
    for (int i = 1; i < N-1; i++) {
        for (int j = 0; j < N; j += (N-1)) {
            int up    = (i-1) & mask;
            int down  = (i+1) & mask;
            int left  = (j-1) & mask;
            int right = (j+1) & mask;
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
}

int main(void) {
    srand(42);
    printf("%-10s %-12s %-12s %-12s %-10s %-10s\n",
           "N", "Branch ms", "Bitwise ms", "Split ms", "Bit spd", "Split spd");
    printf("-------------------------------------------------------------------\n");

    int sizes[] = {256, 512, 1024, 2048};
    for (int si = 0; si < 4; si++) {
        int N = sizes[si];
        int total = N * N;
        float *grid = (float*)malloc(total * sizeof(float));
        float *out  = (float*)malloc(total * sizeof(float));
        for (int i = 0; i < total; i++) grid[i] = (rand()%2)*2.0f - 1.0f;

        int iters = (N <= 512) ? 100 : 20;

        /* Warmup */
        for (int i = 0; i < 3; i++) { neighbor_branch(grid,out,N); neighbor_bitwise(grid,out,N); neighbor_split(grid,out,N); }

        double t0 = time_ms(); for (int i = 0; i < iters; i++) neighbor_branch(grid,out,N); double t_br = (time_ms()-t0)/iters;
        double t1 = time_ms(); for (int i = 0; i < iters; i++) neighbor_bitwise(grid,out,N); double t_bw = (time_ms()-t1)/iters;
        double t2 = time_ms(); for (int i = 0; i < iters; i++) neighbor_split(grid,out,N); double t_sp = (time_ms()-t2)/iters;

        printf("%-10d %-12.3f %-12.3f %-12.3f %-10.3f %-10.3f\n",
               N, t_br, t_bw, t_sp, t_br/t_bw, t_br/t_sp);

        free(grid); free(out);
    }
    return 0;
}
