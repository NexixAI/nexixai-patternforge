#include <stdlib.h>
/* Split: j-neighbors (contiguous stride) separate from i-neighbors (gather) */
void neighbor_2d_split(const float *grid, float *out, int N) {
    int mask = N - 1;
    for (int i = 0; i < N; i++) {
        int up   = (i - 1) & mask;
        int down = (i + 1) & mask;
        /* j-direction: left/right are contiguous in memory */
        /* Vectorizable: grid[i*N + (j-1)&mask] and grid[i*N + (j+1)&mask] */
        /* are stride-1 reads (almost, except at boundary) */
        for (int j = 0; j < N; j++) {
            int left  = (j - 1) & mask;
            int right = (j + 1) & mask;
            /* up*N and down*N are loop-invariant for the j loop */
            out[i*N+j] = grid[up*N+j] + grid[down*N+j] + grid[i*N+left] + grid[i*N+right];
        }
    }
}
