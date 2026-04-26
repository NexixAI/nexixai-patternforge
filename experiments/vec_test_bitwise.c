#include <stdlib.h>
void neighbor_2d_bitwise(const float *grid, float *out, int N) {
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
