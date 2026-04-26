#include <stdlib.h>
void neighbor_2d_branch(const float *grid, float *out, int N) {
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
