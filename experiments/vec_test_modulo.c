#include <stdlib.h>
void neighbor_2d_modulo(const float *grid, float *out, int N) {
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
