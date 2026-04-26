#include <stdlib.h>
/* Interior-only: no boundary handling, pure stride-1 access */
void neighbor_2d_interior(const float * restrict grid, float * restrict out, int N) {
    for (int i = 1; i < N-1; i++) {
        for (int j = 1; j < N-1; j++) {
            out[i*N+j] = grid[(i-1)*N+j] + grid[(i+1)*N+j] + grid[i*N+(j-1)] + grid[i*N+(j+1)];
        }
    }
}
