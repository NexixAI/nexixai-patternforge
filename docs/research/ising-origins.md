# Origins: Ising Model Latency Reduction

## Original Research Context

**Thesis:** Ising Model Latency Reduction from Compiler Optimizations in Multi-Dimensional Matrix Neighbor References

**Period:** circa 2004-2006

**Author:** Emily Yoshida

**Status:** PhD candidacy, research interrupted

## The Ising Model as Motivating Application

The Ising model is a lattice of interacting spins. Each site on the lattice has a value (+1 or -1) and interacts with its nearest neighbors. The energy of the system depends on the alignment of neighboring spins. Simulation involves iterating over every site, computing the neighbor interaction, and updating the spin state.

In 2D, this is a simple grid with 4 neighbors per site. In 3D, 6 neighbors. The computation is dominated by neighbor access: for every site, read the values of all neighbors, compute the interaction energy, decide whether to flip the spin.

The conventional implementation uses conditional logic for boundary handling. On a 2D lattice of size NxN:

```
for i in 0..N:
    for j in 0..N:
        // Each neighbor access requires boundary check
        up    = (i > 0)   ? grid[i-1][j] : grid[N-1][j]  // or 0 for clamped
        down  = (i < N-1) ? grid[i+1][j] : grid[0][j]
        left  = (j > 0)   ? grid[i][j-1] : grid[i][N-1]
        right = (j < N-1) ? grid[i][j+1] : grid[i][0]
        
        energy = -J * grid[i][j] * (up + down + left + right)
```

Four branches per site. In 3D, six. In xD, 2*D. At the boundaries, the branches evaluate differently than in the interior, defeating branch prediction, preventing vectorization, and creating non-uniform cache access patterns.

## Key Finding: Symbolic Substitution

Replacing the conditional boundary logic with algebraic expressions (modulo for periodic boundaries) eliminated all branches:

```
for i in 0..N:
    for j in 0..N:
        up    = grid[(i-1+N) % N][j]
        down  = grid[(i+1) % N][j]
        left  = grid[i][(j-1+N) % N]
        right = grid[i][(j+1) % N]
        
        energy = -J * grid[i][j] * (up + down + left + right)
```

This branchless version enabled the compiler to:

- Vectorize the inner loop (uniform control flow)
- Optimize cache prefetching (predictable access pattern)
- Apply loop tiling for cache blocking
- Unroll without branch-related constraints

The performance improvement was significant, particularly as dimensionality increased and the branch count grew.

## Unfinished Direction: General Symbolic Substitution

The modulo substitution for periodic boundaries was the starting point. The research was heading toward a general framework:

1. **Non-periodic boundary conditions as symbolic substitutions.** Clamped: `min(max(i-1, 0), N-1)`. Reflective: more complex but still expressible algebraically. Each boundary type becomes a substitution rule, not a branch.

2. **xD generalization.** Instead of writing substitution rules per dimension, define them once symbolically and let the compiler instantiate for any dimensionality.

3. **Compiler-level pattern recognition.** The compiler would recognize neighbor reference patterns in source code and apply the appropriate symbolic substitution automatically, without programmer intervention.

4. **Non-uniform neighbor sets.** Beyond face-adjacent neighbors to arbitrary stencils (diagonal neighbors, second-order neighbors, application-specific patterns) expressed in the same symbolic framework.

This direction was not completed. The research was interrupted by military service.

## Connection to Modern Applications

The Ising model is a special case of lattice computation. The general problem (structured neighbor reference in N-dimensional space) now appears as the central computation in:

- LLM attention mechanisms
- Graph neural network message passing
- Convolutional neural network filter application
- Finite difference PDE solvers
- Molecular dynamics force computation

The hand-optimized kernels that the ML community writes today (FlashAttention, PagedAttention, etc.) are solving the same problem that the Ising model research identified: optimizing structured neighbor access patterns in multi-dimensional arrays. They're solving it one kernel at a time. The general framework remains unbuilt.
