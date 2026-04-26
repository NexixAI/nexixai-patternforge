# Problem Statement: Symbolic Substitution for N-Dimensional Neighbor Reference Optimization

## The Core Problem

Any computation over a structured grid or lattice requires accessing neighboring elements. In one dimension this is trivial: `a[i-1]` and `a[i+1]`. In two dimensions: 4 face-adjacent neighbors. In three: 6. In N dimensions: `2N` face-adjacent, or `3^N - 1` including all diagonal neighbors.

The access pattern has two components:

1. **Interior references:** Straightforward index arithmetic. `a[i+1][j][k]` etc.
2. **Boundary conditions:** What happens at the edges. Periodic (wraparound), clamped (repeat edge value), reflective (mirror), or zero-padded.

The conventional implementation uses conditional branching for boundary handling:

```
if (i == 0) neighbor = a[N-1][j]      // wrap
else neighbor = a[i-1][j]              // normal
```

This is correct but has cascading performance consequences:

- Branch prediction fails at boundaries, stalling the pipeline
- The non-uniform control flow prevents vectorization
- The compiler cannot prove loop invariants across the branch
- Cache prefetching is defeated by unpredictable access patterns
- The code scales poorly with dimensionality (branches multiply combinatorially)

## The Symbolic Substitution Insight

The periodic boundary condition can be expressed algebraically:

```
neighbor = a[(i-1+N) % N][j]          // always correct, no branch
```

This is the trivial case (toroidal topology via modulo). But the insight generalizes:

**Any boundary condition that can be expressed as an algebraic function of the index and the dimension size eliminates the branch and enables compiler optimization.**

Further optimizations become available:

- Power-of-2 dimensions: `(i-1) & (N-1)` replaces modulo with a single-cycle bitwise AND
- Precomputed neighbor tables: the entire access pattern becomes a gather operation mappable to SIMD lanes
- Symmetric patterns: if the access pattern is invariant under rotation/reflection of the lattice, the number of unique computations is reduced

## What's Missing: The General Framework

The modulo substitution for periodic boundaries is well-known. What does not exist is:

1. **A symbolic algebra that expresses arbitrary neighbor reference patterns in N dimensions.** Not just "face-adjacent with periodic boundaries" but arbitrary neighbor sets (stencils of any order, non-uniform spacing, multi-scale patterns) with arbitrary boundary conditions, described symbolically.

2. **A compiler that takes such symbolic descriptions and generates optimized code.** The compiler would:
   - Analyze the symbolic pattern for exploitable structure (periodicity, symmetry, separability)
   - Select the optimal substitution (modulo, bitwise, table lookup, gather) per dimension
   - Emit vectorized, tiled, cache-optimized code for the target architecture
   - Support multiple backends (CUDA, Triton, CPU AVX/NEON, etc.)

3. **Dimensional generality.** The framework should handle xD without requiring per-dimension code. You describe the pattern once symbolically. The compiler generates code for any dimensionality.

## Why It's Still Open

The problem sits at the intersection of:

- **Compiler optimization** (symbolic analysis, loop transformations, vectorization)
- **Computational physics** (lattice methods, boundary conditions, stencil computations)
- **Hardware architecture** (memory hierarchy, SIMD, GPU warp scheduling)
- **Machine learning systems** (attention kernels, GNN message passing)

Each community solves their specific cases by hand. The physics community hand-writes stencil kernels. The ML community hand-writes attention kernels. The compiler community builds general frameworks (Halide, TVM, Triton) that are closer to the goal but still require manual specification of tiling and access patterns.

Nobody has built the symbolic layer that sits above all of these and recognizes that they're all instances of the same problem: structured neighbor reference in N-dimensional space.

## The Opportunity

When this research was first conceived (2004-2006), the primary application was physics simulation (Ising model, molecular dynamics). The commercial value was limited to HPC.

Today the primary application is LLM inference. Attention computation is the bottleneck of a multi-billion dollar industry. Every new attention variant requires hand-written kernels because there is no framework that can generate them from a pattern description. FlashAttention, PagedAttention, RingAttention, sliding window attention, sparse attention, grouped-query attention, multi-latent attention: each one is a specific neighbor reference pattern that someone hand-optimized.

A general symbolic framework that could generate optimized kernels for any attention pattern from a symbolic description would be directly applicable to the most compute-intensive operation in modern AI.
