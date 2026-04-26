# Pre-Commitment: Experiment Interpretation

Written before seeing any Triton kernel benchmark results.
Date: 2026-04-16

## Hypothesis

Algebraic substitution of boundary conditions (modulo replacing branches) produces
speedup that scales with lattice dimensionality, because higher dimensionality means
more boundary checks per site, more warp divergence from branches, and therefore
more benefit from eliminating those branches.

## What confirms the hypothesis

- Monotonic speedup increase with dimensionality (2D < 3D < 4D)
- Speedup ratio >2x across multiple lattice sizes at each dimensionality
- Warp divergence measurably higher in branch kernel than modulo kernel
- Divergence difference increases with dimensionality
- Speedup holds at tile sizes used by attention kernels (64-128)

## What weakens but does not kill the hypothesis

- Speedup exists but does not scale with dimensionality (flat across D)
- Speedup exists only at small lattice sizes, disappears at attention-relevant sizes
- Warp divergence difference exists but is small
- Speedup is real but caused by something other than divergence (e.g. instruction count)

If this happens: the paper's core claim (branch elimination) survives but the
dimensionality scaling story needs revision. The technique works but the
"scales with D" argument is wrong or overstated.

## What falsifies the hypothesis

- No meaningful speedup (<1.1x) at any size or dimensionality
- Speedup goes in the wrong direction (branch kernel faster)
- Warp divergence is identical between kernels
- Warp-uniform branch kernel (Kernel C) matches modulo performance, meaning
  the algebra is irrelevant and warp uniformity is the actual mechanism

If this happens: the PyTorch benchmark results were an artifact of the framework,
not the underlying mechanism. The paper's empirical claims must be retracted or
substantially revised. The theoretical framework (symbolic algebra, geometric
modeling) still has value but the performance motivation is undermined.

## What we do in each case

**Confirms:** Proceed with confidence. Add Triton results to the paper, replace
the PyTorch results as primary evidence.

**Weakens:** Revise the paper to present the speedup without the dimensionality
scaling claim. Investigate the actual mechanism. If it's instruction count rather
than divergence, reframe the paper around instruction reduction.

**Falsifies:** Do not hide or explain away. Report the negative result. Investigate
what caused the PyTorch benchmark to show the pattern it did. The theoretical
framework stands on its own merits but loses the empirical performance argument.

## Experiment 3 pre-commitment (warp-uniform branch)

If Kernel C (warp-uniform branch) matches Kernel B (modulo):
- The paper is actually about warp uniformity, not algebraic substitution
- Modulo is one method to achieve warp uniformity, not the fundamental insight
- This is a BETTER finding because it identifies the underlying principle
- Rewrite the paper around warp uniformity as the mechanism, algebra as one path to it
