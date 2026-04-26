# patternforge

> **Public mirror.** Sanitized public release of an academic research project.

PatternForge is a target-aware compiler framework for N-dimensional neighbor reference patterns. It takes symbolic descriptions of access patterns over structured grids and generates optimized GPU and CPU kernels: stencil computations, lattice simulations, and attention kernels.

The mathematical foundation is "lattice algebra" (research origin); the framework that compiles it is PatternForge.

## What this addresses

Every system that computes over structured neighbor relationships in N-dimensional space faces the same problem: how do you express and optimize the access pattern?

In a 2D Ising model, each site references 4 neighbors. In 3D, 6 or 26. In N-dim, the count grows combinatorially but the patterns have exploitable structure. Today, every application hand-writes its access patterns:

- **LLM attention:** FlashAttention is a hand-optimized CUDA kernel for one specific 2D access pattern. Every new variant (sliding window, sparse, grouped-query, multi-latent) requires a new hand-written kernel.
- **Physics simulations:** Ising model, molecular dynamics, lattice QCD all hand-code neighbor references per dimensionality and boundary condition.
- **Graph neural networks:** Message passing over structured graphs is neighbor reference computation with application-specific access patterns.
- **PDE solvers:** Finite difference stencils are neighbor reference patterns. Each new stencil order requires new code.

PatternForge proposes a single symbolic representation that captures the structure, plus a target-aware compiler that selects the right optimization per backend (memory layout for GPU, interior/boundary decomposition for CPU vectorization).

## Status

- Paper: `docs/paper/patternforge-paper.md` — research summary with experimental validation
- Implementation: `patternforge/` Python package
- Tests: 47 unit tests pass
- Experimental validation: 2D, 3D, 4D access patterns benchmarked

## Repository layout

```
patternforge/                Python package: pattern.py, modeler.py, codegen.py, etc.
docs/
  paper/                     research paper
  research/                  problem statement, origins, applications
experiments/                 benchmark scripts (Triton, Halide, CPU vectorization)
tests/                       unit tests
PLAN.md                      implementation plan
```

## Origins

Originated from doctoral research at the University of California, Irvine (2004-2006), formalizing lattice-algebra optimization of multi-dimensional matrix neighbor references for the Ising model. The PhD work was interrupted by other commitments. The problem space remained open and is now directly applicable to modern compiler optimization for ML kernels.

## License

MIT License. See `LICENSE`.

## Companion repository

This research has implications for the broader [LatticeOS / Trust Engine](https://github.com/NexixAI) governance framework — particularly for runtime kernel selection in agent inference paths. PatternForge is technically independent and usable on its own.
