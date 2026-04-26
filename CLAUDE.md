# CLAUDE.md — patternforge

Symbolic algebra and compiler framework for N-dimensional neighbor reference pattern optimization. Public mirror of academic research.

## What This Is

Research project + Python implementation. Formalizes the problem of optimizing structured neighbor access patterns in N-dimensional matrices. Applications span Ising model simulation, finite difference PDE solvers, GNN message passing, and LLM attention kernels.

The mathematical foundation is "lattice algebra" (the research origin); the implementation framework is PatternForge.

## Tech

- Python 3.10+
- Triton (for GPU kernel generation)
- Halide (for CPU comparison benchmarks)
- pytest for unit tests
- numpy

## Structure

- `patternforge/` — Python implementation: pattern.py, modeler.py, codegen.py
- `docs/paper/` — research paper (`patternforge-paper.md`)
- `docs/research/` — problem statement, research origins, attention application notes
- `experiments/` — benchmark scripts (Triton, Halide, CPU vectorization)
- `tests/` — unit tests
- `PLAN.md` — implementation plan

## Key Principle

Neighbor reference patterns in N-dimensional space can be expressed as symbolic substitution rules. A target-aware compiler can transform those rules into optimized memory operations specialized for the target backend (GPU memory layout, CPU interior/boundary decomposition, etc.). This eliminates the need to hand-write kernels for each specific pattern, dimensionality, and target.

## Running tests

```
PYTHONPATH=. python3 -m pytest tests/ -x --tb=short
```

47 unit tests cover the modeler, codegen, and pattern abstractions.

## Process

LatticeOS calibration loop: PRS → plan → execute → calibrate → verify. PRS files (when added) live at `docs/specs/vX.Y/prs.md`.
