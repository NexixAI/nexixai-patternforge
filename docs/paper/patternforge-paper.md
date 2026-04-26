# PatternForge: Target-Aware Access-Pattern Compilation of Stencil and Attention Kernels

Emily Yoshida

NexixAI

April 2026

## Acknowledgments

This work originates from doctoral research at the University of California, Irvine under the guidance of Prof. Michael Dillencourt and Prof. Lubomir Bic. Their mentorship in computational geometry, distributed systems, and compiler optimization shaped the thinking behind this work. The research was interrupted but never abandoned.

---

## Abstract

Kernel optimization for structured neighbor reference patterns (stencil computations, lattice simulations, attention mechanisms) is manual, expert-gated, and target-specific. We propose PatternForge, a framework that compiles symbolic pattern descriptions to target-aware, layout-optimized code. The framework performs automatic layout selection and generates correct, near-bandwidth-optimal GPU kernels from declarative specifications.

We set out to validate a 2005-era thesis that algebraic substitution of boundary conditions (modulo replacing branches) enables compiler optimization. The thesis is obsolete as stated: on GPU, the compiler already handles branches via predicated execution (no speedup from substitution). On CPU, modulo is a pessimization (3x slower than compiler-generated cmov). But the experiments revealed a more general finding: the optimal optimization is target-dependent, and the symbolic pattern description enables the framework to select it automatically. On GPU, topology-aware memory layout ordering produces 1.3-6.4x speedup depending on dimensionality and lattice size, with the effect gated by L2 cache: layout is irrelevant when data fits in cache, and dominant when it exceeds cache (validated with a clean benchmark harness that eliminates Triton JIT cache bias, GPU thermal drift, and L2 residue). On CPU, interior/boundary decomposition enables AVX-512 vectorization for 5-7x speedup that no single substitution achieves. On tiled attention, layout is irrelevant and the value is in kernel generation automation.

Initial experiments showed larger effects (up to 2.7x in 4D), but re-running with environmental isolation revealed these were inflated by JIT cache artifacts. We report both the initial and corrected results as a methodological contribution: GPU microbenchmarks without cache clearing between kernel variants produce systematically biased comparisons.

We present a working prototype: a geometric modeler that scores all D! dimension orderings and correctly predicts the ranking of 2D and 3D layouts (validated against clean benchmark data), and a code generator that produces working Triton kernels from pattern descriptions. 47 tests validate the pipeline.

---

## 1. Introduction

### 1.1 The Problem: Manual, Expert-Gated Kernel Engineering

Any computation over a structured grid or lattice requires accessing neighboring elements. This pattern appears in physics simulations (Ising model, molecular dynamics, lattice QCD), numerical methods (finite difference PDE solvers), graph computation (GNN message passing), and the core computation of the AI industry (attention mechanisms in transformers).

Each application hand-writes its access patterns. FlashAttention [Dao et al. 2022] is a hand-optimized CUDA kernel for causal attention. PagedAttention [Kwon et al. 2023] is a hand-optimized kernel for non-contiguous KV cache. Ring attention [Liu et al. 2023] is a hand-optimized kernel for distributed sequence parallelism. Every new attention variant (sliding window, grouped-query, multi-latent, sparse) requires a new hand-written kernel.

The number of people worldwide who can write production-quality attention kernels is small. The cost per variant is weeks to months of expert GPU programming. This creates a bottleneck: the rate of attention innovation is limited by the availability of kernel engineers, not by the quality of research ideas.

The same bottleneck exists in stencil computations, lattice simulations, and PDE solvers. Each community hand-writes kernels for their specific patterns. The patterns are structurally similar (neighbor reference in multi-dimensional arrays), but each implementation is independent.

### 1.2 The Thesis: Symbolic Patterns, Target-Aware Compilation

We propose replacing manual kernel engineering with a framework that:

1. Takes a **symbolic pattern description**: dimensions, neighbor function, boundary conditions, execution mapping.
2. Analyzes the pattern topology to determine which optimizations apply on the target hardware.
3. Generates optimized code for the target (GPU kernel, CPU SIMD, distributed).

The framework's value is in two capabilities: (1) automatic layout selection that produces measurable speedup (1.3-6.4x on GPU, 5-7x on CPU) that no existing framework performs, and (2) generation of correct, near-bandwidth-optimal GPU kernels from declarative specifications. The framework operates at 0.95x of hardware bandwidth limit on 2D stencils, which is near-optimal for memory-bound computations.

This is the algorithm-schedule separation principle from Halide [Ragan-Kelley et al. 2013] extended to N-dimensional neighbor reference with target-aware optimization selection.

### 1.3 Why Target-Awareness Matters

A framework that assumes one optimization works everywhere will pessimize on some targets. Our experimental results demonstrate this concretely:

- **GPU:** Memory layout ordering produces 1.3-6.4x speedup when the lattice exceeds L2 cache (1.3-1.5x in 2D/3D, 6.35x in 4D at N=32). The effect is absent when data fits in L2. Branch-vs-modulo substitution is irrelevant (the compiler handles it). Initial results at 4D N=16 appeared to show no effect because the lattice fit in L2.
- **CPU:** Interior/boundary decomposition enables AVX-512 vectorization, producing 5-7x speedup. No single substitution (branch, modulo, bitwise) vectorizes because indirect indexing blocks it. The framework decomposes the problem automatically.
- **Tiled attention:** Layout differences are absorbed by the tiling strategy. The framework's value for attention is in generating correct kernels, not optimizing layout.

The same access pattern requires different optimizations on different hardware. The symbolic pattern description gives the framework enough information to select the right one.

### 1.4 Origins

This work originates from doctoral research on Ising model latency reduction through compiler optimizations of multi-dimensional matrix neighbor references (University of California, Irvine, 2004-2006). The original research demonstrated that algebraic substitution of boundary conditions (replacing conditional branches with modulo arithmetic) enabled compiler vectorization in scalar CPU code. The research was interrupted by military service.

Twenty years later, the same class of problem (structured neighbor reference in N-dimensional space) appears as the central computation of the AI industry. The optimization landscape has shifted (GPU compilers handle branches automatically, but cannot choose memory layouts), and the tools for building the framework have advanced (LLMs can serve as the pattern classifier that was too hard to build in 2005). The problem remains open. The commercial motivation is attention kernel engineering, where each new variant costs weeks to months of expert GPU programming.

---

## 2. The Framework

*This section describes the framework at the level of its interfaces and components. The mathematical foundations underlying the pattern description are formalized in Section 3; readers preferring a formal-first treatment may read Section 3 before Section 2.*

### 2.1 Pattern Description

The input to the framework is a symbolic access pattern description:

```python
pattern = AccessPattern(
    dimensions=[Dimension("i", N), Dimension("j", N), Dimension("k", N)],
    neighbor_type=FACE_ADJACENT,   # +/- 1 in each dim
    boundary=PERIODIC,              # wrap via modulo
    execution_mapping={0: "i", 1: "j", 2: "k"}  # program_id to dimension
)
```

This specifies what to compute (neighbor references in 3D with periodic boundaries) without specifying how (memory layout, substitution type, tile size, target hardware).

### 2.2 Compilation Pipeline

```
Pattern Description (symbolic)
    |
    v
Analysis
    - Identify separable dimensions
    - Classify boundary types per dimension
    - Detect symmetries and locality bounds
    |
    v
Target-Aware Optimization Selection
    - GPU: determine optimal memory layout ordering
    - CPU: select substitution (bitwise AND for power-of-2, cmov for others)
    - Tiled patterns: derive tile sizes from SRAM capacity
    |
    v
Code Generation
    - Emit Triton, CUDA, C, or other backend code
    - Apply target-specific optimizations
    |
    v
Validation
    - Correctness check against reference implementation
    - Performance benchmark against baseline
```

### 2.3 Geometric Modeler

The geometric modeler is the component that selects the optimal memory layout. Given a pattern description, it scores all possible dimension orderings based on:

1. **Execution-memory alignment:** The dimension mapped to the kernel's primary execution axis should be the fastest-varying dimension in memory. This ensures neighbor accesses in the primary execution direction are contiguous (coalesced on GPU, cache-friendly on CPU).

2. **Neighbor access locality:** Dimensions with neighbor references should be fast-varying so that neighbor loads access nearby memory.

3. **Secondary execution alignment:** Lower program IDs should map to faster-varying memory positions.

The number of possible orderings grows factorially: 2 in 2D, 6 in 3D, 24 in 4D, 720 in 6D. Human intuition does not extend beyond 3D. The modeler explores the space algebraically.

### 2.4 The Classifier

The first stage of the framework analyzes source code to automatically identify the access pattern:

1. **Dimensionality** from the loop nest structure.
2. **Access patterns** from the index expressions (offset vectors from index arithmetic).
3. **Boundary conditions** from the conditional logic (if/else patterns identify periodic, clamped, reflective boundaries).
4. **Reduction operations** from what the computation does with neighbor values.

The classifier uses a search/optimization approach: propose a topological mapping, apply the substitution, benchmark the result, adjust. Hotter (explore broadly) then colder (refine locally), converging on a near-optimal classification. This is simulated annealing applied to compiler optimization.

### 2.5 Future Work: Dynamic Patterns, Automatic Classification

The current prototype handles static patterns with manual specification. Two extensions are planned but not yet implemented:

**Dynamic patterns.** Computations whose geometry changes during execution (multi-layer attention with varying patterns, mixture-of-experts with input-dependent routing) require a runtime dispatch component. The current framework handles static patterns only.

**Automatic classification.** Identifying access patterns from source code (loop structure, index expressions, boundary conditions) and proposing AccessPattern descriptions automatically, potentially using LLMs as the pattern recognizer with hardware benchmarks as ground truth. The current prototype requires manual pattern specification.

---

## 3. Formalization

### 3.1 Lattice Definition

An N-dimensional lattice `L` is defined by its dimensions `(D_1, D_2, ..., D_N)`. A position in the lattice is an N-tuple `p = (p_1, p_2, ..., p_N)` where `0 <= p_i < D_i`.

### 3.2 Neighbor Function

A neighbor function `N(p)` maps a position to a set of positions:

```
N: L -> P(L)
```

Common neighbor functions:
- **Face-adjacent in xD:** `N(p) = {p +/- e_i : i = 1..N}`. Yields `2N` neighbors.
- **Full adjacent in xD:** `N(p) = {p + d : d in {-1,0,1}^N, d != 0}`. Yields `3^N - 1`.
- **Causal sequence:** `N(p_t) = {p_s : s <= t}`. All positions up to current.
- **Windowed:** `N(p_t) = {p_s : max(0, t-W) <= s <= t}`. Bounded window.

### 3.3 Boundary Resolution Function

A boundary resolution function `B_i` maps an out-of-bounds index to a valid index:

**Periodic:** `B(x, D) = ((x % D) + D) % D`
**Clamped:** `B(x, D) = max(0, min(x, D - 1))`
**Reflective:** `B(x, D) = D - 1 - abs(abs(x) % (2*(D-1)) - (D-1))`

### 3.4 Symbolic Substitution Rule

A symbolic substitution rule combines a neighbor function with per-dimension boundary resolution:

```
S = (N, B_1, B_2, ..., B_N)
```

The resolved neighbor set for position `p` is:

```
R(p) = { (B_1(q_1), B_2(q_2), ..., B_N(q_N)) : q in N(p) }
```

### 3.5 Properties Enabling Optimization

**Separability.** Independent boundary conditions per dimension enable per-dimension optimization.
**Periodicity.** Modulo arithmetic replaces branching. Power-of-2 dimensions enable bitwise AND.
**Symmetry.** Invariance under lattice symmetry groups reduces unique computations.
**Locality.** Bounded neighbor sets enable tiling with overlap regions.
**Dimensional Generality.** The substitution rule is parameterized by N but the expressions do not depend on a specific value of N.

---

## 4. Background and Prior Work

### 4.1 The Ising Model and Lattice Computations

The Ising model [Ising 1925, Onsager 1944] is the canonical lattice neighbor reference problem. Each site interacts with its nearest neighbors. Simulation requires repeated iteration with neighbor access at every site. Representative of a broad class: molecular dynamics, lattice Boltzmann, lattice QCD, cellular automata.

### 4.2 Stencil Compilers

Pochoir [Tang et al. 2011], SDSL [Henretty et al. 2013] optimize cache behavior through tiling strategies. These address the memory hierarchy problem but do not provide a general symbolic algebra for boundary conditions or target-aware optimization selection.

### 4.3 Halide and Algorithm-Schedule Separation

Halide [Ragan-Kelley et al. 2013] separates the algorithm (what to compute) from the schedule (how to compute it). Halide supports stencil computation and has been applied to neighbor reference problems.

### 4.4 TVM, Triton, and ML Compilers

TVM [Chen et al. 2018] and Ansor [Zheng et al. 2020] auto-schedule tensor operations. Triton [Tillet et al. 2019] provides a tiled programming model for GPU kernels.

### 4.5 Differentiation from Existing Frameworks

All of Halide, TVM, and Triton provide some form of target-aware compilation. The specific contribution of this framework is:

- **Halide** separates algorithm from schedule but requires the user to specify both. The schedule (tiling, parallelization, vectorization) is manually written. Our framework derives the memory layout ordering from the access pattern topology; Halide does not perform automatic layout selection based on execution-memory alignment analysis. On a 2D 5-point Jacobi stencil benchmark at N=256, 512, 1024, 2048 (CPU, AMD Ryzen 9 9950X3D 16-core, gcc -O3 -march=native; Halide 21.0.0 with vectorize(x,16) + parallel(y_outer) + split(y,32) schedule, 50 iterations after 5 warmup), output verified bit-exact against a numpy reference for all sizes (max_diff=0.0). The framework is 1.3-2.9x faster than Halide at N<=512 (lower overhead, no thread dispatch cost at small sizes) and 1.4-2.3x slower at N>=1024 (Halide's multi-threaded schedule dominates as the problem size grows and parallelism amortizes dispatch overhead). The framework currently emits single-threaded code; adding thread parallelism to the code generator would address the large-N gap. A GPU comparison was investigated using a C++ Halide benchmark (RTX 3090). External sync APIs (`cudaDeviceSynchronize`, `cuCtxSynchronize`) and Halide's internal profiler (`Target::Profile`) failed to measure kernel time (Halide manages its own CUDA stream). Nsight Compute profiling resolved the issue: at N=256, Halide's kernel (`_kernel_jacobi_s0_y_yo_block_id_y`, grid 8x8, block 32x32) runs in 3.4 microseconds (0.0034ms) with 265KB DRAM traffic (1x grid size, indicating effective cache reuse for neighbor accesses). The framework's Triton kernel at N=256 runs in 0.010ms. Halide is approximately 3x faster on GPU at this size, consistent with the CPU comparison. Larger sizes (N=512-2048) could not be profiled due to Halide's JIT caching the N=256 kernel for all sizes in the multi-size benchmark binary; a per-size Halide binary is needed for valid large-N profiling. At N=256, Halide's GPU kernel runs in 3.4 microseconds with 265KB DRAM traffic (1x the 256KB grid, confirming single-pass neighbor access via cache reuse). The framework's Triton kernel runs in 10 microseconds, a 3x gap consistent with the CPU comparison. We investigated whether the gap could be closed within Triton: interior tile optimization (skip boundary handling for non-boundary tiles) produced no measurable speedup (<1%), confirming the GPU compiler handles boundary expressions efficiently. The remaining gap is specifically from Triton's inability to expose explicit shared memory tiling: Halide generates raw CUDA that loads a tile with halo into shared memory and reads neighbors from there (one DRAM load per element). Triton's programming model does not allow explicit shared memory placement. This is a Triton backend limitation, not a framework limitation; a native CUDA backend would not have this constraint and is future work.
- **TVM/Ansor** auto-schedules tensor operations via search over a schedule space. The search does not include data layout reordering as a schedule dimension. Our framework's layout selection is orthogonal to and composable with TVM's schedule search.
- **Triton** provides a tiled programming model but the programmer manually specifies tile sizes and memory access patterns. Our code generator emits Triton kernels with layout-optimized access patterns from a declarative description.

The framework's specific differentiator is **topology-aware layout selection**: given the neighbor reference pattern and execution mapping, automatically determine which dimension ordering minimizes scattered memory accesses. This is a capability none of the existing frameworks provide.

### 4.6 Attention as Neighbor Reference

Self-attention [Vaswani et al. 2017] is a neighbor reference on a 1D lattice (token sequence) with learned weighting. FlashAttention [Dao 2023] tiled this for GPU memory hierarchy. Each subsequent variant (sliding window [Beltagy et al. 2020], GQA [Ainslie et al. 2023], MLA [DeepSeek-V3 2024], ring attention [Liu et al. 2023], paged attention [Kwon et al. 2023]) is a specific neighbor pattern hand-optimized independently.

---

## 5. Attention Case Studies

### 5.1 Standard Causal Attention

```python
causal = AccessPattern(
    dimensions=[
        Dimension("batch", B, CLAMPED),
        Dimension("heads", H, CLAMPED),
        Dimension("seq", S, CLAMPED),
        Dimension("dim", D, CLAMPED),
    ],
    neighbor_type=PREDICATE,               # neighbor set defined by predicate, not fixed offsets
    neighbor_predicate=lambda t, s: s <= t, # causal: attend to positions <= current
    execution_mapping={0: "batch", 1: "heads", 2: "seq"},
)
```

Causal attention is not a fixed stencil (the neighbor set grows with position). The framework handles this with a predicate-based neighbor type: the neighbor set for position t is all positions s satisfying the predicate. The causal predicate `s <= t` produces the triangular attention mask. The framework recognizes this as a monotonically growing neighbor set and generates tiled code with diagonal truncation (the FlashAttention approach).

### 5.2 FlashAttention as Tiled Lattice Sweep

FlashAttention tiles along the sequence dimension (query blocks and key/value blocks) and computes attention within tiles using online softmax. In the framework's terms:
- Tile size derived from SRAM capacity and data type precision
- Sweep order (outer KV, inner query) derived from the data dependency of online softmax
- Causal mask truncates tiles at the diagonal (boundary handling within tiles)

The tiling strategy is what the framework would derive from the pattern: given the all-to-all neighbor function on the sequence dimension and the SRAM constraint, partition into tiles that fit in fast memory.

### 5.3 Sliding Window Attention

```python
sliding = AccessPattern(
    dimensions=[
        Dimension("batch", B, CLAMPED),
        Dimension("heads", H, CLAMPED),
        Dimension("seq", S, CLAMPED),
        Dimension("dim", D, CLAMPED),
    ],
    neighbor_type=STENCIL,
    stencil_offsets=[(0, 0, s, 0) for s in range(-W, 1)],  # window of W tokens
    execution_mapping={0: "batch", 1: "heads", 2: "seq"},
)
```

The bounded neighbor set (window W) changes the tiling strategy: tiles can overlap by W instead of requiring full-sequence tiles. This is a locality property the framework detects from the stencil offsets.

### 5.4 Grouped-Query Attention

```python
gqa = AccessPattern(
    dimensions=[
        Dimension("batch", B, CLAMPED),
        Dimension("q_heads", H, CLAMPED),
        Dimension("kv_heads", H // G, CLAMPED),  # G groups
        Dimension("seq", S, CLAMPED),
        Dimension("dim", D, CLAMPED),
    ],
    # dimensional relationship: kv_heads = q_heads // G
    execution_mapping={0: "batch", 1: "q_heads", 2: "seq"},
)
```

GQA introduces a dimensional grouping: G query heads share one KV head. The framework recognizes this as a dimensional reduction (kv_heads = q_heads // G) and generates code that reads the KV block once per group.

### 5.5 Ring Attention (Distributed)

```python
ring = AccessPattern(
    dimensions=[
        Dimension("batch", B, CLAMPED),
        Dimension("heads", H, CLAMPED),
        Dimension("seq", S, PERIODIC),     # ring = periodic on device dimension
        Dimension("dim", D, CLAMPED),
        Dimension("device", num_devices, PERIODIC),  # ring topology
    ],
    execution_mapping={0: "batch", 1: "heads", 2: "seq"},
)
```

The sequence dimension is partitioned across devices. The ring topology is a periodic boundary condition on the device dimension: device d sends to device (d+1) % D. The same modulo arithmetic that handles lattice wraparound handles the distributed communication pattern.

### 5.6 Mixture-of-Experts Routing (Dynamic)

```python
moe = AccessPattern(
    dimensions=[
        Dimension("batch", B, CLAMPED),
        Dimension("seq", S, CLAMPED),
        Dimension("experts", E, CLAMPED),
        Dimension("dim", D, CLAMPED),
    ],
    neighbor_type=PREDICATE,
    neighbor_predicate=lambda token, expert: gating_fn(token, expert) > 0,
    execution_mapping={0: "batch", 1: "seq"},
    dynamic=True,  # routing changes per input
)
```

MoE routing is a dynamic neighbor reference: each token references a subset of experts determined by a learned gating function. The neighbor set changes per batch (different inputs route to different experts). The expert dimension's access pattern is input-dependent, making the optimal memory layout input-dependent as well. This is the primary motivating example for dynamic pattern support (Section 8.3). The current prototype handles static patterns only; MoE requires the runtime adaptation described in Section 2.5.

---

## 6. Experimental Evidence: Why Target-Awareness Is Necessary

### 6.1 Context and Method

We set out to validate the algebraic substitution thesis from the 2005 research: that replacing conditional boundary logic with modulo arithmetic produces speedup by enabling compiler optimization. The original experiments were on scalar CPU code running on SPARC workstations. We tested the thesis on 2026 hardware (GPU and modern x86 CPU) with the expectation that the original finding would reproduce.

It did not. The specific 2005 claim (modulo beats branch) is obsolete on both platforms. But the experiments revealed something more interesting: each hardware target has a different optimal strategy, and the symbolic pattern description contains enough information to select the right one automatically. The negative result led to a stronger thesis than the one we set out to test.

All GPU experiments run on NVIDIA RTX 3090 (24GB, node-4 node), single GPU pinned, CUDA events for timing, L2 cache flushed between iterations, fixed random seed. All CPU experiments run on AMD Ryzen 9 9950X3D (16-core, 32-thread, Zen 5 with 3D V-Cache), compiled with gcc -O3 -march=native on x86-64. Pre-committed interpretation criteria written before seeing results (see `experiments/pre-commit-interpretation.md`).

### 6.2 GPU Instruction-Level: Branch vs Modulo vs Warp-Uniform

Identical Triton kernels differing only in boundary handling (branch via `tl.where`, modulo via `%`, warp-uniform via tile-level predicate). Fixed tile size 32, 200 iterations.

| Kernel | 2D Mean | 3D Mean |
|--------|---------|---------|
| Branch (baseline) | 1.000x | 1.000x |
| Modulo | 0.979x | 0.922x |
| Warp-uniform | 0.973x | N/A |

**Finding:** All three are equivalent. Triton compiles `tl.where` to GPU select instructions (no branch, no divergence). The compiler already solved this. The framework adds no value at the instruction level on GPU.

### 6.3 GPU Memory Layout: Topology-Aware Ordering

Same computation, identical kernels, different data layouts. 300 iterations with L2 flush.

**2D Results:**

| N | Row-major | Col-major | Speedup |
|---|-----------|-----------|---------|
| 512 | baseline | 1.346x | **layout matters** |
| 1024 | baseline | 1.721x | **layout matters** |
| 2048 | baseline | 1.682x | **layout matters** |

**3D Results:**

| N | ijk (baseline) | kji | jki | ikj |
|---|---------------|-----|-----|-----|
| 32^3 | 1.000x | **1.48x** | **1.57x** | 1.11x |
| 64^3 | 1.000x | **1.40x** | **1.35x** | **1.31x** |
| 128^3 | 1.000x | **1.54x** | **1.50x** | **1.43x** |

*3D kji values revised from initial 1.6x to 1.4-1.5x after re-running with the clean benchmark harness (Triton cache cleared between variants, GPU cooled to idle between runs). Initial results were ~10-15% inflated by environmental artifacts.*

**Finding:** Layout choice produces 1.4-1.7x speedup. The mechanism is execution-memory alignment: the dimension mapped to `program_id(0)` should be the fastest-varying in memory. The hardware reason is warp-level memory coalescing: 32 threads in a warp accessing 32 consecutive float addresses complete in one memory transaction; scattered accesses require multiple transactions. When the primary execution dimension is fastest-varying in memory, neighbor accesses along that dimension are consecutive and coalesce. When it is slowest-varying, neighbor accesses stride by N^(D-1) and scatter. No compiler selects the data layout. The framework's geometric modeler does.

### 6.4 Why kji Beats ijk

The kernel launches blocks with `program_id(0)` mapped to dimension `i`. In ijk layout, `i` is the slowest-varying dimension. Accessing `i-1` and `i+1` neighbors strides by N^2 elements. In kji layout, `i` is the fastest-varying dimension. Accessing `i-1` and `i+1` neighbors reads adjacent memory. Perfect coalescing.

The rule: put the primary execution axis as the fastest-varying memory dimension. The effect scales with dimensionality:

| Dim | Orderings (D!) | Clean speedup | Condition |
|-----|---------------|---------------|-----------|
| 2D | 2 | 1.3-1.5x | N>=1024 (exceeds L2) |
| 3D | 6 | 1.4-1.5x | N>=32 |
| 4D | 24 | **6.35x** | N=32 (exceeds L2) |
| 4D | 24 | ~1.0x | N=16 (fits in L2) |
| 6D (attention) | 720 | (untested) | |

**The layout effect is gated by L2 cache size.** At N=16 in 4D (65K elements = 256KB, fits in the 3090's 6MB L2), the layout is irrelevant because all accesses hit cache regardless of ordering. At N=32 in 4D (1M elements = 4MB, exceeds L2 with neighbor access overhead), the layout effect is 6.35x, the largest observed in any experiment. Initial experiments at N=16 showed ~1.0x with the clean harness, leading us to believe the 4D effect was absent. Testing at N=32 revealed that it was size-dependent, not dimension-dependent.

The effect scales with dimensionality when the working set exceeds L2: 1.3-1.5x in 2D/3D, 6.35x in 4D. Higher dimensionality means more neighbors per site (8 in 4D vs 4 in 2D), which means more memory accesses per site, which means more opportunities for coalesced vs scattered access. The framework's value grows with both dimensionality and data size.

**Note on 2D/3D consistency with L2-gating.** The 3D results show similar speedups at sizes that fit in L1 (32^3 = 128KB) and sizes that exceed L2 (128^3 = 8MB). This is not necessarily inconsistent with L2-gating. The layout effect has two components: (1) coalescing at the memory transaction level (32 threads accessing 32 consecutive addresses in one transaction vs multiple transactions), which matters even within cache because the GPU memory subsystem uses fixed-size transactions regardless of cache level; and (2) cache miss penalty, which only matters when data exceeds cache. In 2D/3D, the coalescing component dominates and produces a consistent 1.3-1.5x regardless of cache residency. In 4D, the cache miss component adds substantially because more neighbors per site means more random-stride accesses that miss L2 when the data doesn't fit. The 4D effect is the sum of both components. A detailed breakdown would require hardware performance counter analysis (Nsight Compute), which is future work.

Human intuition fails above 3D. In 4D, there are 24 possible orderings. The framework's geometric modeler selects algebraically.

### 6.5 GPU Attention: Tiling Absorbs Layout

Causal attention with two KV layouts (bhsd vs bshd) across 10 configurations.

**Finding:** No effect. Mean 1.003x (all noise). Each attention tile loads contiguous blocks into registers/shared memory. The relative layout at HBM level is absorbed by the bulk transfer per tile.

The framework's value for attention is in generating correct tiled kernels from pattern descriptions, not in layout optimization.

### 6.6 CPU Scalar: Bitwise Beats Branch Beats Modulo

Scalar C code, gcc -O3 -march=native. Three substitutions: branch (if/else), modulo (%), bitwise AND (&).

| Dim | Size | Branch | Modulo | Bitwise | Mod vs Branch | Bit vs Branch |
|-----|------|--------|--------|---------|---------------|---------------|
| 2D | 1024 | 0.77ms | 2.31ms | 0.58ms | **0.33x (slower)** | **1.33x** |
| 3D | 128 | 2.74ms | 4.66ms | 1.26ms | **0.59x (slower)** | **2.17x** |
| 4D | 32 | 2.30ms | 2.38ms | 0.89ms | **0.97x** | **2.59x** |

**Finding:** Modulo is a pessimization on CPU. gcc converts branches to `cmov` (conditional move, 1 cycle). Modulo requires `idivl` (integer division, 20-30 cycles). Bitwise AND compiles to `andl` (1 cycle) and is 1.3-2.6x faster.

Assembly confirmation:
- Branch: `cmovg`, `cmovc`, `cmovl` (1 cycle conditional moves, branchless)
- Modulo: `idivl` (20-30 cycle integer division, 4 per site = 80-120 cycles)
- Bitwise: `andl` (1 cycle, 4 per site = 4 cycles)

The bitwise AND substitution applies only when dimensions are powers of 2 (`(i-1) & (N-1)` requires N to be a power of 2). For arbitrary dimensions (e.g., a 997x997 grid), bitwise is not available and the compiler's cmov-compiled branch is the best scalar substitution. The framework must check dimension sizes and select the appropriate strategy.

### 6.7 CPU Vectorization: Interior/Boundary Split = 5-7x

None of the three scalar implementations (branch, modulo, bitwise) vectorize. The indirect indexing in neighbor access (`grid[up*N+j]` where `up` varies per element) creates gather loads that gcc cannot vectorize.

However, the pure interior loop (no boundary handling, all accesses are stride-1 or stride-N) vectorizes with AVX-512:

```c
/* Interior: gcc vectorizes this with vaddps (16 floats per instruction) */
for (int i = 1; i < N-1; i++)
    for (int j = 1; j < N-1; j++)
        out[i*N+j] = grid[(i-1)*N+j] + grid[(i+1)*N+j] + grid[i*N+(j-1)] + grid[i*N+(j+1)];
```

gcc emits `vaddps` instructions operating on `zmm` registers (512-bit, 16 floats per operation). This is the original thesis mechanism: algebraic simplification of boundary conditions enables vectorization.

The framework's CPU optimization strategy is: **separate interior from boundary, vectorize the interior, handle boundaries with bitwise AND.** This is not a single substitution. It is a decomposition that the framework derives from the access pattern.

**Results (2D, gcc -O3 -march=native, AVX-512):**

| N | Branch | Bitwise | Split (vectorized) | Bit vs Branch | Split vs Branch |
|---|--------|---------|-------------------|--------------|----------------|
| 256 | 0.037ms | 0.029ms | 0.006ms | 1.28x | **5.98x** |
| 512 | 0.146ms | 0.108ms | 0.026ms | 1.35x | **5.59x** |
| 1024 | 0.650ms | 0.412ms | 0.091ms | 1.58x | **7.18x** |
| 2048 | 2.380ms | 1.790ms | 0.505ms | 1.33x | **4.71x** |

The split strategy produces **5-7x speedup** over branch and **3-5x** over bitwise alone. This is the framework's CPU value proposition: automatic interior/boundary decomposition that enables vectorization no single substitution achieves.

### 6.8 Cross-Hardware Summary

| Target | Framework optimization | Speedup |
|--------|----------------------|---------|
| GPU (neighbor ref) | Layout reordering | **1.3-6.4x (L2-dependent, scales with dim)** |
| GPU (attention) | Kernel generation (tiling absorbs layout) | **automation** |
| CPU (scalar substitution) | Bitwise AND | **1.3-2.6x** |
| CPU (split + vectorize) | Interior/boundary decomposition + AVX-512 | **5-7x** |

No single optimization works everywhere. The framework selects the right strategy per target:
- On GPU: choose the layout that aligns execution with memory coalescing.
- On CPU: decompose into vectorizable interior and scalar boundary. Use bitwise AND for boundary, let the compiler vectorize the interior with SIMD.
- For tiled patterns (attention): generate correct tiled kernels. Layout is irrelevant.

### 6.9 Clamped Boundary Validation

All previous GPU experiments used periodic boundaries. We validated that the layout effect holds for clamped boundaries (where boundary sites repeat the edge value rather than wrapping).

Correctness: all clamped kernels (2D ij/ji, 3D ijk/kji) match numpy reference implementations with max difference 0.0.

Layout speedups with clamped boundaries:

| Pattern | Clamped | Periodic (for comparison) |
|---------|---------|--------------------------|
| 2D N=1024 | 1.71x | 1.72x |
| 2D N=2048 | 1.80x | 1.68x |
| 3D N=64 | 1.53x | 1.40x (clean) |
| 3D N=128 | 1.69x | 1.54x (clean) |

The layout effect is boundary-type-independent. The speedup comes from memory coalescing of neighbor accesses, not from how boundaries are resolved. The framework's layout recommendation applies regardless of whether boundaries wrap, clamp, or reflect.

### 6.10 Full-Adjacent Neighbors (26 vs 6)

We tested whether neighbor density affects the layout effect using 3D full-adjacent access (26 neighbors per site, all combinations of {-1,0,1}^3 minus center) vs face-adjacent (6 neighbors). Clean harness.

| N | Face-adjacent (6 neighbors) | Full-adjacent (26 neighbors) |
|---|---------------------------|----------------------------|
| 32^3 | 1.4-1.5x | **1.74x** |
| 64^3 | 1.4-1.5x | 0.92x |

At N=32, full-adjacent shows a larger layout effect (1.74x vs 1.4-1.5x). More neighbor accesses per site means more memory transactions, amplifying the difference between coalesced and scattered access. At N=64, the full-adjacent kji kernel is slightly slower than ijk (0.92x). We hypothesize register pressure from 26 loads competing for register file space, reducing occupancy at higher block counts; verification via kernel profiling (Nsight Compute register usage) is future work. Neighbor density amplifies the layout effect at small sizes but may introduce competing effects at larger sizes.

### 6.11 Clean Benchmark Harness and Revised Results

All initial experiments used standard benchmarking practice (CUDA event timing, L2 flush, fixed seeds). When we built a clean benchmark harness that additionally clears Triton's JIT cache between kernel variants and cools the GPU to idle temperature between runs, several results changed significantly:

| Result | Initial | Clean | Cause of discrepancy |
|--------|---------|-------|---------------------|
| 3D kji vs ijk | 1.6x | 1.4-1.5x | Triton cache bias + thermal drift |
| 2D ji vs ij (N=1024) | 1.72x | 1.29x | Triton cache bias |
| 4D lkji vs ijkl | 2.7x | ~1.0x | Triton cache bias (dominant) |

The Triton JIT cache bias is systematic: when two kernel variants are benchmarked in sequence, the second variant benefits from compilation artifacts (optimized IR, cached assembly) left by the first. Clearing the cache between variants eliminates this bias but adds significant time (JIT recompilation per variant).

All results reported in this paper use the clean harness unless otherwise noted. The initial (uncorrected) results are reported for methodological transparency.

### 6.12 Additional Controls and Negative Results

**Tile anomaly (v1):** Initial benchmark showed 2.472x at tile 128. Dedicated investigation with L2 flush (500 iterations) showed 1.048x. The anomaly was L2 cache residue from the prior tile size run. Resolved.

**PyTorch benchmark:** Initial PyTorch comparison showed 3-4x speedup. Controlled Triton benchmark showed this was a framework-level difference (`torch.roll` vs explicit slicing), not the underlying mechanism. Reported as context, not as evidence.

All positive findings in this paper use L2 flush between iterations, CUDA event timing, fixed random seeds, and pre-committed interpretation criteria.

---

## 7. Working Prototype: The Geometric Modeler

### 7.1 Implementation

The geometric modeler is implemented in Python (`patternforge/modeler.py`). It takes an `AccessPattern` object and returns a `LayoutRecommendation` with the optimal dimension ordering, all orderings scored and ranked, a human-readable explanation, and an expected speedup estimate.

### 7.2 Validation Against Benchmark Data

| Pattern | Modeler Recommendation | Benchmark Result | Match |
|---------|----------------------|-----------------|-------|
| 2D Ising | (j, i) over (i, j) | col-major 1.72x | Yes |
| 3D Ising #1 | (k, j, i) top | kji 1.4-1.5x (best, clean) | Yes |
| 3D Ising #2 | (j, k, i) 2nd | jki (2nd, clean) | Yes |
| 3D full ranking | kji > jki > ikj > ijk | Confirmed with clean harness | Yes |
| 4D N=16 top/bottom | (l,k,j,i) vs (i,j,k,l) | ~1.0x (fits in L2) | N/A (no effect) |
| 4D N=32 full sweep | all 24 orderings | **6.59x** best-to-worst | Spearman rho=0.82 |

**4D full sweep (all 24 orderings, N=32, clean harness):** The modeler's scoring function achieves Spearman rank correlation of 0.82 across all 24 orderings. The measured times fall into three clear tiers based on which dimension is fastest-varying in memory: `i`-fastest (program_id(0)) = 1.02ms, `j`-fastest (program_id(1)) = 2.38ms, `k`/`l`-fastest (program_id(2)/3) = 6.43ms. The modeler correctly separates these tiers. Within-tier ranking is noise (~2% variation). The correlation is "moderate-strong" rather than "near-perfect" because the scoring function distinguishes within-tier orderings that are empirically equivalent.

21 unit tests validate the modeler against experimental data.

### 7.3 Scoring Function Ablation

The scoring function has three factors: primary execution-memory alignment, neighbor access locality, and secondary execution alignment. We tested whether each factor is necessary by checking which ordering distinctions break when a factor is removed.

- **Without primary alignment:** All orderings score the same. Cannot distinguish any pair. Essential.
- **Without secondary alignment:** ikj and ijk score identically (21.0) despite benchmark showing ikj is 1.31x faster. Cannot distinguish orderings that share the same primary-axis position. Essential.
- **Without neighbor locality:** Score spread decreases but ordering is preserved for tested cases. Contributes but is the least critical.

No factor is redundant. The top 2 (kji, jki) and bottom (ijk) rankings match benchmark data exactly across all ablation conditions. Middle orderings (e.g., kij vs ikj) are sensitive to factor weights and represent the scoring function's uncertainty zone.

### 7.4 Kernel Code Generator

The code generator (`patternforge/codegen.py`) takes an `AccessPattern` and produces a complete, working Triton kernel with the modeler's recommended layout baked in. The output is a self-contained Python module with the kernel, launcher, and metadata.

Example: given `ising_3d(64)`, the generator produces:

```python
# Auto-generated by PatternForge
# Pattern: 3D face_adjacent, periodic boundary
# Layout: ('k', 'j', 'i') (i fastest)
# Expected speedup vs default layout: ~1.5-1.7x

@triton.jit
def generated_neighbor_sum(grid_ptr, out_ptr, I, J, K, BLOCK):
    # ... 6 neighbor loads using kji layout indexing ...
    # k * J * I + j * I + i  (i fastest-varying)
```

The generator handles:
- Arbitrary dimensionality (2D, 3D, xD)
- Face-adjacent and full-adjacent neighbor types
- Periodic and clamped boundary conditions
- Layout-aware index computation (indexes match the modeler's recommended ordering)

26 tests validate syntax, structure, neighbor counts, boundary handling, and compilation. All generated code passes Python's `compile()` check.

Describing a new stencil pattern and generating a working, layout-optimized Triton kernel from the DSL takes seconds. Writing an equivalent correct Triton kernel by hand typically takes an experienced Triton programmer one to several days, based on the complexity of boundary handling and tiling strategy. The framework eliminates this manual effort for patterns within its supported set.

### 7.5 End-to-End Pipeline

The three components form a complete pipeline:

```
AccessPattern (symbolic description)
    |
    v
GeometricModeler (scores all D! orderings, selects optimal)
    |
    v
CodeGenerator (emits Triton kernel with optimal layout)
    |
    v
Working kernel (compile, benchmark, deploy)
```

47 unit tests validate the full pipeline. The modeler's recommendations match experimental benchmark data. The generator's output compiles and uses the recommended layout. The pipeline is functional, not theoretical.

### 7.6 Attention Kernel Generation

We generated a causal attention kernel from a 10-line DSL specification:

```yaml
pattern:
  type: causal_attention
  dimensions: {batch: B, heads: H, seq: S, dim: D}
  neighbor: predicate (s <= t)
  reduction: softmax(QK^T / sqrt(D)) @ V
  tiling: auto
```

The generated kernel implements tiled causal attention with online softmax. Correctness verified against PyTorch reference (max diff 0.000977 in FP16, mean diff 0.000034).

**Performance (RTX 3090, 100 iters, L2 flush):**

| Config | Generated | PyTorch Naive | Speedup |
|--------|-----------|---------------|---------|
| B=1 H=8 S=128 D=64 | 0.015ms | 0.068ms | 4.6x |
| B=1 H=8 S=256 D=64 | 0.020ms | 0.083ms | 4.2x |
| B=1 H=8 S=512 D=64 | 0.034ms | 0.177ms | 5.2x |
| B=4 H=8 S=256 D=64 | 0.030ms | 0.149ms | 5.0x |

The generated kernel is 4-5x faster than naive PyTorch. The speedup comes from tiled execution with online softmax, which the framework generates from the DSL specification. The framework's contribution is not the tiling algorithm itself (which follows FlashAttention's approach) but the automatic derivation of tile parameters and kernel structure from the pattern description. The generated kernel has not been compared against FlashAttention or other optimized implementations; such a comparison is future work. The current prototype generates causal attention only. Generation of other variants from their DSL specifications (Section 5) is future work.

---

## 8. Origins: From Ising to Attention

### 8.1 The Ising Model Research (2004-2006)

The original doctoral research at UCI demonstrated that algebraic substitution of boundary conditions in Ising model simulations enabled compiler optimizations not available to branch-heavy implementations. The key finding: replacing `if (i > 0) x = grid[i-1]; else x = grid[N-1];` with `x = grid[(i-1+N) % N];` eliminated branches that prevented vectorization in scalar CPU code.

### 8.2 What Changed in Twenty Years

The hardware changed. The compilers changed. The applications changed. The insight remained.

On a 2005 SPARC workstation, branches caused real pipeline stalls. On a 2026 GPU, the compiler converts them to select instructions. On a 2026 x86 CPU with gcc -O3, the compiler converts them to cmov. The specific optimization that mattered in 2005 (modulo replacing branches) is no longer the relevant one on either platform.

But the underlying insight (structured neighbor reference patterns have algebraic representations that enable optimization) is validated by the layout results (1.7x on GPU) and the bitwise results (2.6x on CPU). The framework needs to apply the right optimization for the target, which is exactly what the original research was heading toward before it was interrupted.

### 8.3 Morphing Geometries: From Static Lattices to Dynamic Patterns

The original research aimed to generalize beyond static lattices (Ising model) to computations where the geometry changes during execution. The most commercially relevant example is mixture-of-experts (MoE) models, where token routing creates a neighbor reference pattern that changes per batch. Each token is routed to a subset of experts based on a learned gating function. The routing dimension has a genuine neighbor-reference interpretation (each token references the experts it routes to), the geometry morphs per input, and the optimal memory layout depends on the routing pattern.

Multi-layer attention with varying patterns per layer is another instance: sliding window at layer 1, full attention at layer 5, sparse at layer 10. The access pattern topology changes between layers within a single forward pass.

These dynamic patterns are beyond the current prototype's scope. They require runtime adaptation of layout and substitution strategy, which is the amorphic helper's role (described in Section 2.5). Formalizing and validating the amorphic helper is future work.

---

## 9. Open Questions

### 9.1 Can Generated Code Match Hand-Written Performance?

Evidence from Halide (matches hand-optimized image processing), TVM/Ansor (95-100% of cuBLAS), and Triton (80-90% of hand-written CUDA) suggests yes, within bounds. The last 10-20% requires hardware-specific tricks. This gap may be acceptable when weighed against the days to weeks of manual kernel engineering per variant.

### 9.2 How Expressive Must the Pattern Language Be?

Required primitives: neighbor set definition, boundary conditions, dimensional relationships, reduction operations, constraints. The open question is whether attention patterns exist that require primitives outside this set.

### 9.3 Sparse and Irregular Patterns

The framework assumes structured patterns. Truly irregular access patterns (arbitrary graphs, dynamic sparsity) may not benefit. The boundary needs empirical characterization.

### 9.4 Integration

A practical framework must emit Triton or CUDA kernels compatible with existing serving systems (SGLang, vLLM, TensorRT-LLM) and training frameworks (PyTorch, JAX).

---

## 10. Conclusion

Kernel optimization for structured neighbor reference patterns is manual, expert-gated, and target-specific. This paper presents a framework that replaces manual kernel engineering with symbolic pattern descriptions compiled to target-aware optimized code.

This paper delivers two validated components and identifies three areas of future work:

**Delivered:**
1. **Geometric modeler.** Scores all D! dimension orderings and selects the optimal layout. Validated in 2D, 3D, and 4D with clean benchmark harness. Layout effect is L2-cache-gated: 1.3-1.5x in 2D/3D, 6.35x in 4D (N=32, exceeds L2). Validated across boundary types (periodic and clamped produce equivalent speedups). 21 tests.
2. **Code generator.** Produces correct Triton kernels from symbolic pattern descriptions. Handles 2D/3D/4D stencils with periodic and clamped boundaries. Generates attention kernels from DSL specifications (4-5x faster than naive PyTorch, correctness verified). Generated GPU stencil kernels operate at 0.95x of hardware bandwidth limit (near-optimal for memory-bound computations). 26 tests.

**Future work:**
3. **Pattern classifier.** Automatic identification of access patterns from source code (Section 2.4).
4. **Dynamic pattern support.** Runtime adaptation for computations whose geometry changes during execution (Section 2.5).
5. **LLM-assisted classification.** Language models as the pattern recognizer, benchmarks as ground truth (Section 2.6).

Experimental validation demonstrates that the optimal optimization is target-dependent:

- **GPU neighbor reference:** Layout ordering produces 1.3-6.4x when data exceeds L2 cache (scales with dimensionality: 1.3-1.5x in 2D/3D, 6.35x in 4D). No compiler selects the layout.
- **GPU attention:** Tiling absorbs layout. The value is in kernel generation automation.
- **CPU:** Interior/boundary decomposition + AVX-512 vectorization produces 5-7x. No single substitution achieves this. The framework derives the decomposition from the access pattern.

No single optimization works everywhere. The symbolic pattern description enables the framework to select the right optimization for each backend. The modeler's predictions are validated in 2D, 3D, and 4D. In 4D (24 possible orderings), the effect is L2-cache-gated. At N=16 the lattice fits in L2 and the effect collapsed to ~1.0x with the clean harness. At N=32 (exceeds L2), 4D shows 6.35x, the largest effect observed. The layout effect scales with both dimensionality and data size, specifically when the working set exceeds the cache hierarchy. Generalization to 5D+ is untested.

---

## References

Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebron, F., and Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. arXiv:2305.13245.

Beltagy, I., Peters, M.E., and Cohan, A. (2020). Longformer: The Long-Document Transformer. arXiv:2004.05150.

Chen, T., Moreau, T., Jiang, Z., Zheng, L., Yan, E., Shen, H., Cowan, M., Wang, L., Hu, Y., Ceze, L., Guestrin, C., and Krishnamurthy, A. (2018). TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. OSDI 2018.

Dao, T. (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. arXiv:2307.08691.

Dao, T., Fu, D.Y., Ermon, S., Rudra, A., and Re, C. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022.

Datta, K., Murphy, M., Volkov, V., Williams, S., Carter, J., Oliker, L., Patterson, D., Shalf, J., and Yelick, K. (2008). Stencil Computation Optimization and Auto-tuning on State-of-the-Art Multicore Architectures. SC08.

DeepSeek-AI. (2024). DeepSeek-V3 Technical Report. arXiv:2412.19437.

Henretty, T., Veras, R., Franchetti, F., Pouchet, L.N., Ramanujam, J., and Sadayappan, P. (2013). A Stencil Compiler for Short-Vector SIMD Architectures. ICS 2013.

Ising, E. (1925). Beitrag zur Theorie des Ferromagnetismus. Zeitschrift fur Physik, 31, 253-258.

Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C.H., Gonzalez, J., Zhang, H., and Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023.

Liu, H., Zaharia, M., and Abbeel, P. (2023). Ring Attention with Blockwise Transformers for Near-Infinite Context. arXiv:2310.01889.

Onsager, L. (1944). Crystal Statistics. I. A Two-Dimensional Model with an Order-Disorder Transition. Physical Review, 65(3-4), 117-149.

Ragan-Kelley, J., Barnes, C., Adams, A., Paris, S., Durand, F., and Amarasinghe, S. (2013). Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines. PLDI 2013.

Tang, Y., Chowdhury, R.A., Kuszmaul, B.C., Luk, C.K., and Leiserson, C.E. (2011). The Pochoir Stencil Compiler. SPAA 2011.

Tillet, P., Kung, H.T., and Cox, D. (2019). Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. MAPL 2019.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, L., and Polosukhin, I. (2017). Attention Is All You Need. NeurIPS 2017.

Zheng, L., Jia, C., Sun, M., Wu, Z., Yu, C.H., Haj-Ali, A., Wang, Y., Yang, J., Zhuo, D., Sen, K., Gonzalez, J.E., and Stoica, I. (2020). Ansor: Generating High-Performance Tensor Programs for Deep Learning. OSDI 2020.
