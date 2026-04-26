# PatternForge Implementation Plan

## Status: All phases complete

## What we know (from experiments)
- Branch elimination: irrelevant on GPU (compiler handles it)
- Memory layout: 1.6-1.7x from topology-aware ordering
- Mechanism: execution-memory alignment (put kernel's primary execution axis as fastest-varying in memory)
- Layout choices grow factorially with dimensionality (2! to 720! for 2D to 6D)
- All Triton kernels verified correct (max diff = 0.0)

## Phase 1: Geometric Modeler Prototype

**Goal:** Given a symbolic access pattern description, output the optimal dimension ordering.

**Input:**
```python
pattern = {
    "dimensions": ["i", "j", "k"],
    "neighbors": ["face_adjacent"],  # +/- 1 in each dim
    "boundary": "periodic",
    "execution_mapping": {"program_id_0": "i", "program_id_1": "j", "program_id_2": "k"}
}
```

**Output:**
```python
{"optimal_ordering": ["k", "j", "i"], "expected_speedup": "~1.6x"}
```

**Implementation:**
1. Define the pattern description format
2. Implement the execution-memory alignment rule: fastest-varying memory dim = primary execution axis
3. Validate against benchmark data (ijk vs kji should match observed 1.6x)
4. Add heuristics for tiled layouts (when does tiling beat reordering?)

**Adjust if:** The alignment rule doesn't explain all the benchmark variation (ikj vs jki differences). Then we need a more sophisticated cost model.

**Done when:** Given a pattern, the modeler recommends a layout, and the recommendation matches our experimental results.

## Phase 2: Attention Kernel Layout Test

**Goal:** Demonstrate that the layout insight applies to attention computation.

**Depends on:** Phase 1 modeler working correctly.

**Implementation:**
1. Write a simple causal attention Triton kernel (Q*K^T with causal mask, softmax, *V)
2. Test with KV cache in different dimension orderings:
   - (batch, heads, seq, dim) - standard
   - (batch, seq, heads, dim) - reordered
   - (seq, batch, heads, dim) - sequence-first
   - Whatever the modeler recommends
3. Measure latency at attention-relevant sizes (seq=512-2048, heads=8-32, dim=64-128)
4. Compare against the modeler's prediction

**Adjust if:** Attention shows no layout sensitivity (possible if FlashAttention-style tiling already absorbs layout differences). Then the framework's attention value is in kernel generation, not layout optimization. Pivot to generating correct attention kernels from pattern descriptions.

**Adjust if:** Attention shows layout sensitivity bigger than 1.7x. Then the xD attention case is a stronger result than the Ising case and becomes the paper's lead experiment.

**Done when:** We have attention benchmark data that either supports or refutes the layout optimization claim for real attention workloads.

## Phase 3: CPU Benchmark

**Goal:** Validate the original thesis (branch elimination) on CPU.

**Depends on:** Nothing. Can run independently.

**Implementation:**
1. Write C version of 2D/3D/4D Ising neighbor sum
2. Branch version: if/else boundary checks
3. Modulo version: (i-1+N)%N
4. Compile with gcc -O3 -march=native
5. Run on node-3 or node-4 CPU (24 cores)
6. Measure with perf stat for branch misses and IPC

**Adjust if:** CPU shows no speedup either (unlikely for scalar code, but possible if gcc is smart enough to convert branches to cmov). Then the branch elimination story is dead on all platforms and the paper is entirely about layout.

**Done when:** We have CPU benchmark data that completes the cross-hardware story.

## After all three phases

Update the paper with:
- Phase 1: working geometric modeler code in the repo
- Phase 2: attention layout data (positive or negative)
- Phase 3: CPU data (expected positive)
- Revised conclusion based on what we actually found

## Decision points

After Phase 1: if the modeler works, proceed to Phase 2. If the alignment rule is insufficient, spend more time on the cost model before moving to attention.

After Phase 2: if attention shows layout sensitivity, the paper's motivation is directly validated. If not, reframe around kernel generation automation. Either way, proceed to Phase 3.

After Phase 3: paper revision. Submit to arXiv.
