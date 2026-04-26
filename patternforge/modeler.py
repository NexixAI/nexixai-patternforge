"""
Geometric Modeler

Given an access pattern, determines the optimal memory layout
by analyzing the interaction between the access topology and
the execution mapping.

Core rule (from experimental validation):
  The dimension mapped to the kernel's primary execution axis
  (program_id(0)) should be the fastest-varying dimension in memory.
  This aligns memory coalescing with the most frequent neighbor access.
"""

from dataclasses import dataclass
from itertools import permutations

from .pattern import AccessPattern, NeighborType


@dataclass
class LayoutRecommendation:
    """Output of the geometric modeler."""
    pattern: AccessPattern
    optimal_ordering: tuple[str, ...]
    default_ordering: tuple[str, ...]
    all_rankings: list[tuple[tuple[str, ...], float]]  # (ordering, score) sorted best-first
    explanation: str
    expected_speedup: str


class GeometricModeler:
    """
    Recommends optimal memory layout for a given access pattern.

    The modeler scores all possible dimension orderings based on
    how well they align with the execution mapping and access pattern.
    """

    def recommend(self, pattern: AccessPattern) -> LayoutRecommendation:
        """Analyze pattern and recommend optimal layout."""
        default_ordering = tuple(pattern.dim_names)
        scored = self._score_all_orderings(pattern)
        scored.sort(key=lambda x: -x[1])  # highest score first

        optimal = scored[0][0]
        worst = scored[-1][0]

        explanation = self._explain(pattern, optimal, default_ordering)

        # Estimate speedup based on how different optimal is from default
        default_score = next(s for o, s in scored if o == default_ordering)
        optimal_score = scored[0][1]
        if default_score > 0:
            ratio = optimal_score / default_score
            if ratio > 1.3:
                expected = "~1.5-1.7x (significant layout mismatch in default)"
            elif ratio > 1.1:
                expected = "~1.1-1.3x (moderate layout improvement)"
            else:
                expected = "~1.0x (default is near-optimal)"
        else:
            expected = "unknown"

        return LayoutRecommendation(
            pattern=pattern,
            optimal_ordering=optimal,
            default_ordering=default_ordering,
            all_rankings=scored,
            explanation=explanation,
            expected_speedup=expected,
        )

    def _score_all_orderings(self, pattern: AccessPattern) -> list[tuple[tuple[str, ...], float]]:
        """Score every possible dimension ordering."""
        results = []
        for ordering in permutations(pattern.dim_names):
            score = self._score_ordering(pattern, ordering)
            results.append((ordering, score))
        return results

    def _score_ordering(self, pattern: AccessPattern, ordering: tuple[str, ...]) -> float:
        """
        Score a dimension ordering for the given pattern.

        Higher score = better layout. The score is based on:
        1. Execution-memory alignment (primary factor)
        2. Neighbor access locality (secondary factor)
        3. Boundary handling cost (minor factor)
        """
        score = 0.0

        # Factor 1: Execution-memory alignment (weight: 10)
        # The fastest-varying dimension in memory (last in ordering for row-major,
        # but in our convention ordering[0] = slowest, ordering[-1] = fastest)
        # should match the primary execution axis.
        fastest_in_memory = ordering[-1]
        primary_exec = pattern.primary_execution_dim

        if primary_exec and fastest_in_memory == primary_exec:
            score += 10.0

        # Also reward alignment for secondary execution axes
        for pid, dim_name in pattern.execution_mapping.items():
            # Position from the fast end: ordering[-1] is fastest (pos 0),
            # ordering[-2] is next (pos 1), etc.
            if dim_name in ordering:
                pos_from_fast = len(ordering) - 1 - list(ordering).index(dim_name)
                # Lower pid should map to faster memory position
                # pid=0 at pos 0 (fastest) is ideal
                alignment = max(0, len(ordering) - abs(pid - pos_from_fast))
                score += alignment * 2.0

        # Factor 2: Neighbor access locality (weight: 5)
        # Dimensions with neighbor references should be fast-varying
        # so that neighbor loads are to nearby memory addresses.
        # Additionally, dimensions mapped to lower program_ids should
        # be faster-varying than dimensions mapped to higher program_ids.
        # This ensures secondary execution axes also have good locality.
        neighbor_dims = pattern.neighbor_dimensions()
        for i, dim_name in enumerate(reversed(ordering)):  # fastest first
            if dim_name in neighbor_dims:
                locality_bonus = (len(ordering) - i) / len(ordering)
                score += locality_bonus * 5.0

        # Factor 2b: Secondary execution alignment (weight: 3)
        # For dimensions mapped to execution axes, penalize orderings
        # where a higher program_id is faster-varying than a lower one.
        # This captures the ikj vs ijk distinction: ikj puts k (pid=2)
        # in the middle and j (pid=1) as fastest non-primary, which
        # better aligns the secondary access pattern.
        for pid_a, dim_a in pattern.execution_mapping.items():
            for pid_b, dim_b in pattern.execution_mapping.items():
                if pid_a < pid_b and dim_a in ordering and dim_b in ordering:
                    pos_a = list(ordering).index(dim_a)
                    pos_b = list(ordering).index(dim_b)
                    # dim_a (lower pid) should be at higher index (faster-varying)
                    if pos_a > pos_b:
                        score += 3.0
                    elif pos_a == pos_b:
                        pass
                    else:
                        # Penalize: lower pid is slower-varying than higher pid
                        score -= 1.0

        # Factor 3: Boundary cost (weight: 1)
        # Periodic boundaries with power-of-2 sizes on fast dimensions
        # can use bitwise AND instead of modulo
        for dim in pattern.dimensions:
            if dim.name == fastest_in_memory:
                if dim.size & (dim.size - 1) == 0:  # power of 2
                    score += 1.0

        return round(score, 2)

    def _explain(self, pattern: AccessPattern, optimal: tuple[str, ...], default: tuple[str, ...]) -> str:
        """Generate human-readable explanation of the recommendation."""
        lines = []

        primary = pattern.primary_execution_dim
        fastest_default = default[-1]
        fastest_optimal = optimal[-1]

        if optimal == default:
            lines.append(f"The default ordering {default} is already optimal.")
            lines.append(f"The primary execution axis '{primary}' is already the fastest-varying dimension.")
            return " ".join(lines)

        lines.append(f"Recommended: {optimal} (default: {default}).")

        if primary:
            lines.append(
                f"The primary execution axis is '{primary}' (program_id(0))."
            )
            if fastest_optimal == primary:
                lines.append(
                    f"In the recommended ordering, '{primary}' is the fastest-varying "
                    f"dimension, aligning memory coalescing with the primary execution axis."
                )
            if fastest_default != primary:
                lines.append(
                    f"In the default ordering, '{fastest_default}' is fastest-varying, "
                    f"causing '{primary}'-neighbor accesses to stride by N^{pattern.ndim - 1} elements."
                )

        lines.append(
            f"The access pattern has {pattern.neighbors_per_site} neighbors per site "
            f"across {pattern.ndim} dimensions with {pattern.num_possible_orderings} possible orderings."
        )

        return " ".join(lines)
