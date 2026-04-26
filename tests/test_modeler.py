"""
Tests for the geometric modeler.

Validates that the modeler's recommendations match experimental results.
"""

import pytest
from patternforge.pattern import (
    AccessPattern, Dimension, BoundaryType, NeighborType,
    ising_2d, ising_3d, causal_attention,
)
from patternforge.modeler import GeometricModeler


@pytest.fixture
def modeler():
    return GeometricModeler()


class TestIsingPatterns:
    """Validate against experimental benchmark data."""

    def test_2d_recommends_ji_not_ij(self, modeler):
        """Benchmark showed col-major (ji) 1.72x faster than row-major (ij)."""
        pattern = ising_2d(1024)
        rec = modeler.recommend(pattern)
        # Optimal should have 'i' as fastest-varying (last position)
        # because program_id(0) = 'i'
        assert rec.optimal_ordering[-1] == "i"
        assert rec.optimal_ordering != rec.default_ordering

    def test_3d_recommends_kji_not_ijk(self, modeler):
        """Benchmark showed kji 1.6x faster than ijk."""
        pattern = ising_3d(128)
        rec = modeler.recommend(pattern)
        # 'i' should be fastest-varying
        assert rec.optimal_ordering[-1] == "i"
        # kji or jki should rank above ijk
        rankings = {o: s for o, s in rec.all_rankings}
        assert rankings[("k", "j", "i")] > rankings[("i", "j", "k")]

    def test_3d_kji_beats_ijk(self, modeler):
        """kji should score higher than ijk."""
        pattern = ising_3d(64)
        rec = modeler.recommend(pattern)
        rankings = dict(rec.all_rankings)
        assert rankings[("k", "j", "i")] > rankings[("i", "j", "k")]

    def test_3d_jki_also_good(self, modeler):
        """jki was also fast (1.57x). Should score higher than ijk."""
        pattern = ising_3d(64)
        rec = modeler.recommend(pattern)
        rankings = dict(rec.all_rankings)
        assert rankings[("j", "k", "i")] > rankings[("i", "j", "k")]

    def test_3d_ikj_middle(self, modeler):
        """ikj was 1.3x, better than ijk but worse than kji."""
        pattern = ising_3d(64)
        rec = modeler.recommend(pattern)
        rankings = dict(rec.all_rankings)
        assert rankings[("i", "k", "j")] > rankings[("i", "j", "k")]
        assert rankings[("k", "j", "i")] > rankings[("i", "k", "j")]


class TestPatternProperties:

    def test_2d_has_4_neighbors(self):
        pattern = ising_2d(64)
        assert pattern.neighbors_per_site == 4

    def test_3d_has_6_neighbors(self):
        pattern = ising_3d(64)
        assert pattern.neighbors_per_site == 6

    def test_2d_has_2_orderings(self):
        pattern = ising_2d(64)
        assert pattern.num_possible_orderings == 2

    def test_3d_has_6_orderings(self):
        pattern = ising_3d(64)
        assert pattern.num_possible_orderings == 6

    def test_attention_has_24_orderings(self):
        pattern = causal_attention(1, 512, 8, 64)
        assert pattern.num_possible_orderings == 24

    def test_all_dims_are_neighbor_dims_for_face_adjacent(self):
        pattern = ising_3d(64)
        assert set(pattern.neighbor_dimensions()) == {"i", "j", "k"}


class TestRecommendationStructure:

    def test_has_explanation(self, modeler):
        rec = modeler.recommend(ising_2d(64))
        assert len(rec.explanation) > 0

    def test_has_expected_speedup(self, modeler):
        rec = modeler.recommend(ising_2d(1024))
        assert rec.expected_speedup != "unknown"

    def test_all_orderings_scored(self, modeler):
        pattern = ising_3d(64)
        rec = modeler.recommend(pattern)
        assert len(rec.all_rankings) == 6

    def test_scores_are_sorted_descending(self, modeler):
        rec = modeler.recommend(ising_3d(64))
        scores = [s for _, s in rec.all_rankings]
        assert scores == sorted(scores, reverse=True)

    def test_optimal_is_first_ranking(self, modeler):
        rec = modeler.recommend(ising_3d(64))
        assert rec.optimal_ordering == rec.all_rankings[0][0]


class TestAttention:

    def test_attention_primary_exec_is_batch(self, modeler):
        pattern = causal_attention(4, 512, 8, 64)
        assert pattern.primary_execution_dim == "batch"

    def test_attention_recommendation_exists(self, modeler):
        pattern = causal_attention(4, 512, 8, 64)
        rec = modeler.recommend(pattern)
        assert rec.optimal_ordering is not None
        assert len(rec.optimal_ordering) == 4

    def test_attention_24_orderings(self, modeler):
        pattern = causal_attention(4, 512, 8, 64)
        rec = modeler.recommend(pattern)
        assert len(rec.all_rankings) == 24


class TestEdgeCases:

    def test_1d_pattern(self, modeler):
        pattern = AccessPattern(
            dimensions=[Dimension("x", 1024)],
            neighbor_type=NeighborType.FACE_ADJACENT,
            execution_mapping={0: "x"},
        )
        rec = modeler.recommend(pattern)
        assert rec.optimal_ordering == ("x",)
        assert rec.optimal_ordering == rec.default_ordering

    def test_power_of_2_bonus(self, modeler):
        """Power-of-2 dimensions on the fast axis should get a small bonus."""
        p_pow2 = AccessPattern(
            dimensions=[Dimension("i", 1024), Dimension("j", 1024)],
            execution_mapping={0: "i", 1: "j"},
        )
        p_non = AccessPattern(
            dimensions=[Dimension("i", 1000), Dimension("j", 1000)],
            execution_mapping={0: "i", 1: "j"},
        )
        r_pow2 = modeler.recommend(p_pow2)
        r_non = modeler.recommend(p_non)
        # Same optimal ordering, but pow2 should have slightly higher top score
        rankings_pow2 = dict(r_pow2.all_rankings)
        rankings_non = dict(r_non.all_rankings)
        assert rankings_pow2[r_pow2.optimal_ordering] >= rankings_non[r_non.optimal_ordering]
