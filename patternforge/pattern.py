"""
Access pattern description.

Defines the symbolic representation of a neighbor reference pattern
in N-dimensional space. This is the input to the geometric modeler.
"""

from dataclasses import dataclass, field
from enum import Enum
from itertools import permutations
from math import factorial


class BoundaryType(Enum):
    PERIODIC = "periodic"      # wrap via modulo
    CLAMPED = "clamped"        # clamp at edges
    REFLECTIVE = "reflective"  # mirror at edges
    ZERO = "zero"              # zero-pad outside


class NeighborType(Enum):
    FACE_ADJACENT = "face_adjacent"    # +/- 1 in each dim (2*D neighbors)
    FULL_ADJACENT = "full_adjacent"    # all 3^D - 1 neighbors including diagonals
    STENCIL = "stencil"                # custom offsets


@dataclass
class Dimension:
    """A named dimension with size and boundary condition."""
    name: str
    size: int
    boundary: BoundaryType = BoundaryType.PERIODIC


@dataclass
class AccessPattern:
    """
    Symbolic description of a neighbor reference pattern.

    This is the central object the framework operates on.
    The geometric modeler takes this and produces an optimal layout.
    """
    dimensions: list[Dimension]
    neighbor_type: NeighborType = NeighborType.FACE_ADJACENT
    stencil_offsets: list[tuple] | None = None  # only for STENCIL type
    execution_mapping: dict[int, str] = field(default_factory=dict)
    # execution_mapping: {program_id_index: dimension_name}
    # e.g., {0: "i", 1: "j", 2: "k"} means program_id(0) iterates over i

    @property
    def ndim(self) -> int:
        return len(self.dimensions)

    @property
    def dim_names(self) -> list[str]:
        return [d.name for d in self.dimensions]

    @property
    def dim_sizes(self) -> list[int]:
        return [d.size for d in self.dimensions]

    @property
    def num_possible_orderings(self) -> int:
        return factorial(self.ndim)

    def all_orderings(self) -> list[tuple[str, ...]]:
        """Return all possible dimension orderings."""
        return list(permutations(self.dim_names))

    @property
    def primary_execution_dim(self) -> str | None:
        """The dimension mapped to program_id(0), the primary execution axis."""
        return self.execution_mapping.get(0)

    @property
    def neighbors_per_site(self) -> int:
        if self.neighbor_type == NeighborType.FACE_ADJACENT:
            return 2 * self.ndim
        elif self.neighbor_type == NeighborType.FULL_ADJACENT:
            return 3 ** self.ndim - 1
        elif self.neighbor_type == NeighborType.STENCIL:
            return len(self.stencil_offsets) if self.stencil_offsets else 0
        return 0

    def neighbor_dimensions(self) -> list[str]:
        """Which dimensions have neighbor references (all for face/full adjacent)."""
        if self.neighbor_type in (NeighborType.FACE_ADJACENT, NeighborType.FULL_ADJACENT):
            return self.dim_names
        elif self.stencil_offsets:
            # Dimensions that have nonzero offsets in any stencil entry
            active = set()
            for offset in self.stencil_offsets:
                for i, v in enumerate(offset):
                    if v != 0:
                        active.add(self.dim_names[i])
            return sorted(active)
        return []


def ising_2d(N: int) -> AccessPattern:
    """Standard 2D Ising model pattern."""
    return AccessPattern(
        dimensions=[Dimension("i", N), Dimension("j", N)],
        neighbor_type=NeighborType.FACE_ADJACENT,
        execution_mapping={0: "i", 1: "j"},
    )


def ising_3d(N: int) -> AccessPattern:
    """Standard 3D Ising model pattern."""
    return AccessPattern(
        dimensions=[Dimension("i", N), Dimension("j", N), Dimension("k", N)],
        neighbor_type=NeighborType.FACE_ADJACENT,
        execution_mapping={0: "i", 1: "j", 2: "k"},
    )


def causal_attention(batch: int, seq: int, heads: int, head_dim: int) -> AccessPattern:
    """Causal attention access pattern."""
    return AccessPattern(
        dimensions=[
            Dimension("batch", batch, BoundaryType.CLAMPED),
            Dimension("seq", seq, BoundaryType.CLAMPED),  # causal = clamped at t
            Dimension("heads", heads, BoundaryType.CLAMPED),
            Dimension("head_dim", head_dim, BoundaryType.CLAMPED),
        ],
        neighbor_type=NeighborType.STENCIL,
        stencil_offsets=None,  # attention is all-to-all within seq, not stencil
        execution_mapping={0: "batch", 1: "heads", 2: "seq"},
    )
