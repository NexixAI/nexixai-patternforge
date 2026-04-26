"""
Kernel Code Generator

Given an AccessPattern and a LayoutRecommendation, generates a working
Triton kernel. This is the "months to hours" component: describe the
pattern, get a kernel.
"""

from textwrap import dedent, indent

from .pattern import AccessPattern, NeighborType, BoundaryType
from .modeler import GeometricModeler, LayoutRecommendation


def _boundary_expr(dim_name: str, offset: int, boundary: BoundaryType) -> str:
    """Generate boundary handling expression for a dimension."""
    if boundary == BoundaryType.PERIODIC:
        if offset > 0:
            return f"({dim_name} + {offset}) % {dim_name.upper()}"
        else:
            return f"({dim_name} + {offset} + {dim_name.upper()}) % {dim_name.upper()}"
    elif boundary == BoundaryType.CLAMPED:
        if offset > 0:
            return f"tl.minimum({dim_name} + {offset}, {dim_name.upper()} - 1)"
        else:
            return f"tl.maximum({dim_name} + {offset}, 0)"
    elif boundary == BoundaryType.ZERO:
        # Needs masking, handled separately
        if offset > 0:
            return f"({dim_name} + {offset})"
        else:
            return f"({dim_name} + {offset})"
    return f"({dim_name} + {offset}) % {dim_name.upper()}"


def _linear_index(dim_names: list[str], ordering: tuple[str, ...],
                  index_vars: dict[str, str]) -> str:
    """
    Generate linear index expression for the given layout ordering.
    ordering[-1] is fastest-varying.
    """
    ndim = len(ordering)
    if ndim == 1:
        return index_vars[ordering[0]]

    terms = []
    for i, dim in enumerate(ordering):
        # Stride for this dimension = product of sizes of all faster dimensions
        faster = ordering[i+1:]
        if faster:
            stride = " * ".join(d.upper() for d in faster)
            terms.append(f"{index_vars[dim]} * {stride}")
        else:
            terms.append(index_vars[dim])

    return " + ".join(terms)


def generate_triton_kernel(pattern: AccessPattern,
                           recommendation: LayoutRecommendation = None,
                           block_size: int = 32,
                           kernel_name: str = "generated_neighbor_sum") -> str:
    """
    Generate a complete Triton kernel for the given access pattern.

    Returns a string of valid Python code that defines the kernel.
    """
    if recommendation is None:
        modeler = GeometricModeler()
        recommendation = modeler.recommend(pattern)

    ordering = recommendation.optimal_ordering
    ndim = pattern.ndim
    dims = pattern.dimensions
    dim_map = {d.name: d for d in dims}

    # Build constexpr parameters
    constexprs = ", ".join(f"{d.upper()}: tl.constexpr" for d in pattern.dim_names)
    constexprs += f", BLOCK: tl.constexpr"

    # Build program_id assignments
    pid_lines = []
    arange_lines = []
    reshape_lines = []

    for i, dim_name in enumerate(pattern.dim_names):
        pid_lines.append(f"pid_{dim_name} = tl.program_id({i})")
        arange_lines.append(
            f"{dim_name}_offs = pid_{dim_name} * BLOCK + tl.arange(0, BLOCK)"
        )

    # Build shaped index variables for broadcasting
    # Each dim gets a reshape: [BLOCK, 1, 1, ...] or [1, BLOCK, 1, ...] etc.
    shape_parts = []
    for i in range(ndim):
        for j in range(ndim):
            if i == j:
                shape_parts.append("BLOCK")
            else:
                shape_parts.append("1")

    index_setup = []
    for i, dim_name in enumerate(pattern.dim_names):
        slices = []
        for j in range(ndim):
            if j == i:
                slices.append(":")
            else:
                slices.append("None")
        slice_str = ", ".join(slices)
        index_setup.append(f"{dim_name} = {dim_name}_offs[{slice_str}]")

    # Build mask
    mask_parts = [f"({d.name} < {d.name.upper()})" for d in dims]
    mask_expr = " & ".join(mask_parts)

    # Build neighbor access expressions
    neighbor_loads = []
    if pattern.neighbor_type == NeighborType.FACE_ADJACENT:
        for dim in dims:
            for offset in [+1, -1]:
                direction = "p" if offset > 0 else "m"
                var_name = f"{dim.name}_{direction}"
                boundary_expr = _boundary_expr(dim.name, offset, dim.boundary)

                # Build index vars for this neighbor (substitute the shifted dim)
                idx_vars = {d.name: d.name for d in dims}
                idx_vars[dim.name] = var_name

                linear = _linear_index(pattern.dim_names, ordering, idx_vars)

                neighbor_loads.append((var_name, boundary_expr, linear))

    elif pattern.neighbor_type == NeighborType.FULL_ADJACENT:
        # Generate all 3^N - 1 neighbors
        import itertools
        for offsets in itertools.product([-1, 0, 1], repeat=ndim):
            if all(o == 0 for o in offsets):
                continue
            var_parts = []
            idx_vars = {d.name: d.name for d in dims}
            neighbor_calcs = []
            for d, o in zip(dims, offsets):
                if o == 0:
                    continue
                direction = "p" if o > 0 else "m"
                var_name = f"{d.name}_{direction}"
                var_parts.append(var_name)
                boundary_expr = _boundary_expr(d.name, o, d.boundary)
                idx_vars[d.name] = var_name
                neighbor_calcs.append((var_name, boundary_expr))

            linear = _linear_index(pattern.dim_names, ordering, idx_vars)
            combined_name = "_".join(var_parts) if var_parts else "center"
            neighbor_loads.append((combined_name, neighbor_calcs, linear))

    # Build center index
    center_idx_vars = {d.name: d.name for d in dims}
    center_linear = _linear_index(pattern.dim_names, ordering, center_idx_vars)

    # Generate the kernel code
    lines = []
    lines.append("import triton")
    lines.append("import triton.language as tl")
    lines.append("")
    lines.append("")
    lines.append("@triton.jit")
    lines.append(f"def {kernel_name}(")
    lines.append(f"    grid_ptr, out_ptr,")
    lines.append(f"    {constexprs},")
    lines.append(f"):")
    lines.append(f'    """Generated {ndim}D neighbor sum kernel.')
    lines.append(f'    Layout: {ordering} ({"->".join(ordering)}, {ordering[-1]} fastest)')
    lines.append(f'    Neighbors: {pattern.neighbor_type.value}')
    lines.append(f'    Boundary: {dims[0].boundary.value}')
    lines.append(f'    """')

    # Program IDs
    for line in pid_lines:
        lines.append(f"    {line}")
    lines.append("")

    # Index ranges
    for line in arange_lines:
        lines.append(f"    {line}")
    lines.append("")

    # Shaped indices
    for line in index_setup:
        lines.append(f"    {line}")
    lines.append("")

    # Mask
    lines.append(f"    mask = {mask_expr}")
    lines.append("")

    if pattern.neighbor_type == NeighborType.FACE_ADJACENT:
        # Neighbor index computations
        for var_name, boundary_expr, linear in neighbor_loads:
            lines.append(f"    {var_name} = {boundary_expr}")

        lines.append("")

        # Sum of neighbor loads
        lines.append(f"    result = (")
        load_lines = []
        for var_name, boundary_expr, linear in neighbor_loads:
            load_lines.append(f"        tl.load(grid_ptr + {linear}, mask=mask)")
        lines.append(" +\n".join(load_lines))
        lines.append(f"    )")
    else:
        # Full adjacent: more complex
        lines.append(f"    result = tl.zeros_like(tl.load(grid_ptr + {center_linear}, mask=mask))")
        for combined_name, neighbor_calcs, linear in neighbor_loads:
            for var_name, boundary_expr in neighbor_calcs:
                lines.append(f"    {var_name} = {boundary_expr}")
            lines.append(f"    result += tl.load(grid_ptr + {linear}, mask=mask)")

    lines.append("")
    lines.append(f"    tl.store(out_ptr + {center_linear}, result, mask=mask)")

    return "\n".join(lines)


def generate_launcher(pattern: AccessPattern,
                      recommendation: LayoutRecommendation = None,
                      block_size: int = 32,
                      kernel_name: str = "generated_neighbor_sum") -> str:
    """Generate a Python launcher function for the kernel."""
    if recommendation is None:
        modeler = GeometricModeler()
        recommendation = modeler.recommend(pattern)

    ndim = pattern.ndim
    ordering = recommendation.optimal_ordering

    lines = []
    lines.append(f"def launch_{kernel_name}(grid_tensor, out_tensor, block_size={block_size}):")
    lines.append(f'    """Launch the generated kernel."""')

    # Extract sizes
    lines.append(f"    shape = grid_tensor.shape")
    for i, dim in enumerate(pattern.dim_names):
        lines.append(f"    {dim.upper()} = shape[{i}]")

    # Grid dimensions
    grid_parts = [f"{d.upper()} // block_size" for d in pattern.dim_names]
    grid_expr = ", ".join(grid_parts)
    lines.append(f"    grid = ({grid_expr})")
    lines.append(f"    {kernel_name}[grid](")
    lines.append(f"        grid_tensor, out_tensor,")
    constexpr_args = ", ".join(f"{d.upper()}={d.upper()}" for d in pattern.dim_names)
    lines.append(f"        {constexpr_args}, BLOCK=block_size,")
    lines.append(f"    )")

    return "\n".join(lines)


def generate_full(pattern: AccessPattern, kernel_name: str = "generated_neighbor_sum",
                  block_size: int = 32) -> str:
    """Generate complete kernel + launcher as a single module."""
    modeler = GeometricModeler()
    rec = modeler.recommend(pattern)

    kernel_code = generate_triton_kernel(pattern, rec, block_size, kernel_name)
    launcher_code = generate_launcher(pattern, rec, block_size, kernel_name)

    header = f"""# Auto-generated by PatternForge
# Pattern: {pattern.ndim}D {pattern.neighbor_type.value}, {pattern.dimensions[0].boundary.value} boundary
# Layout: {rec.optimal_ordering} ({rec.optimal_ordering[-1]} fastest)
# Expected speedup vs default layout: {rec.expected_speedup}
# Block size: {block_size}

import torch
"""

    return header + "\n" + kernel_code + "\n\n\n" + launcher_code
