"""Spherical CG convolution in angular-first storage."""

from collections import defaultdict
from functools import lru_cache

import torch
from e3nn import o3
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.symbolic_shapes import statically_known_true

from equivariantx.o3.harmonics import spherical_harmonics

from .... import config


@lru_cache(maxsize=128)
def directional_table(dx, dy, sizes):
    """Return the fixed angular map before channel mixing."""
    return torch.cat(
        [
            o3.wigner_3j(
                dx // 2, dy // 2, dz // 2, dtype=torch.float64, device="cpu"
            ).permute(1, 2, 0)
            for dz in sizes
        ],
        dim=1,
    ).reshape(dy, -1)


def angular_groups(module, paths=None):
    """Pack single-copy angular maps sharing both inputs into one matrix."""
    directional = paths is not None
    paths = module.paths if paths is None else paths
    groups = defaultdict(list)
    for i, (start, attr, _, channels, copies, dx, dy, dz, *_) in enumerate(paths):
        if copies == 1 and channels >= 16:
            groups[start, attr, channels, dx, dy].append((i, dz))
    result = []
    for key, entries in groups.items():
        _, _, channels, dx, dy = key
        sizes = {dz for _, dz in entries}
        if (
            max(dx, dy, *sizes) > 7
            and dx * sum(sizes) > config.TORCH_CG_ANGULAR_WIDTH_RATIO * channels
        ):
            continue
        tables, rows, sections = [], 0, {}
        indices = []
        for i, dz in entries:
            if dz not in sections:
                sections[dz] = rows
                rows += dz
                if not directional:
                    tables.append(getattr(module, f"cg_{i}").permute(1, 2, 0))
            indices.append((i, sections[dz], dz))
        name = f"angular_cg_{len(result)}"
        table = (
            directional_table(dx, dy, tuple(sections)).to(
                dtype=torch.get_default_dtype(), copy=True
            )
            if directional
            else torch.cat(tables, dim=1).reshape(dy, rows * dx)
        )
        module.register_buffer(name, table, persistent=False)
        result.append((name, *key, rows, tuple(indices)))
    return tuple(result)


def angular_paths(program, features, attrs, groups):
    """Return unweighted path values for the shared angular matrices."""
    parts = {}
    for slot, start, attr, channels, dx, dy, rows, paths in groups:
        table = program.input(slot, "shared", dy * rows * dx)
        angles = program.slice(attrs, attr, dy)
        source = program.slice(features, start, dx * channels)
        if dy == 1 and dx == rows:
            # CG(l, 0, l) is a scaled identity, also for signed conventions.
            scalar = program.binary("mul", angles, program.slice(table, 0, 1))
            coupled = program.matmul(scalar, source, 1, 1, dx * channels)
        elif dx == 1 and dy == rows:
            angular = program.matmul(program.slice(table, 0, 1), angles, 1, 1, dy)
            coupled = program.matmul(angular, source, rows, 1, channels)
        else:
            angular = program.matmul(angles, table, 1, dy, rows * dx)
            coupled = program.matmul(angular, source, rows, dx, channels)
        for i, row, dz in paths:
            parts[i] = program.slice(coupled, row * channels, dz * channels)
    return parts


def harmonic_attributes(module, vectors, amplitudes):
    """Evaluate all spherical degrees in one recurrence and apply their amplitudes."""
    if module.harmonics is None or config.TORCH_REFERENCE:
        parts = [
            spherical_harmonics(
                l, vectors, False, module.normalization, backend="torch"
            )
            for _, l in module.harmonic_entries
        ]
    else:
        values = module.harmonics(vectors)
        if amplitudes is None and module.unit_harmonic_copies:
            return values
        parts = values.split([2 * l + 1 for _, l in module.harmonic_entries], dim=-1)
    sections, offset = [], 0
    for (mul, _), harmonic in zip(module.harmonic_entries, parts):
        value = harmonic.unsqueeze(-1)
        if amplitudes is None:
            value = value.expand(-1, -1, mul)
        else:
            value = value * amplitudes[:, None, offset : offset + mul]
        sections.append(value.flatten(1))
        offset += mul
    return torch.cat(sections, dim=-1)


def packed_angular_map(module):
    """Pack disjoint, equally wide weighted output paths into one angular map."""
    paths = module.paths
    if not paths:
        return None
    channels = paths[0][3]
    if (
        channels < 16
        or any(mul != channels for mul, _ in module.irreps_in1)
        or not module.unit_harmonic_copies
        or len(paths) != len(module.output_sections)
        or len({path[2] for path in paths}) != len(paths)
        or any(path[3] != channels or path[8] < 0 for path in paths)
    ):
        return None
    inputs, outputs = module.input_dim // channels, module.output_dim // channels
    if inputs > 16 or module.edge_dim > 16 or outputs > 256:
        return None
    table = module.cg_0.new_zeros(module.edge_dim, outputs, inputs)
    indices = torch.empty(outputs, dtype=torch.long, device=table.device)
    for i, (sx, sa, so, _, _, dx, dy, dz, sw, scale, _) in enumerate(paths):
        out = slice(so // channels, so // channels + dz)
        table[sa : sa + dy, out, sx // channels : sx // channels + dx] = (
            getattr(module, f"cg_{i}").permute(1, 2, 0) * scale
        )
        indices[out] = sw // channels
    return table.flatten(1), indices


def packed_convolution(module, x, attrs, radial, projection, edge_index, num_nodes):
    """Apply one angular matrix per edge and weight each path independently."""
    source, target = edge_index
    edges = source.numel()
    channels = module.paths[0][3]
    inputs, outputs = module.input_dim // channels, module.output_dim // channels
    x = x.index_select(0, source).reshape(edges, inputs, channels)
    angles = (attrs @ module.packed_angles).reshape(-1, outputs, inputs)
    value = angles * x if inputs == 1 else torch.bmm(angles.expand(edges, -1, -1), x)
    weights = radial @ projection if projection.numel() else radial
    weights = weights.reshape(-1, module.weight_numel // channels, channels)
    value = value * weights.index_select(1, module.packed_paths)
    return value.new_zeros(num_nodes, module.output_dim).index_add(
        0, target, value.flatten(1)
    )


def evaluate(
    module,
    features,
    edge_attrs,
    radial,
    projection,
    edge_index,
    num_nodes,
    radial_network,
):
    """Evaluate validated convolution operands."""
    edge_attrs = edge_attrs.to(features)
    if config.TORCH_REFERENCE:
        result = module.reference(
            features, edge_attrs, radial, projection, edge_index, num_nodes
        )
    elif (
        features.device.type in ("cpu", "cuda")
        and module.packed_angles is not None
        and radial_network is None
        and edge_index is not None
        and not config.TORCH_RECOMPUTE
        and config.TORCH_CG_ANGULAR_MATRICES
        and not torch.compiler.is_compiling()
        and get_proxy_mode() is None
        and statically_known_true(edge_index[0].numel() > 0)
        and statically_known_true(
            edge_index[0].numel()
            * (
                module.packed_angles.size(1)
                + module.input_dim
                + 2 * module.output_dim
                + module.weight_numel
            )
            * features.element_size()
            <= config.TORCH_EDGE_TILE_BYTES
        )
    ):
        result = packed_convolution(
            module, features, edge_attrs, radial, projection, edge_index, num_nodes
        )
    else:
        from equivariantx.ops.common.convolution import convolve

        result = convolve(
            module.kernel_metadata,
            features,
            edge_attrs,
            radial,
            projection,
            edge_index,
            num_nodes,
            module.output_dim,
            network=radial_network,
            recompute=module.radial_mode == "full" or radial_network is not None,
            angular_groups=tuple(
                (getattr(module, name).to(features), *group)
                for name, *group in module.angular_groups
            )
            if features.is_cuda and config.TORCH_CG_ANGULAR_MATRICES
            else (),
        )
    return result


def reference(module, features, edge_attrs, radial, projection, edge_index, num_nodes):
    """Evaluate validated convolution operands."""
    indexed = edge_index is not None
    edges = edge_index[0].numel() if indexed else features.size(0)
    if indexed:
        source, target = edge_index
    weights = radial @ projection if projection.numel() else radial
    weights = weights.expand(edges, -1)
    attrs = edge_attrs.expand(edges, -1)
    zero = sum(
        (value.sum() * 0 for value in (features, edge_attrs, radial, projection))
    )
    if module.grouped_reference:
        message = module.reference_contraction(
            features[source] if indexed else features,
            attrs,
            weights,
            module.reference_scales.to(features),
        )
    else:
        inputs, angular, outputs = ({}, {}, {})
        for index, path in enumerate(module.paths):
            start, attr, end, mul1, mul2, dim1, dim2, dim_out, weight, factor, _ = path
            key = (start, mul1, dim1)
            if key not in inputs:
                x = features[:, start : start + dim1 * mul1]
                inputs[key] = (x[source] if indexed else x).reshape(edges, dim1, mul1)
            other = (attr, mul2, dim2)
            if other not in angular:
                angular[other] = attrs[:, attr : attr + dim2 * mul2].reshape(
                    edges, dim2, mul2
                )
            x, y = (inputs[key], angular[other])
            cg = getattr(module, f"cg_{index}").to(features)
            if weight >= 0:
                w = weights[:, weight : weight + mul1 * mul2].reshape(edges, mul1, mul2)
                angular_value = torch.bmm(y, w.transpose(1, 2)).transpose(1, 2)
            else:
                angular_value = y.sum(-1).unsqueeze(1)
            coupled = (x.transpose(1, 2) @ cg.flatten(1)).reshape(
                edges, mul1, dim2, dim_out
            )
            value = (coupled * angular_value.unsqueeze(-1)).sum(2).transpose(1, 2)
            value = (factor * value).flatten(1)
            outputs[end] = value if end not in outputs else outputs[end] + value
        blocks = [
            outputs[start] if start in outputs else features.new_zeros((edges, width))
            for start, width in module.output_sections
        ]
        message = torch.cat(blocks, -1) if blocks else features.new_zeros((edges, 0))
    return (
        features.new_zeros((num_nodes, module.output_dim)).index_add(0, target, message)
        if indexed
        else message
    ) + zero
