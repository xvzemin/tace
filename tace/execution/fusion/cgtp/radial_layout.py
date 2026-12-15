################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Radial adjoint column layouts fused after complete differentiation."""

import operator
from functools import lru_cache

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from equivariantx.utils.metadata import parse_metadata

from .graph import prepare_graph
from .precision import require_tensors
from .program import refresh_inputs


@lru_cache(maxsize=1)
def split_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def split(
        P,
        Columns,
        Out,
        M,
        N: tl.constexpr,
        MAP: tl.constexpr,
        STRIDES: tl.constexpr,
        I0: tl.constexpr,
        I1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        batch = tl.program_id(1).to(tl.int64)
        row, column = offset // N, offset % N
        selected = tl.load(Columns + batch * I0 + column * I1, offset < M * N, 0)
        value = tl.full((BLOCK,), 0, Out.dtype.element_ty)
        for i in tl.static_range(len(MAP)):
            if batch == i:
                value = tl.load(
                    P[MAP[i][0]]
                    + row * STRIDES[MAP[i][0]][0]
                    + selected * STRIDES[MAP[i][0]][1],
                    offset < M * N,
                    0,
                )
                if len(MAP[i]) == 2:
                    value += tl.load(
                        P[MAP[i][1]]
                        + row * STRIDES[MAP[i][1]][0]
                        + selected * STRIDES[MAP[i][1]][1],
                        offset < M * N,
                        0,
                    )
        tl.store(Out + batch * M * N + offset, value, offset < M * N)

    return split


@torch.library.custom_op(
    "eqx_oam_xl::split_layer_columns", mutates_args=(), device_types="cuda"
)
def split_layer_columns(
    values: list[torch.Tensor], columns: list[torch.Tensor], mapping: str
) -> list[torch.Tensor]:
    """Partition live layer buffers without allocating a stacked copy."""
    require_tensors(values)
    groups = parse_metadata(mapping)
    rows = values[0].shape[0]
    outputs = []
    for index in columns:
        size = index.shape[-1]
        output = values[0].new_empty((len(groups), rows, size))
        if output.numel():
            split_kernel()[((rows * size + 2047) // 2048, len(groups))](
                tuple(values),
                index,
                output,
                rows,
                size,
                groups,
                tuple(x.stride() for x in values),
                *index.stride(),
                2048,
                num_warps=4,
            )
        outputs.append(output)
    return outputs


@split_layer_columns.register_fake
def fake_split(values, columns, mapping):
    return [
        values[0].new_empty(
            (len(parse_metadata(mapping)), values[0].shape[0], x.shape[-1])
        )
        for x in columns
    ]


def fuse_stacked_columns(graph):
    """Gather from layer inputs and optional pointwise sums."""
    count = 0
    for node in list(graph.nodes):
        if str(node.target) != "eqx_oam_xl.split_columns.default":
            continue
        source, columns = node.args
        if source.target != torch.ops.aten.stack.default:
            continue
        if (
            source.args[1] if len(source.args) > 1 else source.kwargs.get("dim", 0)
        ) != 0:
            continue
        example = source.meta.get("val")
        if not isinstance(example, torch.Tensor) or not example.is_cuda:
            continue
        inputs, groups = [], []
        for value in source.args[0]:
            values = [value]
            if (
                value.target == torch.ops.aten.add.Tensor
                and value.kwargs.get("alpha", 1) == 1
            ):
                left, right = value.args[:2]
                if isinstance(left, torch.fx.Node) and isinstance(right, torch.fx.Node):
                    a, b = left.meta.get("val"), right.meta.get("val")
                    if (
                        isinstance(a, torch.Tensor)
                        and isinstance(b, torch.Tensor)
                        and a.ndim == b.ndim == 2
                        and a.dtype == b.dtype
                        and all(
                            statically_known_true(x == y)
                            for x, y in zip(a.shape, b.shape)
                        )
                    ):
                        values = [left, right]
            groups.append(tuple(range(len(inputs), len(inputs) + len(values))))
            inputs.extend(values)
        node.target = torch.ops.eqx_oam_xl.split_layer_columns.default
        node.args = (inputs, columns, repr(tuple(groups)))
        refresh_inputs(node)
        count += 1
    graph.eliminate_dead_code()
    graph.lint()
    return count


@lru_cache(maxsize=1)
def pair_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather(
        Order,
        Pointers,
        Weights,
        Amplitudes,
        Cotangents,
        Columns,
        Out,
        Scalar,
        M,
        N: tl.constexpr,
        C: tl.constexpr,
        I0: tl.constexpr,
        I1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pair = tl.program_id(0).to(tl.int64)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        batch = tl.program_id(2).to(tl.int64)
        selected = tl.load(Columns + batch * I0 + column * I1, column < N, 0)
        begin, end = tl.load(Pointers + pair), tl.load(Pointers + pair + 1)
        value = tl.full((BLOCK,), 0, Out.dtype.element_ty)
        for i in tl.static_range(len(Weights)):
            if batch == i:
                weight = tl.load(Weights[i] + pair * C + selected, column < N, 0)
                for position in range(begin, end):
                    edge = tl.load(Order + position)
                    amplitude = tl.load(Amplitudes[i] + edge)
                    cotangent = tl.load(
                        Cotangents[i] + edge * C + selected, column < N, 0
                    )
                    value += amplitude * cotangent
                    tl.atomic_add(
                        Scalar[i] + edge, tl.sum(weight * cotangent, 0), sem="relaxed"
                    )
        tl.store(Out + batch * M * N + pair * N + column, value, column < N)

    return gather


@torch.library.custom_op(
    "eqx_oam_xl::paired_column_gradients", mutates_args=(), device_types="cuda"
)
def paired_column_gradients(
    index: torch.Tensor,
    weights: list[torch.Tensor],
    amplitudes: list[torch.Tensor],
    cotangents: list[torch.Tensor],
    columns: list[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Write paired adjoints into a complete, disjoint column partition."""
    require_tensors((weights, amplitudes, cotangents))
    weights, amplitudes, cotangents = [
        [value.contiguous() for value in group]
        for group in (weights, amplitudes, cotangents)
    ]
    batch, rows, width = len(weights), *weights[0].shape
    outputs = [weights[0].new_empty((batch, rows, c.shape[-1])) for c in columns]
    scalar = [torch.zeros_like(x) for x in amplitudes]
    if not index.numel():
        for value in outputs:
            value.zero_()
        return outputs, scalar
    order, pointers = prepare_graph(index, index, 0, rows)
    for output, selected in zip(outputs, columns):
        size = selected.shape[-1]
        if size:
            pair_kernel()[(rows, (size + 1023) // 1024, batch)](
                order,
                pointers,
                tuple(weights),
                tuple(amplitudes),
                tuple(cotangents),
                selected,
                output,
                tuple(scalar),
                rows,
                size,
                width,
                *selected.stride(),
                1024,
                num_warps=4,
            )
    return outputs, scalar


@paired_column_gradients.register_fake
def fake_paired_column_gradients(index, weights, amplitudes, cotangents, columns):
    return [
        weights[0].new_empty((len(weights), weights[0].shape[0], c.shape[-1]))
        for c in columns
    ], [torch.empty_like(x) for x in amplitudes]


def fuse_paired_columns(graph):
    """Fuse complete column partitions whose paired outputs have one consumer."""
    count = 0
    for node in list(graph.nodes):
        if str(node.target) != "eqx_oam_xl.split_columns.default":
            continue
        source, columns = node.args
        if source.target != torch.ops.aten.stack.default or (
            len(source.args) > 1 and source.args[1] != 0
        ):
            continue
        example = source.meta.get("val")
        if not isinstance(example, torch.Tensor) or not example.is_cuda:
            continue
        if not statically_known_true(
            sum(column.meta["val"].shape[-1] for column in columns) == example.shape[-1]
        ):
            continue
        collected = []
        for value in source.args[0]:
            if (
                value.target != operator.getitem
                or value.args[1] != 0
                or list(value.users) != [source]
            ):
                break
            parent = value.args[0]
            if str(parent.target) != "eqx_oam_xl.weighted_rows.default":
                break
            index, program, operands = parent.args
            terms = parse_metadata(program)
            if len(terms) != 1 or terms[0][1] != ((0, 0), (1, 1)):
                break
            mapping = terms[0][0]
            if collected and collected[0][1] is not index:
                break
            collected.append((parent, index, *(operands[i] for i in mapping)))
        if len(collected) != len(source.args[0]):
            continue
        old_users = list(node.users)
        old_meta = node.meta["val"]
        weights, amplitudes, cotangents = [
            list(x) for x in zip(*(x[2:] for x in collected))
        ]
        node.target = torch.ops.eqx_oam_xl.paired_column_gradients.default
        node.args = (collected[0][1], weights, amplitudes, cotangents, columns)
        node.meta["val"] = (
            old_meta,
            [x.meta["val"].new_empty(x.meta["val"].shape) for x in amplitudes],
        )
        refresh_inputs(node)
        with graph.inserting_after(node):
            radial = graph.call_function(operator.getitem, (node, 0))
            radial.meta["val"] = old_meta
            refresh_inputs(radial)
        with graph.inserting_after(radial):
            scalars = graph.call_function(operator.getitem, (node, 1))
            scalars.meta["val"] = node.meta["val"][1]
            refresh_inputs(scalars)
        for user in old_users:
            user.replace_input_with(node, radial)
            refresh_inputs(user)
        for i, (parent, *_) in enumerate(collected):
            with graph.inserting_after(scalars):
                scalar = graph.call_function(operator.getitem, (scalars, i))
                scalar.meta["val"] = scalars.meta["val"][i]
                refresh_inputs(scalar)
            for user in list(parent.users):
                if user.target == operator.getitem and user.args[1] == 1:
                    user.replace_all_uses_with(scalar)
        count += len(collected)
    from torch._inductor.pattern_matcher import stable_topological_sort

    stable_topological_sort(graph)
    graph.eliminate_dead_code()
    graph.lint()
    return count


def fuse_column_layouts(graph):
    """Remove intermediate layer stacks and paired-gradient column copies."""
    return fuse_paired_columns(graph), fuse_stacked_columns(graph)
