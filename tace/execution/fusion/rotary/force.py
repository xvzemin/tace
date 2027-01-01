################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Indexed rotary edge expansions and frozen force intermediates."""

from functools import lru_cache

import torch

from equivariantx.utils.autograd import gradient_mask
from equivariantx.utils.metadata import compact_metadata, parse_metadata
from tace.execution.fusion.kernels.tece import (
    contraction,
    tece_contraction_outputs,
    tece_outputs,
)

from .expressions import base_program, first_adjoint

EDGE_TILE = 8192


def saved_capacity(rows):
    """Return the allocation size for retained edge features."""
    if rows < EDGE_TILE:
        return rows
    # Small systems need less than one additional full tile of wide edge features.
    block = min(EDGE_TILE, 1 << max(0, (rows - 1).bit_length() - 5))
    return (rows + block - 1) // block * block


def supports_saved_primals(updates):
    from .program import activation

    return bool(updates) and all(
        layer._eqx_metadata is not None
        and layer.num_head == 4
        and layer.linear_up.irreps_out.dim == 3520
        and layer.linear_coefs.irreps_out.dim == 3040
        and (activation(layer.scalar_act) or (None,))[0] == "silu"
        for layer in updates
    )


def enable_saved_primals(representation):
    updates = [layer.rejector for layer in representation.interactions[1::2]]
    if not supports_saved_primals(updates):
        return None
    device = next(representation.parameters()).device
    total = torch.cuda.get_device_properties(device).total_memory
    sizes = (
        updates[0].linear_coefs.irreps_out.dim,
        updates[0].linear_up.irreps_out.dim,
    )
    # Reserve at most 25% for the expensive scalar projection and 5% for the hidden state.
    limits = tuple(
        total
        // (
            fraction
            * len(updates)
            * representation.model_dtype.itemsize
            * width
            * EDGE_TILE
        )
        * EDGE_TILE
        for fraction, width in zip((4, 20), sizes)
    )
    representation.o2_angular_basis.method = "generator"
    for layer in updates:
        layer.save_force_primals = True
        layer.primal_edge_limit = limits
    return limits


def primal_program(metadata):
    plan = parse_metadata(metadata)
    if (
        len(plan) == 2
        and isinstance(plan[0], (int, tuple))
        and isinstance(plan[1], str)
    ):
        limits, payload = plan
        return (limits if isinstance(limits, tuple) else (limits, limits)), payload
    return None, metadata


def capped_program(metadata, limit):
    """Encode the row limits for the coefficient and hidden projections."""
    if isinstance(limit, tuple) and not 0 <= limit[1] <= limit[0]:
        raise ValueError("Hidden edge rows must fit within the coefficient edge rows.")
    return compact_metadata(repr((limit, compact_metadata(metadata))))


@torch.library.custom_op(
    "eqx_tece_rra::indexed_expansion", mutates_args=(), device_types="cuda"
)
def indexed_expansion(
    metadata: str, scales: list[float], hidden: torch.Tensor, coefficient: torch.Tensor
) -> torch.Tensor:
    """Apply the local edge expansion to indexed attention features."""
    from .expansion import expansion

    return expansion(parse_metadata(metadata), tuple(scales), hidden, coefficient)[0]


@indexed_expansion.register_fake
def indexed_output(metadata, scales, hidden, coefficient):
    return hidden.new_empty((hidden.shape[0], 1440))


@torch.library.custom_op(
    "eqx_tece_rra::indexed_expansion_vjp", mutates_args=(), device_types="cuda"
)
def indexed_expansion_vjp(
    metadata: str,
    scales: list[float],
    hidden: torch.Tensor,
    coefficient: torch.Tensor,
    grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the hidden and coefficient derivatives of the local expansion."""
    from .expansion import expansion

    return expansion(parse_metadata(metadata), tuple(scales), hidden, coefficient, grad)


@indexed_expansion_vjp.register_fake
def indexed_input_grads(metadata, scales, hidden, coefficient, grad):
    return hidden.new_empty(hidden.shape), coefficient.new_empty(coefficient.shape)


@torch.library.custom_op(
    "eqx_tece_rra::indexed_expansion_dual", mutates_args=(), device_types="cuda"
)
def indexed_expansion_dual(
    metadata: str,
    scales: list[float],
    hidden: torch.Tensor,
    coefficient: torch.Tensor,
    grad: torch.Tensor,
    vh: torch.Tensor,
    vc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply both input Hessian-vector products and the output Jacobian-vector product."""
    from .expansion import expansion_dual

    return expansion_dual(
        parse_metadata(metadata), tuple(scales), hidden, coefficient, grad, vh, vc
    )


@indexed_expansion_dual.register_fake
def indexed_dual_outputs(metadata, scales, hidden, coefficient, grad, vh, vc):
    return (
        hidden.new_empty(hidden.shape),
        coefficient.new_empty(coefficient.shape),
        grad.new_empty(grad.shape),
    )


def indexed_vjp_context(ctx, inputs, output):
    ctx.metadata_key, ctx.scales, hidden, coefficient, grad = inputs
    ctx.save_for_backward(hidden, coefficient, grad)


def indexed_vjp_backward(ctx, vh, vc):
    h, c, dy = ctx.saved_tensors
    if torch.is_grad_enabled():
        from .expansion import reference_expansion

        def value(x, w):
            return reference_expansion(
                parse_metadata(ctx.metadata_key), ctx.scales, x, w
            )

        def tangent(x, w):
            return torch.func.jvp(value, (x, w), (vh, vc))[1]

        jv, pullback = torch.func.vjp(tangent, h, c)
        result = (*pullback(dy), jv)
    else:
        result = indexed_expansion_dual(ctx.metadata_key, ctx.scales, h, c, dy, vh, vc)
    return None, None, *result


indexed_expansion_vjp.register_autograd(
    indexed_vjp_backward, setup_context=indexed_vjp_context
)


def indexed_context(ctx, inputs, output):
    ctx.kernel_metadata, ctx.scales, hidden, coefficient = inputs
    ctx.save_for_backward(hidden, coefficient)


def indexed_backward(ctx, grad):
    return (
        None,
        None,
        *indexed_expansion_vjp(
            ctx.kernel_metadata, ctx.scales, *ctx.saved_tensors, grad
        ),
    )


indexed_expansion.register_autograd(indexed_backward, setup_context=indexed_context)


@lru_cache(maxsize=16)
def saved_nodes(base):
    nodes, score, *_ = base
    products = [
        args
        for op, _, args, data in nodes
        if op == "product" and data[1] == 5 and len(args) == 6 and args[0] == args[1]
    ]
    if len(products) != 1:
        raise ValueError("Expected one local bilinear rotary-attention product.")
    hidden, _, _, coefficient, _, _ = products[0]
    op, _, operands, _ = nodes[coefficient]
    if op == "mul":
        activations = [i for i in operands if nodes[i][0] == "silu"]
        coefficient = activations[0] if len(activations) == 1 else coefficient
    if nodes[coefficient][0] != "silu":
        raise ValueError("Expected SiLU rotary-attention product coefficients.")
    return score, nodes[coefficient][2][0], hidden


@lru_cache(maxsize=64)
def saved_adjoint(base, active, start, joint=False, *, count=3):
    from .expansion import lower_expansion
    from .frame import lower_endpoint

    lowered = lower_expansion(base, saved_nodes(base)) if joint else None
    nodes, outputs = parse_metadata(first_adjoint(lowered or base, active))
    rows = list(nodes)
    for slot, i in enumerate(saved_nodes(base)[:count], start):
        rows[i] = "input", rows[i][1], (), (slot, "edge")
    nodes = tuple(rows)
    if lowered is not None:
        nodes = lower_endpoint(nodes, outputs)
    return compact_metadata(repr((nodes, outputs)))


@lru_cache(maxsize=16)
def value_plan(base, joint=False, count=3):
    from equivariantx.ops.common.cuda.execution import execution_plan

    from .expansion import lower_expansion

    nodes, _, value, *_ = (
        (lower_expansion(base, saved_nodes(base)) or base) if joint else base
    )
    roots = (*saved_nodes(base)[1:count], value)
    return execution_plan(
        repr(
            (
                nodes,
                tuple((i, slot, "edge") for slot, i in enumerate(roots)),
            )
        )
    )


@lru_cache(maxsize=16)
def value_tile(base, joint, count=3):
    from .expansion import tile_factory

    return tile_factory(value_plan(base, joint, count)[0])


@lru_cache(maxsize=32)
def adjoint_programs(metadata):
    from .frame import lower_endpoint_matrix

    plans = parse_metadata(metadata)
    if isinstance(plans[0], str):
        return tuple(lower_endpoint_matrix(p) for p in plans)
    return (lower_endpoint_matrix(metadata),)


@lru_cache(maxsize=32)
def edge_slots(metadata):
    nodes, roots = parse_metadata(metadata)
    inputs = set()
    for op, _, _, spec in nodes:
        if op == "input":
            slot, kind = spec
            if kind == "edge":
                inputs.add(slot)
            elif isinstance(kind, tuple):
                inputs.add(kind[1])
    ordered = sorted({slot for _, slot, _ in roots})
    outputs = {slot for _, slot, kind in roots if kind == "edge"}
    return inputs | outputs, [slot in outputs for slot in ordered]


@torch.library.custom_op(
    "eqx_tece_rra::expansion_pullback", mutates_args=(), device_types="cuda"
)
def expansion_pullback(
    metadata: str,
    source: torch.Tensor,
    target: torch.Tensor,
    inputs: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Evaluate the saved edge-expansion and attention input adjoints."""
    from equivariantx.ops.common.cuda.execution import launch
    from tace.execution.fusion.kernels.cuda.tece_attention import BACKWARD_TILE_SIZE

    from .expansion import adjoint_tile
    from .layout import MIN_ORDER_EDGES, lower_order_pullback

    inputs = [x.contiguous() for x in inputs]
    from .score import lower_pullback

    plans = adjoint_programs(metadata)
    split_orders = False
    if inputs[0].dtype in (torch.float32, torch.float64) and all(
        t.dtype == inputs[0].dtype for t in inputs
    ):
        plans = tuple(lower_pullback(plan) for plan in plans)
        if source.dtype == target.dtype == torch.int64:
            from .frame import lower_attention_seeds

            plans = tuple(lower_attention_seeds(plan) for plan in plans)
            split_orders = source.numel() >= MIN_ORDER_EDGES and (
                torch.cuda.get_device_capability(source.device) == (12, 0)
            )
    outputs = tece_contraction_outputs(plans[0], source, target, inputs)
    for x in outputs:
        x.zero_()
    if outputs and source.numel():
        source, target = source.contiguous(), target.contiguous()
        rows = source.numel()
        bounds = (0, *(inputs[-i].shape[0] for i in range(1, len(plans))), rows)
        for begin, end, plan in zip(bounds, bounds[1:], plans):
            if begin == end:
                continue
            if split_orders and end - begin >= MIN_ORDER_EDGES:
                plan = lower_order_pullback(plan)
            if begin == 0 and end == rows:
                args, src, dst, out = inputs, source, target, outputs
            else:
                ids, flags = edge_slots(plan)
                section = slice(begin, end)
                src, dst = source[section], target[section]
                args = [t[section] if i in ids else t for i, t in enumerate(inputs)]
                out = [t[section] if flag else t for t, flag in zip(outputs, flags)]
            launch(
                plan,
                args,
                src,
                dst,
                out,
                BACKWARD_TILE_SIZE,
                tile_class=adjoint_tile(plan),
            )
    return outputs


@expansion_pullback.register_fake
def expansion_outputs(metadata, source, target, inputs):
    return tece_contraction_outputs(
        adjoint_programs(metadata)[0], source, target, inputs
    )


@torch.library.custom_op(
    "eqx_tece_rra::saved_interaction", mutates_args=(), device_types="cuda"
)
def saved_interaction(
    metadata: str,
    source: torch.Tensor,
    target: torch.Tensor,
    inputs: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Evaluate frozen rotary attention and return its force intermediates."""
    from equivariantx.ops.common.cuda.attention import normalized_exp_forward
    from equivariantx.ops.common.cuda.execution import TiledProgram
    from equivariantx.ops.common.cuda.reduction import reduce_messages
    from tace.execution.fusion.kernels.cuda.tece_attention import forward_plan

    from .layout import paired_tile
    from .score import lower_primal

    inputs = [x.contiguous() for x in inputs]
    source, target = source.contiguous(), target.contiguous()
    limits, metadata = primal_program(metadata)
    base = base_program(metadata, inputs)
    if inputs[0].dtype in (torch.float32, torch.float64) and all(
        t.dtype == inputs[0].dtype for t in inputs
    ):
        base = lower_primal(base)
    nodes, score, value, _, _, channels, eps = base
    ids = saved_nodes(base)
    result, denominator, maximum = tece_outputs(metadata, source, target, inputs)
    rows = source.numel()
    capacity = saved_capacity(rows)
    capacities = (capacity,) + (
        (capacity, capacity)
        if limits is None
        else tuple(min(capacity, n) for n in limits)
    )
    saved = [
        inputs[0].new_empty((n, nodes[i][1]))[:rows] for n, i in zip(capacities, ids)
    ]
    result.zero_()
    if not rows:
        denominator.fill_(eps)
        maximum.zero_()
        return [result, denominator, maximum, *saved]
    shared = {}
    score_plan = forward_plan(nodes, score)
    score_tile = (
        paired_tile(nodes)
        if inputs[0].dtype in (torch.float32, torch.float64)
        else TiledProgram
    )
    for begin in range(0, rows, EDGE_TILE):
        end = min(begin + EDGE_TILE, rows)
        tile = score_tile(score_plan, inputs, source, target, begin, end, shared)
        saved[0][begin:end].copy_(tile.value(score))
        del tile
    shared.pop("rotary_node_projections", None)
    scale = normalized_exp_forward(
        saved[0], inputs[4], target, result.shape[0], eps, denominator, maximum
    )
    scale.mul_(inputs[4].square())
    joint = inputs[0].dtype in (torch.float32, torch.float64)
    direct = (
        joint
        and target.dtype == torch.int64
        and not torch.are_deterministic_algorithms_enabled()
    )
    output = result.flatten(1)
    schedules = {}
    for begin in range(0, rows, EDGE_TILE):
        end = min(begin + EDGE_TILE, rows)
        count = 1 + (begin < capacities[1]) + (begin < capacities[2])
        if count not in schedules:
            schedules[count] = (
                value_plan(base, joint, count),
                value_tile(base, joint, count),
            )
        plan, tile_class = schedules[count]
        tile = tile_class(plan, inputs, source, target, begin, end, shared)
        for i, tensor in zip(ids[1:count], saved[1:count]):
            dest = tensor[begin:end]
            value_out = tile.value(i, dest if dest.shape[0] == end - begin else None)
            if value_out is not dest:
                dest.copy_(value_out[: dest.shape[0]])
            del value_out
            tile.release("value", i)
        weight = scale[begin:end]
        if not (
            direct
            and hasattr(tile, "reduce_output")
            and tile.reduce_output(value, weight, output)
        ):
            reduce_messages(tile.value(value), tile.target, output, weight, channels)
        del tile
    return [result, denominator, maximum, *saved]


@saved_interaction.register_fake
def saved_outputs(metadata, source, target, inputs):
    limits, metadata = primal_program(metadata)
    base = base_program(metadata, inputs)
    rows = source.shape[0]
    sizes = (rows,) + (
        (rows, rows)
        if limits is None
        else tuple(torch.sym_min(rows, n) for n in limits)
    )
    return [
        *tece_outputs(metadata, source, target, inputs),
        *(
            inputs[0].new_empty((n, base[0][i][1]))
            for n, i in zip(sizes, saved_nodes(base))
        ),
    ]


def setup_context(ctx, inputs, output):
    ctx.kernel_metadata, source, target, values = inputs
    ctx.num_inputs = len(values)
    ctx.save_for_backward(source, target, *values, *output)
    ctx.mark_non_differentiable(*output[2:])
    ctx.set_materialize_grads(False)


@torch.autograd.function.once_differentiable
def backward(ctx, grads):
    source, target, *items = ctx.saved_tensors
    values = items[: ctx.num_inputs]
    result, denominator, maximum, *primals = items[ctx.num_inputs :]
    grad_result, grad_denominator = grads[:2]
    if grad_result is None:
        grad_result = torch.zeros_like(result)
    if grad_denominator is None:
        grad_denominator = torch.zeros_like(denominator)
    active = tuple(
        i for i, on in enumerate(gradient_mask(values, ctx.needs_input_grad[3])) if on
    )
    output = [None] * len(values)
    if active:
        from .expansion import lower_expansion

        limits, description = primal_program(ctx.kernel_metadata)
        base = base_program(description, values)
        args = [*values, result, denominator, maximum, grad_result, grad_denominator]
        joint = (
            values[0].dtype in (torch.float32, torch.float64)
            and lower_expansion(base, saved_nodes(base)) is not None
        )
        metadata = saved_adjoint(base, active, len(args), joint)
        slots = sorted({slot for _, slot, _ in parse_metadata(metadata)[1]})
        if limits is not None:
            counts = (2, 1) if limits[0] != limits[1] else (1,)
            plans = (
                metadata,
                *(
                    saved_adjoint(base, active, len(args), joint, count=n)
                    for n in counts
                ),
            )
            metadata = compact_metadata(repr(plans))
        operator = expansion_pullback if joint or limits is not None else contraction
        for slot, grad in zip(
            slots, operator(metadata, source, target, [*args, *primals])
        ):
            output[slot] = grad
    return None, None, None, output


saved_interaction.register_autograd(backward, setup_context=setup_context)
