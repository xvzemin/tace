################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Weighted reciprocal radial rows and exact recursive adjoints."""

from functools import lru_cache

import torch

from equivariantx.utils.autograd import gradient_mask
from equivariantx.utils.metadata import parse_metadata

from .graph import prepare_graph
from .precision import require_tensors

BLOCK_SIZE = 2048


@lru_cache(maxsize=1)
def row_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def row_term(
        W,
        A,
        Y,
        Out,
        edge,
        column,
        pair,
        C: tl.constexpr,
        ROLE: tl.constexpr,
        COUNT: tl.constexpr,
    ):
        if ROLE == 0:
            amplitude = tl.load(A + edge)
            cotangent = tl.load(Y + edge * C + column, column < C, 0)
            tl.atomic_add(
                Out + pair * C + column,
                amplitude * cotangent,
                column < C,
                sem="relaxed",
            )
        elif ROLE == 1:
            weight = tl.load(W + pair * C + column, column < C, 0)
            cotangent = tl.load(Y + edge * C + column, column < C, 0)
            value = tl.sum(weight * cotangent, 0)
            tl.atomic_add(Out + edge, value, sem="relaxed")
        else:
            weight = tl.load(W + pair * C + column, column < C, 0)
            amplitude = tl.load(A + edge)
            value = weight * amplitude
            if COUNT == 1:
                tl.store(Out + edge * C + column, value, column < C)
            else:
                tl.atomic_add(Out + edge * C + column, value, column < C, sem="relaxed")

    @triton.jit
    def rows_kernel(
        Index, P, G, E, C: tl.constexpr, STEPS: tl.constexpr, BLOCK: tl.constexpr
    ):
        edge = tl.program_id(0).to(tl.int64)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        pair = tl.load(Index + edge)
        for i in tl.static_range(len(STEPS)):
            row_term(
                P[STEPS[i][0]],
                P[STEPS[i][1]],
                P[STEPS[i][2]],
                G[STEPS[i][4]],
                edge,
                column,
                pair,
                C,
                STEPS[i][3],
                STEPS[i][5],
            )

    @triton.jit
    def pair_term(Order, Pointers, A, Y, Out, C: tl.constexpr, BLOCK: tl.constexpr):
        pair = tl.program_id(0).to(tl.int64)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        begin = tl.load(Pointers + pair)
        end = tl.load(Pointers + pair + 1)
        value = tl.full((BLOCK,), 0, Out.dtype.element_ty)
        for position in range(begin, end):
            edge = tl.load(Order + position)
            amplitude = tl.load(A + edge)
            cotangent = tl.load(Y + edge * C + column, column < C, 0)
            value += amplitude * cotangent
        return value

    @triton.jit
    def pair_kernel(
        Order,
        Pointers,
        P,
        G,
        C: tl.constexpr,
        STEPS: tl.constexpr,
        ROLES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pair = tl.program_id(0).to(tl.int64)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        for slot in tl.static_range(len(G)):
            if ROLES[slot] == 0:
                value = tl.full((BLOCK,), 0, G[slot].dtype.element_ty)
                for i in tl.static_range(len(STEPS)):
                    if STEPS[i][4] == slot:
                        value += pair_term(
                            Order,
                            Pointers,
                            P[STEPS[i][1]],
                            P[STEPS[i][2]],
                            G[slot],
                            C,
                            BLOCK,
                        )
                tl.store(G[slot] + pair * C + column, value, column < C)

    @triton.jit
    def pair_rows_kernel(
        Order,
        Pointers,
        P,
        G,
        C: tl.constexpr,
        STEPS: tl.constexpr,
        ROLES: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pair = tl.program_id(0).to(tl.int64)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        begin = tl.load(Pointers + pair)
        end = tl.load(Pointers + pair + 1)
        accumulators = ()
        for slot in tl.static_range(len(G)):
            accumulators += (tl.full((BLOCK,), 0, G[slot].dtype.element_ty),)
        for position in range(begin, end):
            edge = tl.load(Order + position)
            for slot in tl.static_range(len(G)):
                value = tl.full((BLOCK,), 0, G[slot].dtype.element_ty)
                for i in tl.static_range(len(STEPS)):
                    if STEPS[i][4] == slot:
                        if ROLES[slot] == 0:
                            a = tl.load(P[STEPS[i][1]] + edge)
                            y = tl.load(
                                P[STEPS[i][2]] + edge * C + column, column < C, 0
                            )
                            value += a * y
                        elif ROLES[slot] == 1:
                            w = tl.load(
                                P[STEPS[i][0]] + pair * C + column, column < C, 0
                            )
                            y = tl.load(
                                P[STEPS[i][2]] + edge * C + column, column < C, 0
                            )
                            value += w * y
                        else:
                            w = tl.load(
                                P[STEPS[i][0]] + pair * C + column, column < C, 0
                            )
                            a = tl.load(P[STEPS[i][1]] + edge)
                            value += w * a
                if ROLES[slot] == 0:
                    accumulators = (
                        accumulators[:slot]
                        + (accumulators[slot] + value,)
                        + accumulators[slot + 1 :]
                    )
                elif ROLES[slot] == 1:
                    tl.atomic_add(G[slot] + edge, tl.sum(value, 0), sem="relaxed")
                else:
                    tl.store(G[slot] + edge * C + column, value, column < C)
        for slot in tl.static_range(len(G)):
            if ROLES[slot] == 0:
                tl.store(G[slot] + pair * C + column, accumulators[slot], column < C)

    return rows_kernel, pair_kernel, pair_rows_kernel


def output_description(program, operands):
    terms = parse_metadata(program)
    size = 1 + max(slot for _, pairs in terms for _, slot in pairs)
    templates, counts, roles = [None] * size, [0] * size, [None] * size
    for mapping, pairs in terms:
        for role, slot in pairs:
            templates[slot] = operands[mapping[role]]
            counts[slot] += 1
            roles[slot] = role
    return templates, tuple(counts), roles


@torch.library.custom_op(
    "eqx_oam_xl::weighted_rows", mutates_args=(), device_types="cuda"
)
def row_contract(
    index: torch.Tensor, program: str, operands: list[torch.Tensor]
) -> list[torch.Tensor]:
    """Evaluate the explicit multilinear program on directed and pair rows."""
    require_tensors(operands)
    block = BLOCK_SIZE
    rows_kernel, pair_kernel, pair_rows_kernel = row_kernels()
    terms = parse_metadata(program)
    templates, counts, roles = output_description(program, operands)
    combined = 0 in roles and len(terms) <= 4
    outputs = [
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if (role == 2 and (count == 1 or combined)) or (role == 0 and index.numel())
        else torch.zeros_like(x, memory_format=torch.contiguous_format)
        for x, count, role in zip(templates, counts, roles)
    ]
    if not index.numel():
        return outputs
    active = {
        pointer
        for mapping, pairs in terms
        for output, _ in pairs
        for role, pointer in enumerate(mapping)
        if role != output
    }
    values = tuple(x.contiguous() if i in active else x for i, x in enumerate(operands))
    columns = operands[terms[0][0][0]].shape[1]
    steps = tuple(
        (*mapping, role, slot, counts[slot])
        for mapping, pairs in terms
        for role, slot in pairs
    )
    if combined:
        count = templates[roles.index(0)].shape[0]
        order, pointers = prepare_graph(index, index, 0, count)
        pair_rows_kernel[(count, (columns + block - 1) // block)](
            order,
            pointers,
            values,
            tuple(outputs),
            columns,
            tuple(step[:5] for step in steps),
            tuple(roles),
            block,
            num_warps=4,
        )
        return outputs
    edge_steps = tuple(step for step in steps if step[3] != 0)
    if edge_steps:
        rows_kernel[(index.numel(), (columns + block - 1) // block)](
            index,
            values,
            tuple(outputs),
            index.numel(),
            columns,
            edge_steps,
            block,
            num_warps=4,
        )
    if 0 in roles:
        count = templates[roles.index(0)].shape[0]
        order, pointers = prepare_graph(index, index, 0, count)
        pair_steps = tuple(step for step in steps if step[3] == 0)
        pair_kernel[(count, (columns + block - 1) // block)](
            order,
            pointers,
            values,
            tuple(outputs),
            columns,
            pair_steps,
            tuple(roles),
            block,
            num_warps=4,
        )
    return outputs


@row_contract.register_fake
def fake_rows(index, program, operands):
    templates, _, _ = output_description(program, operands)
    return [
        torch.empty_like(x, memory_format=torch.contiguous_format) for x in templates
    ]


def row_context(ctx, inputs, output):
    index, program, operands = inputs
    ctx.program = parse_metadata(program)
    ctx.save_for_backward(index, *operands)
    ctx.set_materialize_grads(False)


def row_backward(ctx, grad_outputs):
    index, *operands = ctx.saved_tensors
    required = gradient_mask(operands, ctx.needs_input_grad[2], offset=1)
    values, cotangents = list(operands), {}
    for slot, value in enumerate(grad_outputs):
        if value is not None:
            cotangents[slot] = len(values)
            values.append(value)
    terms, destinations = {}, {}
    for mapping, pairs in ctx.program:
        for output, slot in pairs:
            if slot not in cotangents:
                continue
            replacement = list(mapping)
            replacement[output] = cotangents[slot]
            key = tuple(replacement)
            for role, pointer in enumerate(mapping):
                if role != output and required[pointer]:
                    destination = destinations.setdefault(pointer, len(destinations))
                    terms.setdefault(key, []).append((role, destination))
    gradients = [None] * len(operands)
    if terms:
        program = tuple((mapping, tuple(pairs)) for mapping, pairs in terms.items())
        outputs = row_contract(index, repr(program), values)
        for pointer, slot in destinations.items():
            gradients[pointer] = outputs[slot]
    return None, None, gradients


row_contract.register_autograd(row_backward, setup_context=row_context)


def weighted_rows(weights, amplitude, index):
    """Multiply shared radial rows by directed scalar amplitudes.

    Parameters
    ----------
    weights : torch.Tensor
        Radial weights of shape ``(pairs, channels)``.
    amplitude : torch.Tensor
        Scalar edge weights of shape ``(edges, 1)``.
    index : torch.Tensor
        Nonnegative pair indices of shape ``(edges,)``.

    Returns
    -------
    torch.Tensor
        ``weights[index] * amplitude``, with recursively generated adjoints.

    Examples
    --------
    >>> weights = torch.ones(2, 3)
    >>> weighted_rows(weights, torch.tensor([[2.0]]), torch.tensor([1]))
    tensor([[2., 2., 2.]])
    """
    require_tensors((weights, amplitude))
    if weights.dtype != amplitude.dtype or weights.device != amplitude.device:
        raise ValueError(
            "Radial rows and amplitudes must have the same dtype and device"
        )
    if amplitude.shape != (index.shape[0], 1):
        raise ValueError("Each directed edge requires one scalar amplitude")
    if not weights.is_cuda:
        return weights[index] * amplitude
    dummy = weights.new_empty(()).expand(index.shape[0], weights.shape[1])
    return row_contract(
        index, repr((((0, 1, 2), ((2, 0),)),)), [weights, amplitude, dummy]
    )[0]
