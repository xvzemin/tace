################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Whole-irrep linear programs with shared exact mixed-derivative schedules."""

from collections import defaultdict

import torch

from equivariantx.utils.autograd import gradient_mask
from equivariantx.utils.metadata import parse_metadata


def linear_outputs(metadata, program, operands):
    """Allocate fresh contiguous results for a static bilinear program."""
    terms = parse_metadata(program)
    results = [None] * (1 + max(slot for _, _, _, slot in terms))
    for _, mapping, role, slot in terms:
        if results[slot] is None:
            results[slot] = torch.empty_like(
                operands[mapping[role]], memory_format=torch.contiguous_format
            )
    return results


def linear_groups(metadata, program):
    """Collect all contributions to an output irrep before matrix evaluation."""
    paths = parse_metadata(metadata)[-1]
    groups = [defaultdict(list) for _ in range(3)]
    for path, mapping, role, slot in parse_metadata(program):
        groups[role][path, slot].append(mapping)
    return tuple(
        tuple(
            (paths[path], slot, tuple(terms)) for (path, slot), terms in group.items()
        )
        for group in groups
    )


def reference_linear(metadata, program, operands):
    """FP64 implementation of the same complete multilinear program."""
    layout_x, layout_y, width_x, width_y, paths = parse_metadata(metadata)
    results = linear_outputs(metadata, program, operands)
    for result in results:
        result.zero_()
    for path, (x, w, y), role, slot in parse_metadata(program):
        ix, ci, iy, co, dim, scale = paths[path]
        rows = operands[x].size(0)

        def view(value, start, channels, layout):
            block = value[:, start : start + channels * dim]
            return (
                block.reshape(rows, dim, channels)
                if layout == "ir_mul"
                else block.reshape(rows, channels, dim).transpose(1, 2)
            )

        if role == 2:
            value = view(operands[x], ix, ci, layout_x) @ operands[w]
            view(results[slot], iy, co, layout_y).add_(value * scale)
        elif role == 0:
            value = (view(operands[y], iy, co, layout_y) * scale) @ operands[w].T
            view(results[slot], ix, ci, layout_x).add_(value)
        else:
            a = view(operands[x], ix, ci, layout_x).reshape(-1, ci)
            b = view(operands[y], iy, co, layout_y).reshape(-1, co)
            results[slot].add_(a.T @ (b * scale))
    return results


def run_linear(metadata, program, operands):
    """Execute grouped channel maps with native matrix products."""
    if not operands[0].is_cuda:
        return reference_linear(metadata, program, operands)
    from .linear_kernel import run_program

    return run_program(metadata, program, operands)


@torch.library.custom_op("eqx_oam_xl::linear", mutates_args=())
def linear_contract(
    metadata: str, program: str, operands: list[torch.Tensor]
) -> list[torch.Tensor]:
    """Apply disjoint irrep matrices and their explicit bilinear adjoints."""
    return run_linear(metadata, program, operands)


linear_contract.register_fake(linear_outputs)


def linear_context(ctx, inputs, output):
    metadata, program, operands = inputs
    ctx.kernel_metadata, ctx.program = metadata, parse_metadata(program)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*operands)


def linear_backward(ctx, grad_outputs):
    operands = list(ctx.saved_tensors)
    required = gradient_mask(operands, ctx.needs_input_grad[2], offset=0)
    values = list(operands)
    cotangents = {}
    for slot, value in enumerate(grad_outputs):
        if value is not None:
            cotangents[slot] = len(values)
            values.append(value)
    terms, destinations = [], {}
    for path, mapping, output, slot in ctx.program:
        if slot not in cotangents:
            continue
        replacement = list(mapping)
        replacement[output] = cotangents[slot]
        for role, index in enumerate(mapping):
            if role == output or not required[index]:
                continue
            destination = destinations.setdefault(index, len(destinations))
            terms.append((path, tuple(replacement), role, destination))
    gradients = [None] * len(operands)
    if terms:
        outputs = linear_contract(ctx.kernel_metadata, repr(tuple(terms)), values)
        for index, slot in destinations.items():
            gradients[index] = outputs[slot]
    return None, None, gradients


linear_contract.register_autograd(linear_backward, setup_context=linear_context)
