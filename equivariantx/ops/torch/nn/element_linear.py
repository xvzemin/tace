"""Indexed channel maps with bounded packing and an ordinary Torch oracle."""

import torch

from ...common.torch.linear import (
    element_linear,
    element_linear_reference,
    indexed_parameters,
)


def add_bias(output, bias, node_type, blocks):
    """Add one packed bias per expert only to the selected scalar blocks."""
    rows = bias.index_select(0, node_type)
    pieces = []
    end = offset = 0
    for start, width in blocks:
        if start > end:
            pieces.append(output[:, end:start])
        end = start + width * bias.shape[1]
        values = rows[:, :, offset : offset + width].flatten(1)
        pieces.append(output[:, start:end] + values)
        offset += width
    if end < output.shape[1]:
        pieces.append(output[:, end:])
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def reference(module, features, weight, node_type, target_type=None, bias=None):
    """Gather one matrix per sample and use ordinary batched matrix products."""
    weight, node_type = indexed_parameters(
        weight, node_type, target_type, module.num_experts, module.weight_numel
    )
    output = element_linear_reference(
        features, weight, node_type, module.paths, module.output_dim, module.layout
    )
    if bias is None:
        return output
    table = bias.reshape(weight.shape[0], module.num_experts, module.bias_numel)
    return add_bias(output, table, node_type, module.bias_blocks)


def evaluate(module, features, weight, node_type, target_type=None, bias=None):
    """Share indexed matrices across bounded groups of samples."""
    weight, node_type = indexed_parameters(
        weight, node_type, target_type, module.num_experts, module.weight_numel
    )
    output = element_linear(
        features,
        weight,
        node_type,
        module.paths,
        module.output_dim,
        module.layout,
        module.expand_weights,
    )
    if bias is None:
        return output
    table = bias.reshape(weight.shape[0], module.num_experts, module.bias_numel)
    return add_bias(output, table, node_type, module.bias_blocks)
