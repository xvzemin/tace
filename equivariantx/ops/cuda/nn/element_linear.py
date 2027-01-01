"""Indexed channel maps using the native bilinear contraction and its adjoints."""

import torch

from ...common.linear import affine_cuda, contract
from ...common.torch.linear import indexed_parameters
from ...torch.nn.element_linear import add_bias


def evaluate(module, features, weight, node_type, target_type=None, bias=None):
    """Evaluate independent single-element or ordered-pair channel maps."""
    weight, node_type = indexed_parameters(
        weight, node_type, target_type, module.num_experts, module.weight_numel
    )
    if bias is not None:
        bias = bias.reshape(weight.shape[0], module.num_experts, module.bias_numel)
        if (
            not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
        ):
            return affine_cuda(
                module.metadata, module.bias_metadata, node_type, features, weight, bias
            )
    output = contract(
        module.metadata,
        2,
        node_type,
        features,
        weight,
        features.new_empty((0, module.output_dim)),
        indexed=True,
    )
    if bias is None:
        return output
    return add_bias(output, bias, node_type, module.bias_blocks)
