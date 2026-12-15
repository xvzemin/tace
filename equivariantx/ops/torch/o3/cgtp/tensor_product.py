"""Torch angular products, grouped channel GEMMs, and reference paths."""

import math

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.symbolic_shapes import statically_known_true

from .... import config


def evaluate(module, x, y, weight):
    """Select the ordinary reference or optimized channel schedule."""
    if (
        not config.TORCH_REFERENCE
        and config.TORCH_GROUPED_CG
        and x.is_cuda
        and (0 < module.maximum_channels <= 16)
        and statically_known_true(math.prod(x.shape[:-1]) >= 512)
        and (torch.compiler.is_compiling() or get_proxy_mode() is not None)
    ):
        return module.contraction(x, y, weight)
    if module.x_layout is not None:
        x = module.x_layout(x)
    if module.y_layout is not None:
        y = module.y_layout(y)
    output = module._compiled_main_left_right(x, y, weight)
    return (
        module.output_layout.inverse(output)
        if module.output_layout is not None
        else output
    )
