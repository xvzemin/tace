################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Model precision contract; optimizer implementations are outside this boundary."""

import torch
from torch.utils._pytree import tree_leaves


def require_tensors(values):
    """Allow FP32/FP64 floating tensors and ordinary integer graph metadata."""
    for value in tree_leaves(values):
        if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
            if value.dtype not in (torch.float32, torch.float64):
                raise TypeError(
                    f"Model tensor {value.dtype} is forbidden; use FP32 or FP64"
                )


def validate_call(data):
    """Check the model boundary without inspecting values or synchronizing CUDA."""
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise ValueError(
            "Model autocast is disabled; use FP32/FP64 with optional TF32 GEMM"
        )
    require_tensors(dict(data.items()))


def validate_graph(graph):
    """Reject reduced intermediates in the explicit prediction/gradient graph."""
    for node in graph.nodes:
        try:
            require_tensors(node.meta.get("val", node.meta.get("example_value")))
            for value in tree_leaves((node.args, node.kwargs)):
                if isinstance(value, torch.dtype) and value.is_floating_point:
                    if value not in (torch.float32, torch.float64):
                        raise TypeError(f"Forbidden cast/allocation to {value}")
        except TypeError as error:
            raise TypeError(
                f"Precision violation at {node.name} ({node.target}): {error}"
            ) from error
