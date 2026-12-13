################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Register native operators without constructing a model."""

import importlib


def register_runtime_ops():
    """Register operators before loading a cached graph without FX tracing.

    Examples
    --------
    >>> from tace.execution.fusion.cgtp import register_runtime_ops
    >>> register_runtime_ops()
    """
    for name in (
        "edge",
        "packed_product",
        "product",
        "recursive_kernel",
        "linear",
        "compressed",
        "parallel",
        "pipeline",
        "lt_matrix",
        "radial_projection",
        "radial_layout",
        "weighted_rows",
        "packed_fragments",
        "ordered_reductions",
        "precise_matrix",
        "tabulated",
    ):
        importlib.import_module(f"{__package__}.{name}")
