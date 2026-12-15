################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Inference targets for TACE models."""

from tace.utils.env import acceleration_enabled


def prepare_inference(model, *, enable_compile=None, optimize=False):
    """Apply an explicitly requested prediction graph or CUDA execution plan."""
    from tace.models.adapter import TensorModel

    if type(model) is not TensorModel or model.lmp:
        return model
    if enable_compile is None:
        enable_compile = acceleration_enabled("compile")
    if enable_compile:
        from ..compile.wrapper import as_compile_tensor_model

        return as_compile_tensor_model(model)
    if optimize is None:
        optimize = acceleration_enabled("optimize")
    if optimize:
        from ..planner import prepare

        return prepare(model)
    return model


def prepare_export(model, export_graph):
    """Use edge derivatives for supported frozen graphs and ordinary AOTI otherwise."""
    from ..planner import enabled, release_schedule

    if (
        enabled()
        and not hasattr(model.readout_fn, "les")
        and release_schedule(model)[0]
    ):
        from .. import optimize

        candidate = optimize(model)
        if getattr(candidate, "_ase_frozen_force_model", False):
            from .torch import export

            return candidate, export
    return model, export_graph
