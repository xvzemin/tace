################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Inference targets for TACE models."""


def prepare_inference(model):
    """Plan eager inference, preserving explicit compiled and tabulated providers."""
    from tace.models.adapter import TensorModel

    if type(model) is not TensorModel or getattr(model, "lmp", False):
        return model
    from .. import optimize

    return optimize(model)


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
