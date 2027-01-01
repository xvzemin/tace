################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Whole-model CUDA programs for TACE-7M, TACE-L and TECE-RRA."""

from importlib import import_module

import torch

# Shared by both weight sets. Limits are (nodes, edges, graphs) and free GiB.
RELEASES = {
    "tace_l": ((160, 8192, 16), 6),  # TACE L
    "tace_7m": ((1536, 65536, 85), 6),  # TACE 7M
    "tece_rra": ((144, 6400, 16), 12),  # TECE RRA
}


def program(name):
    """Load a release program without importing CUDA code for other models."""
    if name not in RELEASES:
        raise ValueError(f"Unknown release program: {name}")
    return import_module(f".{name}", __package__)


def export_lammps(name, model, output, **options):
    """Export the matching ML-IAP force program for one or more ranks."""
    module = import_module(f"..fusion.{program(name).KERNELS}.lammps", __package__)
    return module.export_lammps(model, output, **options)


def is_released(model):
    """Check the installed plan, not the checkpoint name."""
    return getattr(getattr(model, "execution_plan", None), "schedule", None) in RELEASES


def supports_inference(model):
    """Only select unmodified FP32 or FP64 CUDA potentials automatically."""
    from ..fusion.matching import customized_codegen, customized_message_codegen
    from ..planner import enabled, release_schedule, supports_automatic_plan

    parameter = next(model.parameters(), None)
    return (
        parameter is not None
        and parameter.is_cuda
        and model.get_model_dtype() in (torch.float32, torch.float64)
        and not torch.is_autocast_enabled("cuda")
        and not model.get_embedding_property()
        and set(model.get_target_property())
        <= {"energy", "forces", "stress", "hessian"}
        and supports_automatic_plan(model)
        and enabled(execution="auto")
        and release_schedule(model)[0] is not None
        and not customized_codegen(model)
        and not customized_message_codegen(model.readout_fn.representation)
    )


@torch.no_grad()
def frozen_force_model(model):
    from tace.execution.memory import memory_first

    from ..fusion.quadratic.radial_rows import supports_row_plan
    from ..fusion.rotary.radial import RRARepresentation
    from .tace_7m import SevenRepresentation
    from .tace_l import TaceLRepresentation

    rep = getattr(getattr(model, "readout_fn", None), "representation", None)
    if (
        type(rep) not in (SevenRepresentation, TaceLRepresentation, RRARepresentation)
        or model.training
        or model.get_model_dtype() not in (torch.float32, torch.float64)
        or next(model.parameters()).device.type != "cuda"
        or any(p.requires_grad for p in model.parameters())
        or not set(model.get_target_property()).issubset({"energy", "forces", "stress"})
    ):
        return model

    name = {
        SevenRepresentation: "tace_7m",
        TaceLRepresentation: "tace_l",
        RRARepresentation: "tece_rra",
    }[type(rep)]
    grouped = supports_row_plan(next(rep.parameters()).device) and not memory_first()
    frozen = program(name).freeze(model, grouped)
    if getattr(frozen.readout_fn.representation, "group_radial_rows", False):
        from ..fusion.channel_matrix import prepare_down

        prepare_down(frozen.readout_fn.representation)
    return frozen
