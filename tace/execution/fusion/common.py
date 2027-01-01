################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""TACE model conversion, parameter ownership and local-owner ML-IAP export."""

import copy
from pathlib import Path

import torch


class FrozenTensors(torch.nn.Module):
    """Contiguous derived tensors of an immutable deployment snapshot."""

    def __init__(self, tensors):
        super().__init__()
        for index, value in enumerate(tensors):
            self.register_buffer(
                str(index), value.detach().contiguous(), persistent=False
            )

    def forward(self):
        return tuple(self._buffers.values())


def _model_copy(model, memo=None):
    from .matching import customized_codegen

    if customized_codegen(model):
        raise ValueError(
            "Cannot copy an e3nn generated module with customized execution."
        )
    memo = {} if memo is None else memo
    persistent = set(model.state_dict())
    result = copy.deepcopy(model, memo)
    for path, child in result.named_modules():
        for name in child._buffers.keys():
            if f"{path}.{name}".lstrip(".") not in persistent:
                child._non_persistent_buffers_set.add(name)
    return result


def shared_parameter_copy(model, *, frozen_buffers=False):
    """Copy a module, also sharing immutable tables when binding a frozen graph."""
    memo = {id(p): p for p in model.parameters()}
    if frozen_buffers:
        memo.update((id(b), b) for b in model.buffers())
    return _model_copy(model, memo)


def frozen_export_copy(model):
    """Own one frozen export snapshot, independent of any caller or optimizer.

    Compiled variants may share *these* frozen parameters, never the live model's.
    Deepcopy retains tied parameters while isolating their storage and all buffers.
    """
    return _model_copy(model).eval().requires_grad_(False)


def export_local_lammps(
    frozen, output, *, loader_class, aoti_package=None, receiver_model=None
):
    """Export a frozen FP32/FP64 force graph and optional receiver program.

    Parameters
    ----------
    frozen : torch.nn.Module
        Frozen CUDA model for the compiled branch.
    output : str or Path
        Destination of the ML-IAP loader.
    loader_class : type
        Local-owner ML-IAP calculator.
    aoti_package : str or Path, optional
        Destination of the compiled force graph.
    receiver_model : torch.nn.Module, optional
        Model for receiver-tiled large-system evaluation.
    """
    from tace.execution.compile import export_lammps_aotinductor

    output = Path(output)
    package = (
        Path(aoti_package) if aoti_package is not None else output.with_suffix(".pt2")
    )
    if package.suffix != ".pt2":
        package = Path(str(package) + ".pt2")
    if package.resolve() == output.resolve():
        raise ValueError("The ML-IAP loader and AOTI package need distinct paths.")
    if (
        frozen.get_model_dtype() not in (torch.float32, torch.float64)
        or next(frozen.parameters()).device.type != "cuda"
    ):
        raise ValueError(
            "Single-rank TACE execution export requires FP32 or FP64 on CUDA."
        )
    frozen.eval().requires_grad_(False)
    package = export_lammps_aotinductor(frozen, package, local_owners=True)
    loader = loader_class(
        package,
        frozen.get_atomic_numbers(),
        frozen.get_cutoff(),
        frozen.get_model_dtype(),
    )
    loader.graph_max_atoms = 1024
    if receiver_model is not None:
        loader.attach_frozen_receiver(receiver_model)
    torch.save(loader, output, pickle_protocol=5)
    return output
