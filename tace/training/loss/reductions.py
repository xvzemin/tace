################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict

import torch
import torch.distributed as dist

from tace.dataset.quantity import PROPERTIES

from .labels import apply_element_weights, num_atoms_per_graph


def polarization_error_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    key: str = "polarization",
) -> torch.Tensor:
    lattice = label["lattice"]
    num_atoms = num_atoms_per_graph(label).reshape(-1, 1)
    error = pred[key] - label[key]
    error = torch.einsum("bi, bij -> bj", error, torch.linalg.inv(lattice))
    error = torch.remainder(error, 1.0)
    error = torch.where(error > 0.5, error - 1.0, error)
    error = torch.where(error < -0.5, error + 1.0, error)
    error = torch.einsum("bi, bij -> bj", error, lattice)
    return error / num_atoms


def voigt6_stress(stress: torch.Tensor) -> torch.Tensor:
    # xx, yy, zz, yz, xz, xy without an implicit CPU index tensor in capture.
    columns = stress.reshape(-1, 9).unbind(1)
    return torch.stack([columns[i] for i in (0, 4, 8, 5, 2, 1)], dim=1)


def tensor_loss(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    key: str,
    loss: str,
    *,
    voigt: bool = False,
    per_atom: bool = False,
    delta: float = 0.01,
) -> torch.Tensor:
    """Reduce a stress or virial loss over valid labels across all ranks.

    Sample weights multiply the loss without changing the Huber threshold.
    Elementwise losses count tensor entries; L2 losses count structures.
    """
    target = label[key]
    weight = (label["entropy"] * label[f"{key}_weight"]).reshape(-1, 1, 1)
    valid = weight > 0
    # Mask the operands before subtraction, powers or norms, not only the loss.
    error = torch.where(valid, pred[key], 0) - torch.where(valid, target, 0)
    if per_atom:
        error = error / num_atoms_per_graph(label).reshape(-1, 1, 1)
    if voigt:
        error = voigt6_stress(error)
        weight = weight.reshape(-1, 1)

    if loss == "mse":
        values = error.square()
    elif loss == "mae":
        values = error.abs()
    elif loss == "huber":
        values = torch.nn.functional.huber_loss(
            error, torch.zeros_like(error), reduction="none", delta=delta
        )
    elif loss == "l2mae":
        values = torch.linalg.vector_norm(error.flatten(1), dim=-1)
        weight = weight.reshape(-1)
    else:
        raise ValueError(f"Unknown tensor loss: {loss}")

    count_key = f"_valid_{key}_count"
    prepared = count_key in label
    if loss == "l2mae":
        count = label[count_key] if prepared else valid.sum()
    else:
        components = 6 if voigt else 9
        # Promote before expanding so the reduction does not allocate G*components integers.
        count = (
            label[count_key] * components
            if prepared
            else valid.long().expand(-1, components, 1).sum()
        )
    world_size = label["_loss_world_size"] if prepared else 1
    if not prepared and dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    return (values * weight).sum() * world_size / count.clamp_min(1)


def expand_rows(values, target):
    return values.reshape(-1, *(1,) * (target.ndim - 1))


def property_inputs(pred, label, key, *, per_atom=False):
    """Return prediction, target, sample weight and optional per-atom divisor."""
    weight = label["entropy"] * label[f"{key}_weight"]
    if PROPERTIES[key]["scope"] == "per-atom":
        weight = weight[label["batch"]]
    if key == "polarization":
        target = polarization_error_per_atom(pred, label)
        prediction = torch.zeros_like(target)
    else:
        target, prediction = label[key], pred[key]
    count = expand_rows(num_atoms_per_graph(label), target) if per_atom else None
    return prediction, target, weight, count


def weighted_error(pred, label, key, element_weights=None, *, per_atom=False):
    """Prepare residuals and independent row weights for MAE, MSE and L2MAE."""
    prediction, target, weight, count = property_inputs(
        pred, label, key, per_atom=per_atom
    )
    error = (
        prediction - target
        if PROPERTIES[key]["scope"] == "per-atom"
        else target - prediction
    )
    if count is not None:
        error = error / count
    return error, apply_element_weights(weight, label, element_weights)
