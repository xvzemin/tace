################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch
import torch.distributed as dist

from tace.dataset.quantity import PROPERTIES
from tace.utils.precision import DATA_DTYPE


def loss_inputs(pred, label):
    """Convert floating loss operands to FP64 without modifying the input mappings."""
    pred = {
        key: value.to(DATA_DTYPE)
        if isinstance(value, torch.Tensor) and value.is_floating_point()
        else value
        for key, value in pred.items()
    }
    label = {
        key: value.to(DATA_DTYPE)
        if isinstance(value, torch.Tensor)
        and value.is_floating_point()
        # Geometric regularizers differentiate with respect to the original coordinates.
        and key != "positions"
        else value
        for key, value in label.items()
    }
    return pred, label


def apply_element_weights(
    total_weight: torch.Tensor,
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float] | torch.Tensor],
) -> torch.Tensor:
    if element_weights is None:
        return total_weight

    # The table is a loss constant, not a trainable operand. A prepositioned
    # tensor must not be unpacked into Python scalars during CUDA Graph capture.
    values = (
        element_weights.detach()
        if torch.is_tensor(element_weights) and element_weights.ndim == 1
        else list(element_weights)
    )
    weights = torch.as_tensor(
        values,
        dtype=total_weight.dtype,
        device=total_weight.device,
    )
    atom_weights = weights[label["node_type"]]
    shape = (atom_weights.shape[0],) + (1,) * (total_weight.ndim - 1)
    return total_weight * atom_weights.reshape(shape)


def num_atoms_per_graph(label: Dict[str, torch.Tensor]) -> torch.Tensor:
    return label["ptr"][1:] - label["ptr"][:-1]


def has_valid_labels(
    label: Dict[str, torch.Tensor], key: str, off_diagonal: bool = False
) -> torch.Tensor:
    """Return whether any rank has a positive-weight label."""
    count = (
        f"_valid_{key}_off_diagonal_count" if off_diagonal else f"_valid_{key}_count"
    )
    if count in label:
        return (label[count] > 0).long()
    weight = label["entropy"].to(DATA_DTYPE).reshape(-1) * label[f"{key}_weight"].to(
        DATA_DTYPE
    ).reshape(-1)
    valid = weight > 0
    if off_diagonal:
        valid = valid & (num_atoms_per_graph(label) > 1)
    present = valid.any().long()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(present, op=dist.ReduceOp.MAX)
    return present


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


def local_loss_counts(label, keys):
    names, values = [], []
    for key in keys:
        valid = (
            label["entropy"].to(DATA_DTYPE).reshape(-1)
            * label[f"{key}_weight"].to(DATA_DTYPE).reshape(-1)
            > 0
        )
        names.append(f"_valid_{key}_count")
        values.append(valid.sum())
        if PROPERTIES.get(key, {}).get("scope") == "per-atom":
            names.append(f"_valid_{key}_atom_count")
            values.append((valid * num_atoms_per_graph(label)).sum())
        if key in ("direct_hessian", "hessian"):
            sizes = num_atoms_per_graph(label)
            names.extend(
                (
                    f"_valid_{key}_pair_count",
                    f"_valid_{key}_diagonal_pair_count",
                    f"_valid_{key}_off_diagonal_count",
                )
            )
            values.extend(
                (
                    (valid * sizes.square()).sum(),
                    (valid * sizes).sum(),
                    (valid & (sizes > 1)).sum(),
                )
            )
    return names, values


def prepare_tensor_loss_counts(label, properties, *, include_batch_size=False):
    """Normalize each property once across distributed ranks."""
    keys = tuple(dict.fromkeys(properties))
    if not keys or "_loss_world_size" in label:
        return label
    names, values = local_loss_counts(label, keys)
    if include_batch_size:
        names.append("_loss_batch_size")
        values.append(label["entropy"].count_nonzero())
    counts = torch.stack(values)
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    shared = dict(zip(names, counts))
    shared["_loss_world_size"] = counts.new_full((), world_size)
    return dict(label.items()) | shared


def prepare_source_labels(label, properties):
    """Reduce mixed-batch label counts in one collective before computing losses."""
    if "source_idx" not in label or "_loss_world_size" in label:
        return label
    return prepare_tensor_loss_counts(label, properties)


def tensor_loss(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    key: str,
    loss: str,
    *,
    voigt: bool = False,
    per_atom: bool = False,
    huber_delta: float = 0.01,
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
            error, torch.zeros_like(error), reduction="none", delta=huber_delta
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


def hessian_loss(
    pred, label, key, loss, reduction="structure", huber_delta=0.01, block="all"
):
    """Reduce Cartesian-entry errors or atom-pair Frobenius norms.

    Parameters
    ----------
    pred, label : dict
        Predictions and labels in packed ``(sum_g N_g**2, 3, 3)`` layout.
    key : str
        Hessian property name.
    loss : {'mse', 'mae', 'l2mae', 'huber'}
        Elementwise loss, or a Frobenius norm per atom pair for ``l2mae``.
    reduction : {'structure', 'component'}
        Average within each structure, then over structures, or directly over
        valid Cartesian entries. For ``l2mae``, count atom pairs, not entries.
    huber_delta : float
        Huber threshold in the units of the Hessian labels.
    block : {'all', 'diagonal', 'off_diagonal'}
        Select all atom pairs, self pairs or distinct ordered pairs.
    """
    target = label[key]
    if pred[key].shape != target.shape:
        raise ValueError("Hessian predictions and labels must have the same shape.")
    sizes = num_atoms_per_graph(label)
    pairs = sizes.square()
    graph = torch.repeat_interleave(
        torch.arange(pairs.numel(), device=pairs.device),
        pairs,
        output_size=target.shape[0],
    )
    weight = (label["entropy"] * label[f"{key}_weight"]).reshape(-1)
    selected = weight[graph] > 0
    if block != "all":
        if block not in ("diagonal", "off_diagonal"):
            raise ValueError(
                "Hessian block must be 'all', 'diagonal' or 'off_diagonal'."
            )
        # In each packed N x N array, self pairs occur every N + 1 blocks.
        offsets = pairs.cumsum(0) - pairs
        index = torch.arange(target.shape[0], device=graph.device) - offsets[graph]
        diagonal = index.remainder(sizes[graph] + 1) == 0
        selected = selected & (diagonal if block == "diagonal" else ~diagonal)
        pairs = sizes if block == "diagonal" else pairs - sizes
    valid = (weight > 0) & (pairs > 0)
    error = torch.where(selected[:, None, None], pred[key] - target, 0)
    if loss == "mse":
        values = error.square()
    elif loss == "mae":
        values = error.abs()
    elif loss == "l2mae":
        values = torch.linalg.vector_norm(error.flatten(1), dim=-1)
    elif loss == "huber":
        values = torch.nn.functional.huber_loss(
            error, torch.zeros_like(error), reduction="none", delta=huber_delta
        )
    else:
        raise ValueError(f"Unknown Hessian loss: {loss}")
    components = 1 if loss == "l2mae" else 9
    if components != 1:
        values = values.sum(dim=(-2, -1))
    if reduction == "structure":
        weight = weight.to(torch.promote_types(values.dtype, weight.dtype))
        weight = weight / (pairs * components).clamp_min(1)
    elif reduction != "component":
        raise ValueError("reduction must be 'structure' or 'component'.")
    numerator = (values * weight[graph]).sum()
    if f"_valid_{key}_count" in label:
        world_size = label["_loss_world_size"]
        if reduction == "structure":
            suffix = "off_diagonal_count" if block == "off_diagonal" else "count"
            denominator = label[f"_valid_{key}_{suffix}"]
        else:
            count = label[f"_valid_{key}_pair_count"]
            if block != "all":
                diagonal_count = label[f"_valid_{key}_diagonal_pair_count"]
                count = (
                    diagonal_count if block == "diagonal" else count - diagonal_count
                )
            denominator = count * components
    else:
        denominator = (
            valid.sum()
            if reduction == "structure"
            else (pairs * valid).sum() * components
        )
        world_size = 1
        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
    return numerator * world_size / denominator.clamp_min(1)
