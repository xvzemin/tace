################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from collections.abc import Mapping
from typing import Dict

import torch
import torch.distributed as dist

from equivariantx.utils import element_mapping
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


def resolve_element_weights(weights, atomic_numbers=None):
    """Validate sparse overrides and pack them when the model order is known."""
    overrides = element_mapping(weights)
    for value in overrides.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("element_weights must be finite nonnegative numbers.")
    if atomic_numbers is None:
        return overrides
    missing = overrides.keys() - set(atomic_numbers)
    if missing:
        raise ValueError(
            f"element_weights contains elements not in the model: {sorted(missing)}"
        )
    return [overrides.get(z, 1.0) for z in atomic_numbers]


def apply_element_weights(
    total_weight: torch.Tensor,
    label: Dict[str, torch.Tensor],
    element_weights: Mapping[int | str, float] | list[float] | torch.Tensor | None,
) -> torch.Tensor:
    if element_weights is None:
        return total_weight

    if isinstance(element_weights, Mapping):
        # Direct loss calls have no model table. Here the row index is Z.
        if "atomic_numbers" not in label:
            raise ValueError(
                "Provide atomic_numbers on the labels or when constructing the loss."
            )
        indices = label["atomic_numbers"]
        element_weights = resolve_element_weights(element_weights, range(119))
    else:
        indices = label["node_type"]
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
    atom_weights = weights[indices]
    shape = (atom_weights.shape[0],) + (1,) * (total_weight.ndim - 1)
    return total_weight * atom_weights.reshape(shape)


def num_atoms_per_graph(label: Dict[str, torch.Tensor]) -> torch.Tensor:
    return label["ptr"][1:] - label["ptr"][:-1]


def free_force_mask(label):
    """Select unconstrained atoms in structures with positive force weight."""
    if "fixed" not in label:
        raise ValueError(
            "Free-force losses require 'fixed'. Rebuild graphs from the raw structures."
        )
    fixed = label["fixed"]
    if fixed.dtype != torch.bool or fixed.shape != label["batch"].shape:
        raise ValueError("fixed must be a boolean vector with one entry per atom.")
    valid = (label["entropy"].reshape(-1) > 0) & (
        label["forces_weight"].reshape(-1) > 0
    )
    return ~fixed & valid[label["batch"]]


def has_valid_labels(
    label: Dict[str, torch.Tensor], key: str, off_diagonal: bool = False
) -> torch.Tensor:
    """Return whether any rank has a positive-weight label."""
    count = (
        f"_valid_{key}_off_diagonal_count" if off_diagonal else f"_valid_{key}_count"
    )
    if count in label:
        return (label[count] > 0).long()
    if key == "free_forces":
        valid = free_force_mask(label)
    else:
        weight = label["entropy"].to(DATA_DTYPE).reshape(-1) * label[
            f"{key}_weight"
        ].to(DATA_DTYPE).reshape(-1)
        valid = weight > 0
    if off_diagonal:
        valid = valid & (num_atoms_per_graph(label) > 1)
    present = valid.any().long()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(present, op=dist.ReduceOp.MAX)
    return present


def local_loss_counts(label, keys):
    names, values = [], []
    for key in keys:
        if key == "free_forces":
            names.append("_valid_free_forces_count")
            values.append(free_force_mask(label).sum())
            continue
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
    if "_loss_world_size" in label:
        keys = tuple(key for key in keys if f"_valid_{key}_count" not in label)
    if not keys:
        return label
    return dict(label.items()) | shared_loss_counts(
        [label], keys, label["entropy"].device, include_batch_size=include_batch_size
    )


def shared_loss_counts(batches, keys, device, *, include_batch_size=True):
    """Use one collective per sampler step, independent of local microbatch count."""
    counts = None
    for label in batches:
        names, values = local_loss_counts(label, keys)
        if include_batch_size:
            names.append("_loss_batch_size")
            values.append(label["entropy"].count_nonzero())
        local = torch.stack(values)
        counts = local if counts is None else counts + local
    counts = counts.to(device)
    world_size = 1
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    shared = dict(zip(names, counts))
    shared["_loss_world_size"] = counts.new_full((), world_size)
    return shared


def prepare_source_labels(label, properties):
    """Reduce mixed-batch label counts in one collective before computing losses."""
    if "source_idx" not in label or "_loss_world_size" in label:
        return label
    return prepare_tensor_loss_counts(label, properties)
