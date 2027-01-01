################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from tace.dataset.quantity import PROPERTIES
from tace.utils.precision import DATA_DTYPE


class ParameterLoss(torch.autograd.Function):
    """Attach precomputed first parameter derivatives to a scalar loss."""

    @staticmethod
    def forward(ctx, loss, gradients, *parameters):
        ctx.save_for_backward(*gradients)
        return loss.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        # Multiplication gives each parameter independent storage even if the
        # compiler shared outputs. It also applies Lightning's loss scaling.
        gradients = ctx.saved_tensors
        result = [None] * len(gradients)
        groups = {}
        for i, gradient in enumerate(gradients):
            if gradient is not None:
                groups.setdefault((gradient.device, gradient.dtype), []).append(i)
        for (device, dtype), indices in groups.items():
            values = torch._foreach_mul(
                [gradients[i] for i in indices], scale.to(device=device, dtype=dtype)
            )
            for i, value in zip(indices, values):
                result[i] = value
        return None, None, *result


def parameter_loss(loss, parameters, scaler=None):
    """Release the forward graph while deferring gradient accumulation to Lightning."""
    if not loss.requires_grad:
        return loss
    parameters = tuple(p for p in parameters if p.requires_grad)
    # FP16 needs scaling inside this backward, not only at the final optimizer step.
    scale = scaler.scale(loss.new_ones(())) if scaler is not None else None
    scaled = loss if scale is None else loss * scale
    grads = torch.autograd.grad(scaled, parameters, allow_unused=True)
    used = [(p, g) for p, g in zip(parameters, grads, strict=True) if g is not None]
    if not used:
        return loss.detach()
    owners, gradients = zip(*used)
    result = ParameterLoss.apply(scaled.detach(), gradients, *owners)
    return result if scale is None else result / scale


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


def hessian_errors(error, loss, delta):
    """Sum component penalties or take the Euclidean norm along the last axis."""
    if loss == "mse":
        return error.square().sum(-1)
    if loss == "mae":
        return error.abs().sum(-1)
    if loss == "l2mae":
        return torch.linalg.vector_norm(error, dim=-1)
    if loss == "huber":
        return torch.nn.functional.huber_loss(
            error, torch.zeros_like(error), reduction="none", delta=delta
        ).sum(-1)
    raise ValueError(f"Unknown Hessian loss: {loss}")


def hvp_loss(pred, label, loss, num_vectors, reduction, delta=0.01):
    """Compare Cartesian responses of shape (N, 3, K) to K random directions."""
    batch = label["batch"]
    if "hessian_nodes" in label:
        batch = batch[label["hessian_nodes"]]
    target = label["hvp"]
    prediction = pred["hvp"]
    if prediction.shape != target.shape or target.shape != (len(batch), 3, num_vectors):
        raise ValueError("Expected projected Hessians of shape (N, 3, num_vectors).")
    label = prepare_tensor_loss_counts(label, ("hessian",))
    weight = (label["entropy"] * label["hessian_weight"]).reshape(-1)
    error = torch.where(weight[batch, None, None] > 0, prediction - target, 0)
    # Each atom and direction has its own Cartesian response, even for L2MAE.
    values = hessian_errors(error.transpose(1, 2), loss, delta).sum(-1)
    sizes = num_atoms_per_graph(label)
    if loss == "mse":
        # Only the squared projection estimates the full 9 N² entry sum.
        sizes = sizes.square()
        components = 9
        count = label["_valid_hessian_pair_count"]
    else:
        components = 1 if loss == "l2mae" else 3
        # One diagonal pair per atom, already counted across all ranks.
        count = label["_valid_hessian_diagonal_pair_count"]
    if reduction == "structure":
        weight = weight / sizes.clamp_min(1)
        count = label["_valid_hessian_count"]
    elif reduction != "component":
        raise ValueError("Hessian reduction must be 'structure' or 'component'.")
    total = (values * weight[batch]).sum()
    return (
        total
        * label["_loss_world_size"]
        / (components * num_vectors * count.clamp_min(1))
    )


def hessian_loss(
    pred, label, key, loss, reduction="structure", delta=0.01, block="all"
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
    delta : float
        Huber threshold in the units of the Hessian labels.
    block : {'all', 'diagonal', 'off_diagonal'}
        Select all atom pairs, self pairs or distinct ordered pairs.
    """
    target = label[key]
    if pred[key].shape != target.shape:
        raise ValueError("Hessian predictions and labels must have the same shape.")
    sizes = num_atoms_per_graph(label)
    weight = (label["entropy"] * label[f"{key}_weight"]).reshape(-1)
    if key == "hessian" and "hessian_graphs" in label:
        graphs = label["hessian_graphs"]
        sizes, weight = sizes[graphs], weight[graphs]
    pairs = sizes.square()
    graph = torch.repeat_interleave(
        torch.arange(pairs.numel(), device=pairs.device),
        pairs,
        output_size=target.shape[0],
    )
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
    error = torch.where(selected[:, None, None], pred[key] - target, 0)
    values = hessian_errors(error.flatten(1), loss, delta)
    return reduce_hessian(
        values, label, key, loss, reduction, block, weight, pairs, graph
    )


def reduce_hessian(
    values, label, key, loss, reduction, block, weight, pairs, graph=None
):
    """Normalize per-pair penalties or their streamed sums per structure."""
    components = 1 if loss == "l2mae" else 9
    if reduction == "structure":
        weight = weight.to(torch.promote_types(values.dtype, weight.dtype))
        weight = weight / (pairs * components).clamp_min(1)
    elif reduction != "component":
        raise ValueError("reduction must be 'structure' or 'component'.")
    numerator = (values * (weight if graph is None else weight[graph])).sum()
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
        valid = (weight > 0) & (pairs > 0)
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
