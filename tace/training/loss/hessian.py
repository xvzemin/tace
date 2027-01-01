################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch
import torch.distributed as dist

from .labels import num_atoms_per_graph, prepare_tensor_loss_counts, shared_loss_counts
from .registry import LOSS_FN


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


class HessianReduction:
    """Consume complete atom rows once for all Hessian losses and metrics."""

    def __init__(self, label, objective, replay):
        self.target = label["hessian"]
        self.replay = replay
        size = len(label["ptr"]) - 1
        self.moments = self.target.new_zeros((3, size, 3), dtype=torch.float64)
        self.terms = {}
        for i, term in enumerate(objective.terms):
            if term.target != "hessian":
                continue
            kind, _, suffix = term.type.partition("_")
            options = term.options
            block = (
                suffix.removesuffix("_hessian")
                if suffix.endswith("diagonal_hessian")
                else "all"
            )
            index = ("all", "diagonal", "off_diagonal").index(block)
            if kind in ("mae", "mse"):
                sums = self.moments[index, :, int(kind == "mse")]
            else:
                sums = self.moments.new_zeros(size)
            self.terms[i] = (kind, block, options, sums)

    @torch.no_grad()
    def __call__(self, graph, offset, start, rows):
        n = rows.size(1)
        first = offset + start * n
        target = self.target.narrow(0, first, len(rows) * n).view_as(rows)
        error = (rows.double() - target.double()).flatten(2)
        indices = torch.arange(n, device=error.device)
        diagonal = indices[start : start + len(rows), None] == indices
        entries = torch.stack(
            (
                error.abs().sum(-1),
                error.square().sum(-1),
                torch.full_like(error[..., 0], 9),
            ),
            -1,
        )
        # Accumulate both parts independently to retain small off-diagonal errors.
        same = entries.masked_fill(~diagonal[..., None], 0).sum((0, 1))
        other = entries.masked_fill(diagonal[..., None], 0).sum((0, 1))
        self.moments[:, graph].add_(torch.stack((same + other, same, other)))
        for kind, block, options, sums in self.terms.values():
            if kind in ("mae", "mse"):
                continue
            penalty = hessian_errors(error, kind, options.get("delta", 0.01))
            if block != "all":
                penalty = penalty.masked_fill(
                    ~diagonal if block == "diagonal" else diagonal, 0
                )
            sums[graph].add_(penalty.sum())

    def loss(self, i, label):
        kind, block, options, sums = self.terms[i]
        sizes = label["ptr"].diff()
        pairs = sizes.square()
        if block != "all":
            pairs = sizes if block == "diagonal" else pairs - sizes
        weight = (
            label["entropy"].double() * label["hessian_weight"].double()
        ).flatten()
        return reduce_hessian(
            sums,
            label,
            "hessian",
            kind,
            options.get("reduction", "structure"),
            block,
            weight,
            pairs,
        )


@torch.no_grad()
def evaluate_hessian(model, batches, objective, meter):
    """Score homogeneous batches with the original global loss denominators."""
    from tace.execution.replay import hessian_evaluation

    device = meter.moments.device
    counts = shared_loss_counts(batches, objective.count_properties, device)
    losses = meter.moments.new_zeros(len(objective.terms))

    def score(batch):
        label = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        label.update(counts)
        label = model.prepare_property_data(label)
        reducer = HessianReduction(
            label, objective, replay and len(label["positions"]) >= 8
        )
        with torch.enable_grad():
            output = model(dict(label, _hessian_consumer=reducer))
        meter.update(output, label, hessian_moments=reducer.moments)
        for i, term in enumerate(objective.terms):
            if i in reducer.terms:
                losses[i] += reducer.loss(i, label)
            else:
                losses[i] += LOSS_FN[term.type](output, label, **term.options)

    with hessian_evaluation(model, device) as replay:
        for batch in batches:
            score(batch)
    # Uncertainty regularizers apply once, even when ranks split differently.
    loss = sum(
        objective.weighted_term(i, value, counts) for i, value in enumerate(losses)
    )
    return loss, int(counts["_loss_batch_size"])
