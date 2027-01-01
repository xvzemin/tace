################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Any

import torch
from omegaconf import ListConfig

from .common import (
    hessian_errors,
    prepare_source_labels,
    reduce_hessian,
    shared_loss_counts,
)
from .registry import LOSS_FN, hvp_options, prepare_loss_function_kwargs


class NormalLoss(torch.nn.Module):
    """Sum independently weighted loss terms, including repeated properties."""

    def __init__(
        self,
        loss_property: list[str],
        loss_function_name: list[str],
        loss_property_weights: list[float],
        loss_function_kwargs: list[dict[str, Any]] | None = None,
        normalize: bool = False,
    ):
        super().__init__()
        terms = (loss_property, loss_function_name, loss_property_weights)
        if not all(isinstance(values, (list, ListConfig)) for values in terms):
            raise TypeError("Loss properties, functions and weights must be lists.")
        if not loss_property or any(
            len(values) != len(loss_property) for values in terms
        ):
            raise ValueError(
                "Provide one loss_property, loss_function_name and loss_property_weights "
                "entry per term. Repeat the property for multiple losses."
            )
        self.loss_property = list(loss_property)
        self.loss_function_name = list(loss_function_name)
        self.count_properties = list(dict.fromkeys(self.loss_property))
        if any(name.endswith("_free_forces") for name in self.loss_function_name):
            self.count_properties.append("free_forces")
        self.loss_function_kwargs = prepare_loss_function_kwargs(
            loss_function_name, loss_function_kwargs
        )
        self.hvp_k, self.hvp_delta = hvp_options(
            self.loss_function_name, self.loss_function_kwargs
        )
        if self.hvp_k and any(
            (prop == "hessian") != name.endswith("_hvp_hessian")
            for prop, name in zip(self.loss_property, self.loss_function_name)
        ):
            raise ValueError(
                "Use projected losses only for hessian and do not mix them with "
                "full Hessian losses."
            )
        self.loss_property_weights = list(loss_property_weights)
        if normalize:
            normalizer = sum(loss_property_weights)
            if normalizer <= 0:
                raise ValueError("Normalized loss weights must have a positive sum.")
            self.loss_property_weights = [w / normalizer for w in loss_property_weights]

    def weighted_term(self, i, loss, label):
        return loss * self.loss_property_weights[i]

    def forward(self, pred, label):
        label = prepare_source_labels(label, self.count_properties)
        total_loss = 0.0
        for i, func_name in enumerate(self.loss_function_name):
            kwargs = self.loss_function_kwargs[i]
            loss = LOSS_FN[func_name](pred, label, **kwargs)
            total_loss += self.weighted_term(i, loss, label)
        return total_loss

    def __repr__(self):
        task_strs = [
            f"  - {p:<12} | weight={w:>7.3f} | fn={fn} | kwargs={kwargs}"
            for p, fn, w, kwargs in zip(
                self.loss_property,
                self.loss_function_name,
                self.loss_property_weights,
                self.loss_function_kwargs,
            )
        ]
        tasks_info = "\n".join(task_strs)
        return f"{self.__class__.__name__}(\n{tasks_info}\n)"


class HessianReduction:
    """Consume complete atom rows once for all Hessian losses and metrics."""

    def __init__(self, label, objective, replay):
        self.target = label["hessian"]
        self.replay = replay
        size = len(label["ptr"]) - 1
        self.moments = self.target.new_zeros((3, size, 3), dtype=torch.float64)
        self.terms = {}
        for i, name in enumerate(objective.loss_function_name):
            if objective.loss_property[i] != "hessian":
                continue
            kind, _, suffix = name.partition("_")
            options = objective.loss_function_kwargs[i]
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
            penalty = hessian_errors(error, kind, options.get("huber_delta", 0.01))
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
    losses = meter.moments.new_zeros(len(objective.loss_property))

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
        for i, name in enumerate(objective.loss_function_name):
            if i in reducer.terms:
                losses[i] += reducer.loss(i, label)
            else:
                losses[i] += LOSS_FN[name](
                    output, label, **objective.loss_function_kwargs[i]
                )

    with hessian_evaluation(model, device) as replay:
        for batch in batches:
            score(batch)
    # Uncertainty regularizers apply once, even when ranks split differently.
    loss = sum(
        objective.weighted_term(i, value, counts) for i, value in enumerate(losses)
    )
    return loss, int(counts["_loss_batch_size"])
