################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch

from .common import (
    hessian_errors,
    prepare_source_labels,
    reduce_hessian,
    shared_loss_counts,
)
from .registry import LOSS_FN, hvp_options, parse_terms


class WeightedSumLoss(torch.nn.Module):
    """Sum independently weighted loss terms, including repeated properties."""

    def __init__(self, terms):
        super().__init__()
        self.terms = parse_terms(terms)
        self.properties = list(dict.fromkeys(term.target for term in self.terms))
        self.count_properties = self.properties.copy()
        if any(term.type.endswith("_free_forces") for term in self.terms):
            self.count_properties.append("free_forces")
        self.hvp_num_vectors, self.hvp_displacement = hvp_options(terms)

    def weighted_term(self, i, loss, label):
        return loss * self.terms[i].weight

    def forward(self, pred, label):
        label = prepare_source_labels(label, self.count_properties)
        total_loss = 0.0
        for i, term in enumerate(self.terms):
            loss = LOSS_FN[term.type](pred, label, **term.options)
            total_loss += self.weighted_term(i, loss, label)
        return total_loss

    def term_weight(self, i):
        return self.terms[i].weight

    def __repr__(self):
        lines = []
        for i, term in enumerate(self.terms):
            options = "".join(f", {k}={v}" for k, v in term.options.items())
            lines.append(f"  {term.type}(weight={self.term_weight(i):.5g}{options})")
        return f"{self.__class__.__name__}(\n" + "\n".join(lines) + "\n)"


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
