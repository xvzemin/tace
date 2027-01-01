################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math

import torch
from torch import nn

from tace.utils.precision import DATA_DTYPE

from .labels import has_valid_labels, prepare_source_labels
from .registry import LOSS_FN, hvp_options, parse_terms


class WeightedSumLoss(torch.nn.Module):
    """Sum independently weighted loss terms, including repeated properties."""

    def __init__(self, terms, *, atomic_numbers=None):
        super().__init__()
        self.terms = parse_terms(terms, atomic_numbers=atomic_numbers)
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


class UncertaintyLoss(WeightedSumLoss):
    """
    Multi-task uncertainty weighted loss.
    Based on: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"
    (https://arxiv.org/abs/1705.07115)
    """

    def __init__(self, terms, *, atomic_numbers=None):
        super().__init__(terms, atomic_numbers=atomic_numbers)
        self.log_sigmas = nn.ParameterDict()
        self.term_keys = []
        for i, term in enumerate(self.terms):
            prop, weight = term.target, term.weight
            if weight <= 0:
                raise ValueError("Uncertainty loss weights must be positive.")
            key = (
                prop
                if sum(t.target == prop for t in self.terms) == 1
                else f"{prop}_{i}"
            )
            self.term_keys.append(key)
            self.log_sigmas[key] = nn.Parameter(
                torch.tensor(-math.log(2.0 * weight), dtype=DATA_DTYPE)
            )

    def weighted_term(self, i, loss, label):
        log_sigma = self.log_sigmas[self.term_keys[i]].to(DATA_DTYPE)
        weighted = 0.5 * torch.exp(-log_sigma) * loss
        off_diagonal = "_off_diagonal_" in self.terms[i].type
        key = (
            "free_forces"
            if self.terms[i].type.endswith("_free_forces")
            else self.terms[i].target
        )
        valid = has_valid_labels(label, key, off_diagonal)
        if "_loss_regularizer" in label:
            valid = valid * label["_loss_regularizer"]
        return weighted + log_sigma * valid

    def term_weight(self, i):
        return 0.5 * (-self.log_sigmas[self.term_keys[i]].detach()).exp().item()
