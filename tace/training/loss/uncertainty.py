################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math

import torch
from torch import nn

from tace.utils.precision import DATA_DTYPE

from .common import has_valid_labels
from .weighted_sum import WeightedSumLoss


class UncertaintyLoss(WeightedSumLoss):
    """
    Multi-task uncertainty weighted loss.
    Based on: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"
    (https://arxiv.org/abs/1705.07115)
    """

    def __init__(self, terms):
        super().__init__(terms)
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
