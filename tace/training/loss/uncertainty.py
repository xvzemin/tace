################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from typing import Any, Optional

import torch
from torch import nn

from tace.utils.precision import DATA_DTYPE

from .common import has_valid_labels
from .normal import NormalLoss


class UncertaintyLoss(NormalLoss):
    """
    Multi-task uncertainty weighted loss.
    Based on: "Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics"
    (https://arxiv.org/abs/1705.07115)
    """

    def __init__(
        self,
        loss_property: list[str],
        loss_function_name: list[str],
        loss_property_weights: list[float],
        loss_function_kwargs: Optional[list[dict[str, Any]]] = None,
    ):
        super().__init__(
            loss_property,
            loss_function_name,
            loss_property_weights,
            loss_function_kwargs,
        )
        self.log_sigmas = nn.ParameterDict()
        self.term_keys = []
        for i, (prop, weight) in enumerate(
            zip(self.loss_property, self.loss_property_weights)
        ):
            if weight <= 0:
                raise ValueError("Uncertainty loss weights must be positive.")
            key = prop if self.loss_property.count(prop) == 1 else f"{prop}_{i}"
            self.term_keys.append(key)
            self.log_sigmas[key] = nn.Parameter(
                torch.tensor(-math.log(2.0 * weight), dtype=DATA_DTYPE)
            )

    def weighted_term(self, i, loss, label):
        log_sigma = self.log_sigmas[self.term_keys[i]].to(DATA_DTYPE)
        weighted = 0.5 * torch.exp(-log_sigma) * loss
        off_diagonal = "_off_diagonal_" in self.loss_function_name[i]
        key = (
            "free_forces"
            if self.loss_function_name[i].endswith("_free_forces")
            else self.loss_property[i]
        )
        valid = has_valid_labels(label, key, off_diagonal)
        if "_loss_regularizer" in label:
            valid = valid * label["_loss_regularizer"]
        return weighted + log_sigma * valid

    def __repr__(self):
        task_strs = [
            f"  - {p:<10} | weight={0.5 * (-v.detach()).exp().item():>7.3f} | fn={fn} | kwargs={kwargs}"
            for p, fn, v, kwargs in zip(
                self.term_keys,
                self.loss_function_name,
                self.log_sigmas.values(),
                self.loss_function_kwargs,
            )
        ]
        tasks_info = "\n".join(task_strs)
        return f"{self.__class__.__name__}(\n{tasks_info}\n)"
