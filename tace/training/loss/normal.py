################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Any

import torch
from omegaconf import ListConfig

from .common import prepare_source_labels
from .registry import LOSS_FN, prepare_loss_function_kwargs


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
        self.loss_function_kwargs = prepare_loss_function_kwargs(
            loss_function_name, loss_function_kwargs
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
        label = prepare_source_labels(label, self.loss_property)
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
