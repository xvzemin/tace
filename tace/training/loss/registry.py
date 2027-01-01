################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import inspect
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Iterable

import torch
from omegaconf import ListConfig

from tace.dataset.element import element_numbers
from tace.dataset.quantity import PROPERTIES

from .labels import (
    free_force_mask,
    loss_inputs,
    prepare_tensor_loss_counts,
    resolve_element_weights,
)

LOSS_FN: dict[str, Callable] = {}


def register_loss(func: Callable = None, *, key: str = None):
    """Register a loss evaluated in FP64, independently of network precision."""

    def decorator(f: Callable):
        loss_name = key or f.__name__
        name = loss_property_name(loss_name)
        scope = PROPERTIES.get(name, {}).get("scope")
        per_atom = scope == "per-atom"
        local_mean = (
            not loss_name.endswith("_free_forces")
            and not is_regularizer(loss_name)
            and scope in {"per-system", "per-atom"}
            and name
            not in {
                "stress",
                "virials",
                "direct_stress",
                "direct_virials",
                "hessian",
                "direct_hessian",
            }
        )

        @wraps(f)
        def loss(pred, label, *args, **kwargs):
            pred, label = loss_inputs(pred, label)
            device = next(
                value.device
                for value in pred.values()
                if isinstance(value, torch.Tensor)
            )
            with torch.autocast(device_type=device.type, enabled=False):
                value = f(pred, label, *args, **kwargs)
                if not local_mean or "source_idx" not in label:
                    return value
                # Undo the local mean, then normalize over labeled rows on all ranks.
                suffix = "atom_count" if per_atom else "count"
                count = label.get(f"_valid_{name}_{suffix}")
                if count is None:
                    valid = (label["entropy"] * label[f"{name}_weight"]) > 0
                    count = valid[label["batch"]].sum() if per_atom else valid.sum()
                rows = (
                    label["ptr"][-1] if kwargs.get("padded") else label[name].shape[0]
                )
                return (
                    value * rows * label.get("_loss_world_size", 1) / count.clamp_min(1)
                )

        LOSS_FN[loss_name] = loss
        return loss

    return decorator if func is None else decorator(func)


def register_free_forces(base):
    """Reuse a force loss with only labeled free atoms in its mean."""
    name = base.__name__.removesuffix("_forces") + "_free_forces"
    # Reuse the formula, not the all-atom reduction wrapper.
    kernel = base.__wrapped__

    @wraps(base)
    def free(pred, label, *args, **kwargs):
        if "_valid_free_forces_count" not in label:
            label = prepare_tensor_loss_counts(label, ("free_forces",))
        mask = free_force_mask(label)[:, None]
        forces = torch.where(mask, pred["forces"], 0)
        targets = torch.where(mask, label["forces"], 0)
        value = kernel({"forces": forces}, dict(label, forces=targets), *args, **kwargs)
        rows = label["ptr"][-1] if kwargs.get("padded") else forces.shape[0]
        count = label["_valid_free_forces_count"]
        return value * rows * label["_loss_world_size"] / count.clamp_min(1)

    free.__name__ = free.__qualname__ = name
    return register_loss(free)


LOSS_PROPERTIES = sorted(PROPERTIES, key=len, reverse=True)


def natural_sort_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def loss_property_name(loss_name: str) -> str:
    """Match the longest property suffix, e.g. direct_hessian before hessian."""
    for name in LOSS_PROPERTIES:
        if loss_name.endswith("_" + name):
            return name
    return loss_name


def is_regularizer(name: str) -> bool:
    return name.endswith("_curl_direct_forces")


def available_losses_by_property(
    *,
    include_special: bool = False,
) -> dict[str, list[str]]:
    losses_by_property: dict[str, list[str]] = defaultdict(list)
    for loss_name in LOSS_FN:
        if not include_special and is_regularizer(loss_name):
            continue
        losses_by_property[loss_property_name(loss_name)].append(loss_name)

    return {
        property_name: sorted(loss_names, key=natural_sort_key)
        for property_name, loss_names in sorted(
            losses_by_property.items(),
            key=lambda item: natural_sort_key(item[0]),
        )
    }


def format_available_losses_by_property() -> str:
    lines = ["Available loss functions by property:"]
    for property_name, loss_names in available_losses_by_property().items():
        lines.append(f"{property_name}:")
        lines.extend(f"  - {loss_name}" for loss_name in loss_names)
    return "\n".join(lines)


def format_unknown_loss_error(unknown_loss_names: Iterable[str]) -> str:
    unknown = sorted(set(unknown_loss_names), key=natural_sort_key)
    unknown_lines = "\n".join(f"  - {loss_name}" for loss_name in unknown)
    return (
        "Unknown loss function(s):\n"
        f"{unknown_lines}\n\n"
        f"{format_available_losses_by_property()}"
    )


@dataclass
class LossTerm:
    """A registered penalty, its prediction target and its fixed settings."""

    type: str
    target: str
    weight: float
    options: dict[str, Any]


def parse_terms(terms, *, atomic_numbers=None) -> list[LossTerm]:
    """Resolve flat loss entries without modifying the configuration."""
    if not isinstance(terms, (list, ListConfig)) or not terms:
        raise ValueError("loss.terms must be a nonempty list of mappings.")
    if atomic_numbers is not None:
        atomic_numbers = element_numbers(atomic_numbers)
    parsed = []
    for i, term in enumerate(terms):
        if not isinstance(term, Mapping) or not isinstance(term.get("type"), str):
            raise ValueError(f"loss.terms[{i}] requires a loss type.")
        options = dict(term)
        name = options.pop("type")
        if name not in LOSS_FN:
            raise ValueError(format_unknown_loss_error([name]))
        target = loss_property_name(name)
        if target not in PROPERTIES:
            raise ValueError(f"Cannot infer a registered property from loss {name!r}.")
        weight = options.pop("weight", 1.0)
        if type(weight) not in (int, float) or not math.isfinite(weight):
            raise ValueError(f"{name} requires a finite numeric weight.")
        if target in ("hessian", "direct_hessian") and options.get(
            "reduction", "structure"
        ) not in ("structure", "component"):
            raise ValueError("Hessian reduction must be 'structure' or 'component'.")
        try:
            inspect.signature(LOSS_FN[name]).bind(None, None, **options)
        except TypeError as error:
            raise ValueError(
                f"Invalid parameters for loss function {name!r}: {error}"
            ) from error
        if name.startswith("huber_"):
            delta = options.get("delta", 0.01)
            if (
                type(delta) not in (float, int)
                or not math.isfinite(delta)
                or delta <= 0
            ):
                raise ValueError(f"{name} requires a finite positive delta.")
        weights = options.get("element_weights")
        if isinstance(weights, Mapping):
            options["element_weights"] = resolve_element_weights(
                weights, atomic_numbers
            )
        parsed.append(LossTerm(name, target, weight, options))
    return parsed


def hvp_options(terms):
    """Resolve the shared vectors and displacement for one model evaluation."""
    projection = None
    for term in terms:
        name = term["type"]
        if not name.endswith("_hvp_hessian"):
            continue
        num_vectors = term.get("num_vectors", 1)
        displacement = term.get("displacement")
        if type(num_vectors) is not int or num_vectors < 1:
            raise ValueError(f"{name} requires a positive integer num_vectors.")
        if displacement is not None and (
            type(displacement) not in (float, int)
            or not math.isfinite(displacement)
            or displacement <= 0
        ):
            raise ValueError("displacement must be finite and positive in angstrom.")
        if projection is not None and projection != (num_vectors, displacement):
            raise ValueError("HVP losses must share num_vectors and displacement.")
        projection = (num_vectors, displacement)
    if projection and any(
        loss_property_name(term["type"]) == "hessian"
        and not term["type"].endswith("_hvp_hessian")
        for term in terms
    ):
        raise ValueError("Do not mix projected and full Hessian losses.")
    return projection or (0, None)
