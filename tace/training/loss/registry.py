################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import inspect
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from functools import wraps
from typing import Any, Callable, Iterable, Union

import torch
from omegaconf import ListConfig

from tace.dataset.quantity import PROPERTIES

from .common import free_force_mask, loss_inputs, prepare_tensor_loss_counts

LOSS_FN: dict[str, Callable] = {}


def register_loss(func: Callable = None, *, key: str = None):
    """Register a loss evaluated in FP64, independently of network precision."""

    def decorator(f: Callable):
        loss_name = key or f.__name__
        name = loss_property_name(loss_name)
        scope = PROPERTIES.get(name, {}).get("scope")
        per_atom = scope == "per-atom"
        local_mean = (
            not loss_name.endswith(("_free_forces", "_curl_direct_forces"))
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


def is_special_loss(loss_fn) -> bool:
    return loss_fn.__module__.endswith(".special_fn")


def available_losses_by_property(
    *,
    include_special: bool = False,
) -> dict[str, list[str]]:
    losses_by_property: dict[str, list[str]] = defaultdict(list)
    for loss_name, loss_fn in LOSS_FN.items():
        if not include_special and is_special_loss(loss_fn):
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


def validate_loss_function_names(loss_function_names: Iterable[str]) -> None:
    unknown = [
        loss_name for loss_name in loss_function_names if loss_name not in LOSS_FN
    ]
    if unknown:
        raise ValueError(format_unknown_loss_error(unknown))


def hvp_options(names, options):
    """Resolve the shared directions and displacement for one model evaluation."""
    projection = None
    for i, name in enumerate(names):
        if not name.endswith("_hvp_hessian"):
            continue
        kwargs = (options[i] if options else None) or {}
        k = kwargs.get("k", 1)
        delta = kwargs.get("delta")
        if type(k) is not int or k < 1:
            raise ValueError(f"{name} requires a positive integer k.")
        if delta is not None and (
            type(delta) not in (float, int) or not math.isfinite(delta) or delta <= 0
        ):
            raise ValueError(
                "delta must be a finite positive displacement in angstrom."
            )
        if projection is not None and projection != (k, delta):
            raise ValueError("HVP losses must share k and delta.")
        projection = (k, delta)
    return projection or (0, None)


def prepare_loss_function_kwargs(
    loss_function_names: Iterable[str],
    loss_function_kwargs: Union[list[dict[str, Any]], ListConfig, None],
) -> list[dict[str, Any]]:
    loss_function_names = list(loss_function_names)
    validate_loss_function_names(loss_function_names)

    if loss_function_kwargs is None:
        loss_function_kwargs = [{} for _ in loss_function_names]
    if not isinstance(loss_function_kwargs, (list, ListConfig)):
        raise TypeError("loss_function_kwargs must be a list of mappings.")
    if len(loss_function_kwargs) != len(loss_function_names):
        raise ValueError(
            "loss_function_kwargs and loss_function_name must have the same length."
        )

    prepared = []
    for loss_name, kwargs in zip(loss_function_names, loss_function_kwargs):
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, Mapping):
            raise TypeError(f"Parameters for {loss_name!r} must be a mapping.")
        kwargs = dict(kwargs)
        if loss_property_name(loss_name) in ("hessian", "direct_hessian"):
            if kwargs.get("reduction", "structure") not in ("structure", "component"):
                raise ValueError(
                    "Hessian reduction must be 'structure' or 'component'."
                )
        try:
            inspect.signature(LOSS_FN[loss_name]).bind(None, None, **kwargs)
        except TypeError as error:
            raise ValueError(
                f"Invalid parameters for loss function {loss_name!r}: {error}"
            ) from error
        prepared.append(kwargs)
    return prepared
