################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import importlib
from collections.abc import Mapping
from typing import Any, Dict, List

import torch

from tace.utils.cfg import deep_convert
from tace.utils.env import acceleration_enabled


def _restore_model_config(config: dict, state_dict: Mapping) -> None:
    """Restore gate types and the TECE expert layout from released weights."""
    atomic = config["atomic_basis"]
    for key, legacy in (
        ("nonlinear", "sigmoid_gate"),
        ("edge_nonlinear", "so2_silu_gate"),
    ):
        value = atomic[key]
        if isinstance(value, list):
            atomic[key] = ["gate" if entry == legacy else entry for entry in value]
        elif value == legacy:
            atomic[key] = "gate"
    product = config["product_basis"]
    if product["nonlinear"] == "silu_bilineargate":
        product["nonlinear"] = "bilinear_gate"
    if any(
        key.startswith("readout_fn.representation.products.")
        and ".shared_coefs." in key
        for key in state_dict
    ):
        config["_tece_oam_rra"] = True


def select_wrapper(wrapper_path: str) -> Any:
    """Import a model wrapper from its fully qualified class path."""
    module_name, class_name = wrapper_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


def resolve_model_class(config: Mapping) -> tuple[Any, bool]:
    """Return the model class and whether it uses the TACE configuration."""
    from tace.models import SphericalTACE

    cls = select_wrapper(config.get("_target_", "tace.models.SphericalTACE"))
    return cls, isinstance(cls, type) and issubclass(cls, SphericalTACE)


def create_model(
    model_config: Dict,
    statistics: Dict,
    target_property: List[str],
    embedding_property: List[str] | None,
    state_dict: Mapping | None = None,
    enable_compile: bool | None = None,
) -> torch.nn.Module:
    model_config = dict(deep_convert(model_config))
    model_cls, is_tace_model = resolve_model_class(model_config)
    model_config.setdefault("statistics", statistics)
    model_config.setdefault("target_property", target_property)
    model_config.setdefault("embedding_property", embedding_property)
    if is_tace_model:
        from tace.models.spherical.default import recursive_update

        model_config = recursive_update(model_config)
        if state_dict is not None:
            _restore_model_config(model_config, state_dict)
    wrapper_config = model_config.get("wrapper") or {}
    wrapper_path = wrapper_config.get("_target_", "tace.models.TensorModel")

    if enable_compile is None:
        enable_compile = acceleration_enabled("compile")
    if enable_compile and is_tace_model and wrapper_path == "tace.models.TensorModel":
        wrapper_path = "tace.models.CompileTensorModel"

    wrapper_cls = select_wrapper(wrapper_path)

    if model_config["embedding_property"] is None:
        from tace.dataset.quantity import get_embedding_property

        model_config["embedding_property"] = get_embedding_property(
            {
                "model": {"config": model_config},
                "loss": {"loss_property": target_property},
            }
        )
    try:
        return wrapper_cls(model_cls(**model_config))
    except ModuleNotFoundError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"Failed to instantiate the model using the provided configuration: {e}"
        ) from e
