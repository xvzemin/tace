################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import importlib
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Dict, List

import torch

from tace.utils.cfg import deep_convert
from tace.utils.env import acceleration_enabled


def _restore_model_config(config: dict, state_dict: Mapping) -> tuple[dict, bool]:
    """Restore the architecture of a saved TACE state dictionary."""
    from tace.models.short_range import ZBL_SCREENING
    from tace.models.spherical.default import check_model_options

    config = deepcopy(config)
    while isinstance(config.get("kwargs"), Mapping):
        config = {**config.pop("kwargs"), **config}
    # Older checkpoints stored the non-persistent decay rates in the configuration.
    zbl = config.get("short_range", {}).get("zbl", {})
    screening = zbl.pop("screening", None)
    if screening is not None and zbl.get("enable") and "type" not in zbl:
        for preset, values in ZBL_SCREENING.items():
            if tuple(screening) == values:
                zbl["type"] = preset
                break
        else:
            raise ValueError(
                "The saved ZBL coefficients do not match a supported type."
            )
    check_model_options(config, drop_unknown=True)
    atomic = config.get("atomic_basis", {})
    for key, legacy in (
        ("nonlinear", "sigmoid_gate"),
        ("edge_nonlinear", "so2_silu_gate"),
    ):
        value = atomic.get(key)
        if isinstance(value, list):
            atomic[key] = ["gate" if entry == legacy else entry for entry in value]
        elif value == legacy:
            atomic[key] = "gate"
    product = config.get("product_basis", {})
    if product.get("nonlinear") == "silu_bilineargate":
        product["nonlinear"] = "bilinear_gate"
    shared = any(
        key.startswith("readout_fn.representation.products.")
        and ".shared_coefs." in key
        for key in state_dict
    )
    return config, shared


def select_wrapper(wrapper_path: str) -> Any:
    """Import a model wrapper from its fully qualified class path."""
    module_name, class_name = wrapper_path.rsplit(".", 1)
    if module_name == "tace.models" or module_name.startswith("tace.models."):
        for old, new in (("_e3nn", "spherical"), ("_cart", "cartesian")):
            prefix = f"tace.models.{old}"
            if module_name == prefix or module_name.startswith(prefix + "."):
                module_name = f"tace.models.{new}" + module_name[len(prefix) :]
                break
        class_name = {"e3nnTACE": "SphericalTACE", "cartTACE": "CartesianTACE"}.get(
            class_name, class_name
        )
    return getattr(importlib.import_module(module_name), class_name)


def create_model(
    model_config: Dict,
    statistics: Dict,
    target_property: List[str],
    embedding_property: List[str] | None,
    state_dict: Mapping | None = None,
    enable_compile: bool | None = None,
) -> torch.nn.Module:
    from tace.models import SphericalTACE

    model_config = dict(deep_convert(model_config))
    model_path = model_config.get("_target_", "tace.models.SphericalTACE")
    MODEL_CLS = select_wrapper(model_path)
    is_tace_model = isinstance(MODEL_CLS, type) and issubclass(MODEL_CLS, SphericalTACE)
    if is_tace_model:
        shared = False
        if state_dict is not None:
            model_config, shared = _restore_model_config(model_config, state_dict)
        if "_tece_oam_rra" in model_config:
            raise ValueError("model.config._tece_oam_rra is not configurable.")
        if shared:
            model_config["_tece_oam_rra"] = True
    wrapper_config = model_config.get("wrapper") or {}
    wrapper_path = wrapper_config.get("_target_", "tace.models.TensorModel")

    if enable_compile is None:
        enable_compile = acceleration_enabled("compile")
    if enable_compile and is_tace_model and wrapper_path == "tace.models.TensorModel":
        wrapper_path = "tace.models.CompileTensorModel"

    # === wrapper cls ===
    WRAPPER_CLS = select_wrapper(wrapper_path)

    model_config.setdefault("statistics", statistics)
    model_config.setdefault("target_property", target_property)
    model_config.setdefault("embedding_property", embedding_property)
    if is_tace_model and state_dict is not None:
        from tace.models.spherical.default import recursive_update

        model_config = recursive_update(model_config)
    if model_config["embedding_property"] is None:
        from tace.dataset.quantity import get_embedding_property

        model_config["embedding_property"] = get_embedding_property(
            {
                "model": {"config": model_config},
                "loss": {"loss_property": target_property},
            }
        )
    # === instantiate ===
    try:
        MODEL = WRAPPER_CLS(
            MODEL_CLS(
                **model_config,
            )
        )
    except ModuleNotFoundError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"Failed to instantiate the model using the provided configuration: {e}"
        ) from e

    return MODEL
