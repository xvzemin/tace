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
    from tace.models.spherical.tece_oam_rra import BilinearACE, BilinearMoEACE

    config = deepcopy(config)
    while "kwargs" in config:
        config = {**config.pop("kwargs"), **config}
    if not config.get("normalizer"):
        config.pop("normalizer", None)
    for section, keys in (
        (
            "atomic_basis",
            (
                "edge_ace_hidden",
                "use_asymmetric_contraction",
                "use_so2_edge_ace",
                "use_graph_softmax",
                "so2_linear_type",
                "use_temperature",
            ),
        ),
        (
            "product_basis",
            ("num_latitude", "num_longitude", "truncation", "trainable_scale"),
        ),
        ("special", ("hessians",)),
    ):
        options = config.get(section, {})
        for key in keys:
            options.pop(key, None)
    for section in ("atomic_basis", "product_basis"):
        options = config.get(section, {})
        options.pop("ictp_ictc_like", None)
        for key in ("num_experts", "top_k", "num_shared_experts"):
            if options.get(key) is None:
                options.pop(key, None)

    radial = config.get("radial_basis", {})
    if radial.get("order") == 0:
        del radial["order"]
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
    embedding = config.get("universal_embedding", {})
    for key in (
        "charges",
        "total_charge",
        "spin_multiplicity",
        "initial_noncollinear_magmoms",
    ):
        if key in embedding and not embedding[key]["enable"]:
            del embedding[key]
    for key in ("electric_field", "magnetic_field"):
        field = embedding.get(key, {})
        for legacy in ("linear", "nonlinear"):
            if not field.get(legacy):
                field.pop(legacy, None)

    product = config.get("product_basis", {})
    if product.get("num_channel") in (None, config.get("num_channel")):
        product.pop("num_channel", None)
    if product.get("nonlinear") == "silu_bilineargate":
        product["nonlinear"] = "bilinear_gate"
    shared = any(
        key.startswith("readout_fn.representation.products.")
        and ".shared_coefs." in key
        for key in state_dict
    )
    cls = BilinearMoEACE if shared else BilinearACE
    for key in ("num_expert", "num_channel_per_expert", "use_shared_expert"):
        value = product.pop(key, None)
        if value is not None and value != getattr(cls, key, None):
            raise ValueError(
                f"product_basis.{key} conflicts with the saved product weights."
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
    embedding_property: List[str],
    state_dict: Mapping | None = None,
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

    if (
        acceleration_enabled("compile")
        and is_tace_model
        and wrapper_path == "tace.models.TensorModel"
    ):
        from tace.models.compile.wrapper import loading_frozen_graph

        # Only a frozen graph exporter can load a native LES host here.
        # Its readout is validated by export_aotinductor, not enabled for fit.
        if not (
            loading_frozen_graph.get()
            and model_config.get("long_range", {}).get("les", {}).get("enable", False)
        ):
            wrapper_path = "tace.models.CompileTensorModel"

    # === wrapper cls ===
    WRAPPER_CLS = select_wrapper(wrapper_path)

    if "statistics" not in model_config:
        model_config["statistics"] = statistics
    if "target_property" not in model_config:
        model_config["target_property"] = target_property
    if "embedding_property" not in model_config:
        model_config["embedding_property"] = embedding_property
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
