################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy
import importlib
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

from tace.dataset.quantity import get_target_property
from tace.models.adapter import TensorModel
from tace.training.finetune import apply_finetune
from tace.utils.cfg import deep_convert
from tace.utils.env import DTYPE, execution_mode, resolve_device, set_tf32
from tace.utils.precision import configure_model_precision, torch_default_dtype

from .foundations import resolve_model_path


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
        config["_tece_rra"] = True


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
    execution: str | None = None,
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

    if (
        execution_mode(execution) == "compile"
        and is_tace_model
        and wrapper_path == "tace.models.TensorModel"
    ):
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


def load_checkpoint(
    ckpt_path: str,
    map_location: str = "cpu",
    strict: Optional[bool] = True,
    use_ema: Union[int, bool] = 1,
    dtype: Optional[torch.dtype] = None,
    execution: str | None = None,
) -> Any:
    """Restore model parameters and optional EMA weights from a training checkpoint."""
    checkpoint = torch.load(
        ckpt_path,
        map_location=map_location,
        weights_only=False,
    )
    cfg = checkpoint["hyper_parameters"]["cfg"]
    checkpoint_dtype = getattr(torch, cfg["dtype"]["model"])
    model_dtype = dtype or checkpoint_dtype
    target_property = get_target_property(cfg)
    statistics = checkpoint["hyper_parameters"]["statistics"]
    state_dict = {
        k[len("model.") :]: v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith("model.")
    }
    with torch_default_dtype(model_dtype):
        model = create_model(
            cfg["model"]["config"],
            statistics,
            target_property,
            embedding_property=None,
            state_dict=state_dict,
            execution=execution,
        )
        if cfg.get("finetune"):
            apply_finetune(model, cfg["finetune"])
    _load_model_state_dict(
        model,
        state_dict,
        strict=strict,
        rebuild_constants=model_dtype != checkpoint_dtype,
    )
    if bool(use_ema) and "ema_state_dict" in checkpoint:
        ema_params = checkpoint["ema_state_dict"]["shadow_params"]
        with torch.no_grad():
            for (name, param), value in zip(
                model.named_parameters(), ema_params, strict=True
            ):
                if param.shape != value.shape:
                    raise ValueError(f"EMA parameter shape mismatch for {name}")
                param.copy_(value)

        from tace.models.sigma_reparam import SigmaReparam, update_sigma_reparam

        update_sigma_reparam(model, SigmaReparam.initial_iterations)

    return configure_model_precision(model, model_dtype, device=map_location)


def _dominant_floating_dtype(values) -> torch.dtype:
    dtypes = [
        value.dtype
        for value in values
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value)
    ]
    if not dtypes:
        raise ValueError("Cannot infer model dtype: no floating-point tensors found.")
    return Counter(dtypes).most_common(1)[0][0]


def _load_model_state_dict(
    model: torch.nn.Module,
    state_dict: Dict[str, torch.Tensor],
    strict: bool,
    rebuild_constants: bool,
) -> None:
    """Load model state, rebuilding angular coupling constants when changing dtype."""
    if rebuild_constants:
        state_dict = copy.copy(state_dict)
        for name, value in model.named_buffers(remove_duplicate=False):
            # Only angular constants are independent of the saved model state.
            # Reference energies, scales and other persistent buffers must be loaded.
            if name in state_dict and name.rsplit(".", 1)[-1].startswith(
                ("_w3j_", "U_matrix_")
            ):
                state_dict[name] = value
    model.load_state_dict(state_dict, strict=strict)


def load_tace(
    model: Union[str, Path, torch.nn.Module],
    device: Union[str, torch.device, None] = None,
    strict: bool = True,
    use_ema: bool = True,
    target_property: Optional[list[str]] = None,
    dtype: Union[str, int, torch.dtype, None] = None,
    matmul: str | None = None,
    execution: str | None = None,
    **kwargs: Any,
) -> TensorModel:
    """Load a model file, a registered foundation model, or a model instance.

    Foundation model names are downloaded and cached automatically. File paths
    support ``.pt``, ``.ckpt``, and ``.pt2`` packages.
    Loading does not change the default PyTorch dtype. ``execution`` overrides
    ``TACE_EXECUTION``: ``auto`` and ``eager`` use the selected operators,
    ``compile`` compiles predictions and ``fused`` requires a CUDA model plan.
    Compiled and serialized models keep the dtype and matrix policy used at export.
    Loading a file with ``fused`` freezes its weights for inference.
    When rebuilding TACE from saved weights, only current model options are
    applied over the defaults. ``strict`` controls state dictionary loading.
    """
    execution = execution_mode(execution)
    if device is not None or not isinstance(model, torch.nn.Module):
        device = resolve_device(device)
    from_file = isinstance(model, (str, Path))
    if from_file:
        model_path = resolve_model_path(model)
        suffix = model_path.suffix.lower()
        if suffix == ".pt2":
            from tace.execution.compile import load_aotinductor

            model = load_aotinductor(model_path, device)
        elif suffix == ".pt":
            model = torch.load(
                model_path,
                map_location=device,
                weights_only=False,
                **kwargs,
            )
            if not (
                isinstance(model, torch.nn.Module)
                or (isinstance(model, dict) and "state_dict" in model)
            ):
                raise ValueError(
                    "Unsupported .pt TACE model format. Expected a TACE "
                    "state_dict package or a serialized torch.nn.Module."
                )
        elif suffix != ".ckpt":
            raise ValueError("Model path must end with .pt, .ckpt, or .pt2")
    elif not isinstance(model, torch.nn.Module):
        raise TypeError(
            "Model must be a file path, foundation model name, or torch.nn.Module"
        )

    if isinstance(model, torch.nn.Module) and (
        from_file or hasattr(model, "export_tf32") or hasattr(model, "compile_device")
    ):
        if target_property:
            model.reset_target_property(target_property)
        return model.to(device=device)

    set_tf32(matmul=matmul)
    try:
        requested_dtype = DTYPE[dtype]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unsupported model dtype: {dtype!r}") from exc
    if from_file and suffix == ".ckpt":
        model = load_checkpoint(
            model_path,
            map_location=device,
            strict=strict,
            use_ema=use_ema,
            dtype=requested_dtype,
            execution=execution,
        )

    if isinstance(model, dict):
        stored_dtype = model.get("dtype", {}).get("model")
        model_dtype = (
            DTYPE[stored_dtype]
            if stored_dtype is not None
            else _dominant_floating_dtype(
                value
                for name, value in model["state_dict"].items()
                if name.endswith(("weight", "weight.0")) and value.is_floating_point()
            )
        )
    else:
        model_dtype = model.get_model_dtype()
    target_dtype = requested_dtype or model_dtype

    training = None
    if isinstance(model, torch.nn.Module) and target_dtype != model_dtype:
        try:
            model_config = model.readout_fn.model_config
            statistics = model.readout_fn.statistics
        except AttributeError as exc:
            raise ValueError(
                "Changing dtype requires a TACE model with construction metadata."
            ) from exc
        training = model.training
        model = {
            "state_dict": model.state_dict(),
            "finetune": getattr(model, "finetune_config", None),
            "cfg": model_config,
            "statistics": statistics,
            "target_property": model.get_target_property(),
            "embedding_property": model.get_embedding_property(),
        }

    if isinstance(model, dict):
        state_dict = model["state_dict"]
        plan = model.get("finetune")
        with torch_default_dtype(target_dtype):
            model = create_model(
                model_config=model["cfg"],
                statistics=model["statistics"],
                target_property=model["target_property"],
                embedding_property=model["embedding_property"],
                state_dict=state_dict,
                execution=execution,
            )
            if plan:
                apply_finetune(model, plan)
        _load_model_state_dict(
            model,
            state_dict,
            strict=strict,
            rebuild_constants=target_dtype != model_dtype,
        )
        if training is not None:
            model.train(training)

    model = configure_model_precision(model, target_dtype, device=device)

    if target_property:
        model.reset_target_property(target_property)

    if execution in ("compile", "fused"):
        from tace.execution.inference import prepare_inference

        if from_file and execution == "fused":
            model.eval().requires_grad_(False)
        model = prepare_inference(model, execution=execution)
    return model


def export_tace(
    model: torch.nn.Module,
    name: str | Path,
) -> None:
    """Save model weights, architecture and statistics as a .pt package."""
    name = str(name)
    torch.save(
        {
            "state_dict": model.state_dict(),
            **(
                {"finetune": model.finetune_config}
                if hasattr(model, "finetune_config")
                else {}
            ),
            "cfg": model.readout_fn.model_config,
            "target_property": model.get_target_property(),
            "embedding_property": model.get_embedding_property(),
            "statistics": model.readout_fn.statistics,
            "dtype": {"model": str(model.get_model_dtype()).removeprefix("torch.")},
        },
        name if name.endswith(".pt") else name + ".pt",
    )
