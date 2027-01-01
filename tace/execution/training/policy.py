################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""CUDA training policy for live TACE modules."""

import logging
import os
from collections.abc import Mapping

import torch

from equivariantx.ops import resolve_backend
from tace.utils.env import (
    ACCELERATION_ENV,
    acceleration_enabled,
    execution_mode,
)
from tace.utils.precision import resolve_precision

from ..planner import (
    enabled,
    release_schedule,
    supports_automatic_plan,
    supports_compilation,
)


def use_cuda(cfg):
    trainer = cfg.get("trainer", {})
    if not enabled(require_kernels=False):
        logging.debug(
            "Automatic fusion disabled by the execution mode or operator backend."
        )
    elif not torch.version.cuda or not torch.cuda.is_available():
        logging.debug("Automatic fusion requires NVIDIA CUDA.")
    elif trainer.get("accelerator", "auto") not in ("auto", "gpu", "cuda"):
        logging.debug("Automatic fusion disabled for the requested device.")
    elif resolve_precision(cfg, training=True).autocast is not None:
        logging.debug("Keeping the selected autocast policy without model fusion.")
    else:
        return True
    return False


def cgtp_recipe(model, *, scheduled):
    """Identify the E/F or E/F/S recipe shared by compilation and replay."""
    from tace.models.spherical.interaction import O3CgtpInteraction
    from tace.models.spherical.product import FullyConnectedSymmetricContraction

    from ..fusion.interactions import StreamedInteraction
    from ..fusion.products import _ScheduledCgtpACE

    host = model.readout_fn
    rep = getattr(host, "representation", None)
    interactions = getattr(rep, "interactions", ())
    products = getattr(rep, "products", ())
    if (
        not interactions
        or len(interactions) != len(products)
        or model.num_fidelities != 1
    ):
        return None
    messages = (
        (O3CgtpInteraction, StreamedInteraction) if scheduled else (O3CgtpInteraction,)
    )
    contractions = (
        (FullyConnectedSymmetricContraction, _ScheduledCgtpACE)
        if scheduled
        else (FullyConnectedSymmetricContraction,)
    )
    if not all(type(m) in messages for m in interactions) or not all(
        type(m) in contractions for m in products
    ):
        return None
    targets = set(model.get_target_property())
    if targets == {"energy", "forces"}:
        return "ef"
    if targets == {"energy", "forces", "stress"}:
        return "efs"
    return None


def capture_supported(cfg, strategy):
    trainer = cfg.get("trainer", {})
    loss = cfg.get("loss", {})
    targets = tuple(loss.get("loss_property", ()))
    names = tuple(loss.get("loss_function_name", ()))
    stress = targets == ("energy", "forces", "stress")
    return (
        strategy in ("auto", "tace.lightning.strategy.SimpleDDPStrategy")
        and trainer.get("accumulate_grad_batches", 1) == 1
        and not trainer.get("inference_mode", True)
        and loss.get("_target_") == "tace.training.loss.NormalLoss"
        and (stress or targets == ("energy", "forces"))
        and len(names) == len(targets)
        and names[0] == "mae_per_atom_energy"
        and names[1] in ("l2mae_forces", "l2mae_free_forces")
        and (not stress or names[2] == "mae_voigt_stress")
        and resolve_precision(cfg, training=True).autocast is None
    )


def compile_supported(cfg, model):
    """Select joint CUDA compilation for built-in differentiable losses."""
    if (
        cfg.get("trainer", {}).get("fast_dev_run")
        or cfg.get("loss", {}).get("_target_")
        not in ("tace.training.loss.NormalLoss", "tace.training.loss.UncertaintyLoss")
        or not supports_compilation(model)
    ):
        return False

    from ..compile.joint import supports_joint_runtime

    return supports_joint_runtime()


def training_mode(cfg, model):
    """Choose the training loop independently of individual block fusions."""
    from tace.execution.compile.wrapper import CompileTensorModel
    from tace.models.adapter import TensorModel

    requested = execution_mode()
    if requested == "eager":
        return "native"
    if requested == "compile":
        if type(model) not in (TensorModel, CompileTensorModel):
            raise ValueError("TACE_EXECUTION=compile requires a TACE TensorModel.")
        return "compile"

    def native(reason):
        if requested == "fused":
            raise ValueError(f"TACE_EXECUTION=fused is unavailable: {reason}")
        logging.debug(reason)
        return "native"

    fine_tuning = (
        cfg.get("finetune_from_model")
        or cfg.get("finetune")
        or getattr(model, "finetune_config", None) is not None
    )
    full_release = getattr(model, "finetune_config", None) == {
        "rules": [{"target": "*", "type": "full"}]
    }
    if fine_tuning and not full_release:
        return native(
            "Fine-tuning requires the original adapters and parameter groups."
        )
    if not use_cuda(cfg):
        return native("Model fusion requires EQX on NVIDIA CUDA without autocast.")
    if type(model) not in (
        TensorModel,
        CompileTensorModel,
    ) or not supports_automatic_plan(model):
        return native(f"Unsupported model or adapter: {type(model).__name__}.")
    if any(
        type(callback).__name__ == "ExecutionCallback"
        or isinstance(callback, Mapping)
        and (
            str(callback.get("_target_", "")).endswith(".ExecutionCallback")
            or "training_package" in callback
            or "replay_bucket" in callback
        )
        for callback in (cfg.get("callbacks") or {}).values()
    ):
        if requested == "fused":
            raise ValueError(
                "TACE_EXECUTION=fused conflicts with an explicit ExecutionCallback."
            )
        return "regional"
    trainer = cfg.get("trainer", {})
    strategy = trainer.get("strategy", "auto")
    if isinstance(strategy, Mapping):
        strategy = strategy.get("_target_")
    if trainer.get("sync_batchnorm"):
        return native("Synchronized batch normalization requires native execution.")
    native_kernels = resolve_backend() == "cuda"
    if full_release and not (
        native_kernels and release_schedule(model, task="training")[0]
    ):
        return native("Full-model tuning requires a matching release program.")
    if native_kernels and not full_release and capture_supported(cfg, strategy):
        schedule, reason = release_schedule(model, task="joint_training")
        if schedule:
            logging.debug("Matched joint training: %s.", schedule)
            return "capture"
        logging.debug("Joint training capture not selected: %s", reason)
    if type(model) is CompileTensorModel:
        if requested == "fused":
            raise ValueError("TACE_EXECUTION=fused requires an uncompiled model.")
        return "compile"
    if not (
        isinstance(strategy, str)
        and (
            strategy == "auto"
            or strategy == "ddp"
            or strategy.startswith("ddp_")
            or strategy.rsplit(".", 1)[-1]
            in ("SimpleDDPStrategy", "DDPStrategy", "SingleDeviceStrategy")
        )
    ):
        return native(f"Unsupported Lightning strategy: {strategy}.")
    if native_kernels:
        schedule, reason = release_schedule(model, task="training")
        if schedule:
            return "regional"
        if requested == "fused":
            return native(reason)
    elif requested == "fused":
        return native("EQX CUDA kernels are unavailable.")
    if compile_supported(cfg, model):
        logging.debug("Selected automatic joint CUDA compilation.")
        return "compile"
    return "regional" if native_kernels else "native"


def execution_path(model, *, training):
    """Describe the active model plan for a training or prediction pass."""
    from ..compile.wrapper import CompileTensorModel

    plan = getattr(model, "execution_plan", None)
    if not training and hasattr(model, "adapter"):
        model = model.adapter
        if isinstance(model, CompileTensorModel):
            return f"compile (prediction graph, {type(model).__name__})"
    if plan is not None and plan.schedule == "regional":
        return f"regional (block fusion, {plan.backend})"
    if plan is not None and plan.schedule != "native":
        return f"fused ({plan.schedule}, {plan.backend})"
    if isinstance(model, CompileTensorModel):
        if "hessian" in model.get_target_property():
            return "compile (forces and Hessian projections)"
        return (
            "compile (joint loss and gradients)"
            if training
            else "compile (prediction graph)"
        )
    return f"eager ({type(model).__name__})"


def log_training_backend(module):
    trainer = module.trainer
    if not trainer.is_global_zero or not logging.getLogger().isEnabledFor(logging.INFO):
        return
    from equivariantx.ops import config

    model = module.model
    device = trainer.strategy.root_device
    precision = resolve_precision(module.cfg, training=True)
    tf32 = precision.matmul == "tf32"
    eqx = "off"
    if acceleration_enabled("eqx"):
        eqx = config.DEFAULT_BACKEND if device.type == "cuda" else "torch"
    logging.info(
        "TACE options: TACE_EXECUTION=%s, TACE_USE_TF32=%d (policy), "
        "TACE_ALLOW_UNSUPPORTED_ELEMENTS=%d (inference only)",
        execution_mode(),
        tf32,
        os.getenv("TACE_ALLOW_UNSUPPORTED_ELEMENTS") == "1",
    )
    logging.info(
        "Operator switches: %s",
        ", ".join(
            f"{flag}={int(bool(acceleration_enabled(name)))}"
            for name, flag in ACCELERATION_ENV.items()
        ),
    )
    host = getattr(model, "readout_fn", None)
    arch = getattr(host, "model_config", None)
    if arch:
        logging.info(
            "Architecture: %s, layers=%s, channels=%s, interaction=%s, product=%s",
            type(host).__name__,
            getattr(host, "num_layers", arch.get("num_layers")),
            getattr(host, "num_channel", arch.get("num_channel")),
            arch.get("atomic_basis", {}).get("type", "default"),
            arch.get("product_basis", {}).get("type", "default"),
        )
    if hasattr(module, "captured_training"):
        targets = ", ".join(model.get_target_property())
        path = f"fused (joint CUDA {targets} and gradients; adaptive CUDA Graph replay)"
    else:
        path = execution_path(model, training=True)
    logging.info("Training execution: %s", path)
    logging.info(
        "Training backend: device=%s, strategy=%s, ranks=%d, adapter=%s, "
        "EQX=%s, workspace=auto, TF32=%s",
        device,
        type(trainer.strategy).__name__,
        trainer.world_size,
        type(model).__name__,
        eqx,
        "on"
        if tf32 and precision.model == "float32" and device.type == "cuda"
        else "off",
    )
    rep = getattr(host, "representation", None)
    if (
        rep is None
        or getattr(model, "execution_plan", None) is not None
        or hasattr(module, "captured_training")
    ):
        return
    from ..fusion.interactions import host_interaction_provider
    from ..fusion.products import host_product_provider

    for kind, provider in (
        ("interactions", host_interaction_provider),
        ("products", host_product_provider),
    ):
        layers = []
        for layer in getattr(rep, kind, ()):
            name = provider(layer)
            layers.append(name or type(layer).__name__)
        if layers:
            logging.info("Host %s by layer: %s", kind, ", ".join(layers))
