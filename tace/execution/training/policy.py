################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""CUDA training policy for live TACE modules."""

import logging
from collections.abc import Mapping

import torch

from tace.utils.env import ACCELERATION_ENV, acceleration_enabled, memory_first
from tace.utils.precision import resolve_precision

from ..planner import enabled, release_schedule, supports_automatic_plan


def use_cuda(cfg):
    trainer = cfg.get("trainer", {})
    if not enabled():
        logging.debug(
            "Automatic fusion disabled by the selected backend or TACE_USE_OPTIMIZE=0."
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


def capture_supported(cfg, strategy):
    trainer = cfg.get("trainer", {})
    loss = cfg.get("loss", {})
    return (
        acceleration_enabled("compile") is not False
        and strategy in ("auto", "tace.utils.strategy.SimpleDDPStrategy")
        and trainer.get("accumulate_grad_batches", 1) == 1
        and not trainer.get("inference_mode", True)
        and not cfg.get("misc", {}).get("LossSkipController", {}).get("enable")
        and loss.get("_target_") == "tace.utils.loss.NormalLoss"
        and tuple(loss.get("loss_property", ())) == ("energy", "forces", "stress")
        and tuple(loss.get("loss_function_name", ()))
        == ("mae_energy_per_atom", "l2mae_forces", "mae_voigt_stress")
        and resolve_precision(cfg, training=True).model == "float32"
    )


def training_mode(cfg, model):
    """Choose the training loop independently of individual block fusions."""
    from tace.execution.compile.wrapper import CompileTensorModel
    from tace.models.adapter import TensorModel

    if (
        cfg.get("finetune_from_model")
        or cfg.get("finetune")
        or getattr(model, "finetune_config", None) is not None
    ):
        logging.debug("Preserving fine-tuning adapters and parameter groups.")
        return "native"
    if not use_cuda(cfg):
        return "native"
    if type(model) not in (
        TensorModel,
        CompileTensorModel,
    ) or not supports_automatic_plan(model):
        logging.debug("Preserving model adapter %s.", type(model).__name__)
        return "native"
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
        return "regional"
    trainer = cfg.get("trainer", {})
    strategy = trainer.get("strategy", "auto")
    if isinstance(strategy, Mapping):
        strategy = strategy.get("_target_")
    if trainer.get("sync_batchnorm"):
        logging.debug("Preserving Lightning synchronized batch normalization.")
        return "native"
    if capture_supported(cfg, strategy):
        schedule, reason = release_schedule(model, task="joint_training")
        if schedule:
            logging.debug("Matched joint E/F/S training: %s.", schedule)
            return "capture"
        logging.debug("Joint E/F/S capture not selected: %s", reason)
    if type(model) is CompileTensorModel or acceleration_enabled("compile"):
        logging.debug("Keeping the configured torch.compile adapter.")
        return "native"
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
        logging.debug("Preserving the configured Lightning strategy: %s", strategy)
        return "native"
    return "regional"


def log_training_backend(model, trainer):
    if not logging.getLogger().isEnabledFor(logging.DEBUG):
        return
    from equivariantx.ops import config

    device = trainer.strategy.root_device
    eqx = "off"
    if acceleration_enabled("eqx"):
        eqx = config.DEFAULT_BACKEND if device.type == "cuda" else "torch"
    switches = []
    for name, flag in ACCELERATION_ENV.items():
        value = acceleration_enabled(name)
        status = (
            "auto"
            if value is None and name in ("optimize", "compile")
            else int(bool(value))
        )
        switches.append(f"{flag}={status}")
    logging.debug(
        "Training backend: device=%s, strategy=%s, ranks=%d, adapter=%s, "
        "EQX=%s, radial=%s, switches: %s",
        device,
        type(trainer.strategy).__name__,
        trainer.world_size,
        type(model).__name__,
        eqx,
        "memory-first" if memory_first() else "speed-first",
        ", ".join(switches),
    )
    rep = getattr(getattr(model, "readout_fn", None), "representation", None)
    if rep is None or getattr(model, "execution_plan", None) is not None:
        return
    from ..fusion.interactions import host_interaction_provider
    from ..fusion.products import host_product_provider
    from ..fusion.wigner6j import host_wigner6j_provider

    for kind, provider in (
        ("interactions", host_interaction_provider),
        ("products", host_product_provider),
    ):
        layers = []
        for layer in getattr(rep, kind, ()):
            name = provider(layer)
            if kind == "interactions" and not name:
                name = host_wigner6j_provider(layer)
            layers.append(name or type(layer).__name__)
        if layers:
            logging.debug("Host %s by layer: %s", kind, ", ".join(layers))
