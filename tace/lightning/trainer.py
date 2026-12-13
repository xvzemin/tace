################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Dict

import lightning as L
from hydra.utils import instantiate
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    ProgressBar,
    StochasticWeightAveraging,
    TQDMProgressBar,
)
from lightning.pytorch.plugins.precision import MixedPrecision, Precision
from torch_geometric.loader import DataLoader

from ..utils.callbacks import PrintMetricsCallback
from ..utils.env import acceleration_enabled
from ..utils.logger import log_parameters
from ..utils.precision import resolve_precision
from .execution import ExecutionCallback
from .lit_model import LightningWrapperModel


def check_training_entry(cfg):
    """Validate training options before dataset preparation."""
    if "fast_schedule" in cfg:
        raise ValueError(
            "Remove fast_schedule. The training plan is selected automatically."
        )
    if cfg.get("trainer", {}).get("callbacks"):
        raise ValueError(
            "Configure callbacks under top-level callbacks, not trainer.callbacks."
        )
    for callback in cfg.get("callbacks", {}).values():
        target = callback.get("_target_") if isinstance(callback, Mapping) else None
        if isinstance(callback, Mapping) and target is None:
            for key in ("training_package", "replay_bucket"):
                if key in callback:
                    raise ValueError(
                        f"{key} requires _target_: tace.utils.callbacks.ExecutionCallback"
                    )


def _maybe_start_wsd_decay_on_resume(cfg: Dict, resume_ckpt: str) -> None:
    scheduler_cfg = cfg.get("scheduler", None)
    if not scheduler_cfg:
        return

    scheduler_target = scheduler_cfg.get("_target_", "")
    if not str(scheduler_target).endswith("WarmupStableDecay"):
        return

    scheduler_extra = scheduler_cfg.get("extra", {})
    if not scheduler_extra.get("start_decay_on_resume", False):
        return
    import torch

    checkpoint = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    global_step = int(checkpoint.get("global_step", 0))
    num_warmup_steps = int(scheduler_cfg.get("num_warmup_steps", 0))
    old_num_stable_steps = int(scheduler_cfg.get("num_stable_steps", 0))
    new_num_stable_steps = max(0, global_step - num_warmup_steps)
    scheduler_cfg["num_stable_steps"] = new_num_stable_steps

    logging.info(
        "Start WSD decay on resume: global_step=%s, num_warmup_steps=%s, "
        "num_stable_steps %s -> %s",
        global_step,
        num_warmup_steps,
        old_num_stable_steps,
        new_num_stable_steps,
    )


def build_trainer(
    cfg: Dict,
    dataloader_valid: DataLoader = None,
    *,
    execution: str = "native",
) -> L.Trainer:
    """Build and configure a PyTorch Lightning Trainer.

    Args:
        cfg: Hydra configuration object containing:
            - logger: Configuration for experiment logger
            - callbacks: Dictionary of callback configurations
            - trainer: Base Trainer configuration

    Returns:
        Fully configured PyTorch Lightning Trainer instance

    Raises:
        ValueError: For missing critical configurations
        RuntimeError: For initialization failures in components
    """

    # === Configuration Preprocessing ===
    if not isinstance(cfg, Dict):
        raise TypeError(f"Expected DictConfig type, got {type(cfg)}")
    check_training_entry(cfg)

    # === Logger Configuration ===
    logger_cfg = cfg.get("logger", None)
    logger_instance = None
    if logger_cfg is not None:
        try:
            logger_instance = instantiate(logger_cfg)
        except Exception as e:
            raise RuntimeError(f"Logger initialization failed: {str(e)}") from e

    # === User Callbacks Configuration ===
    initialized_callbacks = []
    for cb_name, cb_config in cfg.get("callbacks", {}).items():
        if isinstance(cb_config, ExecutionCallback):
            initialized_callbacks.append(cb_config)
            continue
        target = cb_config.get("_target_") if isinstance(cb_config, Mapping) else None
        if target is None:
            logging.warning(f"Skipping unconfigured callback: {cb_name}")
            continue
        try:
            callback = instantiate({k: v for k, v in cb_config.items() if k != "extra"})
            initialized_callbacks.append(callback)
            logging.debug(
                f"Successfully loaded callback: {cb_name} ({type(callback).__name__})"
            )
        except Exception as e:
            error_msg = (
                f"Callback '{cb_name}' initialization failed\n"
                f"Config: {cb_config}\n"
                f"Error: {str(e)}"
            )
            # This explicit execution-provider request must not fall back to a
            # different training path if its Hydra construction fails.
            if (
                str(target).endswith(".ExecutionCallback")
                or target is ExecutionCallback
            ):
                raise RuntimeError(error_msg) from e
            logging.error(error_msg, exc_info=True)

    providers = [c for c in initialized_callbacks if isinstance(c, ExecutionCallback)]
    if providers and execution != "regional":
        raise ValueError(
            f"ExecutionCallback is incompatible with {execution} training."
        )
    if len(providers) > 1:
        raise ValueError("Configure at most one ExecutionCallback.")
    if execution == "regional" and not providers:
        initialized_callbacks.insert(0, ExecutionCallback())

    # === Built-in callbacks ===
    initialized_callbacks.append(PrintMetricsCallback())
    if cfg["trainer"].get("enable_progress_bar", True) and not any(
        isinstance(callback, ProgressBar) for callback in initialized_callbacks
    ):
        initialized_callbacks.append(TQDMProgressBar())

    # === Disallow SWA callback ===
    swa_cbs = [
        cb for cb in initialized_callbacks if isinstance(cb, StochasticWeightAveraging)
    ]
    if swa_cbs:
        raise RuntimeError(
            "StochasticWeightAveraging (SWA) is currently not allowed in TACE when used "
            "directly via PyTorch Lightning callbacks.\n\n"
            "Reason: During testing, we observed some strange issues "
            "when using Lightning's built-in SWA.\n\n"
            "Recommended alternative:\n"
            "- Save a series of model checkpoints during training.\n"
            "- After training, use the provided `tace-average` command to compute an averaged "
            "model from any set of models with the same architecture.\n\n"
            "This approach is especially useful in the late stage of training, "
            "particularly when increasing the energy loss weight, and can significantly "
            "improve the model's generalization performance."
        )

    # === Put checkpoint at the end ===
    other_cbs = [
        cb for cb in initialized_callbacks if not isinstance(cb, ModelCheckpoint)
    ]
    checkpoint_cbs = [
        cb for cb in initialized_callbacks if isinstance(cb, ModelCheckpoint)
    ]
    initialized_callbacks = other_cbs + checkpoint_cbs
    if checkpoint_cbs:
        for cb in checkpoint_cbs:
            logging.info(f"Model checkpoints will be saved to: {cb.dirpath}")
            if not cb.monitor:
                logging.warning(
                    f"Checkpoint in {cb.dirpath} has no monitor metric specified"
                )
    else:
        raise RuntimeError(
            "No ModelCheckpoint callback configured. "
            "You must provide at least one ModelCheckpoint to save the model checkpoints."
        )

    try:
        trainer_cfg = cfg["trainer"]
        filter_trainer_cfg = {}
        for k, v in trainer_cfg.items():
            filter_keys = ["logger", "callbacks", "precision", "plugins"]
            if k not in filter_keys:
                filter_trainer_cfg.update({k: v})
        if execution == "capture" and trainer_cfg.get("strategy", "auto") == "auto":
            filter_trainer_cfg["strategy"] = {
                "_target_": "tace.utils.strategy.SimpleDDPStrategy"
            }
            logging.debug("Selected SimpleDDPStrategy for joint E/F/S gradients.")
        if cfg.get("dataset", {}).get("no_valid_set", False):
            filter_trainer_cfg["num_sanity_val_steps"] = 0
        policy = resolve_precision(cfg, training=True)
        policy.apply()
        if policy.autocast is not None:
            if any(
                acceleration_enabled(name) for name in ("eqx", "oeq", "cue", "luna")
            ):
                raise ValueError(
                    "Autocast is not supported by the selected fused backend; disable it or set dtype.autocast=null."
                )
            import torch

            plugin = MixedPrecision(
                "bf16-mixed" if policy.autocast == "bfloat16" else "16-mixed",
                device="cuda"
                if torch.cuda.is_available() and trainer_cfg.get("accelerator") != "cpu"
                else "cpu",
            )
        else:
            plugin = Precision()
            plugin.precision = "64-true" if policy.model == "float64" else "32-true"
        plugins = [
            instantiate(p) if isinstance(p, dict) else p
            for p in trainer_cfg.get("plugins", []) or []
        ]
        trainer = instantiate(
            filter_trainer_cfg,
            logger=logger_instance,
            callbacks=initialized_callbacks,
            plugins=[*plugins, plugin],
            # _convert_="partial" # none, partial, all
        )
    except Exception as e:
        error_detail = (
            "Trainer initialization failed\n"
            f"Configuration: {cfg['trainer']}\n"
            f"Error: {str(e)}"
        )
        raise RuntimeError(error_detail) from e

    logging.info(f"Callbacks: {list(cfg.get('callbacks', {}))}")

    return trainer


# === Training entrypoint ===
def train(
    cfg: Dict,
    statistics,
    model,
    datamodule,
    target_property,
    embedding_property: list[str] = [],
):
    from tace.execution.training.policy import training_mode

    resolve_precision(cfg, training=True).apply()
    execution = training_mode(cfg, model)
    if execution == "compile":
        from tace.execution.compile import CompileTensorModel

        if not isinstance(model, CompileTensorModel):
            model = CompileTensorModel(model.readout_fn)
    logging.debug("Training execution: %s, model=%s", execution, type(model).__name__)
    module_type = LightningWrapperModel
    if execution == "capture":
        from .capture import CapturedTrainingModule

        module_type = CapturedTrainingModule
    lit_model = module_type(
        cfg,
        model,
        target_property,
        embedding_property,
        statistics,
    )

    # In manual optimization the module applies the configured clipping itself.
    trainer_cfg = (
        cfg
        if lit_model.automatic_optimization
        else dict(cfg, trainer=dict(cfg["trainer"], gradient_clip_val=None))
    )
    trainer = build_trainer(trainer_cfg, execution=execution)

    # TRAIN AND VALID
    resume_ckpt = cfg.get("resume_from_model", None)
    if resume_ckpt:
        ckpt_path = Path(resume_ckpt)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not exists: {ckpt_path}")
        logging.info(f"Resume Training from checkpoint: {resume_ckpt}")
    else:
        logging.debug(lit_model)
        log_parameters(model)
    trainer.fit(lit_model, datamodule=datamodule, ckpt_path=resume_ckpt)

    # TEST
    if cfg["dataset"].get("test_files", None):
        trainer.test(
            lit_model,
            datamodule=datamodule,
            ckpt_path="best",
            verbose=False,
        )
    logging.info("Training completed at %s", datetime.now().strftime("%Y-%m-%d %H:%M"))
