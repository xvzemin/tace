################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import warnings
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from tace import load_tace
from tace.checkpoint.loading import create_model, resolve_model_class
from tace.dataset.quantity import (
    get_embedding_property,
    get_target_property,
)
from tace.dataset.statistics import (
    compute_statistics,
    load_statistics,
    prepare_atomic_energies,
    resolve_atomic_references,
)
from tace.lightning.datamodule import build_datamodule
from tace.lightning.trainer import check_training_entry, train
from tace.training.finetune import finetune, resolve_finetune
from tace.utils.cfg import deep_convert, save_full_cfg, training_cli
from tace.utils.env import set_env, set_global_seed
from tace.utils.logger import set_logger
from tace.utils.precision import (
    configure_model_precision,
    set_precision,
    torch_default_dtype,
)


def initialize(cfg):
    cfg = deep_convert(cfg)
    if cfg.get("resume_from_model") and cfg.get("finetune_from_model"):
        raise ValueError("Choose either resume_from_model or finetune_from_model")
    for key in ("resume_from_model", "finetune_from_model"):
        if cfg.get(key):
            path = Path(hydra.utils.to_absolute_path(str(Path(cfg[key]).expanduser())))
            if key == "resume_from_model" or path.is_file():
                cfg[key] = str(path)
    if cfg.get("finetune_from_model"):
        config = cfg.get("finetune")
        if isinstance(config, str):
            config = hydra.utils.to_absolute_path(config)
        cfg["finetune"] = resolve_finetune(config)
    elif cfg.get("finetune") and not cfg.get("resume_from_model"):
        raise ValueError("finetune requires finetune_from_model.")
    set_logger(cfg["misc"].get("log_level", "info"))
    if cfg["misc"].get("ignore_warning", True):
        try:
            warnings.simplefilter("ignore", FutureWarning)
            warnings.filterwarnings(
                "ignore", module="pydantic._internal._generate_schema"
            )
        except Exception:
            pass
    set_env(cfg)
    trainer = cfg.setdefault("trainer", {})
    accelerator = trainer.get("accelerator", "auto")
    cuda = accelerator in ("auto", "cuda", "gpu") and torch.cuda.is_available()
    if accelerator == "auto" and not cuda:
        trainer["accelerator"] = "cpu"
    if cfg["misc"].get("device", "auto") == "auto":
        cfg["misc"]["device"] = "cuda" if cuda else "cpu"
    logging.debug("Data preparation device: %s", cfg["misc"]["device"])
    set_global_seed(cfg)
    set_precision(cfg)
    config = cfg["model"]["config"]
    _, is_tace_model = resolve_model_class(config)
    if is_tace_model:
        from tace.models.spherical.default import recursive_update

        cfg["model"]["config"] = recursive_update(config, fill_defaults=False)
        resolve_atomic_references(cfg["model"]["config"])
    save_full_cfg(cfg)
    return cfg


def _restore_loaded_model_config(cfg, model):
    """Use the loaded model configuration for finetuning or resumed training."""
    loaded_config = getattr(model.readout_fn, "model_config", None)
    if loaded_config is not None:
        cfg["model"]["config"] = loaded_config


def build(cfg: DictConfig):
    cfg = initialize(
        OmegaConf.to_container(cfg, resolve=True, structured_config_mode="dict")
    )
    target_property = get_target_property(cfg)
    embedding_property = get_embedding_property(cfg)

    # Resolve the effective element table before selecting normalization statistics.
    statistics = None
    datamodule = None
    if not (cfg.get("finetune_from_model", None) or cfg.get("resume_from_model", None)):
        datamodule = build_datamodule(cfg, None, target_property, embedding_property)
        datamodule.setup("fit")
        statistics = load_statistics(datamodule)
        if not statistics or len(statistics) < len(cfg["model"]["config"]["fidelity"]):
            logging.info("Computing statistics for the remaining training heads")
            element, atomic_energies = prepare_atomic_energies(cfg, datamodule)
            statistics = compute_statistics(
                cfg, datamodule, element, atomic_energies, statistics or ()
            )
    if cfg.get("finetune_from_model", None):
        model = finetune(cfg)
        statistics = model.readout_fn.statistics
        atomic_numbers = statistics[0]["atomic_numbers"]
        _restore_loaded_model_config(cfg, model)
    elif cfg.get("resume_from_model", None):
        model = load_tace(
            cfg["resume_from_model"],
            device="cpu",
            strict=True,
            use_ema=False,
            execution="eager",
            dtype=cfg["dtype"]["model"],
        )
        statistics = model.readout_fn.statistics
        atomic_numbers = statistics[0]["atomic_numbers"]
        _restore_loaded_model_config(cfg, model)
        restored = getattr(model, "finetune_config", None)
        if cfg.get("finetune") and resolve_finetune(cfg["finetune"]) != restored:
            raise ValueError(
                "Resume must use the fine-tuning plan saved in the checkpoint."
            )
        cfg["finetune"] = restored
    else:  # From scratch
        with torch_default_dtype(getattr(torch, cfg["dtype"]["model"])):
            model = create_model(
                cfg["model"]["config"],
                statistics,
                target_property,
                embedding_property,
            )
    configure_model_precision(model, getattr(torch, cfg["dtype"]["model"]))

    if datamodule is None:
        datamodule = build_datamodule(
            cfg,
            atomic_numbers,
            target_property,
            embedding_property,
        )
        datamodule.setup("fit")
    return cfg, statistics, target_property, embedding_property, model, datamodule


@training_cli
def main(cfg: DictConfig):
    check_training_entry(cfg)
    cfg, statistics, target_property, embedding_property, model, datamodule = build(cfg)
    train(
        cfg=cfg,
        statistics=statistics,
        model=model,
        datamodule=datamodule,
        target_property=target_property,
        embedding_property=embedding_property,
    )


if __name__ == "__main__":
    main()
