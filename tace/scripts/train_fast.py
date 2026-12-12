################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import os
from copy import deepcopy

from tace.utils.cfg import training_cli

FIXED_ENVIRONMENT = {
    "TACE_USE_COMPILE": "1",
    "TACE_USE_EQX": "1",
}


def select_schedule(cfg):
    """Resolve the training schedule before constructing the model or its optimizer."""
    schedule = cfg.get("fast_schedule", "auto")
    if schedule == "auto":
        from tace.scripts.train_oamv2 import matches_config

        return "oam_v2" if matches_config(cfg) else "atomfuse"
    if schedule not in ("atomfuse", "oam_v2"):
        raise ValueError("fast_schedule must be 'auto', 'atomfuse' or 'oam_v2'")
    return schedule


def launch(cfg, *, schedule=None):
    """Run the selected AtomFuse training schedule."""
    from atomfuse.registry import require_cuda

    if schedule is None:
        schedule = select_schedule(cfg)
    if schedule == "oam_v2" and (cfg.get("finetune_from_model") or cfg.get("finetune")):
        raise ValueError(
            "Use tace-train for fine-tuning. AtomFuse requires merged weights."
        )
    require_cuda()
    from omegaconf import open_dict

    cfg = deepcopy(cfg)
    with open_dict(cfg):
        if cfg.get("misc") is None:
            cfg.misc = {}
        if cfg.misc.get("env") is None:
            cfg.misc.env = {}
        cfg.misc.env.update(FIXED_ENVIRONMENT)
    os.environ.update(FIXED_ENVIRONMENT)
    logging.getLogger(__name__).info("Fast training schedule: %s", schedule)
    if schedule == "oam_v2":
        from tace.scripts import train_oamv2

        # Configure FP32/TF32 and kernels before importing the model modules.
        train_oamv2.configure_environment(
            preserve_existing=cfg.get("fast_schedule", "auto") == "auto"
        )
        return train_oamv2.launch(cfg)
    from tace.scripts.train import train_from_config

    return train_from_config(cfg, fast=True)


def main():
    previous = None

    @training_cli
    def job(cfg):
        nonlocal previous
        schedule = select_schedule(cfg)
        if previous is not None and schedule != previous:
            raise ValueError(
                "Run different fast schedules in separate processes; OAM-v2 fixes process-wide precision and compiler settings."
            )
        previous = schedule
        return launch(cfg, schedule=schedule)

    job()


if __name__ == "__main__":
    main()
