################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import random
import weakref

import numpy as np
import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.trainer.states import TrainerFn

from tace.training.ema import ExponentialMovingAverage


class EpochSamplerCallback(Callback):
    """Checkpoint completed batches, per-rank random streams and training errors."""

    def __init__(self):
        self.pending_state = None

    def setup(self, trainer, pl_module, stage):
        if stage != "fit":
            return
        if trainer.overfit_batches:
            raise ValueError("EpochSampler requires overfit_batches=0.")
        limit = trainer.limit_train_batches
        if not isinstance(limit, float) or limit != 1.0:
            raise ValueError("EpochSampler requires limit_train_batches=1.0.")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        trainer.train_dataloader.mark_batch_complete()

    def on_train_epoch_end(self, trainer, pl_module):
        # Integer intervals schedule step evaluations only. Run a separate full
        # epoch evaluation even when the last step just triggered validation.
        if not trainer.enable_validation or not isinstance(
            trainer.val_check_interval, int
        ):
            return
        if trainer.train_dataloader.sampler.consumed < len(trainer.train_dataloader):
            return
        trainer.validating = True
        try:
            pl_module.on_validation_model_zero_grad()
            trainer.fit_loop.epoch_loop.val_loop.run()
        finally:
            trainer.training = True

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        # Lightning can close a partial epoch at max_steps or max_time.
        sampler = getattr(trainer.train_dataloader, "sampler", None)
        mid_epoch = sampler is not None and 0 < sampler.consumed < len(sampler)
        if mid_epoch:
            for progress in checkpoint["loops"]["fit_loop"]["epoch_progress"].values():
                progress["processed"] = progress["completed"] = sampler.epoch
            checkpoint["epoch"] = sampler.epoch

        kind, keys, *tail = np.random.get_state()
        state = {
            "python": random.getstate(),
            "numpy": (kind, keys.tolist(), *tail),
            "torch": torch.get_rng_state(),
        }
        device = pl_module.device.type
        if device in ("cuda", "mps"):
            state[device] = getattr(torch, device).get_rng_state(pl_module.device)
        for name in ("train_metrics", "train_loss"):
            metric = getattr(pl_module, name, None)
            if mid_epoch and metric is not None:
                state[name] = {
                    key: value.detach().cpu().clone()
                    for key, value in metric.metric_state.items()
                }
        if trainer.world_size > 1:
            states = [None] * trainer.world_size if trainer.is_global_zero else None
            dist.gather_object(state, states, dst=0)
        else:
            states = [state]
        checkpoint["training_rank_states"] = states

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if trainer.state.fn != TrainerFn.FITTING:
            return
        state = checkpoint.get(type(trainer.datamodule).__qualname__, {})
        if state.get("epoch_dataloader") is None:
            raise ValueError(
                "The checkpoint has no epoch sampler progress. Resume with the "
                "original sampling configuration, or start a new training run."
            )
        states = checkpoint.get("training_rank_states")
        if states is not None:
            if len(states) != trainer.world_size:
                raise ValueError("Cannot restore training with a different world size")
            self.pending_state = states[trainer.global_rank]

    def on_train_start(self, trainer, pl_module):
        state = self.pending_state
        if state is None:
            return
        self.pending_state = None
        # Lightning otherwise compares the last batch of the saved epoch
        # with the length of the new one, which can grow under an atom budget.
        loop = trainer.fit_loop.epoch_loop
        if (
            trainer.train_dataloader.sampler.global_max_atoms is not None
            and loop.restarted_on_train_batch_end
            and loop.batch_progress.is_last_batch
        ):
            loop.batch_progress.increment_completed()
            loop.batch_progress.reset_on_run()
            loop.reset_restart_stage()
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        device = pl_module.device.type
        if device in state and device in ("cuda", "mps"):
            getattr(torch, device).set_rng_state(state[device].cpu(), pl_module.device)
        for name in ("train_metrics", "train_loss"):
            for key, value in state.get(name, {}).items():
                getattr(getattr(pl_module, name), key).copy_(value)


class EMACallback(Callback):
    def __init__(self, decay: float = 0.99, use_num_updates: bool = True, device=None):
        self.decay = decay
        self.use_num_updates = use_num_updates
        self.device = device
        self.ema = None
        self.owner = None
        self.pending_state = None

    def initialize(self, pl_module):
        """Bind the average to the active model after checkpoint restoration."""
        if self.ema is not None and self.owner() is pl_module:
            return
        self.ema = ExponentialMovingAverage(
            pl_module.model.parameters(),
            self.decay,
            self.use_num_updates,
        )
        self.owner = weakref.ref(pl_module)
        if self.pending_state is not None:
            self.ema.load_state_dict(self.pending_state)
            self.pending_state = None
        self.ema.to(self.device or pl_module.device)

    def on_train_start(self, trainer, pl_module):
        self.initialize(pl_module)
        self.last_step = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step != self.last_step:
            self.ema.update()
            self.last_step = trainer.global_step

    def on_validation_start(self, trainer, pl_module):
        self.initialize(pl_module)
        self.ema.store()
        self.ema.copy_to()
        from tace.models.sigma_reparam import SigmaReparam, update_sigma_reparam

        self.spectral_state = [
            (buffer, buffer.clone())
            for layer in pl_module.model.modules()
            if isinstance(layer, SigmaReparam)
            for buffer in layer.buffers()
        ]
        update_sigma_reparam(pl_module.model, SigmaReparam.initial_iterations)

    def on_validation_end(self, trainer, pl_module):
        self.ema.restore()
        with torch.no_grad():
            for buffer, value in self.spectral_state:
                buffer.copy_(value)
        self.spectral_state = []

    def on_test_start(self, trainer, pl_module):
        self.on_validation_start(trainer, pl_module)

    def on_test_end(self, trainer, pl_module):
        self.on_validation_end(trainer, pl_module)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        if self.ema:
            checkpoint["ema_state_dict"] = self.ema.state_dict()

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        self.ema = None
        self.pending_state = checkpoint.get("ema_state_dict")
