################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy
import gc
import logging
import math

import torch

from tace.execution.fusion.cgtp.precision import (
    require_tensors,
    validate_environment,
)
from tace.execution.training.capture import CapturedTraining
from tace.execution.training.padding import (
    graph_blocks,
    pad_batch,
    padded_force_loss,
    polar_storage,
)
from tace.execution.training.workspace import (
    GradientWorkspace,
)
from tace.lightning.model import LightningWrapperModel
from tace.training.loss.common import prepare_tensor_loss_counts


class CapturedTrainingModule(LightningWrapperModel):
    """Use the retained FP32 schedule with canonical TACE checkpoint state."""

    def __init__(self, *args, capture_limit=256, **kwargs):
        super().__init__(*args, **kwargs)
        self.automatic_optimization = False
        self.capture_limit = capture_limit
        self.captured_training = None
        object.__setattr__(self, "canonical_model", None)
        self.workspace = None
        self.training_loss = None

    def configure_optimizers(self):
        return super().configure_optimizers(shard_muon=True)

    def training_step(self, batch, batch_idx):
        """Consume the complete E/F/S parameter gradients from the joint graph."""
        optimizer = self.optimizers()
        optimizer.zero_grad(set_to_none=True)
        loss = self._shared_step(batch, "train")
        self.workspace.synchronize()
        optimizer.step()
        self.step_scheduler("step", self.global_step)
        return loss.detach()

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        self.step_scheduler("epoch", self.current_epoch + 1)

    def step_scheduler(self, interval, index):
        for schedule in self.trainer.lr_scheduler_configs:
            if schedule.interval == interval and index % schedule.frequency == 0:
                if isinstance(
                    schedule.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    monitor = (
                        self.cfg["scheduler"]
                        .get("extra", {})
                        .get("monitor", "val/loss")
                    )
                    metric = self.trainer.callback_metrics.get(monitor)
                    if metric is not None:
                        schedule.scheduler.step(metric)
                else:
                    schedule.scheduler.step()

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        maximum = self.cfg["trainer"].get("gradient_clip_val")
        if maximum:
            algorithm = self.cfg["trainer"].get("gradient_clip_algorithm", "norm")
            self.configure_gradient_clipping(optimizer, maximum, algorithm)

    def prepare_execution(self):
        """Convert after checkpoint restoration, retaining Parameter identities."""
        if self.canonical_model is not None:
            return
        validate_environment()
        if (
            type(self.loss_fn).__name__ != "NormalLoss"
            or next(self.loss_fn.parameters(), None) is not None
        ):
            raise ValueError(
                "This production entry uses the original parameter-free NormalLoss"
            )
        require_tensors((*self.model.parameters(), *self.model.buffers()))
        original = self.model
        from tace import optimize

        self.model = optimize(original, loss_fn=self.loss_fn)
        if self.trainer.is_global_zero:
            logging.info(
                "Joint training: %s (%s), CUDA Graph selection=adaptive",
                self.model.execution_plan.schedule,
                self.model.execution_plan.backend,
            )
        object.__setattr__(self, "canonical_model", original)
        if hasattr(original.readout_fn, "polar"):
            self.polar_storage = polar_storage(original.readout_fn)
        self.training_loss = padded_force_loss(copy.deepcopy(self.loss_fn))

    def _process_batch(self, batch):
        if not self.training and self.canonical_model is None:
            return super()._process_batch(batch)
        self.prepare_execution()
        # Lightning restores registered training flags without calling train().
        # The unregistered adapter must follow the active loop before tracing.
        if self.model.adapter.training != self.training:
            self.model.train(self.training)
            self.training_loss.train(self.training)
        if hasattr(self.canonical_model.readout_fn, "polar") and "source_idx" in batch:
            return self.polar_step(batch)
        return self.run_batch(batch)

    def polar_step(self, batch):
        """Retry a memory-limited rank without repeating the loss collective."""
        data = prepare_tensor_loss_counts(batch, self.loss_fn.loss_property)
        graphs = data["ptr"].numel() - 1
        parts = self.polar_blocks(data)
        while True:
            try:
                if parts <= 1:
                    return self.run_batch(data)
                return self.block_step(data, parts)
            except torch.cuda.OutOfMemoryError:
                if parts >= graphs:
                    raise
                parts = min(2 * parts, graphs)
            self.release_training_capture(keep_programs=True)
            torch.cuda.empty_cache()
            logging.warning("Retrying %d Polar graphs in %d blocks", graphs, parts)

    def polar_blocks(self, batch):
        """Estimate simultaneous node and edge storage for the joint E/F/S graph."""
        device = batch["positions"].device
        free, total = torch.cuda.mem_get_info(device)
        capacity = free + torch.cuda.memory_reserved(device)
        fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        if fraction is not None:
            capacity = min(capacity, int(total * fraction(device)))
        available = capacity - torch.cuda.memory_allocated(device)
        node_bytes, edge_bytes = self.polar_storage
        storage = (
            batch["positions"].size(0) * node_bytes
            + batch["edge_index"].size(1) * edge_bytes
        )
        if not self.training:
            storage *= 0.5
        return min(
            batch["ptr"].numel() - 1, math.ceil(storage / max(1, 0.85 * available))
        )

    def block_step(self, data, parts):
        """Accumulate per-graph contributions with one set of global denominators."""
        results = []
        gradients = None
        for block in graph_blocks(data, parts, self.polar_storage):
            outputs, loss = self.run_batch(block)
            results.append(
                (
                    {
                        k: v.detach().clone() if v is not None else None
                        for k, v in outputs.items()
                    },
                    loss.detach().clone(),
                )
            )
            if self.training:
                if gradients is None:
                    gradients = [t.clone() for t in self.workspace.buffers]
                else:
                    torch._foreach_add_(gradients, self.workspace.buffers)
        if gradients is not None:
            torch._foreach_copy_(self.workspace.buffers, gradients)
        predictions = {
            key: torch.cat([out[key] for out, _ in results])
            if value is not None
            else None
            for key, value in results[0][0].items()
        }
        return predictions, sum(loss for _, loss in results)

    def run_batch(self, batch):
        if not self.training:
            return super()._process_batch(batch)
        if self.captured_training is None:
            self.workspace = GradientWorkspace(
                p for p in self.model.parameters() if p.requires_grad
            )
            self.captured_training = CapturedTraining(
                self.model.adapter,
                self.training_loss,
                self.workspace,
                maximum=self.capture_limit,
                shared_graph_plan=True,
                defer_new_shapes=True,
                measure=True,
            )
            self.captured_training.programs = self._training_programs()
        data = dict(batch.items())
        nodes = data["positions"].shape[0]
        cutoff = self.canonical_model.readout_fn.model_config["cutoff"]
        predictions, value = self.captured_training(
            pad_batch(data, 64, 1024, cutoff=cutoff)
        )
        loss = value.detach()
        predictions = {
            key: tensor[:nodes] if key in ("forces", "node_energy") else tensor
            for key, tensor in predictions.items()
        }
        return predictions, loss

    def _training_programs(self):
        # The adapter invalidates its cache on device, dtype, target or fidelity
        # changes. Optimizer updates and temporary EMA weights are live inputs.
        cache = self.model.adapter._compiled_cache
        loss = self.training_loss
        key = (
            id(loss),
            tuple(loss.loss_property),
            tuple(loss.loss_function_name),
            tuple(loss.loss_property_weights),
            repr(loss.loss_function_kwargs),
            tuple((id(p), p.requires_grad) for p in self.model.parameters()),
        )
        cached = cache.get("oam_training_programs")
        if cached is None or cached[0] != key:
            cached = cache["oam_training_programs"] = (key, {})
        return cached[1]

    def release_training_capture(self, *, keep_programs=False):
        """Release graph storage and its gradient views before evaluation."""
        if not keep_programs and self.canonical_model is not None:
            self.model.adapter._compiled_cache.pop("oam_training_programs", None)
        if self.captured_training is None:
            return
        torch.cuda.synchronize(self.captured_training.stream.device)
        if keep_programs:
            programs = self.captured_training.programs
            reusable = [
                (key, program)
                for key, program in programs.items()
                if program.artifact_info["status"] in ("hit", "saved")
            ][-self.capture_limit :]
            programs.clear()
            programs.update(reusable)
        self.workspace.detach()
        self.captured_training = None
        self.workspace = None
        gc.collect()
        torch.cuda.empty_cache()

    def on_validation_start(self):
        from lightning.pytorch.trainer.states import TrainerFn

        self.release_training_capture(
            keep_programs=self.trainer.state.fn == TrainerFn.FITTING
        )

    def on_train_end(self):
        self.release_training_capture()

    def on_test_start(self):
        self.release_training_capture()

    def on_validation_end(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def on_test_end(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def on_save_checkpoint(self, checkpoint):
        """Export original-layout buffers with current, shared trainable weights."""
        if self.canonical_model is not None:
            state = checkpoint["state_dict"]
            for key in list(state):
                if key.startswith("model."):
                    del state[key]
            state.update(
                ("model." + key, value)
                for key, value in self.canonical_model.state_dict().items()
            )

    def on_load_checkpoint(self, checkpoint):
        """Restore canonical state before converting again, also for trainer.test."""
        super().on_load_checkpoint(checkpoint)
        if self.canonical_model is not None:
            self.release_training_capture()
            self.model = self.canonical_model
            object.__setattr__(self, "canonical_model", None)
            self.training_loss = None
