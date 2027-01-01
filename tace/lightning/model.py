################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy
import importlib
import inspect
import logging
from typing import Dict, Union

import lightning as L
import torch
from omegaconf import OmegaConf
from torchmetrics import MeanMetric

from tace.dataset.sources import fidelity_names, source_fidelities
from tace.execution.training.gradients import parameter_loss
from tace.models.hessian import check_finite_difference
from tace.training.finetune import apply_finetune
from tace.training.loss import UncertaintyLoss, WeightedSumLoss
from tace.training.loss.hessian import evaluate_hessian
from tace.training.loss.labels import prepare_tensor_loss_counts, shared_loss_counts
from tace.training.metrics import SourceMetrics
from tace.training.parameters import clip_gradient_norm, get_optimizer_param_groups


def get_class_from_cfg(cfg):
    if cfg is None:
        raise ValueError("Config is None")

    if not isinstance(cfg, Dict):
        cfg = OmegaConf.to_container(cfg, resolve=True)

    if "_target_" not in cfg:
        raise ValueError("Config must contain '_target_'")

    target = cfg["_target_"]

    module_path, class_name = target.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)

    return cls, cfg


class LightningWrapperModel(L.LightningModule):
    def __init__(
        self,
        cfg: Dict,
        model: torch.nn.Module,
        target_property: list[str],
        embedding_property: list[str],
        statistics,
    ):
        super().__init__()
        cfg = copy.deepcopy(cfg)
        self.cfg = cfg
        self.statistics = statistics
        self.model = model
        if cfg.get("finetune") or cfg.get("finetune_from_model"):
            apply_finetune(model, cfg.get("finetune"))
        if hasattr(model, "finetune_config"):
            cfg["finetune"] = model.finetune_config
        self.save_hyperparameters(ignore=["model"])

        # === Loss ===
        loss_cls, loss_cfg = get_class_from_cfg(cfg["loss"])
        loss_args = {k: v for k, v in loss_cfg.items() if k != "_target_"}
        if loss_cls in (WeightedSumLoss, UncertaintyLoss) and any(
            "element_weights" in term for term in loss_args.get("terms", ())
        ):
            loss_args["atomic_numbers"] = model.get_atomic_numbers()
        self.loss_fn = loss_cls(**loss_args)
        self.hvp_displacement = getattr(self.loss_fn, "hvp_displacement", None)
        check_finite_difference(cfg["model"]["config"], self.hvp_displacement)
        self.evaluate_hessian = "hessian" in target_property

        # === Metric ===
        data = cfg.get("dataset", {})
        heads = fidelity_names(cfg)
        self.test_position = None
        self.validation_execution = None
        self.train_loss = MeanMetric(nan_strategy="disable").set_dtype(torch.float64)
        for stage in ("train", "val", "test"):
            sources = source_fidelities(data, stage, heads)
            properties = list(target_property)
            if (
                stage == "train"
                and self.evaluate_hessian
                and self.loss_fn.hvp_num_vectors
            ):
                properties[properties.index("hessian")] = "hvp"
            setattr(
                self,
                f"{stage}_metrics",
                SourceMetrics(
                    stage,
                    list(sources),
                    properties,
                    fidelities=list(sources.values())
                    if len(heads) > 1 or len(sources) > 1
                    else None,
                ),
            )
        synth_metric = cfg.get("synth_metric", None)
        if synth_metric:
            total = sum(
                [v for k, v in synth_metric.items() if k != "monitor_metric_name"]
            )
            if total:
                synth_metric = {
                    k: (v / total if k != "monitor_metric_name" else v)
                    for k, v in synth_metric.items()
                }
        self.synth_metric = synth_metric

    def prediction_inputs(self, batch, stage):
        data = self.model.prepare_property_data(batch)
        if stage == "train" and self.hvp_displacement is not None:
            data["hvp_displacement"] = self.hvp_displacement
        return data

    def _process_batch(self, batch, stage="train", *, accumulate=False):
        if self.training and hasattr(self.model, "forward_loss"):
            return self.model.forward_loss(batch, self.loss_fn)
        batch = self.prediction_inputs(batch, stage)
        output = self.model(batch)
        loss = self.loss_fn(output, batch)
        return output, loss

    def backward(self, loss, *args, **kwargs):
        """Accumulate parameter gradients without differentiating input labels."""
        if not isinstance(
            getattr(self._trainer, "model", None),
            torch.nn.parallel.DistributedDataParallel,
        ):
            kwargs.setdefault(
                "inputs", tuple(p for p in self.parameters() if p.requires_grad)
            )
        super().backward(loss, *args, **kwargs)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if isinstance(batch, list):
            # Stage only one training or Hessian evaluation batch at a time.
            return batch
        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    def split_training_loss(self, batches):
        """Run two independently balanced passes with one global objective."""
        counts = shared_loss_counts(batches, self.loss_fn.count_properties, self.device)
        batch_size = int(counts.pop("_loss_batch_size"))

        def evaluate(batch, *, accumulate):
            label = {
                k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
                for k, v in batch.items()
            }
            label.update(counts)
            if isinstance(self.loss_fn, UncertaintyLoss):
                # Apply the regularizer once for all terms valid across either pass.
                label["_loss_regularizer"] = counts["_loss_world_size"].new_full(
                    (), int(not accumulate)
                )
            output, loss = self._process_batch(label, accumulate=accumulate)
            with torch.no_grad():
                self.train_metrics.update(output, label)
            return loss

        main, extra = batches
        loss = evaluate(main, accumulate=False)
        if self.automatic_optimization:
            # Only the outer backward touches .grad, DDP and the optimizer.
            precision = getattr(self._trainer, "precision_plugin", None)
            loss = parameter_loss(
                loss, self.parameters(), getattr(precision, "scaler", None)
            )
        return loss + evaluate(extra, accumulate=True), batch_size

    def _shared_step(self, batch, prefix):
        meter = getattr(self, f"{prefix}_metrics")
        if prefix == "train" and isinstance(batch, list):
            loss, batch_size = self.split_training_loss(batch)
        elif prefix != "train" and isinstance(batch, list) and self.evaluate_hessian:
            loss, batch_size = evaluate_hessian(self.model, batch, self.loss_fn, meter)
        else:
            if prefix != "train" and self.sync_dist and "source_idx" in batch:
                with torch.no_grad():
                    batch = prepare_tensor_loss_counts(
                        batch, self.loss_fn.count_properties, include_batch_size=True
                    )
            output, loss = self._process_batch(batch, prefix)
            with torch.no_grad():
                meter.update(output, batch)
            # Globally normalized rank contributions must have equal logging weights.
            batch_size = int(batch.get("_loss_batch_size", batch["ptr"].numel() - 1))
        self.log(
            "train/loss_step" if prefix == "train" else f"{prefix}/loss",
            loss.detach(),
            prog_bar=(prefix == "train"),
            batch_size=batch_size,
            on_step=(prefix == "train"),
            on_epoch=(prefix != "train"),
            logger=True,
            sync_dist=self.sync_dist,
            reduce_fx="mean",
        )

        if prefix == "train":
            if self.trainer.loggers:
                self.log_position(on_step=True)
            self.train_loss.update(loss.detach())
            lr = self.optimizers().param_groups[0]["lr"]
            self.log(
                "train/lr",
                lr,
                on_step=True,
                prog_bar=True,
            )

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def on_load_checkpoint(self, checkpoint):
        if getattr(self._trainer, "testing", False):
            self.test_position = checkpoint["epoch"], checkpoint["global_step"]

    def log_position(self, *, on_step):
        # Lightning uses the reserved step key as the logger's horizontal axis.
        epoch, count = self.test_position or (self.current_epoch, self.global_step)
        # The training step is logged before the optimizer increments global_step.
        step = count if on_step else max(0, count - 1)
        if not on_step and self.trainer.is_global_zero:
            logging.info("[Epoch %d | step %d]", epoch, step)
        self.log_dict(
            {"step": step, "epoch": epoch},
            on_step=on_step,
            on_epoch=not on_step,
            sync_dist=not on_step and self.sync_dist,
            batch_size=1,
        )

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ):
        """Keep global norm clipping finite for large coordinate-loss gradients."""
        if (
            gradient_clip_algorithm in (None, "norm")
            and gradient_clip_val is not None
            and gradient_clip_val > 0
        ):
            clip_gradient_norm(
                (p for group in optimizer.param_groups for p in group["params"]),
                gradient_clip_val,
                return_norm=False,
            )
        else:
            super().configure_gradient_clipping(
                optimizer, gradient_clip_val, gradient_clip_algorithm
            )

    def validation_step(self, batch, batch_idx):
        with torch.enable_grad():
            return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        with torch.enable_grad():
            return self._shared_step(batch, "test")

    def report_errors(self, meter):
        """Send the same reduced errors to the console and experiment loggers."""
        metrics = meter.compute()
        if self.trainer.is_global_zero:
            logging.info("%s", meter.format_table(metrics))
        self.log_dict(metrics, on_epoch=True, batch_size=1, sync_dist=self.sync_dist)
        return metrics

    def log_errors(self, prefix):
        metrics = self.report_errors(getattr(self, f"{prefix}_metrics"))
        if prefix == "train":
            self.log(
                "train/loss_epoch",
                self.train_loss.compute(),
                on_epoch=True,
                batch_size=1,
                sync_dist=self.sync_dist,
            )

        if prefix == "val":
            if self.synth_metric is not None:
                weights = {
                    k: v
                    for k, v in self.synth_metric.items()
                    if k != "monitor_metric_name"
                }
                for key in self.val_metrics.keys:
                    for reduction in ("mae", "rmse"):
                        name = f"val/{key}_{reduction}"
                        if name not in metrics:
                            weights.pop(name, None)
                total = sum(weights.values())
                if not total:
                    raise ValueError("No labeled validation targets for synth_metric")
                weights = {k: v / total for k, v in weights.items()}
                synth_metric = sum(metrics[k] * v * 0.001 for k, v in weights.items())
                self.log(
                    f"{prefix}/synth_metric",
                    synth_metric,
                    sync_dist=self.sync_dist,
                    reduce_fx="mean",
                    on_epoch=True,
                    add_dataloader_idx=True,
                )

    def on_train_epoch_end(self):
        self.log_position(on_step=False)
        self.log_errors("train")
        sampler = self.trainer.train_dataloader.sampler
        if not hasattr(sampler, "consumed") or sampler.consumed == len(sampler):
            self.train_loss.reset()
            self.train_metrics.reset()
        if isinstance(self.loss_fn, UncertaintyLoss):
            logging.info("Updated objective: %s", self.loss_fn)

    def configure_callbacks(self):
        from tace.lightning.callbacks import EpochSamplerCallback
        from tace.lightning.datamodule import GraphDataModule

        if not isinstance(self.trainer.datamodule, GraphDataModule):
            return []
        return [EpochSamplerCallback()]

    def on_validation_epoch_start(self):
        if self.trainer.sanity_checking or not self.trainer.is_global_zero:
            return
        from tace.execution.training.policy import execution_path

        path = execution_path(self.model, training=False)
        if self.validation_execution != path:
            logging.info("Validation execution: %s", path)
            self.validation_execution = path

    def validate_isolated_atoms(self):
        """Report reference errors without affecting validation loss or selection."""
        from tace.lightning.datamodule import GraphDataModule

        data = self.trainer.datamodule
        if not isinstance(data, GraphDataModule):
            return
        for name, batch in data.isolated_validation_batches():
            batch = batch.to(self.device)
            with torch.enable_grad():
                output = self.model(self.prediction_inputs(batch, "val"))
            meter = SourceMetrics(f"val/{name}", [], self.val_metrics.properties).to(
                self.device
            )
            meter.update(output, batch)
            self.report_errors(meter)

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            self.val_metrics.reset()
            return
        self.log_position(on_step=False)
        if not self.trainer.is_last_batch and self.train_metrics.update_called:
            self.log_errors("train")
        self.log_errors("val")
        self.val_metrics.reset()
        self.validate_isolated_atoms()

    def on_test_epoch_end(self):
        self.log_position(on_step=False)
        self.log_errors("test")
        self.test_metrics.reset()
        self.test_position = None

    def on_fit_start(self):
        from tace.execution.training.policy import log_training_backend

        log_training_backend(self)
        if self.val_metrics.sources:
            interval = self.trainer.val_check_interval
            logging.info(
                "Validation: %s, sources=%s",
                f"every {interval} batches and at epoch end"
                if isinstance(interval, int)
                else "at epoch end"
                if interval == 1.0
                else f"val_check_interval={interval}",
                ", ".join(self.val_metrics.sources),
            )
        if hasattr(self, "ema") and self.ema is not None:
            self.ema.to(self.device)
        logging.info("Objective: %s", self.loss_fn)

    def setup(self, stage: Union[str, None] = None):
        if self.trainer.world_size > 1:
            self.sync_dist = True
        else:
            self.sync_dist = False

    def update_spectral_state(self, optimizer, args, kwargs):
        """Advance spectral vectors after the complete optimizer update."""
        from tace.models.sigma_reparam import spectral_step

        spectral_step(self.model, optimizer)

    def configure_optimizers(self, *, shard_muon: bool = False):
        """Build the optimizer and attach its scheduler after optional sharding."""
        from tace.training.optimizer import MuonOptimizer

        optimizer_cfg = copy.deepcopy(self.cfg["optimizer"])

        optimizer_target = optimizer_cfg.pop("_target_")

        optimizer_cfg.pop("extra", None)
        optimizer_cfg.pop("params", None)

        module_path, class_name = optimizer_target.rsplit(".", 1)
        module = importlib.import_module(module_path)
        OptimizerClass = getattr(module, class_name)

        use_muon = inspect.isclass(OptimizerClass) and issubclass(
            OptimizerClass, MuonOptimizer
        )
        default_weight_decay = (
            inspect.signature(OptimizerClass).parameters["weight_decay"].default
            if use_muon
            else 0.0
        )
        weight_decay = float(optimizer_cfg.pop("weight_decay", default_weight_decay))
        param_groups = get_optimizer_param_groups(
            self,
            weight_decay,
            use_muon=use_muon,
            muon_mode=optimizer_cfg.get("muon_mode", "slice"),
        )
        if use_muon:
            optimizer = OptimizerClass(
                params=param_groups,
                named_parameters=[
                    (name, p) for name, p in self.named_parameters() if p.requires_grad
                ],
                **optimizer_cfg,
            )
            if shard_muon:
                optimizer = optimizer.shard()
        else:
            optimizer = OptimizerClass(
                params=param_groups,
                **optimizer_cfg,
            )
        from tace.models.sigma_reparam import SigmaReparam

        if any(isinstance(layer, SigmaReparam) for layer in self.model.modules()):
            optimizer.register_step_post_hook(self.update_spectral_state)
        if "scheduler" not in self.cfg:
            return {"optimizer": optimizer}

        scheduler_cfg = copy.deepcopy(self.cfg["scheduler"])

        scheduler_target = scheduler_cfg.pop("_target_")

        scheduler_extra = scheduler_cfg.pop("extra", {})
        scheduler_cfg.pop("optimizer", None)

        monitor = scheduler_extra.get("monitor", "val/loss")
        interval = scheduler_extra.get("interval", "epoch")
        frequency = scheduler_extra.get("frequency", 1)

        module_path, class_name = scheduler_target.rsplit(".", 1)
        module = importlib.import_module(module_path)
        SchedulerClass = getattr(module, class_name)

        scheduler = SchedulerClass(
            optimizer=optimizer,
            **scheduler_cfg,
        )

        if not self.val_metrics.sources:
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": interval,
                    "frequency": frequency,
                },
            }
        else:
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": monitor,
                    "interval": interval,
                    "frequency": frequency,
                },
            }
