################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy
import importlib
import inspect
import logging
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Optional, Union

import lightning as L
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torchmetrics import MetricCollection

from tace.dataset.quantity import get_target_property
from tace.foundations import resolve_model_path
from tace.foundations.u_shift import shift_energy_labels
from tace.models.adapter import TensorModel
from tace.utils.env import (
    DTYPE,
    get_tace_use_dens,
    resolve_device,
    set_tf32,
)
from tace.utils.loss.uncertainty import UncertaintyLoss
from tace.utils.metrics import build_metrics, update_metrics
from tace.utils.precision import (
    configure_model_precision,
    resolve_precision,
    torch_default_dtype,
)

from ..utils.loss.dens import add_gaussian_noise_to_position
from .finetune import apply_finetune, merge_finetune
from .loss_skip import LossSkipController
from .optimizer import clip_gradient_norm, get_optimizer_param_groups
from .torch_model import create_model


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
        self.loss_fn = loss_cls(
            **{k: v for k, v in loss_cfg.items() if k != "_target_"}
        )
        self.loss_property = target_property

        # === Metric ===
        self._create_metrics("train")
        self._create_metrics("val")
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
        test_sets = cfg.get("dataset", {}).get("test_files", [])
        if test_sets is None:
            self.num_test_sets = 0
        elif isinstance(test_sets, (str, Path, Mapping)):
            self.num_test_sets = 1
            self._create_metrics("test_0")
        else:
            self.num_test_sets = len(test_sets)
            for i in range(self.num_test_sets):
                self._create_metrics(f"test_{i}")

        # === Misc ===
        self.no_valid_set = cfg.get("dataset", {}).get("no_valid_set", False)

        self.skip_controller = None
        if cfg["misc"].get("LossSkipController", {}).get("enable", False):
            self.skip_controller = LossSkipController(
                manual_threshold=cfg["misc"]["LossSkipController"]["manual_threshold"],
                start_step=cfg["misc"]["LossSkipController"]["start_step"],
                ema_window=cfg["misc"]["LossSkipController"]["ema_window"],
                multiplier=cfg["misc"]["LossSkipController"]["multiplier"],
                skip_nan=cfg["misc"]["LossSkipController"].get("skip_nan", True),
                skip_large=cfg["misc"]["LossSkipController"].get("skip_large", True),
            )

    def _create_metrics(self, prefix):
        metric_collection = MetricCollection(build_metrics(prefix, self.loss_property))
        setattr(self, f"{prefix}_metrics", metric_collection)

    def _process_batch(self, batch):
        if self.training and hasattr(self.model, "forward_loss"):
            return self.model.forward_loss(batch, self.loss_fn)
        batch = self.model.prepare_property_data(batch)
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

    def _shared_step(self, batch, batch_idx, prefix):

        with torch.no_grad():
            batch = shift_energy_labels(batch)

            if prefix == "train" and get_tace_use_dens() == "1":
                batch = add_gaussian_noise_to_position(copy.copy(batch))

        output, loss = self._process_batch(batch)

        if prefix == "train" and self.skip_controller is not None:
            skip, reason_code, threshold = self.skip_controller.check(
                loss, self.global_step
            )
            if skip:
                if (not dist.is_initialized()) or dist.get_rank() == 0:
                    if reason_code == 1:
                        reason_str = "non-finite"
                    elif reason_code == 2:
                        reason_str = "large"
                    else:
                        reason_str = "unknown"
                    logging.warning(
                        f"[Skip:{reason_str}] "
                        f"epoch={self.current_epoch}, "
                        f"step={self.global_step}, "
                        f"batch={batch_idx}, "
                        f"loss={loss.detach().item():.4f}, "
                        f"threshold={threshold}"
                    )

                zero = torch.zeros((), device=self.device, dtype=loss.dtype)

                for p in self.parameters():
                    if p.grad is not None:
                        if p.grad.requires_grad:
                            p.grad = p.grad.detach()
                        p.grad.zero_()

                for p in self.parameters():
                    if p.requires_grad:
                        zero = zero + p.sum() * 0.0
                loss = zero
                output = {
                    k: torch.zeros_like(v) if torch.is_tensor(v) else v
                    for k, v in output.items()
                }

        self.log(
            f"{prefix}/loss",
            loss.detach(),
            prog_bar=(prefix == "train"),
            batch_size=batch["ptr"].numel() - 1,
            on_step=(prefix == "train"),
            on_epoch=True,
            logger=True,
            sync_dist=self.sync_dist,
            reduce_fx="mean",
        )

        if prefix == "train":
            lr = self.optimizers().param_groups[0]["lr"]
            self.log(
                "train/lr",
                lr,
                on_step=True,
                prog_bar=True,
            )

        metrics = getattr(self, f"{prefix}_metrics")
        with torch.no_grad():
            update_metrics(metrics, prefix, output, batch, self.loss_property)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._shared_step(batch, batch_idx, "train")
        return loss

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
            output = self._shared_step(batch, batch_idx, "val")
        return output

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        with torch.enable_grad():
            output = self._shared_step(batch, batch_idx, f"test_{dataloader_idx}")
        return output

    def on_epoch_end(self, prefix):
        metrics = getattr(self, f"{prefix}_metrics").compute()
        for name, metric in metrics.items():
            self.log(
                name,
                metric,
                sync_dist=self.sync_dist,
                reduce_fx="mean",
                on_epoch=True,
                add_dataloader_idx=True,
            )

        if prefix == "val":
            if self.synth_metric is not None:
                synth_metric = sum(
                    [
                        metrics[k] * v * 0.001
                        for k, v in self.synth_metric.items()
                        if k != "monitor_metric_name"
                    ]
                )
                self.log(
                    f"{prefix}/synth_metric",
                    synth_metric,
                    sync_dist=self.sync_dist,
                    reduce_fx="mean",
                    on_epoch=True,
                    add_dataloader_idx=True,
                )
        getattr(self, f"{prefix}_metrics").reset()

    def on_train_epoch_end(self):
        self.on_epoch_end("train")
        if isinstance(self.loss_fn, UncertaintyLoss):
            with torch.no_grad():
                logging.info("")
                for k, v in self.loss_fn.log_sigmas.items():
                    logging.info(
                        f"{k}: weight(log_sigma)|{0.5 * torch.exp(-v).item():.3f}({v.item():.3f})"
                    )

    def configure_callbacks(self):
        sampler_options = self.cfg.get("dataset", {}).get("epoch_sampler") or {}
        if sampler_options.get("epoch_size") is not None:
            from tace.utils.callbacks import EpochSamplerCallback

            return [EpochSamplerCallback()]
        return []

    def on_validation_epoch_end(self):
        self.on_epoch_end("val")

    def on_test_epoch_end(self):
        logging.info("The error is 1000 times")
        for i in range(self.num_test_sets):
            metrics = getattr(self, f"test_{i}_metrics").compute()
            for name, metric in metrics.items():
                self.log(
                    name,
                    metric,
                    sync_dist=self.sync_dist,
                    reduce_fx="mean",
                    on_epoch=True,
                    add_dataloader_idx=True,
                )
                logging.info(f"{name}: {metric.item():.6f}")
            getattr(self, f"test_{i}_metrics").reset()
            logging.info("═" * 50 + "\n")

    def on_fit_start(self):
        from tace.execution.training.policy import log_training_backend

        log_training_backend(self.model, self.trainer)
        if hasattr(self, "ema") and self.ema is not None:
            self.ema.to(self.device)
        if isinstance(self.loss_fn, UncertaintyLoss):
            with torch.no_grad():
                logging.info("")
                for k, v in self.loss_fn.log_sigmas.items():
                    logging.info(
                        f"{k}: weight(log_sigma)|{0.5 * torch.exp(-v).item():.3f}({v.item():.3f})"
                    )

    def setup(self, stage: Union[str, None] = None):
        if self.trainer.world_size > 1:
            self.sync_dist = True
        else:
            self.sync_dist = False

    def update_spectral_state(self, optimizer, args, kwargs):
        """Advance spectral vectors after the complete optimizer update."""
        from tace.models.sigma_reparam import update_sigma_reparam

        update_sigma_reparam(self.model)

    def configure_optimizers(self, *, shard_muon: bool = False):
        """Build the optimizer and attach its scheduler after optional sharding."""
        from tace.utils.optimizer import HybridMuonOptimizer

        optimizer_cfg = copy.deepcopy(self.cfg["optimizer"])

        optimizer_target = optimizer_cfg.pop("_target_")

        optimizer_cfg.pop("extra", None)
        optimizer_cfg.pop("params", None)

        module_path, class_name = optimizer_target.rsplit(".", 1)
        module = importlib.import_module(module_path)
        OptimizerClass = getattr(module, class_name)

        hybrid_muon = inspect.isclass(OptimizerClass) and issubclass(
            OptimizerClass, HybridMuonOptimizer
        )
        default_weight_decay = (
            inspect.signature(OptimizerClass).parameters["weight_decay"].default
            if hybrid_muon
            else 0.0
        )
        weight_decay = float(optimizer_cfg.pop("weight_decay", default_weight_decay))
        param_groups = get_optimizer_param_groups(
            self,
            weight_decay,
            use_muon=hybrid_muon,
            muon_mode=optimizer_cfg.get("muon_mode", "slice"),
        )
        if hybrid_muon:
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

        if getattr(self, "no_valid_set", False):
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

    @classmethod
    def load_from_checkpoint(
        cls,
        ckpt_path: str,
        map_location: str = "cpu",
        strict: Optional[bool] = True,
        use_ema: Union[int, bool] = 1,
        dtype: Optional[torch.dtype] = None,
        enable_compile: bool | None = None,
    ) -> Any:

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
                saved_radial_config(cfg["model"]["config"], state_dict),
                statistics,
                target_property,
                embedding_property=None,
                state_dict=state_dict,
                enable_compile=enable_compile,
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
            parameters = set(dict(model.named_parameters()))
            from tace.models.linear import IrrepLinear

            parameters.update(
                f"{name}.weight" if name else "weight"
                for name, module in model.named_modules()
                if isinstance(module, IrrepLinear) and module.internal_weights
            )
            # Use checkpoint order before splitting legacy O(3) matrices.
            ema_state = dict(state_dict)
            names = (name for name in state_dict if name in parameters)
            for name, value in zip(names, ema_params, strict=True):
                if state_dict[name].shape != value.shape:
                    raise ValueError(f"EMA parameter shape mismatch for {name}")
                ema_state[name] = value
            _load_model_state_dict(
                model,
                ema_state,
                strict=strict,
                rebuild_constants=model_dtype != checkpoint_dtype,
            )

            from tace.models.sigma_reparam import SigmaReparam, update_sigma_reparam

            update_sigma_reparam(model, SigmaReparam.initial_iterations)

        return configure_model_precision(model, model_dtype, device=map_location)


def saved_radial_config(config, state):
    """Restore the selector and spectral cutoff of a pre-SPB state dictionary."""
    radial = config.get("radial_basis", {})
    if radial.get("radial_basis") != "physical_basis":
        return config
    radial = {**radial, "radial_basis": "spb"}
    if radial.get("num_radial_basis") is None and radial.get("max_eigenvalue") is None:
        from tace.models.physical_basis import space_spectrum

        # Historical default thresholds differed. Use the actual number of
        # Fourier rows in the saved model instead of today's default.
        key = next(
            k
            for k in state
            if k.endswith(".representation.radial_basis.radial_fn.coefficients")
        )
        coefficients = state[key]
        n = coefficients.shape[0] if coefficients.ndim == 2 else coefficients.shape[-1]
        spectrum = space_spectrum().E_ln[: config["lmax"] + 1].flatten()
        spectrum.partition(n - 1)
        radial["max_eigenvalue"] = float(spectrum[n - 1])
    return {**config, "radial_basis": radial}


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
    conv_weights: str | Path | dict | None = None,
    enable_compile: bool | None = None,
    **kwargs: Any,
) -> TensorModel:
    """Load a model file, a registered foundation model, or a model instance.

    Foundation model names are downloaded and cached automatically. File paths
    support ``.pt``, ``.pth``, ``.ckpt``, and ``.pt2`` packages.
    Loading does not change the default PyTorch dtype. Inference uses eager
    EQX operators by default. Set ``enable_compile=True`` to compile predictions.
    When rebuilding TACE from saved weights, only current model options are
    applied over the defaults. ``strict`` controls state dictionary loading.

    Pass ``conv_weights="spline"``, ``"sample"``, or a YAML path to prepare
    spatial radial heads for inference from an eager checkpoint.
    """
    set_tf32(matmul=matmul)
    if device is not None or not isinstance(model, torch.nn.Module):
        device = resolve_device(device)
    try:
        requested_dtype = DTYPE[dtype]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unsupported model dtype: {dtype!r}") from exc
    is_aoti = False
    if isinstance(model, (str, Path)):
        model_path = resolve_model_path(model)
        suffix = model_path.suffix.lower()
        if suffix == ".ckpt":
            model = LightningWrapperModel.load_from_checkpoint(
                model_path,
                map_location=device,
                strict=strict,
                use_ema=use_ema,
                dtype=requested_dtype,
                enable_compile=enable_compile,
            )
        elif suffix == ".pt2":
            from tace.execution.compile import load_aotinductor

            model = load_aotinductor(model_path, device)
            is_aoti = True
        elif suffix in (".pt", ".pth"):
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
                    "Unsupported .pt/.pth TACE model format. Expected a TACE "
                    "state_dict package or a serialized torch.nn.Module."
                )
        else:
            raise ValueError("Model path must end with .ckpt, .pt2, .pt or .pth")
    elif isinstance(model, torch.nn.Module):
        is_aoti = hasattr(model, "compiled_model") and hasattr(model, "compile_device")
    else:
        raise TypeError(
            "Model must be a file path, foundation model name, or torch.nn.Module"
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
    if is_aoti and target_dtype != model_dtype:
        raise ValueError(
            f"AOTI package dtype is fixed to {model_dtype}; "
            f"requested {target_dtype}. Re-export the package with the target dtype."
        )

    packed_heads = model.get("conv_weights") if isinstance(model, dict) else None
    prepared = packed_heads is not None or (
        isinstance(model, torch.nn.Module)
        and any(hasattr(layer, "conv_weights") for layer in model.modules())
    )
    if prepared and (target_dtype != model_dtype or conv_weights is not None):
        raise ValueError(
            "Change conv_weights or dtype on the original eager checkpoint."
        )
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
                model_config=saved_radial_config(model["cfg"], state_dict),
                statistics=model["statistics"],
                target_property=model["target_property"],
                embedding_property=model["embedding_property"],
                state_dict=state_dict,
                enable_compile=enable_compile,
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

    if is_aoti:
        model = model.to(device=device)
    else:
        model = configure_model_precision(model, target_dtype, device=device)

    if target_property:
        model.reset_target_property(target_property)

    if packed_heads is not None:
        from tace.models.conv_weights import restore_conv_weights

        restore_conv_weights(model, packed_heads)
    if conv_weights is not None:
        from tace.models.conv_weights import prepare_conv_weights

        prepare_conv_weights(model, conv_weights)
    elif not is_aoti and not prepared and enable_compile is not False:
        from tace.execution.inference import prepare_inference

        model = prepare_inference(model, enable_compile=enable_compile)
    return model


def convert_cgtp(model: TensorModel, implementation: str = "auto") -> TensorModel:
    """Copy a model with an equivalent spherical, aligned-frame, or Cartesian CGTP.

    Parameters
    ----------
    model : TensorModel
        Eager TACE model, for example returned by ``load_tace``.
    implementation : {"auto", "o2", "o3", "co3"}, optional
        By default, switch spherical interactions to aligned-frame ones and
        other CGTP implementations to spherical ones. Select ``"o2"`` or
        ``"o3"`` to convert all CGTP
        interactions to aligned-frame or spherical tensor products. Select
        ``"co3"`` for Cartesian ICTD contractions with spherical products.

    Returns
    -------
    TensorModel
        Independent model with the same learned parameters, dtype, device,
        and training mode. The original model is unchanged.

    Notes
    -----
    Only ``cgtp``, ``o2_cgtp``, and ``co3`` interactions are converted. Their paths,
    weights, and normalization are identical; outputs and derivatives agree
    up to floating-point roundoff. Other interaction types are unchanged.
    Recreate any optimizer for the returned model before further training.
    """
    from tace.models.spherical.inter import (
        O2CgtpInteraction,
        O3CgtpInteraction,
        O3IctdInteraction,
    )

    if implementation not in ("auto", "o2", "o3", "co3"):
        raise ValueError("implementation must be 'auto', 'o2', 'o3' or 'co3'.")
    if not isinstance(model, TensorModel):
        raise TypeError(
            "Conversion requires an eager TensorModel; use load_tace first."
        )
    config = copy.deepcopy(model.readout_fn.model_config)
    interactions = model.readout_fn.representation.interactions
    types = config["atomic_basis"]["type"]
    types = [types] * len(interactions) if isinstance(types, str) else list(types)
    selected = [
        index
        for index, interaction in enumerate(interactions)
        if type(interaction)
        in (
            O3CgtpInteraction,
            O2CgtpInteraction,
            O3IctdInteraction,
        )
    ]
    if not selected:
        raise ValueError(
            "The model has no cgtp, o2_cgtp or co3 interactions to convert."
        )
    for index in selected:
        to_o2 = (
            type(interactions[index]) is O3CgtpInteraction
            if implementation == "auto"
            else implementation == "o2"
        )
        types[index] = (
            "co3" if implementation == "co3" else "o2_cgtp" if to_o2 else "cgtp"
        )
    config["atomic_basis"]["type"] = types
    config["target_property"] = model.get_target_property()
    config["embedding_property"] = model.get_embedding_property()
    source_state = model.state_dict()
    with (
        torch.random.fork_rng(devices=[]),
        torch_default_dtype(model.get_model_dtype()),
    ):
        converted = create_model(
            config,
            model.readout_fn.statistics,
            config["target_property"],
            config["embedding_property"],
            state_dict=source_state,
        )
    configure_model_precision(
        converted, model.get_model_dtype(), device=model.readout_fn.cutoff.device
    )
    parameters = dict(model.named_parameters())
    converted_parameters = dict(converted.named_parameters())
    if parameters.keys() != converted_parameters.keys() or any(
        parameters[name].shape != parameter.shape
        for name, parameter in converted_parameters.items()
    ):
        raise ValueError(
            "CGTP conversion must preserve all parameter names and shapes."
        )

    # Reuse matching state and retain freshly constructed implementation-specific buffers.
    converted_state = converted.state_dict()
    for name, value in source_state.items():
        if name.endswith(".block_weights") or (
            name in converted_state and converted_state[name].shape == value.shape
        ):
            converted_state[name] = value
    converted.load_state_dict(converted_state, strict=True)
    for name, parameter in converted_parameters.items():
        parameter.requires_grad_(parameters[name].requires_grad)
    converted.train(model.training)
    converted.reset_fidelity_idx(model.get_fidelity_idx())
    converted._set_lammps_mliap(model.lmp)
    converted.retain_graph = model.retain_graph
    converted.create_graph = model.create_graph
    return converted


def export_tace(
    model: torch.nn.Module,
    name: str,
) -> None:
    from tace.models.conv_weights import radial_owners

    packed_heads = (
        {
            name: owner.conv_weights.pack()
            for name, _, owner, _ in radial_owners(model)
            if hasattr(owner, "conv_weights")
        }
        if any(hasattr(layer, "conv_weights") for layer in model.modules())
        else {}
    )
    state = model.state_dict()
    if packed_heads:
        state = {name: v for name, v in state.items() if ".conv_weights." not in name}
    torch.save(
        {
            "state_dict": state,
            **(
                {"finetune": model.finetune_config}
                if hasattr(model, "finetune_config")
                else {}
            ),
            **({"conv_weights": packed_heads} if packed_heads else {}),
            "cfg": model.readout_fn.model_config,
            "target_property": model.get_target_property(),
            "embedding_property": model.get_embedding_property(),
            "statistics": model.readout_fn.statistics,
            "dtype": {"model": str(model.get_model_dtype()).removeprefix("torch.")},
        },
        name if name.endswith(".pt") else name + ".pt",
    )


def finetune(cfg: Dict) -> torch.nn.Module:
    dtype = resolve_precision(cfg, training=True).torch_dtype
    model = load_tace(
        cfg["finetune_from_model"],
        device="cpu",
        strict=True,
        use_ema=True,
        dtype=dtype,
    )

    if hasattr(model, "compiled_model") or any(
        hasattr(layer, "conv_weights") for layer in model.modules()
    ):
        raise ValueError("Fine-tuning requires the original eager model weights.")
    merge_finetune(model)
    return apply_finetune(model.train(), cfg.get("finetune"))
