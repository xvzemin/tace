################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy
import logging
import math
from collections.abc import Mapping
from fnmatch import fnmatchcase
from pathlib import Path

import torch
import yaml

from equivariantx.nn import DoRAFT, LoRAFT
from equivariantx.nn.finetune import AdaptableWeights, has_adapter
from tace.dataset.quantity import get_target_property


class FullFT:
    """Train the original parameters of a selected module."""

    @staticmethod
    def apply(module, frozen):
        for parameter in module.parameters():
            if id(parameter) not in frozen:
                parameter.requires_grad_(True)


class FreezeFT:
    """Exclude modules or parameter names from any fine-tuning method."""

    @staticmethod
    def select(owners, patterns):
        if (
            not isinstance(patterns, list)
            or not patterns
            or not all(isinstance(pattern, str) and pattern for pattern in patterns)
        ):
            raise ValueError("parameters must be a non-empty list of name patterns.")
        matches = set()
        for pattern in patterns:
            selected = {
                id(param)
                for module in owners
                for name, param in module.named_parameters(remove_duplicate=False)
                if fnmatchcase(name, pattern)
            }
            if not selected:
                raise ValueError(f"No parameters matched freeze pattern {pattern!r}.")
            matches.update(selected)
        return matches


METHODS = {"full": FullFT, "freeze": FreezeFT, "lora": LoRAFT, "dora": DoRAFT}
FINETUNE_CONFIG = Path("finetune_config.yaml")

DEFAULT_FINETUNE = {"rules": [{"target": "*", "type": "full"}]}

LAYER_TARGETS = {
    "interaction": "interactions",
    "product": "products",
    "edge_update": "edge_updates",
}


def load_finetune_config(directory=Path(".")):
    """Read the training directory's plan, or fine-tune the full model."""
    path = directory / FINETUNE_CONFIG
    if path.exists():
        return resolve_finetune(path), str(path)
    return resolve_finetune(None), "FullFT (default)"


def resolve_finetune(config):
    if isinstance(config, (str, Path)):
        config = yaml.safe_load(Path(config).expanduser().read_text(encoding="utf-8"))
        if not config:
            raise ValueError("Empty fine-tuning configuration.")
    if config is None:
        return copy.deepcopy(DEFAULT_FINETUNE)
    if not isinstance(config, Mapping) or not config:
        raise ValueError("finetune must be a method mapping or a list under rules.")
    if "rules" not in config:
        return {"rules": [{"target": "*", **config}]}
    if (
        set(config) != {"rules"}
        or not isinstance(config["rules"], list)
        or not config["rules"]
    ):
        raise ValueError("Specify either one method or a non-empty list of rules.")
    return copy.deepcopy(config)


def targets(model, target, layers):
    root = model._modules.get("readout_fn", model)
    if layers is not None and target not in LAYER_TARGETS:
        raise ValueError(f"layers is not supported for {target!r}.")
    if target == "*":
        yield "", model
    elif target in LAYER_TARGETS:
        name = LAYER_TARGETS[target]
        blocks = getattr(getattr(root, "representation", None), name, None)
        if blocks is None:
            return
        if layers is None:
            layers = range(len(blocks))
        elif (
            not isinstance(layers, list)
            or any(type(i) is not int or not 0 <= i < len(blocks) for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError(f"Invalid layers for {target!r}: {layers}.")
        for index in layers:
            yield f"representation.{name}.{index}", blocks[index]
    elif target in ("node_embedding", "edge_embedding"):
        module = getattr(getattr(root, "representation", None), target, None)
        if module is not None:
            yield f"representation.{target}", module
    elif target == "readout":
        for name, module in root.named_children():
            if "readout" in name:
                yield name, module
    else:
        for name, module in root.named_modules(remove_duplicate=False):
            if fnmatchcase(name, target):
                yield name, module


def finetune_summary(model):
    """Show the active rules and trainable counts relative to the base weights."""

    def counts(module):
        trained = base = 0
        for name, param in module.named_parameters():
            if param.requires_grad:
                trained += param.numel()
            if "ft_adapters" not in name.split("."):
                base += param.numel()
        return trained, base

    lines = [
        yaml.safe_dump(model.finetune_config, sort_keys=False).rstrip(),
        f"{'Module':42} {'Trainable':>14} {'Base':>14}",
    ]
    for target in ("node_embedding", "edge_embedding", *LAYER_TARGETS, "readout"):
        for name, layer in targets(model, target, None):
            trained, base = counts(layer)
            lines.append(f"{name:42} {trained:14,d} {base:14,d}")
    trained, base = counts(model)
    lines.append(
        f"Trainable parameters: {trained:,} / {base:,} base ({trained / base:.2%})"
    )
    return "\n".join(lines)


def adapter_options(rule):
    rank = rule.get("rank", 4)
    alpha = rule.get("alpha", rank)
    if type(rank) is not int or rank < 1:
        raise ValueError("rank must be a positive integer.")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive.")
    sharing = {
        key: rule.get(key, default)
        for key, default in (("element_aware", False), ("expert_aware", True))
    }
    if not all(type(v) is bool for v in sharing.values()):
        raise ValueError("element_aware and expert_aware must be boolean.")
    return dict(rank=rank, alpha=alpha, **sharing)


def build_finetune_plan(model, config=None):
    """Resolve fine-tuning rules without changing the model.

    Parameters
    ----------
    model : torch.nn.Module
        Eager model with its original parameter storage.
    config : dict or path, optional
        Method or target rules. Defaults to full fine-tuning.

    Returns
    -------
    list
        Method, options and selected weight owners for each rule.
    """
    plan = []
    claimed = {}
    for rule in resolve_finetune(config)["rules"]:
        if not isinstance(rule, Mapping) or not isinstance(
            rule.get("target", "*"), str
        ):
            raise ValueError("Each fine-tuning rule requires a target.")
        target = rule.get("target", "*")
        if not target:
            raise ValueError("A fine-tuning target cannot be empty.")
        kind = rule.get("type")
        method = METHODS.get(kind) if isinstance(kind, str) else None
        if method is None:
            raise ValueError(f"Unknown fine-tuning type: {rule.get('type')!r}.")
        if method is FreezeFT:
            options = {"parameters": rule.get("parameters", ["*"])}
        elif method is FullFT:
            options = {}
        else:
            options = adapter_options(rule)
        extra = set(rule) - {"type", "target", "layers"} - options.keys()
        if extra:
            raise ValueError(f"Unsupported fine-tuning options: {sorted(extra)}.")
        owners = {}
        for name, block in targets(model, target, rule.get("layers")):
            if method in (FullFT, FreezeFT):
                owners[block] = name
                continue
            for path, layer in block.named_modules():
                if not isinstance(layer, AdaptableWeights) or not getattr(
                    layer, "internal_weights", True
                ):
                    continue
                if any(w.ndim >= 2 and w.numel() for w in layer.base_matrices()):
                    owners[layer] = ".".join(filter(None, (name, path)))
        if method is FreezeFT:
            if not owners:
                raise ValueError(f"Unknown freeze target {target!r}.")
            plan.append((method, options, owners))
            continue
        selected = {}
        for owner, name in owners.items():
            for param in owner.parameters():
                if not param.requires_grad:
                    continue
                if id(param) in claimed:
                    raise ValueError(
                        f"Conflicting fine-tuning rules: {claimed[id(param)]!r} and {target!r}."
                    )
                if method is not FullFT and id(param) in selected:
                    raise ValueError(
                        f"Shared weight has multiple adapter owners: {name}."
                    )
                selected[id(param)] = target
        if not selected:
            raise ValueError(
                f"No eligible parameters for {target!r} with {rule['type']}."
            )
        claimed.update(selected)
        plan.append((method, options, owners))
    if all(method is FreezeFT for method, _, _ in plan):
        plan.insert(0, (FullFT, {}, {model: ""}))
    return plan


def apply_finetune(model, config=None):
    """Apply a fine-tuning plan in place before optimizer construction.

    Parameters
    ----------
    model : torch.nn.Module
        Eager model to fine-tune.
    config : dict or path, optional
        Method or target rules. Unselected parameters are frozen.

    Returns
    -------
    torch.nn.Module
        Model with the selected parameters and adapters enabled.
    """
    config = resolve_finetune(config)
    if hasattr(model, "finetune_config"):
        if config != model.finetune_config:
            raise ValueError(
                "Merge existing fine-tuning weights before changing the plan."
            )
        return model
    if any(has_adapter(layer) for layer in model.modules()):
        raise ValueError("Merge existing adapters before applying a fine-tuning plan.")
    plan = build_finetune_plan(model, config)
    original = {name for name, p in model.named_parameters() if not p.requires_grad}
    frozen = {id(p) for p in model.parameters() if not p.requires_grad}
    try:
        model.requires_grad_(False)
        for method, options, owners in plan:
            if method is FreezeFT:
                continue
            for layer in owners:
                if method is FullFT:
                    method.apply(layer, frozen)
                else:
                    shared_axes = ()
                    if hasattr(layer, "num_elements") and not options["element_aware"]:
                        shared_axes += (0,)
                    if hasattr(layer, "num_experts") and not options["expert_aware"]:
                        shared_axes += (1,)
                    layer.add_adapter(
                        method,
                        options["rank"],
                        options["alpha"],
                        shared_axes=shared_axes,
                    )
            logging.info("%s: %d modules", method.__name__, len(owners))
        for method, options, owners in plan:
            if method is FreezeFT:
                frozen.update(method.select(owners, options["parameters"]))
        # Freezing a base matrix also disables its update, including after merge.
        for layer in tuple(model.modules()):
            if not has_adapter(layer):
                continue
            weights = layer.weight
            for i in range(len(layer.ft_adapters)):
                weight = (
                    weights[i]
                    if isinstance(weights, torch.nn.ParameterList)
                    else weights
                )
                if id(weight) in frozen:
                    layer.ft_adapters[i] = None
            if not any(layer.ft_adapters):
                del layer.ft_adapters
        for param in model.parameters():
            if id(param) in frozen:
                param.requires_grad_(False)
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError("Fine-tuning plan leaves no trainable parameters.")
    except Exception:
        for layer in tuple(model.modules()):
            if has_adapter(layer):
                del layer.ft_adapters
        for name, param in model.named_parameters():
            param.requires_grad_(name not in original)
        raise
    model.finetune_frozen = original
    model.finetune_config = config
    if hasattr(model, "_compiled_cache"):
        model._compiled_cache.clear()
    return model


def merge_finetune(model):
    """Merge active adapters into the original weight storage in place.

    Parameters
    ----------
    model : torch.nn.Module
        Model returned by ``apply_finetune``.

    Returns
    -------
    torch.nn.Module
        Model with ordinary weights and no adapters.
    """
    for layer in tuple(model.modules()):
        if has_adapter(layer):
            layer.merge_adapter()
    if hasattr(model, "finetune_config"):
        frozen = set(model.finetune_frozen)
        for name, param in model.named_parameters():
            param.requires_grad_(name not in frozen)
        del model.finetune_config, model.finetune_frozen
        if hasattr(model, "_compiled_cache"):
            model._compiled_cache.clear()
    return model


def finetune(cfg: dict) -> torch.nn.Module:
    """Load eager weights and apply the configured fine-tuning plan."""
    from tace import load_tace
    from tace.utils.precision import resolve_precision

    dtype = resolve_precision(cfg, training=True).torch_dtype
    model = load_tace(
        cfg["finetune_from_model"],
        device="cpu",
        strict=True,
        use_ema=True,
        execution="eager",
        dtype=dtype,
    )

    if hasattr(model, "compiled_model"):
        raise ValueError("Fine-tuning requires the original eager model weights.")
    if cfg.get("loss") and "hessian" in get_target_property(cfg):
        # A conservative Hessian adds no learned readout. Persist the derivative
        # target so a resumed fit builds the same model from the checkpoint.
        targets = list(model.readout_fn.target_property)
        if "energy" not in targets:
            raise ValueError(
                "Conservative Hessian fine-tuning requires an energy model."
            )
        model.reset_target_property([*targets, "hessian"])
        model.readout_fn.model_config["target_property"] = (
            model.readout_fn.target_property
        )
    merge_finetune(model)
    return apply_finetune(model.train(), cfg.get("finetune"))
