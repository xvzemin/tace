################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch

from equivariantx.nn import IrrepSigmaReparam, SigmaReparam
from equivariantx.nn.linear import LinearWeights, TensorProductWeights


def enable_sigma_reparam(model):
    """Add unit-initialized spectral scales to TACE maps outside readouts."""
    from .linear import (
        e3nnElementLinear,
        e3nnLinear,
        e3nnMoEElementLinear,
        mlpLinear,
        raw_linear_weights,
        torchLinear,
    )
    from .spherical.base import ReadOut
    from .spherical.readout import DirectHessianReadout, EdgeReadOut

    excluded = {
        id(child)
        for layer in model.modules()
        if isinstance(layer, (ReadOut, DirectHessianReadout, EdgeReadOut))
        for child in layer.modules()
    }
    for layer in tuple(model.modules()):
        if id(layer) in excluded or hasattr(layer, "sigma_reparam"):
            continue
        if (
            isinstance(layer, TensorProductWeights)
            and layer.internal_weights
            and any(layer.channel_maps)
        ):
            layer.sigma_reparam = torch.nn.ModuleList(
                SigmaReparam(w) if coupled and w.numel() else None
                for w, coupled in zip(layer.weight, layer.channel_maps)
            )
        elif type(layer) in (torchLinear, mlpLinear):
            layer.sigma_reparam = SigmaReparam(layer.raw_weight() * layer.alpha)
        elif (
            type(layer) in (e3nnLinear, e3nnElementLinear, e3nnMoEElementLinear)
            and layer.weight is not None
        ):
            layer.sigma_reparam = IrrepSigmaReparam(
                layer.linear, raw_linear_weights(layer)
            )
        elif (
            isinstance(layer, LinearWeights)
            and layer.internal_weights
            and layer.weight_numel
        ):
            layer.sigma_reparam = IrrepSigmaReparam(
                layer, layer.channel_matrices(layer.weight)
            )
    for layer in model.modules():
        config = getattr(layer, "model_config", None)
        if isinstance(config, dict):
            config["sigma_reparam"] = True
    return model


@torch.no_grad()
def update_sigma_reparam(model, iterations=1):
    """Update spectral buffers once after an optimizer step or an EMA swap."""
    from .linear import raw_linear_weights

    for layer in model.modules():
        reparam = getattr(layer, "sigma_reparam", None)
        if isinstance(layer, TensorProductWeights) and reparam is not None:
            for scale, weight in zip(reparam, layer.weight):
                if scale is not None:
                    scale.update(weight, iterations)
        elif isinstance(reparam, SigmaReparam):
            reparam.update(layer.raw_weight() * layer.alpha, iterations)
        elif isinstance(reparam, IrrepSigmaReparam):
            weights = (
                raw_linear_weights(layer)
                if hasattr(layer, "linear")
                else layer.channel_matrices(layer.weight)
            )
            reparam.update(weights, iterations)


@torch.no_grad()
def fold_sigma_reparam(model):
    """Fold spectral scales into ordinary weights for inference, in place."""
    from .linear import linear_weights, merge_lora

    for layer in tuple(model.modules()):
        reparam = getattr(layer, "sigma_reparam", None)
        if isinstance(layer, TensorProductWeights) and reparam is not None:
            for scale, weight in zip(reparam, layer.weight):
                if scale is not None:
                    weight.copy_(scale(weight))
            del layer.sigma_reparam
        elif isinstance(reparam, (SigmaReparam, IrrepSigmaReparam)):
            if hasattr(layer, "lora_A"):
                merge_lora(layer)
            if isinstance(reparam, SigmaReparam):
                layer.weight.mul_(
                    reparam.factor(layer.weight * layer.alpha)[..., None, None]
                )
            else:
                parameters = (
                    layer.weight
                    if hasattr(layer, "linear")
                    else layer.channel_matrices(layer.weight)
                )
                weights = (
                    linear_weights(layer)
                    if hasattr(layer, "linear")
                    else reparam(parameters)
                )
                if getattr(layer, "f_in", None) is not None and isinstance(
                    layer.weight, torch.Tensor
                ):
                    layer.weight.copy_(layer.get_weights(weights, layer.weight))
                else:
                    for parameter, value in zip(parameters, weights):
                        parameter.copy_(value)
            del layer.sigma_reparam
        config = getattr(layer, "model_config", None)
        if isinstance(config, dict) and config.get("sigma_reparam"):
            config["sigma_reparam"] = False
        cache = getattr(layer, "_compiled_cache", None)
        if isinstance(cache, dict):
            cache.clear()
    return model
