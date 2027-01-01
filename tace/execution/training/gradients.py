################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch
from torch.autograd.function import once_differentiable


class ParameterLoss(torch.autograd.Function):
    """Attach precomputed first parameter derivatives to a scalar loss."""

    @staticmethod
    def forward(ctx, loss, gradients, *parameters):
        ctx.save_for_backward(*gradients)
        return loss.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        # Multiplication gives each parameter independent storage even if the
        # compiler shared outputs. It also applies Lightning's loss scaling.
        gradients = ctx.saved_tensors
        result = [None] * len(gradients)
        groups = {}
        for i, gradient in enumerate(gradients):
            if gradient is not None:
                groups.setdefault((gradient.device, gradient.dtype), []).append(i)
        for (device, dtype), indices in groups.items():
            values = torch._foreach_mul(
                [gradients[i] for i in indices], scale.to(device=device, dtype=dtype)
            )
            for i, value in zip(indices, values):
                result[i] = value
        return None, None, *result


def parameter_loss(loss, parameters, scaler=None):
    """Release the forward graph while deferring gradient accumulation to Lightning."""
    if not loss.requires_grad:
        return loss
    parameters = tuple(p for p in parameters if p.requires_grad)
    # FP16 needs scaling inside this backward, not only at the final optimizer step.
    scale = scaler.scale(loss.new_ones(())) if scaler is not None else None
    scaled = loss if scale is None else loss * scale
    grads = torch.autograd.grad(scaled, parameters, allow_unused=True)
    used = [(p, g) for p, g in zip(parameters, grads, strict=True) if g is not None]
    if not used:
        return loss.detach()
    owners, gradients = zip(*used)
    result = ParameterLoss.apply(scaled.detach(), gradients, *owners)
    return result if scale is None else result / scale
