################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch

from .common import apply_element_weights
from .registry import register_free_forces, register_loss


@register_loss
def huber_conditional_forces(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    huber_delta: float = 0.01,
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    pred_forces = pred["forces"]
    label_forces = label["forces"]
    norms = torch.linalg.vector_norm(label_forces, dim=-1, keepdim=True)
    factor = torch.where(
        norms < 100,
        1.0,
        torch.where(norms < 200, 0.7, torch.where(norms < 300, 0.4, 0.1)),
    )
    delta = huber_delta * factor.to(label_forces.dtype)
    weight = (label["entropy"] * label["forces_weight"])[label["batch"]].unsqueeze(-1)
    error = ((pred_forces - label_forces) * weight).abs()
    quadratic = torch.minimum(error, delta)
    se = quadratic * (error - 0.5 * quadratic)
    return torch.mean(apply_element_weights(se, label, element_weights))


huber_conditional_free_forces = register_free_forces(huber_conditional_forces)


@register_loss
def mse_curl_direct_forces(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Penalize one sampled antisymmetric entry of the force Jacobian."""
    forces = pred["direct_forces"].reshape(-1)
    positions = label["positions"]
    if not positions.requires_grad:
        raise RuntimeError(
            "positions must have requires_grad=True before model forward."
        )

    def partial(i, j):
        (row,) = torch.autograd.grad(forces[i], positions, create_graph=True)
        return row.reshape(-1)[j].squeeze(0).double()

    a = torch.randint(forces.numel(), (1,), device=forces.device)
    b = torch.randint(positions.numel(), (1,), device=forces.device)
    return (partial(a, b) - partial(b, a)).square()
