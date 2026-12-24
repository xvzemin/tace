################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch

from .common import apply_element_weights
from .registry import register_loss


@register_loss
def conditional_huber_forces(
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


# TODO
@register_loss
def mse_direct_forces_curl(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:

    num_pairs = 1
    forces = pred["direct_forces"]
    positions = label["positions"]

    if not positions.requires_grad:
        raise RuntimeError(
            "positions must have requires_grad=True before model forward."
        )

    F_flat = forces.reshape(-1)
    R_dim = positions.numel()

    losses = []

    for _ in range(num_pairs):
        a = torch.randint(0, F_flat.numel(), (1,), device=F_flat.device).item()
        b = torch.randint(0, R_dim, (1,), device=F_flat.device).item()

        grad_a = torch.autograd.grad(
            outputs=F_flat[a],
            inputs=positions,
            retain_graph=True,
            create_graph=True,
        )[0].reshape(-1)

        grad_b = torch.autograd.grad(
            outputs=F_flat[b],
            inputs=positions,
            retain_graph=True,
            create_graph=True,
        )[0].reshape(-1)

        curl_ab = grad_a[b].double() - grad_b[a].double()

        losses.append(curl_ab**2)

    return torch.mean(torch.stack(losses))
