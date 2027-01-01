################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict

import torch

from .registry import register_loss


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
