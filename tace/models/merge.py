################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from abc import ABC, abstractmethod

import torch
from e3nn import o3

__all__ = [
    "MERGES",
    "Merge",
    "Add",
    "ScaledAdd",
    "LayerScale",
    "ReZero",
    "get_merge_layer",
]


class Merge(torch.nn.Module, ABC):
    """Combine a node update with its projected shortcut.

    Parameters
    ----------
    irreps : Irreps or str
        Feature representation in ``mul_ir`` layout.
    num_residuals : int, optional
        Number of active residual additions in the representation.

    Examples
    --------
    >>> from tace.models.merge import get_merge_layer
    >>> merge = get_merge_layer(None, "2x0e")
    >>> merge(torch.ones(1, 2), torch.ones(1, 2)).tolist()
    [[2.0, 2.0]]
    """

    def __init__(self, irreps, num_residuals: int = 1):
        super().__init__()
        self.irreps = o3.Irreps(irreps) if isinstance(irreps, str) else irreps
        self.num_residuals = num_residuals

    def forward(
        self, update: torch.Tensor, shortcut: torch.Tensor | None
    ) -> torch.Tensor:
        """Merge matching features, leaving updates without a shortcut unchanged.

        Parameters
        ----------
        update : torch.Tensor
            Update features of shape ``(..., irreps.dim)``.
        shortcut : torch.Tensor or None
            Projected shortcut of the same shape, or no residual connection.

        Returns
        -------
        torch.Tensor
            Merged features of shape ``(..., irreps.dim)``.
        """
        return update if shortcut is None else self.combine(update, shortcut)

    @abstractmethod
    def combine(self, update: torch.Tensor, shortcut: torch.Tensor) -> torch.Tensor:
        """Apply the merge rule to both branches."""
        raise NotImplementedError

    def extra_repr(self):
        return str(self.irreps)


class Add(Merge):
    """Add the update and shortcut with unit coefficients."""

    def combine(self, update, shortcut):
        return shortcut + update


class ScaledAdd(Merge):
    """Scale the update by ``1 / sqrt(num_residuals)`` before addition."""

    def __init__(self, irreps, num_residuals: int = 1):
        super().__init__(irreps, num_residuals)
        if type(num_residuals) is not int or num_residuals < 1:
            raise ValueError("num_residuals must be a positive integer.")
        self.scale = 1.0 / math.sqrt(num_residuals)

    def combine(self, update, shortcut):
        return shortcut + self.scale * update

    def extra_repr(self):
        return f"{self.irreps}, num_residuals={self.num_residuals}"


class LayerScale(Merge):
    """Learn one update coefficient per irrep channel, initialized to 0.1."""

    def __init__(self, irreps, num_residuals: int = 1):
        super().__init__(irreps, num_residuals)
        self.weight = torch.nn.Parameter(torch.full((self.irreps.num_irreps,), 0.1))
        self.register_buffer(
            "expand_index", torch.empty(0, dtype=torch.long), persistent=False
        )
        self.set_storage(self.irreps)

    def set_storage(self, irreps):
        """Set component storage while retaining the channel coefficients."""
        self.irreps = irreps
        index, offset = [], 0
        for mul, ir in irreps:
            index.extend(c for c in range(offset, offset + mul) for _ in range(ir.dim))
            offset += mul
        self.expand_index = torch.tensor(
            index, dtype=torch.long, device=self.weight.device
        )

    def combine(self, update, shortcut):
        return shortcut + update * self.weight[self.expand_index]


class ReZero(Merge):
    """Learn one scalar update coefficient, initialized to zero."""

    def __init__(self, irreps, num_residuals: int = 1):
        super().__init__(irreps, num_residuals)
        self.alpha = torch.nn.Parameter(torch.zeros(()))

    def combine(self, update, shortcut):
        return shortcut + self.alpha * update


MERGES = {
    "add": Add,
    "scaled_add": ScaledAdd,
    "layerscale": LayerScale,
    "rezero": ReZero,
}


def get_merge_layer(merge_type: str | None, irreps, num_residuals: int = 1) -> Merge:
    """Build a residual merge with the selected update scaling.

    Parameters
    ----------
    merge_type : str or None
        ``None`` or ``"add"``, ``"scaled_add"``, ``"layerscale"`` or ``"rezero"``.
    irreps : Irreps or str
        Feature representation in ``mul_ir`` layout.
    num_residuals : int, optional
        Number of active residual additions, used by ``"scaled_add"``.

    Returns
    -------
    Merge
        Module accepting an update and a projected shortcut.

    Examples
    --------
    >>> merge = get_merge_layer("scaled_add", "2x0e", num_residuals=4)
    >>> merge(torch.ones(1, 2), torch.ones(1, 2)).tolist()
    [[1.5, 1.5]]
    """
    name = "add" if merge_type is None else merge_type
    if not isinstance(name, str) or name not in MERGES:
        raise ValueError(f"Unknown resnet.merge_type: {merge_type!r}.")
    return MERGES[name](irreps, num_residuals)
