"""Low-rank updates of independent channel maps."""

import math

import torch


class LoRAFT(torch.nn.Module):
    """Add a low-rank update to a channel matrix.

    Parameters
    ----------
    in_features, out_features : int
        Input and output channel counts.
    rank : int
        Rank of the update.
    alpha : float, optional
        Update scale before division by rank. Defaults to rank.
    batch_shape : tuple of int
        Leading axes of the factors. Singleton axes share an update.
    device, dtype : optional
        Device and floating-point dtype of the factors.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.nn import LoRAFT
    >>> adapter = LoRAFT(16, 8, rank=2)
    >>> adapter(torch.randn(16, 8)).shape
    torch.Size([16, 8])
    """

    def __init__(
        self,
        in_features,
        out_features,
        rank=4,
        alpha=None,
        *,
        batch_shape=(),
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError("rank must be a positive integer.")
        self.scale = float(rank if alpha is None else alpha) / rank
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("alpha must be finite and positive.")
        self.A = torch.nn.Parameter(
            torch.empty(*batch_shape, in_features, rank, device=device, dtype=dtype)
        )
        self.B = torch.nn.Parameter(
            torch.zeros(*batch_shape, rank, out_features, device=device, dtype=dtype)
        )
        bound = in_features**-0.5
        torch.nn.init.uniform_(self.A, -bound, bound)

    @classmethod
    def from_weight(cls, weight, rank, alpha, batch_shape):
        return cls(
            *weight.shape[-2:],
            rank,
            alpha,
            batch_shape=batch_shape,
            device=weight.device,
            dtype=weight.dtype,
        )

    def forward(self, weight):
        """Compute the updated matrix.

        Parameters
        ----------
        weight : torch.Tensor
            Frozen matrix of shape ``(..., in_features, out_features)``.

        Returns
        -------
        torch.Tensor
            Updated matrix with the same shape as the input.
        """
        return weight + (self.A @ self.B) * self.scale


class DoRAFT(LoRAFT):
    """Adapt channel directions and learn an independent output magnitude.

    Parameters
    ----------
    weight : torch.Tensor
        Initial matrix of shape ``(..., in_features, out_features)``.
    rank : int
        Rank of the directional update.
    alpha : float, optional
        Update scale before division by rank. Defaults to rank.
    batch_shape : tuple of int, optional
        Leading axes of the low-rank factors. Defaults to the matrix batch
        shape. Magnitudes always retain the complete batch shape.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.nn import DoRAFT
    >>> weight = torch.randn(3, 16, 8)
    >>> adapter = DoRAFT(weight, rank=2, batch_shape=(1,))
    >>> torch.equal(adapter(weight), weight)
    True
    """

    def __init__(self, weight, rank=4, alpha=None, *, batch_shape=None):
        super().__init__(
            *weight.shape[-2:],
            rank,
            alpha,
            batch_shape=weight.shape[:-2] if batch_shape is None else batch_shape,
            device=weight.device,
            dtype=weight.dtype,
        )
        self.magnitude = torch.nn.Parameter(self.norm(weight.detach()))

    @classmethod
    def from_weight(cls, weight, rank, alpha, batch_shape):
        return cls(weight, rank, alpha, batch_shape=batch_shape)

    @staticmethod
    def norm(weight):
        # Keep zero-initialized columns trainable with a bounded inverse scale.
        return weight.square().sum(-2).clamp_min(1e-6).sqrt()

    def forward(self, weight):
        direction = super().forward(weight)
        return direction * (self.magnitude / self.norm(direction)).unsqueeze(-2)


class AdaptableWeights:
    """Attach independent updates to the channel maps of a weight owner."""

    def raw_matrices(self):
        matrices = self.base_matrices()
        if not hasattr(self, "ft_adapters"):
            return matrices
        return tuple(
            value if adapter is None else adapter(value)
            for value, adapter in zip(matrices, self.ft_adapters)
        )

    def add_adapter(self, method, rank=4, alpha=None, *, shared_axes=(), paths=None):
        """Freeze the base layer and adapt selected channel matrices.

        Parameters
        ----------
        method : type
            Weight update class, e.g. ``LoRAFT`` or ``DoRAFT``.
        rank : int
            Rank of each low-rank update.
        alpha : float, optional
            Scale before division by rank.
        shared_axes : tuple of int
            Leading batch axes shared by the low-rank factors.
        paths : sequence of int, optional
            Indices in weight order. Defaults to all channel matrices.

        Examples
        --------
        >>> from equivariantx import nn, o3
        >>> layer = o3.Linear("8x0e", "4x0e", backend="torch")
        >>> layer.add_adapter(nn.LoRAFT, rank=2)
        >>> layer.ft_adapters[0].A.shape
        torch.Size([8, 2])
        """
        if hasattr(self, "ft_adapters"):
            raise ValueError("This layer already has weight adapters.")
        if not getattr(self, "internal_weights", True):
            raise ValueError("Adapt the owner of external weights instead.")
        matrices = self.base_matrices()
        available = {i for i, w in enumerate(matrices) if w.ndim >= 2 and w.numel()}
        selected = available if paths is None else set(paths)
        if not selected or not selected <= available:
            raise ValueError("Select at least one valid channel matrix.")
        adapters = torch.nn.ModuleList()
        for i, weight in enumerate(matrices):
            if i not in selected:
                adapters.append(None)
                continue
            batch = list(weight.shape[:-2])
            for axis in shared_axes:
                batch[axis] = 1
            adapters.append(method.from_weight(weight, rank, alpha, tuple(batch)))
        self.requires_grad_(False)
        self.ft_adapters = adapters

    @torch.no_grad()
    def merge_adapter(self):
        """Fold all active channel updates into the original weight storage."""
        if not hasattr(self, "ft_adapters"):
            return
        updated = self.raw_matrices()
        if getattr(self, "weight_layout", None) == "flat":
            self.weight.copy_(self.get_weights(updated, self.weight))
        else:
            for weight, value in zip(self.base_matrices(), updated):
                weight.copy_(value)
        del self.ft_adapters


def has_adapter(layer):
    return hasattr(layer, "ft_adapters")
