################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import abc

import torch

from equivariantx.utils import EdgePairs
from tace.utils.torch_scatter import scatter_sum

from ..linear import IndexedFeatures
from ..mlp import MLP


class ScatterNorm(torch.nn.Module):
    """Normalize aggregated node features.

    Parameters
    ----------
    avg_num_neighbors : float
        Mean neighbor count in the training data.
    edge_feats_channel : int
        Number of input edge feature channels.
    radial_bias : bool, optional
        Include biases in the density network.
    radial_layer_norm : bool, optional
        Apply layer normalization in the density network.
    mlp_type : {"mlp_v1", "mlp_v2"}, optional
        Density network implementation.
    """

    def __init__(
        self,
        avg_num_neighbors: float,
        edge_feats_channel: int,
        radial_bias: bool = False,
        radial_layer_norm: bool = False,
        mlp_type: str = "mlp_v1",
    ) -> None:
        super().__init__()
        self.avg_num_neighbors = avg_num_neighbors
        self.edge_feats_channel = edge_feats_channel
        self.radial_bias = radial_bias
        self.radial_layer_norm = radial_layer_norm
        self.mlp_type = mlp_type

    @abc.abstractmethod
    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor | IndexedFeatures,
        edge_index: torch.Tensor,
        edge_cutoff: torch.Tensor | None,
        num_nodes: int,
        edge_pairs: EdgePairs | None = None,
    ) -> torch.Tensor:
        """Normalize node features after message aggregation.

        Parameters
        ----------
        node_feats : torch.Tensor
            Aggregated features with one row per local node.
        edge_feats : torch.Tensor or IndexedFeatures
            Edge descriptors of width ``edge_feats_channel``.
        edge_index : torch.Tensor
            Directed source and target indices of shape ``(2, edges)``.
        edge_cutoff : torch.Tensor or None
            Cutoff values of shape ``(edges, 1)``, if supplied separately.
        num_nodes : int
            Node count for the scatter, including any ghost nodes.
        edge_pairs : EdgePairs, optional
            Map from pair descriptors to directed edges.

        Returns
        -------
        torch.Tensor
            Normalized features of the same shape as ``node_feats``.
        """
        raise NotImplementedError


class IdentityScatterNorm(ScatterNorm):
    """Leave aggregated features unchanged."""

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor | IndexedFeatures,
        edge_index: torch.Tensor,
        edge_cutoff: torch.Tensor | None,
        num_nodes: int,
        edge_pairs: EdgePairs | None = None,
    ) -> torch.Tensor:
        return node_feats


class CutoffScatterNorm(IdentityScatterNorm):
    @staticmethod
    def edge_weights(
        edge_cutoff: torch.Tensor | None, target: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        """Normalize the edge cutoff against the other edges entering the same node."""
        if edge_cutoff is None:
            raise ValueError(
                "scatter_norm='cutoff' requires radial_basis.apply_cutoff=false."
            )
        squared = edge_cutoff.square()
        total = squared.new_zeros((num_nodes, *squared.shape[1:])).index_add(
            0, target, squared
        )
        return edge_cutoff * ((total[target] - squared) + 1).rsqrt()


class AvgNumNeighborsScatterNorm(ScatterNorm):
    """Divide aggregated features by the mean neighbor count."""

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor | IndexedFeatures,
        edge_index: torch.Tensor,
        edge_cutoff: torch.Tensor | None,
        num_nodes: int,
        edge_pairs: EdgePairs | None = None,
    ) -> torch.Tensor:
        return node_feats / self.avg_num_neighbors


class SqrtAvgNumNeighborsScatterNorm(ScatterNorm):
    """Divide aggregated features by the square root of the mean neighbor count."""

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor | IndexedFeatures,
        edge_index: torch.Tensor,
        edge_cutoff: torch.Tensor | None,
        num_nodes: int,
        edge_pairs: EdgePairs | None = None,
    ) -> torch.Tensor:
        return node_feats / self.avg_num_neighbors**0.5


class DensityScatterNorm(ScatterNorm):
    r"""Divide features by a learned local density.

    The denominator is
    :math:`\alpha + \beta \sum_j c_{ij}\tanh(f(e_{ij})^2)`, where
    :math:`f` is an MLP with one hidden layer of width 64 and :math:`c_{ij}`
    is the edge cutoff. Initially, :math:`\alpha=\sqrt{\bar{N}}` and
    :math:`\beta=0`, with mean neighbor count :math:`\bar{N}`.

    Parameters
    ----------
    avg_num_neighbors : float
        Mean neighbor count.
    edge_feats_channel : int
        Number of radial input features.
    radial_bias, radial_layer_norm : bool, optional
        Enable bias or layer normalization in the density network.
    mlp_type : {"mlp_v1", "mlp_v2"}, optional
        Density network implementation.

    Examples
    --------
    >>> import torch
    >>> from tace.models.spherical.scatter_norm import DensityScatterNorm
    >>> norm = DensityScatterNorm(4.0, 3)
    >>> edge_index = torch.tensor([[0, 1], [1, 0]])
    >>> norm(torch.ones(2, 1), torch.ones(2, 3), edge_index, torch.ones(2, 1), 2).tolist()
    [[0.5], [0.5]]
    """

    apply_cutoff = True

    def __init__(
        self,
        avg_num_neighbors: float,
        edge_feats_channel: int,
        radial_bias: bool = False,
        radial_layer_norm: bool = False,
        mlp_type: str = "mlp_v1",
    ) -> None:
        super().__init__(
            avg_num_neighbors,
            edge_feats_channel,
            radial_bias,
            radial_layer_norm,
            mlp_type,
        )
        self.edge_density = MLP[self.mlp_type](
            [edge_feats_channel, 64, 1],
            bias=radial_bias,
            layer_norm=radial_layer_norm,
            act="silu",
        )
        self.alpha = torch.nn.Parameter(torch.tensor(avg_num_neighbors**0.5))
        self.beta = torch.nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor | IndexedFeatures,
        edge_index: torch.Tensor,
        edge_cutoff: torch.Tensor | None,
        num_nodes: int,
        edge_pairs: EdgePairs | None = None,
    ) -> torch.Tensor:
        density = torch.tanh(self.edge_density(edge_feats) ** 2)
        if edge_pairs is not None:
            density = edge_pairs.expand(density)
        if edge_cutoff is not None and self.apply_cutoff:
            density = density * edge_cutoff
        density = scatter_sum(density, edge_index[1], dim=0, dim_size=num_nodes)
        density = density[: node_feats.size(0)]
        density = density * self.beta + self.alpha
        return node_feats / density


class NoCutoffDensityScatterNorm(DensityScatterNorm):
    """Use the same learned density as :class:`DensityScatterNorm` with unit
    cutoff factors in its denominator.
    """

    apply_cutoff = False


def get_scatter_norm_layer(
    norm_type: str | None,
    avg_num_neighbors: float,
    edge_feats_channel: int,
    radial_bias: bool = False,
    radial_layer_norm: bool = False,
    mlp_type: str = "mlp_v1",
) -> ScatterNorm:
    """Construct a scatter normalization layer.

    Parameters
    ----------
    norm_type : str or None
        ``None``, ``"identity"``, ``"avg_num_neighbors"``,
        ``"sqrt_avg_num_neighbors"``, ``"cutoff"``, ``"density"`` or
        ``"no_cutoff_density"``.
    avg_num_neighbors : float
        Mean neighbor count in the training data.
    edge_feats_channel : int
        Number of input edge feature channels.
    radial_bias : bool, optional
        Include biases in the density network.
    radial_layer_norm : bool, optional
        Apply layer normalization in the density network.
    mlp_type : {"mlp_v1", "mlp_v2"}, optional
        Density network implementation.

    Returns
    -------
    ScatterNorm
        Normalizer for the selected mode.

    Examples
    --------
    >>> from tace.models.spherical.scatter_norm import get_scatter_norm_layer
    >>> type(get_scatter_norm_layer("no_cutoff_density", 4.0, 3)).__name__
    'NoCutoffDensityScatterNorm'
    """
    if norm_type is None or norm_type == "identity":
        norm_class = IdentityScatterNorm
    elif norm_type == "cutoff":
        norm_class = CutoffScatterNorm
    elif norm_type == "avg_num_neighbors":
        norm_class = AvgNumNeighborsScatterNorm
    elif norm_type == "sqrt_avg_num_neighbors":
        norm_class = SqrtAvgNumNeighborsScatterNorm
    elif norm_type == "density":
        norm_class = DensityScatterNorm
    elif norm_type == "no_cutoff_density":
        norm_class = NoCutoffDensityScatterNorm
    else:
        raise ValueError(f"Unknown scatter normalization: {norm_type!r}.")
    return norm_class(
        avg_num_neighbors,
        edge_feats_channel,
        radial_bias=radial_bias,
        radial_layer_norm=radial_layer_norm,
        mlp_type=mlp_type,
    )
