################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import abc
from typing import Union

import torch
from e3nn import o3

from ..lammps import e3nnGhostExchangeMixin
from ..merge import get_merge_layer
from ..time_reversal import with_natural_parity
from .dropout import GraphDropPath
from .paths import to_possible_tp_irreps


class NodeEmbedding(torch.nn.Module):
    def __init__(self, num_elements: int, num_channel: int) -> None:
        super().__init__()
        self.num_elements = num_elements
        self.num_channel = num_channel
        self._setup()

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError


class NodeUpdate(torch.nn.Module):
    """Base class for source and target node updates."""

    def __init__(
        self,
        num_elements: int,
        num_radial_basis: int,
        num_channel: int,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.num_elements = num_elements
        self.num_radial_basis = num_radial_basis
        self.num_channel = num_channel
        self.use_bias = bias
        self._setup()

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError


class EdgeEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_elements: int,
        num_radial_basis: int,
        num_channel: int,
        bias: bool = False,
    ) -> None:
        super().__init__()

        self.num_elements = num_elements
        self.num_radial_basis = num_radial_basis
        self.num_channel = num_channel
        self.use_bias = bias

        self._setup()

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError


class EdgeUpdate(torch.nn.Module):
    def __init__(
        self,
        layer: int,
        num_layers: int,
        num_elements: int,
        num_radial_basis: int,
        num_channel: int,
        edge_embedding_channel: int,
        bias: bool = False,
    ) -> None:
        super().__init__()

        self.layer = layer
        self.num_layers = num_layers
        self.first_layer = layer == 0
        self.last_layer = layer == num_layers - 1
        self.num_elements = num_elements
        self.num_radial_basis = num_radial_basis
        self.num_channel = num_channel
        self.edge_embedding_channel = edge_embedding_channel
        self.use_bias = bias

        self._setup()

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError


class EdgeInteraction(torch.nn.Module):
    def __init__(
        self,
        irreps_in: o3.Irreps | str,
        irreps_sh: o3.Irreps | str,
        irreps_out: o3.Irreps | str,
        num_channel: int,
        num_elements: int,
        radial_basis: dict,
        mlp_type: str = "mlp_v1",
    ) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_sh = o3.Irreps(irreps_sh)
        self.irreps_out = o3.Irreps(irreps_out).regroup()
        self.num_channel = num_channel
        self.num_elements = num_elements
        self.radial_basis = radial_basis
        self.mlp_type = mlp_type
        self._setup()

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def forward(
        self,
        node_feats: torch.Tensor,
        edge_index: torch.Tensor,
        edge_radial_basis: torch.Tensor,
        edge_attrs: torch.Tensor | None,
        edge_cutoff: torch.Tensor,
        edge_wigner: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class Interaction(torch.nn.Module, e3nnGhostExchangeMixin):
    _legacy_state_dict_keys = {
        "alpha": "scatter_norm.alpha",
        "beta": "scatter_norm.beta",
        "edge_density": "scatter_norm.edge_density",
    }

    def __init__(
        self,
        layer: int,
        num_layers: int,
        num_elements: int,
        avg_num_neighbors: float,
        mmax: int,
        Lmax: int,
        lmax: int,
        correlation: list[int],
        num_channel: int,
        edge_feats_channel: int,
        target_irreps: list[str],
        num_radial_basis: int,
        radial_mlp: list[int],
        radial_bias: bool,
        irreps_in: o3.Irreps,
        scalar_act: Union[str, list[str], None],
        tensor_act: str,
        l1l2: Union[str, None] = None,
        scatter_norm: Union[str, None] = "avg_num_neighbors",
        bias: bool = True,
        nonlinear: Union[str, None] = None,
        edge_nonlinear: Union[str, None] = None,
        resnet_type: str = "BB",
        resnet_linear_type: str = "aware",
        use_first_resnet: bool = False,
        pre_norm_type: Union[str, None] = None,
        use_first_pre_norm: bool = False,
        stochastic_depth: float = 0.0,
        use_first_dropout: bool = False,
        parity: bool | None = None,
        num_head: Union[int, None] = None,
        gate_m0: bool = True,
        num_mag_radial_basis: int = 8,
        magnetic_edge_irreps: o3.Irreps = None,
        magnetic_node_irreps: o3.Irreps | None = None,
        magnetic_edge_feats_channel: int = 0,
        mlp_type: str = "mlp_v1",
        radial_mlp_norm: str | None = None,
        path_irreps: o3.Irreps | None = None,
        norm_eps: float | None = None,
        radial_widths: tuple[int, ...] | None = None,
        num_hidden_channel: int | None = None,
    ) -> None:
        super().__init__()

        self.layer = layer
        self.num_layers = num_layers
        self.mmax = mmax
        self.Lmax = Lmax
        self.lmax = lmax
        self.correlation = correlation[layer]
        self.num_radial_basis = num_radial_basis
        self.radial_widths = radial_widths
        self.avg_num_neighbors = avg_num_neighbors
        self.edge_feats_channel = edge_feats_channel
        self.l1l2 = l1l2
        self.num_elements = num_elements
        self.num_channel = num_channel
        self.num_hidden_channel = (
            num_channel if num_hidden_channel is None else num_hidden_channel
        )
        self.target_irreps = target_irreps
        self.path_irreps = o3.Irreps(
            target_irreps if path_irreps is None else path_irreps
        )
        self.radial_mlp = radial_mlp
        self.radial_bias = radial_bias
        self.mlp_type = mlp_type
        self.radial_mlp_norm = radial_mlp_norm
        self.use_bias = bias
        self.scatter_norm_type = scatter_norm
        self.scalar_act = scalar_act
        self.tensor_act = tensor_act
        activation_names = (
            [scalar_act]
            if isinstance(scalar_act, str)
            else scalar_act
            if isinstance(scalar_act, list)
            else []
        )
        if isinstance(tensor_act, str):
            activation_names = [*activation_names, tensor_act]
        if any(
            isinstance(name, str) and name.startswith("scaled_")
            for name in activation_names
        ):
            raise ValueError(
                "scalar_act and tensor_act must use activation names without "
                "the 'scaled_' prefix."
            )
        self.radial_layer_norm = False
        if self.edge_feats_channel != self.num_radial_basis:
            self.radial_layer_norm = True
        self.gate_m0 = gate_m0

        self.use_first_resnet = use_first_resnet
        self.resnet_type = resnet_type
        self.use_first_dropout = use_first_dropout
        self.resnet_linear_type = resnet_linear_type
        self.pre_norm_type = pre_norm_type
        self.use_first_pre_norm = use_first_pre_norm
        self.norm_eps = norm_eps
        self.nonlinear = nonlinear
        self.edge_nonlinear = edge_nonlinear
        self.stochastic_depth_p = stochastic_depth
        self.parity = parity
        self.num_head = num_head or 1
        self.num_mag_radial_basis = num_mag_radial_basis
        self.magnetic_edge_irreps = magnetic_edge_irreps
        self.magnetic_node_irreps = magnetic_node_irreps
        self.magnetic_edge_feats_channel = magnetic_edge_feats_channel

        self.irreps_in = irreps_in
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax=self.lmax, p=-1)
        self.irrreps_tp_out = to_possible_tp_irreps(
            self.irreps_in,
            self.irreps_sh,
            parity,
            lmax=Lmax if self.correlation == 1 else lmax,
            target_irreps=self.path_irreps,
        )
        self.irreps_out = (self.irrreps_tp_out * num_channel).sort().irreps.simplify()

        if self.layer == num_layers - 1:
            self.irreps_sc = (
                (o3.Irreps(target_irreps) * num_channel).sort().irreps.simplify()
            )
        else:
            self.irreps_sc = to_possible_tp_irreps(
                self.irreps_in,
                self.irreps_sh,
                parity,
                lmax=Lmax,
                target_irreps=self.path_irreps,
            )
            self.irreps_sc = (self.irreps_sc * num_channel).sort().irreps.simplify()

        self._setup()

        if hasattr(self, "resnetBA"):
            self.merge = get_merge_layer(None, self.irreps_out)

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Density parameters previously belonged directly to the interaction.
        for key in list(state_dict):
            name, separator, suffix = key[len(prefix) :].partition(".")
            if name in self._legacy_state_dict_keys:
                new_key = (
                    prefix + self._legacy_state_dict_keys[name] + separator + suffix
                )
                if new_key in state_dict:
                    error_msgs.append(f"Checkpoint contains both {key} and {new_key}.")
                else:
                    state_dict[new_key] = state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class Product(torch.nn.Module):
    num_hidden_channel: int | None = None

    def __init__(
        self,
        layer: int,
        num_layers: int,
        num_elements: int,
        Lmax: int,
        lmax: int,
        num_channel: int,
        target_irreps: list[str],
        irreps_in: o3.Irreps,
        correlation: list[int],
        l1l2: Union[str, None],
        bias: bool = True,
        nonlinear: Union[str, None] = None,
        scalar_act: Union[str, None] = None,
        stochastic_depth: float = 0.0,
        use_first_dropout: bool = False,
        parity: bool | None = None,
        agnostic: bool = False,
        use_time_reversal: bool = False,
        path_irreps: o3.Irreps | None = None,
        num_hidden_channel: int | None = None,
    ) -> None:
        super().__init__()

        self.layer = layer
        self.num_layers = num_layers
        self.Lmax = Lmax
        self.lmax = lmax
        self.correlation = correlation[layer]
        self.num_channel = num_channel
        self.agnostic = agnostic
        self.project_input = num_hidden_channel is not None
        if self.num_hidden_channel is not None and num_hidden_channel not in (
            None,
            self.num_hidden_channel,
        ):
            raise ValueError(
                f"{type(self).__name__} requires num_hidden_channel={self.num_hidden_channel}."
            )
        self.num_hidden_channel = (
            self.num_hidden_channel or num_hidden_channel or num_channel
        )
        self.target_irreps = target_irreps
        self.path_irreps = o3.Irreps(
            target_irreps if path_irreps is None else path_irreps
        )
        self.num_elements = num_elements
        self.l1l2 = l1l2
        self.use_bias = bias
        self.nonlinear = nonlinear
        self.use_bilinear_gate = self.nonlinear == "bilinear_gate"
        self.scalar_act = scalar_act or "silu"
        self.stochastic_depth_p = stochastic_depth
        self.use_first_dropout = use_first_dropout
        self.parity = parity
        self.use_time_reversal = use_time_reversal
        self.last_layer = layer == num_layers - 1
        self.irreps_in = irreps_in
        self.irreps_hidden = o3.Irreps(
            [(self.num_hidden_channel, ir) for _, ir in self.irreps_in]
        )

        self.irreps_tp_out_list = []
        product_in = self.irreps_hidden
        for nu in range(2, self.correlation + 1):
            if nu == self.correlation:
                if self.last_layer:
                    self.irreps_tp_out_list.append(
                        (self.target_irreps * self.num_hidden_channel)
                        .sort()
                        .irreps.simplify()
                    )
                else:
                    self.irreps_tp_out_list.append(
                        (
                            to_possible_tp_irreps(
                                self.irreps_hidden,
                                self.irreps_hidden,
                                parity,
                                Lmax,
                                target_irreps=self.path_irreps,
                            )
                            * self.num_hidden_channel
                        )
                        .sort()
                        .irreps.simplify()
                    )
            else:
                self.irreps_tp_out_list.append(
                    to_possible_tp_irreps(
                        product_in,
                        self.irreps_hidden,
                        parity,
                        lmax,
                        target_irreps=self.path_irreps,
                    )
                )
            product_in = self.irreps_tp_out_list[-1]

        if self.correlation == 1:
            self.irreps_coefs_out = o3.Irreps(
                [
                    (self.num_hidden_channel, ir)
                    for _, ir in self.irreps_in
                    if ir.l <= Lmax
                ]
            )
        else:
            self.irreps_coefs_out = (
                (
                    to_possible_tp_irreps(
                        self.irreps_in,
                        self.irreps_in,
                        parity,
                        Lmax,
                        target_irreps=self.path_irreps,
                    )
                    * self.num_hidden_channel
                )
                .sort()
                .irreps.simplify()
            )

        if self.last_layer:
            self.irreps_coefs_out = (
                (self.target_irreps * self.num_hidden_channel).sort().irreps.simplify()
            )
        self.irreps_out = o3.Irreps(
            [(self.num_channel, ir) for _, ir in self.irreps_coefs_out]
        )

        self._setup()
        if (layer > 0 or use_first_dropout) and stochastic_depth > 0:
            self.stochastic_depth = GraphDropPath(stochastic_depth)
        self.merge = get_merge_layer(None, self.irreps_out)

    def apply_residual(
        self, update: torch.Tensor, sc: torch.Tensor | None, batch: torch.Tensor
    ) -> torch.Tensor:
        if hasattr(self, "stochastic_depth"):
            update = self.stochastic_depth(update, batch)
        return self.merge(update, sc)

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError


class ReadOut(torch.nn.Module):
    """Base class for equivariant property readouts.

    Parameters
    ----------
    layer, num_layers : int
        Representation layer index and total number of layers.
    hidden_channel : list of int
        Hidden channels per fidelity, after activation or gating.
    bias : bool
        Include even-scalar biases in the linear maps.
    num_elements, num_fidelities : int
        Number of chemical elements and property heads.
    parity : bool or None
        Replace output parity by natural parity when False.
    irreps_in, irreps_out : e3nn.o3.Irreps
        Input and single-fidelity output representations.
    readout_type : {"mlp", "glu"}, optional
        Hidden-layer activation. GLU multiplies values by SiLU-activated
        invariant gates; the final output map remains linear.
        Tensor and odd-scalar hidden layers retain invariant gate channels
        as inputs to the following hidden layer.

    Examples
    --------
    >>> from tace.models.spherical.readout import ScalarReadOut
    >>> head = ScalarReadOut(0, 1, [8], False, 1, 1, True, "4x0e", "0e", "glu")
    >>> head(torch.ones(2, 4)).shape
    torch.Size([2, 1])
    """

    def __init__(
        self,
        layer: int,
        num_layers: int,
        hidden_channel: list[int],
        bias: bool,
        num_elements: int,
        num_fidelities: int,
        parity: bool | None,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        readout_type: str = "mlp",
    ) -> None:
        super().__init__()

        self.layer = layer
        self.num_layers = num_layers
        self.use_bias = bias
        self.num_elements = num_elements
        self.num_fidelities = num_fidelities
        self.parity = parity
        if readout_type not in ("mlp", "glu"):
            raise ValueError("readout_type must be 'mlp' or 'glu'.")
        self.readout_type = readout_type
        self.irreps_in = o3.Irreps(irreps_in)
        irreps_out = o3.Irreps(irreps_out)
        if parity is False:
            irreps_out = with_natural_parity(irreps_out)
        self.irreps_out = (irreps_out * num_fidelities).sort().irreps.simplify()
        self.scalar_act = (
            "tanh"
            if any(ir.l == 0 and not ir.is_scalar() for _, ir in self.irreps_out)
            else "silu"
        )
        self.tensor_act = "sigmoid"

        self.irreps_gates = [
            o3.Irreps([(c * self.num_fidelities, (0, 1))]) for c in hidden_channel
        ]
        self.irreps_hidden = [
            o3.Irreps([(c * self.num_fidelities, self.irreps_out[0].ir)])
            for c in hidden_channel
        ]
        self.l = self.irreps_out.lmax
        assert len(set(self.irreps_out.ls)) == 1

        self._setup()
        if self.layer == self.num_layers - 1 and self.num_fidelities > 1:
            # After masking, only one head contributes to each linear map.
            # Adjust initialization only, preserving saved weights and outputs.
            with torch.no_grad():
                for linear in self.linear2[1:]:
                    weights = linear.weight
                    if isinstance(weights, torch.Tensor):
                        weights = (weights,)
                    for weight in weights:
                        weight.mul_(self.num_fidelities**0.5)

    @abc.abstractmethod
    def _setup(self) -> None:
        raise NotImplementedError

    def extra_repr(self) -> str:
        activation = (
            "gate_act=silu"
            if self.readout_type == "glu"
            else f"scalar_act={self.scalar_act}, tensor_act={self.tensor_act}"
        )
        return (
            f"type={self.readout_type}, "
            f"{activation}, "
            f"num_fidelities={self.num_fidelities}"
        )
