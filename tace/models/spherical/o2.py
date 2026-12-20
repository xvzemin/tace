################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Optional

import torch
from e3nn import o3

import equivariantx as eqx
from equivariantx import o2
from equivariantx.o3 import TransposeIrrepsLayout
from tace.utils.env import acceleration_enabled, eqx_backend
from tace.utils.torch_scatter import scatter_sum

from ..utils import repr_without


def uv_linears(module):
    if module.linear_down is None:
        return (module.linear_up,)
    return (module.linear_up, *module.hidden, module.linear_down)


def uv_parameters(module):
    return tuple(
        value
        for linear in uv_linears(module)
        for value in (linear.get_weights(), linear.bias)
    )


def uv_mlp(module, features):
    value = module.linear_up(features)
    if module.linear_down is None:
        return value
    for linear in module.hidden:
        value = linear(module.nonlinearity(value))
    return module.linear_down(module.nonlinearity(value))


def uv_convolution(
    module,
    node_feats,
    magnetic_edge_attrs,
    conv_weights,
    edge_index,
    wigner,
    wigner_inv,
    edge_cutoff,
    radial_network=None,
    edge_pairs=None,
    *,
    num_nodes=None,
):
    """Evaluate radial weighting and the fused local O(2) MLP."""
    message = module.eqx_tp(
        module.reshape_in(node_feats),
        module.reshape_magnetic(magnetic_edge_attrs)
        if magnetic_edge_attrs is not None
        else None,
        conv_weights,
        edge_index,
        wigner,
        wigner_inv,
        edge_cutoff,
        uv_parameters(module),
        radial_network=radial_network,
        edge_pairs=edge_pairs,
        **({"num_nodes": num_nodes} if num_nodes is not None else {}),
    )
    return module.reshape_out.inverse(message)


def uv_kernel(module):
    """Describe the native paths; unsupported activations keep their Torch path."""
    linears = uv_linears(module)
    try:
        return eqx.o2.UvO2TensorProductConv(
            module.local_frame_in,
            linears,
            [module.nonlinearity] * (len(linears) - 1),
            module.local_frame_out,
            use_target=module.use_target,
            backend=eqx_backend("conv"),
            radial_mode="full",
            frame_edge=getattr(module, "magnetic_frame", None),
            with_transverse=False,
        )
    except NotImplementedError:
        return None


class UvO2TensorProductConv(torch.nn.Module):
    """Apply a radially weighted local O(2) network and sum at each receiver.

    Parameters
    ----------
    irreps_in, irreps_out : e3nn.o3.Irreps
        Input and output representations.
    num_channel : int
        Multiplicity of each representation.
    mmax : int
        Maximum local order.
    even_scalar_act, odd_scalar_act, tensor_act : torch.nn.Module
        Even-scalar, odd-scalar and gate activations. ``None`` gates odd scalars.
    use_target : bool, optional
        Concatenate target copies before source copies in each local irrep.
    num_linears : int, optional
        Number of channel maps. A Gate separates each consecutive pair.

    Examples
    --------
    >>> conv = UvO2TensorProductConv(
    ...     "2x0e", "2x0e", num_channel=2, mmax=0,
    ...     even_scalar_act=torch.nn.SiLU(), odd_scalar_act=torch.nn.Tanh(),
    ...     tensor_act=torch.nn.Sigmoid(),
    ... )
    >>> conv.weight_numel
    4
    """

    supports_receiver_count = True

    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        *,
        num_channel: int,
        mmax: int,
        even_scalar_act: torch.nn.Module,
        odd_scalar_act: Optional[torch.nn.Module],
        tensor_act: torch.nn.Module,
        use_target: bool = True,
        num_linears: int = 2,
    ) -> None:
        super().__init__()
        if type(num_linears) is not int or num_linears < 1:
            raise ValueError("num_linears must be a positive integer.")
        self.use_target = use_target
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.num_channel = num_channel
        self.mmax = min(self.irreps_in.lmax, mmax)
        if any(entry.mul != num_channel for entry in self.irreps_in + self.irreps_out):
            raise ValueError("irreps_in/out multiplicity must equal num_channel.")
        self.local_frame_in = o2.LocalFrame(self.irreps_in, mmax=self.mmax)
        self.local_frame_out = o2.LocalFrame(
            self.irreps_out,
            mmax=self.mmax,
            reverse=True,
        )
        self.reshape_in = TransposeIrrepsLayout(
            self.irreps_in,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("conv"),
        )
        self.reshape_out = TransposeIrrepsLayout(
            self.irreps_out,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("conv"),
        )
        self.node_irreps = self.local_frame_in.irreps_out
        self.local_irreps_in = self.node_irreps.scale_multiplicities(1 + use_target)
        self.local_irreps_out = self.local_frame_out.irreps_out
        self.weight_numel = self.local_irreps_in.num_irreps
        self.hidden = torch.nn.ModuleList()
        if num_linears == 1:
            self.linear_up = o2.Linear(
                self.local_irreps_in,
                self.local_irreps_out,
                backend=eqx_backend("linear"),
            )
            self.nonlinearity = self.linear_down = None
            self.eqx_tp = uv_kernel(self)
            return
        hidden_irreps = self.local_irreps_out.filter(
            keep=lambda ir_mul: self.local_irreps_in.count(ir_mul.ir) > 0
        )
        scalar_entries = []
        scalar_acts = []
        gated_entries = []
        for mul, ir in hidden_irreps:
            if ir.is_scalar():
                scalar_entries.append((mul, ir))
                scalar_acts.append(even_scalar_act)
            elif ir.m == 0 and odd_scalar_act is not None:
                scalar_entries.append((mul, ir))
                scalar_acts.append(odd_scalar_act)
            else:
                gated_entries.append((mul, ir))
        irreps_gated = o2.Irreps(gated_entries)
        irreps_gates = (
            o2.Irreps([(irreps_gated.num_irreps, o2.Irrep("0ee"))])
            if irreps_gated.num_irreps
            else o2.Irreps()
        )
        self.nonlinearity = o2.Gate(
            o2.Irreps(scalar_entries),
            scalar_acts,
            irreps_gates,
            [tensor_act] if len(irreps_gates) else [],
            irreps_gated,
            backend=eqx_backend("linear"),
        )
        self.linear_up = o2.Linear(
            self.local_irreps_in,
            self.nonlinearity.irreps_in,
            backend=eqx_backend("linear"),
        )
        for _ in range(num_linears - 2):
            self.hidden.append(
                o2.Linear(
                    self.nonlinearity.irreps_out,
                    self.nonlinearity.irreps_in,
                    backend=eqx_backend("linear"),
                )
            )
        self.linear_down = o2.Linear(
            self.nonlinearity.irreps_out,
            self.local_irreps_out,
            backend=eqx_backend("linear"),
        )
        self.eqx_tp = uv_kernel(self)

    def __repr__(self) -> str:
        return repr_without(self, "reshape_in", "reshape_out")

    def _to_local(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        node_features = self.reshape_in(node_features)
        if not self.use_target:
            return (
                node_features,
                self.local_frame_in.to_local(node_features[edge_index[0]], wigner),
                None,
            )
        paired = self.local_frame_in.to_local(
            node_features[edge_index.T],
            wigner,
        )
        return node_features, paired[:, 0], paired[:, 1]

    def _convolution(
        self,
        source_features: torch.Tensor,
        target_features: Optional[torch.Tensor],
        conv_weights: torch.Tensor,
    ) -> torch.Tensor:
        inputs = []
        offset = 0
        for (mul, ir), ir_slice in zip(
            self.node_irreps,
            self.node_irreps.slices(),
        ):
            values = source_features[..., ir_slice].unflatten(-1, (ir.dim, mul))
            if target_features is not None:
                target = target_features[..., ir_slice].unflatten(-1, (ir.dim, mul))
                values = torch.cat((target, values), -1)
            width = values.size(-1)
            weight = conv_weights[..., offset : offset + width].unsqueeze(-2)
            values = values * weight
            inputs.append(values.reshape(values.size(0), ir.dim * width))
            offset += width
        features = torch.cat(inputs, dim=-1)
        if offset != conv_weights.size(-1):
            raise ValueError("Invalid O2 convolution weight size.")
        return uv_mlp(self, features)

    def _to_global(
        self,
        message: torch.Tensor,
        edge_index: torch.Tensor,
        wigner_inv: torch.Tensor,
        edge_cutoff: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        message = self.local_frame_out.to_global(message, wigner_inv)
        message = message * edge_cutoff
        message = scatter_sum(message, edge_index[1], dim=0, dim_size=num_nodes)
        return self.reshape_out.inverse(message)

    def forward(
        self,
        node_feats: torch.Tensor,
        conv_weights: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: Optional[torch.Tensor],
        wigner_inv: Optional[torch.Tensor],
        edge_cutoff: Optional[torch.Tensor] = None,
        radial_network=None,
        edge_pairs=None,
        *,
        num_nodes: int | None = None,
    ) -> torch.Tensor:
        if edge_cutoff is None:
            raise ValueError("O2 convolution requires edge_cutoff.")
        if (
            getattr(self, "eqx_tp", None) is not None
            and node_feats.is_cuda
            and node_feats.dtype in (torch.float32, torch.float64)
            and acceleration_enabled("eqx", kernel="conv")
        ):
            return uv_convolution(
                self,
                node_feats,
                None,
                conv_weights,
                edge_index,
                wigner,
                wigner_inv,
                edge_cutoff,
                radial_network=radial_network,
                edge_pairs=edge_pairs,
                num_nodes=num_nodes,
            )
        node_features, source_features, target_features = self._to_local(
            node_feats, edge_index, wigner
        )
        message = self._convolution(
            source_features,
            target_features,
            conv_weights,
        )
        return self._to_global(
            message,
            edge_index,
            wigner_inv,
            edge_cutoff,
            node_features.size(0) if num_nodes is None else num_nodes,
        )
