################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from e3nn import o3

import equivariantx as eqx
from equivariantx.nn.finetune import AdaptableWeights, has_adapter
from equivariantx.nn.linear import LinearWeights, load_weight_layout
from tace.utils.env import acceleration_enabled, eqx_backend

IndexedFeatures = tuple[tuple[torch.Tensor, torch.Tensor | None], ...]


def linear_weights(module):
    """Return channel matrices after adaptation and spectral scaling."""
    return module.internal_linear_weights()


def radial_features(features):
    """Keep edge, target and source partitions for a streamed radial network."""
    if isinstance(features, tuple):
        return tuple(
            (value, kind)
            for (value, _), kind in zip(features, ("edge", "target", "source"))
        )
    return features


class torchLinear(AdaptableWeights, torch.nn.Module):
    __constants__ = ["in_features", "out_features"]
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(
            torch.randn((out_features, in_features), **factory_kwargs)
        )
        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.alpha = 1.0 / math.sqrt(in_features)

    def base_matrices(self):
        return (self.weight.mT,)

    def raw_weight(self) -> torch.Tensor:
        return self.raw_matrices()[0].mT if has_adapter(self) else self.weight

    def get_weight(self) -> torch.Tensor:
        """Return the effective output-by-input matrix."""
        weight = self.raw_weight() * self.alpha
        if hasattr(self, "sigma_reparam"):
            weight = self.sigma_reparam(weight)
        return weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.get_weight(), self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class mlpLinear(AdaptableWeights, torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        alpha: float = 1.0,
        bias: bool = False,
        std: float = math.sqrt(3),
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha = alpha
        self.weight = torch.nn.Parameter(torch.empty((in_dim, out_dim)))
        torch.nn.init.uniform_(self.weight, -std, std)
        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(out_dim))
        else:
            self.register_parameter("bias", None)

    def get_weight(self) -> torch.Tensor:
        """Return the scaled weight, including an active low-rank update."""
        weight, scale = self.weight_and_scale()
        return weight * scale

    def base_matrices(self):
        return (self.weight,)

    def raw_weight(self) -> torch.Tensor:
        return self.raw_matrices()[0] if has_adapter(self) else self.weight

    def weight_and_scale(self) -> tuple[torch.Tensor, float]:
        """Return the effective matrix and its constant gain for grouped projections."""
        weight = self.raw_weight()
        if hasattr(self, "sigma_reparam"):
            weight = weight * self.sigma_reparam.factor(weight * self.alpha)
        return weight, self.alpha

    def forward(self, input: torch.Tensor | IndexedFeatures) -> torch.Tensor:
        """Project dense or partitioned inputs, gathering after projection.

        Each partition contains features and optional row indices. The result
        equals applying this linear map to their gathered concatenation.
        Scaling uses the full input width and the bias is applied once.
        """
        weight = self.get_weight()
        if isinstance(input, tuple):
            weights = weight.split([value.size(-1) for value, _ in input], dim=0)
            if (
                weight.is_cuda
                and weight.dtype in (torch.float32, torch.float64)
                and len(input) > 1
                and acceleration_enabled("eqx", kernel="linear")
            ):
                from equivariantx.ops.common.layout import gather_sum

                projected = [
                    torch.addmm(self.bias, value, part)
                    if i == 0 and self.bias is not None
                    else torch.mm(value, part)
                    for i, ((value, _), part) in enumerate(zip(input, weights))
                ]
                return gather_sum(projected, [index for _, index in input])
            output = None
            for (value, index), part in zip(input, weights):
                projected = (
                    torch.addmm(self.bias, value, part)
                    if output is None and self.bias is not None
                    else torch.mm(value, part)
                )
                if index is not None:
                    projected = projected.index_select(0, index)
                output = projected if output is None else output + projected
            return output
        if self.bias is None:
            return torch.mm(input, weight)
        else:
            return torch.addmm(self.bias, input, weight)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(in_dim={self.in_dim}, out_dim={self.out_dim} bias={self.bias is not None})"


def set_scalar_bias_layout(module: torch.nn.Module) -> int:
    """Register the scalar bias indices and return the number of scalar biases."""
    indices = torch.zeros(module.irreps_out.dim, dtype=torch.long)
    mask = torch.zeros_like(indices, dtype=torch.bool)
    module._0e_muls, module._0e_slices = [], []
    offset = 0
    for (mul, ir), section in zip(module.irreps_out, module.irreps_out.slices()):
        if ir.is_scalar():
            indices[section] = torch.arange(offset, offset + mul)
            mask[section] = True
            module._0e_muls.append(mul)
            module._0e_slices.append(section)
            offset += mul
    module.register_buffer("_bias_index", indices, persistent=False)
    module.register_buffer("_bias_mask", mask, persistent=False)
    return offset


class IrrepLinear(LinearWeights, torch.nn.Module):
    """Adapt EQX channel matrices to TACE model state dictionaries."""

    def _load_from_state_dict(self, state_dict, prefix, *args):
        load_weight_layout(self, state_dict, prefix)
        key = prefix + "bias"
        if self.bias is not None and key in state_dict:
            value = state_dict[key]
            if value.numel() == self.bias.numel():
                state_dict[key] = value.reshape(self.bias.shape)
        super()._load_from_state_dict(state_dict, prefix, *args)


class e3nnLinear(IrrepLinear):
    """Map channels independently within each matching irrep.

    Parameters
    ----------
    irreps_in, irreps_out : e3nn.o3.Irreps
        Input and output representations.
    bias : bool, optional
        Add biases to even scalar outputs. Defaults to True.
    internal_weights : bool, optional
        Own the trainable weights. Defaults to True.

    Examples
    --------
    >>> from tace.models.linear import e3nnLinear
    >>> layer = e3nnLinear("4x0e", "8x0e")
    >>> len(layer.weight)
    1
    """

    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        *,
        bias: bool = True,
        internal_weights: bool = True,
    ):
        super().__init__()

        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)

        self.linear = eqx.o3.Linear(
            irreps_in=self.irreps_in,
            irreps_out=self.irreps_out,
            internal_weights=False,
            shared_weights=internal_weights,
            backend=eqx_backend("linear"),
        )

        self.weight_numel = self.linear.weight_numel
        self._path_shapes = [tuple(ins.path_shape) for ins in self.linear.instructions]

        bias_acc = set_scalar_bias_layout(self)

        self.instructions = self.linear.instructions
        self.internal_weights = internal_weights
        if internal_weights:
            self.init_weights()
        else:
            self.weight_shapes = tuple(self._path_shapes)
            self.register_parameter("weight", None)

        if bias and bias_acc > 0:
            self.bias = torch.nn.Parameter(torch.zeros(bias_acc))
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Map channels within each irrep.

        Parameters
        ----------
        x : torch.Tensor
            Features with shape ``(..., irreps_in.dim)`` in ``mul_ir`` layout.
        weight : torch.Tensor or sequence of torch.Tensor, optional
            Flat coefficients or one matrix per path. Supply only when
            ``internal_weights=False``; leading dimensions broadcast with x.

        Returns
        -------
        torch.Tensor
            Features with shape ``(..., irreps_out.dim)``.
        """
        if self.weight is None:
            if weight is None:
                raise RuntimeError(
                    "Weights must be provided when internal_weights=False."
                )
        else:
            if weight is not None:
                raise RuntimeError(
                    "Weights must not be provided when internal_weights=True."
                )
            weight = linear_weights(self)

        out = self.linear(x, weight)

        if self.bias is not None:
            bias = self.bias.index_select(0, self._bias_index)
            out = out + bias * self._bias_mask

        return out

    def __repr__(self):
        return repr(self.linear) + f"(bias={self.bias is not None})"


class ElementEmbedding(e3nnLinear):
    """Look up scalar features with the normalization of an e3nn Linear.

    Parameters
    ----------
    num_elements : int
        Number of element types.
    num_channels : int
        Number of scalar output channels.
    bias : bool, optional
        Add a shared scalar bias.

    Examples
    --------
    >>> embedding = ElementEmbedding(3, 8)
    >>> embedding(torch.tensor([0, 2])).shape
    torch.Size([2, 8])
    """

    def __init__(self, num_elements: int, num_channels: int, bias: bool = True):
        super().__init__(f"{num_elements}x0e", f"{num_channels}x0e", bias=bias)
        self.num_embeddings = num_elements
        self.num_channels = num_channels
        self.path_weight = self.linear.instructions[0].path_weight

    def forward(self, node_type: torch.Tensor) -> torch.Tensor:
        weight = linear_weights(self)[0]
        output = weight[node_type] * self.path_weight
        if self.bias is not None:
            output = output + self.bias
        return output


class e3nnElementLinear(IrrepLinear):
    """Apply an element-specific equivariant channel map.

    Parameters
    ----------
    irreps_in, irreps_out : e3nn.o3.Irreps
        Input and output representations.
    bias : bool, optional
        Add biases to even scalar outputs. Defaults to True.
    num_elements : int
        Number of independent element matrices.

    Examples
    --------
    >>> from tace.models.linear import e3nnElementLinear
    >>> layer = e3nnElementLinear("4x0e", "8x0e", num_elements=2)
    >>> len(layer.weight)
    1
    """

    use_eqx_linear = False

    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        *,
        bias: bool = True,
        num_elements: int,
    ):
        super().__init__()

        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.num_elements = num_elements

        self.linear = eqx.o3.Linear(
            irreps_in=self.irreps_in,
            irreps_out=self.irreps_out,
            internal_weights=False,
            shared_weights=False,
            backend=eqx_backend("linear"),
        )
        weight_numel = self.linear.weight_numel
        self.eqx_linear = eqx.o3.ElementLinear(self.linear)
        self.torch_linear = eqx.o3.ElementLinear(self.linear, backend="torch")
        self._path_shapes = [tuple(ins.path_shape) for ins in self.linear.instructions]

        bias_acc = set_scalar_bias_layout(self)

        self.instructions = self.linear.instructions
        self.weight_numel = weight_numel
        self.internal_weights = True
        self.init_weights(leading_shape=(num_elements,))
        if bias and bias_acc > 0:
            self.bias = torch.nn.Parameter(torch.zeros(num_elements * bias_acc))
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
    ) -> torch.Tensor:
        """Map channels using each node's element.

        Parameters
        ----------
        x : torch.Tensor
            Features with shape ``(nodes, irreps_in.dim)`` in ``mul_ir`` layout.
        node_type : torch.Tensor
            Element indices with shape ``(nodes,)``.

        Returns
        -------
        torch.Tensor
            Features with shape ``(nodes, irreps_out.dim)``.
        """
        weight = linear_weights(self)
        bias = (
            self.bias.reshape(self.num_elements, -1) if self.bias is not None else None
        )
        if x.is_cuda and (
            self.use_eqx_linear or acceleration_enabled("eqx", kernel="linear")
        ):
            out = self.eqx_linear(x, weight, node_type)
        else:
            out = self.torch_linear(x, weight, node_type)
        if bias is not None:
            bias = bias[node_type]
            bias = bias.index_select(1, self._bias_index)
            out = out + bias * self._bias_mask
        return out

    def __repr__(self):
        return "Element" + repr(self.linear) + f"(bias={self.bias is not None})"


class e3nnMoEElementLinear(IrrepLinear):
    """Apply independent equivariant channel maps per element and expert.

    Parameters
    ----------
    irreps_in, irreps_out : e3nn.o3.Irreps
        Input and output representations.
    bias : bool, optional
        Add biases to even scalar outputs. Defaults to True.
    num_elements : int
        Number of elements.
    num_experts : int
        Number of independent experts per element.

    Examples
    --------
    >>> from tace.models.linear import e3nnMoEElementLinear
    >>> layer = e3nnMoEElementLinear("4x0e", "8x0e", num_elements=2, num_experts=2)
    >>> len(layer.weight)
    1
    """

    use_eqx_linear = False

    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_out: o3.Irreps,
        *,
        bias: bool = True,
        num_elements: int,
        num_experts: int,
    ):
        super().__init__()

        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.num_elements = num_elements
        self.num_experts = num_experts

        if num_experts < 1:
            raise ValueError(f"num_experts must be positive, got {num_experts}")

        invalid_in = [mul for mul, _ in self.irreps_in if mul % num_experts != 0]
        invalid_out = [mul for mul, _ in self.irreps_out if mul % num_experts != 0]
        if invalid_in or invalid_out:
            raise ValueError(
                "every input and output irrep multiplicity must be divisible by "
                f"num_experts={num_experts}, got invalid input multiplicities="
                f"{invalid_in} and output multiplicities={invalid_out}"
            )

        self.expert_irreps_in = o3.Irreps(
            [(mul // num_experts, ir) for mul, ir in self.irreps_in]
        )
        self.expert_irreps_out = o3.Irreps(
            [(mul // num_experts, ir) for mul, ir in self.irreps_out]
        )
        self.linear = eqx.o3.Linear(
            self.expert_irreps_in,
            self.expert_irreps_out,
            internal_weights=False,
            shared_weights=False,
            backend=eqx_backend("linear"),
        )
        self._input_slices = list(self.irreps_in.slices())
        self._output_slices = list(self.irreps_out.slices())
        self._output_dims = [ir.dim for _, ir in self.irreps_out]
        self._output_expert_muls = [
            mul // self.num_experts for mul, _ in self.irreps_out
        ]
        self._path_shapes = [tuple(ins.path_shape) for ins in self.linear.instructions]
        self.eqx_linear = eqx.o3.MoEElementLinear(self.linear, num_experts)
        self.torch_linear = eqx.o3.MoEElementLinear(
            self.linear, num_experts, backend="torch"
        )

        self.instructions = self.linear.instructions
        self.weight_numel = self.linear.weight_numel
        self.internal_weights = True
        self.init_weights(leading_shape=(num_elements, num_experts))

        self._bias_out_indices = []
        bias_numel = 0
        for out_idx, (mul, ir) in enumerate(self.expert_irreps_out):
            if ir.is_scalar():
                self._bias_out_indices.append((out_idx, bias_numel, bias_numel + mul))
                bias_numel += mul
        if bias and bias_numel > 0:
            self.bias = torch.nn.Parameter(
                torch.zeros(num_elements, num_experts, bias_numel)
            )
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        x: torch.Tensor,
        node_type: torch.Tensor,
    ) -> torch.Tensor:
        """Map each node's expert channels with its element-specific matrices.

        Parameters
        ----------
        x : torch.Tensor
            Features with shape ``(nodes, irreps_in.dim)``. Each irrep contains
            ``(num_experts, multiplicity, components)`` before flattening.
        node_type : torch.Tensor
            Element indices with shape ``(nodes,)``.

        Returns
        -------
        torch.Tensor
            Features with shape ``(nodes, irreps_out.dim)`` in the same ordering.
        """
        weight = linear_weights(self)
        if x.is_cuda and (
            self.use_eqx_linear or acceleration_enabled("eqx", kernel="linear")
        ):
            out = self.eqx_linear(x, weight, node_type)
        else:
            out = self.torch_linear(x, weight, node_type)
        if self.bias is None:
            return out
        outputs = [
            out[:, sl].reshape(x.shape[0], self.num_experts, mul, dim)
            for sl, mul, dim in zip(
                self._output_slices, self._output_expert_muls, self._output_dims
            )
        ]
        bias = self.bias[node_type]
        for out_idx, start, end in self._bias_out_indices:
            outputs[out_idx] = outputs[out_idx] + bias[:, :, start:end].unsqueeze(-1)
        return torch.cat([output.flatten(1) for output in outputs], dim=-1)

    def __repr__(self):
        return (
            "MoE"
            + repr(self.linear)
            + f"(bias={self.bias is not None}, num_experts={self.num_experts})"
        )
