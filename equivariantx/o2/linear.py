"""Equivariant linear maps between O(2) features."""

import math
from typing import NamedTuple, Optional, Sequence, Union

import torch

from ..nn.element_linear import ElementLinear as ElementLinearBase
from ..nn.linear import LinearRepr, LinearWeights, bias_indices, flat_weights
from ..ops import resolve_backend
from ..ops.common.torch.linear import linear_layout
from ..ops.precision import validate_module_precision
from ..ops.torch.o2 import linear as torch_kernel
from ..utils.layout import check_layout, feature_layout
from .irreps import Irreps, IrrepsLike


class Instruction(NamedTuple):
    i_in: int
    i_out: int
    path_shape: tuple[int, ...]
    path_weight: float


class Linear(LinearWeights, torch.nn.Module):
    """Linear operation equivariant to O(2) and time reversal.

    Parameters
    ----------
    irreps_in : Irreps, str, or sequence
        Input representation.
    irreps_out : Irreps, str, or sequence
        Output representation.
    internal_weights : bool, optional
        Store trainable weights and biases in the module. Defaults to ``True``
        unless ``shared_weights=False``. Otherwise, supply them to :meth:`forward`.
    shared_weights : bool, optional
        Share weights over batch dimensions. Defaults to ``True``;
        required when ``internal_weights=True``.
    instructions : sequence of tuple of int, optional
        Paths ``(i_in, i_out)`` connecting identical irreps. Defaults to all
        compatible input-output pairs.
    biases : bool or sequence of bool, optional
        Enable biases for all eligible outputs or per output entry. Only
        reflection- and time-even scalars admit biases. Partial selections
        display zero-based indices, e.g. ``bias=out[0, 2]``.
    path_normalization : {"element", "path"}, optional
        ``"element"`` normalizes by the total input multiplicity, while
        ``"path"`` assigns equal variance to each path.
    weight_layout : {"list", "flat"}, optional
        Store one matrix per path (default), or a flat parameter tensor.
        External weights accept either layout.

    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        Native kernels fuse shared channel maps; CPU
        and general broadcasted parameters use Torch.

    Examples
    --------
    >>> from equivariantx import o2
    >>> linear = o2.Linear("4x0e + 2x1m", "2x0e + 3x1m")
    >>> linear.weight_numel
    14
    >>> x = linear.irreps_in.randn(5, -1)
    >>> linear(x).shape
    torch.Size([5, 8])
    """

    def __init__(
        self,
        irreps_in: IrrepsLike,
        irreps_out: IrrepsLike,
        *,
        internal_weights: Optional[bool] = None,
        shared_weights: Optional[bool] = None,
        instructions: Optional[Sequence[tuple[int, int]]] = None,
        biases: Union[bool, Sequence[bool]] = False,
        path_normalization: str = "element",
        weight_layout: str = "list",
        layout: str = "ir_mul",
        backend: str | None = None,
    ) -> None:
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend

        if path_normalization not in ("element", "path"):
            raise ValueError("path_normalization must be 'element' or 'path'.")
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        self.path_normalization = path_normalization

        if instructions is None:
            instructions = [
                (i_in, i_out)
                for i_in, (_, ir_in) in enumerate(self.irreps_in)
                for i_out, (_, ir_out) in enumerate(self.irreps_out)
                if ir_in == ir_out
            ]
        else:
            instructions = list(instructions)

        for instruction in instructions:
            if not isinstance(instruction, tuple) or len(instruction) != 2:
                raise TypeError("Each Linear instruction must be (i_in, i_out).")
            i_in, i_out = instruction
            if not isinstance(i_in, int):
                raise TypeError("Linear instruction indices must be integers.")
            if not isinstance(i_out, int):
                raise TypeError("Linear instruction indices must be integers.")
            if not 0 <= i_in < len(self.irreps_in):
                raise IndexError(f"{i_in} is not a valid index for irreps_in.")
            if not 0 <= i_out < len(self.irreps_out):
                raise IndexError(f"{i_out} is not a valid index for irreps_out.")
            if self.irreps_in[i_in].ir != self.irreps_out[i_out].ir:
                raise ValueError(f"{i_in} and {i_out} do not have the same irrep.")

        weighted_instructions = []
        for i_in, i_out in instructions:
            mul_in = self.irreps_in[i_in].mul
            if path_normalization == "element":
                denominator = sum(
                    self.irreps_in[j_in].mul
                    for j_in, j_out in instructions
                    if j_out == i_out
                )
            else:
                denominator = mul_in * sum(j_out == i_out for _, j_out in instructions)
            path_weight = 1.0 if denominator == 0 else denominator**-0.5
            weighted_instructions.append(
                Instruction(
                    i_in,
                    i_out,
                    (mul_in, self.irreps_out[i_out].mul),
                    path_weight,
                )
            )

        self.bias_indices = bias_indices(self.irreps_out, biases)
        bias_instructions = [
            Instruction(-1, j, (self.irreps_out[j].mul,), 1.0)
            for j in self.bias_indices
        ]
        self.instructions = tuple(weighted_instructions + bias_instructions)
        self._weight_instructions = tuple(weighted_instructions)
        self._bias_instructions = tuple(bias_instructions)

        if shared_weights is False and internal_weights is None:
            internal_weights = False
        if shared_weights is None:
            shared_weights = True
        if internal_weights is None:
            internal_weights = True
        if internal_weights and not shared_weights:
            raise ValueError("Internal weights require shared_weights=True.")
        self.internal_weights = bool(internal_weights)
        self.shared_weights = bool(shared_weights)

        self.weight_numel = sum(
            math.prod(instruction.path_shape)
            for instruction in self._weight_instructions
        )
        self.bias_numel = sum(
            math.prod(instruction.path_shape) for instruction in self._bias_instructions
        )
        self.init_weights(weight_layout)
        if self.internal_weights and self.bias_numel > 0:
            self.bias = torch.nn.Parameter(torch.zeros(self.bias_numel))
        else:
            self.register_buffer("bias", torch.empty(0))

        self._input_slices = self.irreps_in.slices()
        weight_offsets = []
        offset = 0
        for instruction in self._weight_instructions:
            size = math.prod(instruction.path_shape)
            weight_offsets.append((offset, size))
            offset += size
        self._weight_offsets = tuple(weight_offsets)
        self._input_sizes = tuple(ir_mul.dim for ir_mul in self.irreps_in)
        self._weight_sizes = tuple(size for _, size in weight_offsets)
        bias_offsets = {}
        offset = 0
        for instruction in self._bias_instructions:
            size = math.prod(instruction.path_shape)
            bias_offsets[instruction.i_out] = (offset, size)
            offset += size
        self._bias_offsets = bias_offsets
        self.layout = check_layout(layout)
        self.channel_layout = linear_layout(
            [(ir.dim, mul) for mul, ir in self.irreps_in],
            [(ir.dim, mul) for mul, ir in self.irreps_out],
            self.instructions,
        )
        self.channel_metadata = repr((self.layout, self.channel_layout))

        output_mask = []
        for i_out, ir_mul in enumerate(self.irreps_out):
            connected = any(
                instruction.i_out == i_out for instruction in self.instructions
            )
            output_mask.append(
                torch.ones(ir_mul.dim) if connected else torch.zeros(ir_mul.dim)
            )
        self.register_buffer(
            "output_mask",
            torch.cat(output_mask) if output_mask else torch.ones(0),
            persistent=False,
        )

    def forward(
        self,
        features: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply the linear map.

        Parameters
        ----------
        features : torch.Tensor
            Input with shape ``(..., irreps_in.dim)`` in the selected layout.
        weight : torch.Tensor or sequence of torch.Tensor, optional
            Flat coefficients ending in ``weight_numel`` or one matrix per
            instruction. Leading dimensions broadcast with ``features``.
            Omit to use the internal parameters.
        bias : torch.Tensor, optional
            External biases with dimension ``bias_numel``. Leading
            dimensions follow the same broadcasting rules as ``weight``.

        Returns
        -------
        torch.Tensor
            Output with shape ``(..., irreps_out.dim)`` over the broadcast
            leading shape.
        """
        weight = self.get_weights(weight, features)
        validate_module_precision(self, (features, weight, bias))
        if features.ndim < 1 or features.size(-1) != self.irreps_in.dim:
            raise ValueError(
                "Linear feature trailing dimension must be "
                f"{self.irreps_in.dim}, got {tuple(features.shape)}."
            )
        if bias is None:
            if self.bias_numel > 0 and not self.internal_weights:
                raise RuntimeError(
                    "Biases must be provided when internal_weights=False."
                )
            bias = self.bias if self.bias_numel else features.new_empty(0)
        if bias.ndim < 1 or bias.size(-1) != self.bias_numel:
            raise ValueError(
                f"Linear bias trailing dimension must be {self.bias_numel}."
            )
        try:
            leading_shape = torch.broadcast_shapes(
                features.shape[:-1],
                weight.shape[:-1],
                bias.shape[:-1],
            )
        except RuntimeError as error:
            raise ValueError(
                "Linear feature, weight, and bias batch dimensions do not broadcast."
            ) from error

        if self.backend == "cuda" and features.is_cuda:
            from ..ops.cuda.o2 import linear as cuda_kernel

            return cuda_kernel.linear(self, features, weight, bias, leading_shape)
        return torch_kernel.linear(self, features, weight, bias, leading_shape)


class ElementLinear(ElementLinearBase):
    """Apply element-dependent O(2) Linear paths.

    Parameters
    ----------
    linear : Linear
        Map defining irreps, paths and normalization. Weights are
        supplied to :meth:`forward`; the map's parameters are not copied.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use PyTorch.
    element_mode : {"pair", "single"}, optional
        Independent weights for each ordered element pair, or each element.
        Defaults to ``"pair"``.
    layout : {"mul_ir", "ir_mul"}, optional
        Feature layout. Defaults to the supplied map's layout.
    biases : bool or sequence of bool, optional
        Select invariant scalar output entries. Inherits the map's selection
        by default. Supply the corresponding bias table to :meth:`forward`.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o2
    >>> linear = o2.Linear("2x0e + 2x1m", "3x0e + 2x1m")
    >>> layer = o2.ElementLinear(linear, biases=True)
    >>> x = torch.randn(4, linear.irreps_in.dim)
    >>> source = torch.tensor([0, 1, 0, 1])
    >>> target = torch.tensor([1, 0, 1, 1])
    >>> weight = torch.randn(2, 2, linear.weight_numel)
    >>> bias = torch.zeros(2, 2, layer.bias_numel)
    >>> layer(x, weight, source, target, bias=bias).shape
    torch.Size([4, 7])
    """

    def __init__(
        self, linear, backend=None, *, element_mode="pair", layout=None, biases=None
    ):
        backend = resolve_backend(backend)
        super().__init__(
            linear,
            backend,
            element_mode,
            (getattr(linear, "layout", None) or "ir_mul") if layout is None else layout,
            biases=biases,
        )


class MoEElementLinear(ElementLinear):
    """Apply an independent O(2) element map to each expert's channels.

    Parameters
    ----------
    linear : Linear
        Paths and scalar biases of one expert.
    num_experts : int
        Number of independently weighted channel groups per output entry.
    backend, element_mode, layout, biases
        As in :class:`ElementLinear`.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o2
    >>> layer = o2.MoEElementLinear(o2.Linear("0e", "0e", biases=True), 2)
    >>> z = torch.tensor([0, 1])
    >>> w = torch.ones(2, 2, 2, 1)
    >>> layer(torch.ones(2, 2), w, z, z, bias=w).shape
    torch.Size([2, 2])
    """

    def __init__(
        self,
        linear,
        num_experts,
        backend=None,
        *,
        element_mode="pair",
        layout=None,
        biases=None,
    ):
        super().__init__(
            linear, backend, element_mode=element_mode, layout=layout, biases=biases
        )
        self._set_experts(num_experts)


class UuLinear(LinearRepr, torch.nn.Module):
    """Mix equivalent O(2) representations without mixing channels.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in : Irreps, str, or sequence
        Input representation.
    irreps_out : Irreps, str, or sequence
        Output representation.
    num_channel : int
        Number of matching channels. Each multiplicity must be divisible by
        this value and is interpreted as ``(copies, num_channel)``.
    path_mode : {"sum", "expand"}, optional
        Sum input copies or retain each input-output copy path as a separate
        output channel. The external weight layout is identical in both modes.
    backend : {None, "torch", "cuda"}, optional
        Execution backend. Native kernels accept shared or per-node weights.
        CPU tensors and general broadcasts use PyTorch.

    Notes
    -----
    Summed paths are normalized by the inverse square root of the number of
    input irrep copies. Expanded paths have unit normalization. Weights are
    external; biases are not supported.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o2
    >>> linear = o2.UuLinear("4x0e + 2x1m", "2x0e + 2x1m", num_channel=2)
    >>> x = linear.irreps_in.randn(5, -1)
    >>> weight = torch.randn(5, linear.weight_numel)
    >>> linear(x, weight).shape
    torch.Size([5, 6])
    """

    def __init__(
        self,
        irreps_in: IrrepsLike,
        irreps_out: IrrepsLike,
        num_channel: int,
        *,
        path_mode: str = "sum",
        backend: str | None = None,
        layout="ir_mul",
    ) -> None:
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        self.num_channel = num_channel
        if path_mode not in ("sum", "expand"):
            raise ValueError("path_mode must be 'sum' or 'expand'.")
        self.path_mode = path_mode
        self.requested_irreps_out = self.irreps_out
        if num_channel < 1 or any(
            mul % num_channel for mul, _ in self.irreps_in + self.irreps_out
        ):
            raise ValueError("num_channel must divide every positive multiplicity.")
        self.instructions = tuple(
            Instruction(
                i_in,
                i_out,
                (mul_in // num_channel, mul_out // num_channel, num_channel),
                1.0
                if path_mode == "expand"
                else (self.irreps_in.count(ir_in) // num_channel) ** -0.5,
            )
            for i_in, (mul_in, ir_in) in enumerate(self.irreps_in)
            for i_out, (mul_out, ir_out) in enumerate(self.irreps_out)
            if ir_in == ir_out and mul_in and mul_out
        )
        self.weight_numel = sum(
            math.prod(instruction.path_shape) for instruction in self.instructions
        )
        self.weight_shape = (self.weight_numel,)
        self.weight_shapes = tuple(ins.path_shape for ins in self.instructions)
        self._input_slices = self.irreps_in.slices()
        self._instructions_by_output = tuple(
            tuple(i for i, ins in enumerate(self.instructions) if ins.i_out == i_out)
            for i_out in range(len(self.irreps_out))
        )
        offsets = []
        offset = 0
        for instruction in self.instructions:
            size = math.prod(instruction.path_shape)
            offsets.append((offset, size))
            offset += size
        self._weight_offsets = tuple(offsets)
        self._input_sizes = tuple(ir_mul.dim for ir_mul in self.irreps_in)
        self._weight_sizes = tuple(size for _, size in offsets)
        if path_mode == "expand":
            self.irreps_out = Irreps(
                (
                    sum(
                        math.prod(self.instructions[i].path_shape)
                        for i in self._instructions_by_output[j]
                    ),
                    ir,
                )
                for j, (_, ir) in enumerate(self.requested_irreps_out)
            )

        from ..ops.common.torch.uu_linear import layout as uu_layout

        self.uu_metadata = uu_layout(
            "ir_mul",
            [(ir.dim, mul) for mul, ir in self.irreps_in],
            [(ir.dim, mul) for mul, ir in self.irreps_out],
            self.instructions,
            num_channel,
            path_mode,
        )
        self.layout = check_layout(layout)
        self.features_layout = feature_layout(
            self.irreps_in, self.layout, "ir_mul", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "ir_mul", self.backend
        )

    def forward(self, features: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Apply externally weighted channelwise paths.

        Parameters
        ----------
        features : torch.Tensor
            Input with shape ``(..., irreps_in.dim)``.
        weight : torch.Tensor
            Weights with shape ``(..., weight_numel)``, ordered as
            ``(copies_in, copies_out, num_channel)`` within each instruction.
            Leading dimensions must broadcast with the input.

        Returns
        -------
        torch.Tensor
            Output with shape ``(..., irreps_out.dim)`` over the broadcast
            leading dimensions.
        """
        if self.features_layout is not None:
            features = self.features_layout(features)
        weight = flat_weights(weight, self.weight_shapes, features)
        validate_module_precision(self, (features, weight))
        if features.ndim < 1 or features.size(-1) != self.irreps_in.dim:
            raise ValueError(f"UuLinear features must end in {self.irreps_in.dim}.")
        if weight.ndim < 1 or weight.size(-1) != self.weight_numel:
            raise ValueError(f"UuLinear weights must end in {self.weight_numel}.")
        if self.backend == "cuda" and features.is_cuda:
            from ..ops.cuda.o2 import linear as cuda_kernel

            result = cuda_kernel.uu_linear(self, features, weight)
        else:
            result = torch_kernel.uu_linear(self, features, weight)
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )
