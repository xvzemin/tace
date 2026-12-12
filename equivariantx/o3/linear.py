"""Channel-linear maps in spherical O(3) storage."""

import math
from typing import NamedTuple

import torch
from e3nn.o3 import Irreps

from ..nn.element_linear import ElementLinear as ElementLinearBase
from ..nn.linear import LinearWeights, load_weight_layout, weight_matrices
from ..ops import resolve_backend
from ..ops.common.torch.linear import linear_layout
from ..ops.precision import validate_precision
from ..utils.layout import check_layout, component_channels, flatten_channels


class Instruction(NamedTuple):
    i_in: int
    i_out: int
    path_shape: tuple[int, ...]
    path_weight: float


class Linear(LinearWeights, torch.nn.Module):
    """Apply an O(3)-equivariant linear map in the selected feature layout.

    Parameters
    ----------
    irreps_in, irreps_out : e3nn.o3.Irreps or str
        Input and output representations. Repeated entries retain independent paths.
    f_in, f_out : int, optional
        Additional input and output feature axes. Supply both or neither.
    internal_weights : bool, optional
        Own trainable weights and biases. Defaults to ``shared_weights``.
    shared_weights : bool, optional
        Share parameters over batch dimensions. Defaults to True.
    instructions : list of tuple of int, optional
        Input/output entry pairs. Defaults to all matching irreps.
    biases : bool or list of bool, optional
        Enable biases on invariant scalar outputs. Defaults to False.
    path_normalization : {"element", "path"}, optional
        Normalize by input multiplicity or by incoming path count.
    _optimize_einsums : bool, optional
        Retained e3nn contraction-policy argument. EQX selects its own kernels.
    layout : {"mul_ir", "ir_mul"}, optional
        Order within each feature block.
    weight_layout : {"list", "flat"}, optional
        Internal parameter storage. Defaults to one matrix per path.
        External weights accept either layout. Loading converts either layout.
    backend : {None, "torch", "cuda"}, optional
        Execution backend. CPU inputs use PyTorch.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.o3 import Linear
    >>> layer = Linear("2x0e + 3x1o", "4x0e + 2x1o")
    >>> [tuple(weight.shape) for weight in layer.weight]
    [(2, 4), (3, 2)]
    >>> layer(torch.randn(5, 11)).shape
    torch.Size([5, 10])
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        *,
        f_in=None,
        f_out=None,
        internal_weights=None,
        shared_weights=None,
        instructions=None,
        biases=False,
        path_normalization="element",
        _optimize_einsums=None,
        weight_layout="list",
        layout="mul_ir",
        backend=None,
    ):
        super().__init__()
        self.irreps_in, self.irreps_out = Irreps(irreps_in), Irreps(irreps_out)
        self.backend = resolve_backend(backend)
        self.layout = check_layout(layout)
        self.f_in, self.f_out = f_in, f_out
        self._optimize_einsums = _optimize_einsums
        if (f_in is None) != (f_out is None):
            raise ValueError("f_in and f_out must be supplied together.")
        if path_normalization not in ("element", "path"):
            raise ValueError("path_normalization must be 'element' or 'path'.")
        self.path_normalization = path_normalization
        self.shared_weights = True if shared_weights is None else shared_weights
        self.internal_weights = (
            self.shared_weights if internal_weights is None else internal_weights
        )
        if self.internal_weights and not self.shared_weights:
            raise ValueError("Internal weights require shared_weights=True.")
        paths = (
            list(instructions)
            if instructions is not None
            else [
                (i, j)
                for i, (_, a) in enumerate(self.irreps_in)
                for j, (_, b) in enumerate(self.irreps_out)
                if a == b
            ]
        )
        for i, j in paths:
            if not 0 <= i < len(self.irreps_in) or not 0 <= j < len(self.irreps_out):
                raise IndexError("Linear instruction index is out of range.")
            if self.irreps_in[i].ir != self.irreps_out[j].ir:
                raise ValueError("Linear paths must connect identical irreps.")
        self.instructions = []
        for i, j in paths:
            denominator = sum(
                self.irreps_in[k if path_normalization == "element" else i].mul
                for k, dest in paths
                if dest == j
            ) * (1 if f_in is None else f_in)
            self.instructions.append(
                Instruction(
                    i,
                    j,
                    (self.irreps_in[i].mul, self.irreps_out[j].mul),
                    (denominator or 1) ** -0.5,
                )
            )
        if biases is None:
            biases = False
        if isinstance(biases, bool):
            biases = [biases and ir.is_scalar() for _, ir in self.irreps_out]
        if len(biases) != len(self.irreps_out) or any(
            enabled and not ir.is_scalar()
            for enabled, (_, ir) in zip(biases, self.irreps_out)
        ):
            raise ValueError("Biases must select invariant scalar outputs.")
        self.weight_numel = sum(math.prod(ins.path_shape) for ins in self.instructions)
        self.instructions.extend(
            Instruction(-1, j, (mul,), 1.0)
            for j, ((mul, _), enabled) in enumerate(zip(self.irreps_out, biases))
            if enabled
        )
        self.bias_numel = sum(
            mul for (mul, _), enabled in zip(self.irreps_out, biases) if enabled
        )
        self.init_weights(weight_layout, () if f_in is None else (f_in, f_out))
        if self.internal_weights and self.bias_numel:
            self.bias = torch.nn.Parameter(
                torch.zeros(*(() if f_out is None else (f_out,)), self.bias_numel)
            )
        else:
            self.register_buffer("bias", torch.empty(0))
        self.input_dim = self.irreps_in.dim
        self.input_paths = tuple(
            (entry.mul, entry.ir.dim, section)
            for entry, section in zip(self.irreps_in, self.irreps_in.slices())
        )
        self.output_paths = tuple(
            (entry.mul, entry.ir.dim) for entry in self.irreps_out
        )
        self.channel_layout = linear_layout(
            [(ir.dim, mul) for mul, ir in self.irreps_in],
            [(ir.dim, mul) for mul, ir in self.irreps_out],
            self.instructions,
        )
        self.channel_metadata = repr((self.layout, self.channel_layout))
        connected = {ins.i_out for ins in self.instructions if all(ins.path_shape)}
        self.register_buffer(
            "output_mask",
            torch.cat(
                [
                    torch.full((entry.dim,), float(i in connected))
                    for i, entry in enumerate(self.irreps_out)
                ]
            )
            if self.irreps_out
            else torch.empty(0),
            persistent=False,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        state_dict.pop(prefix + "output_mask", None)
        load_weight_layout(self, state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, features, weight=None, bias=None):
        """Evaluate the map with optional external coefficients.

        Parameters
        ----------
        features : torch.Tensor
            Shape ``(..., irreps_in.dim)`` or ``(..., f_in, irreps_in.dim)``.
        weight : torch.Tensor or sequence of torch.Tensor, optional
            Flat coefficients ending in ``weight_numel``, or one matrix ending
            in ``(mul_in, mul_out)`` per path. With feature axes, use a matrix
            ``(f_in * mul_in, f_out * mul_out)`` or its e3nn instruction view.
            Unshared weights prepend batch dimensions.
        bias : torch.Tensor, optional
            Biases ending in ``bias_numel``, preceded by ``f_out`` when enabled.

        Returns
        -------
        torch.Tensor
            Shape ``(..., irreps_out.dim)`` or ``(..., f_out, irreps_out.dim)``.
        """
        if features.shape[-1] != self.input_dim:
            raise ValueError("The feature dimension does not match irreps_in.")
        if weight is None:
            if not self.internal_weights and self.weight_numel:
                raise RuntimeError(
                    "Weights must be provided when internal_weights=False."
                )
            weight = (
                self.weight
                if self.internal_weights
                else features.new_empty(self.weight_shape)
            )
            if self.internal_weights and hasattr(self, "sigma_reparam"):
                weight = self.sigma_reparam(self.channel_matrices(weight))
        if self.f_in is None or isinstance(weight, torch.Tensor):
            matrices = weight_matrices(weight, self.weight_shapes)
        elif weight is self.weight:
            matrices = self.instruction_matrices(weight)
        else:
            matrices = self.instruction_matrices(self.channel_matrices(weight))
        if bias is None:
            if self.bias_numel and not self.internal_weights:
                raise RuntimeError(
                    "Biases must be provided when internal_weights=False."
                )
            bias = self.bias
        validate_precision((features, matrices, bias))
        if bias.shape[-1] != self.bias_numel:
            raise ValueError("Bias size does not match the instructions.")
        if self.shared_weights and any(
            w.ndim != (2 if self.f_in is None else 4) for w in matrices
        ):
            raise ValueError("Shared weights cannot carry batch dimensions.")
        if self.f_in is None and self.backend == "cuda" and features.is_cuda:
            from ..ops.common.cuda.channel_linear import evaluate
            from ..ops.common.torch.channel_linear import supported
            from ..utils.autograd import forward_ad_active

            flat = self.get_weights(weight, features)
            if (
                supported(features, flat, bias, self.channel_layout)
                and not forward_ad_active()
            ):
                return evaluate(self.channel_metadata, features, flat, bias)
        axes = 1 if self.f_in is None else 2
        leading = torch.broadcast_shapes(
            features.shape[:-axes],
            *(w.shape[: -(axes * 2)] for w in matrices),
            bias.shape[:-axes] if self.bias_numel else (),
        )
        zero = features[..., :0].sum() + bias[..., :0].sum()
        terms = [[] for _ in self.output_paths]
        offset, index = 0, 0
        for ins in self.instructions:
            co, dim = self.output_paths[ins.i_out]
            if ins.i_in < 0:
                value = bias[..., offset : offset + co].unsqueeze(-2)
                offset += co
            else:
                ci, _, section = self.input_paths[ins.i_in]
                block = component_channels(features[..., section], ci, dim, self.layout)
                matrix = matrices[index]
                index += 1
                if self.f_in is None:
                    value = block @ matrix
                else:
                    value = torch.einsum("...udi,...uvij->...vdj", block, matrix)
                value = value * ins.path_weight
                zero = zero + matrix[..., :0].sum()
            terms[ins.i_out].append(value)
        outputs = []
        for values, (mul, dim) in zip(terms, self.output_paths):
            shape = (*leading, *(() if self.f_out is None else (self.f_out,)), dim, mul)
            value = (
                sum(values[1:], values[0]).expand(shape)
                if values
                else features.new_zeros(shape)
            )
            outputs.append(flatten_channels(value, self.layout))
        if outputs:
            return torch.cat(outputs, dim=-1) + zero
        return (
            features.new_zeros(
                (*leading, *(() if self.f_out is None else (self.f_out,)), 0)
            )
            + zero
        )

    def extra_repr(self):
        return f"{self.irreps_in} -> {self.irreps_out} | {self.weight_numel} weights"


class ElementLinear(ElementLinearBase):
    """Apply element-dependent Linear paths in the selected feature layout.

    Parameters
    ----------
    linear : Linear or co3.Linear
        Unbiased map defining irreps, paths and normalization. Its parameters
        are not copied; weights are supplied to :meth:`forward`.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use PyTorch.
    element_mode : {"single", "pair"}, optional
        Independent weights for each element, or each ordered element pair.
        Defaults to ``"single"``.

    Examples
    --------
    >>> from equivariantx.o3 import ElementLinear, Linear
    >>> import torch
    >>> linear = Linear("2x0e + 2x1o", "3x0e + 2x1o")
    >>> layer = ElementLinear(linear)
    >>> x = torch.randn(5, linear.irreps_in.dim)
    >>> weight = torch.randn(3, linear.weight_numel)
    >>> layer(x, weight, torch.tensor([0, 1, 2, 0, 1])).shape
    torch.Size([5, 9])
    """

    def __init__(self, linear, backend=None, *, element_mode="single", layout=None):
        backend = resolve_backend(backend)
        super().__init__(
            linear,
            backend,
            element_mode,
            (getattr(linear, "layout", None) or "mul_ir") if layout is None else layout,
        )


class MoEElementLinear(ElementLinear):
    """Apply independent element-dependent maps to expert channels.

    Parameters
    ----------
    linear : Linear
        Unbiased map defining one expert's paths and normalization.
    num_experts : int
        Number of experts. Each irrep stores ``(experts, channels, angular)``.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use PyTorch.
    element_mode : {"single", "pair"}, optional
        Single or two-endpoint element dependence. Defaults to ``"single"``.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.o3 import Linear, MoEElementLinear
    >>> linear = Linear("2x0e + 1x1o", "0e + 1o")
    >>> layer = MoEElementLinear(linear, num_experts=2)
    >>> weights = torch.randn(3, 2, layer.weight_numel)
    >>> features = torch.randn(4, layer.irreps_in.dim)
    >>> layer(features, weights, torch.tensor([0, 1, 2, 0])).shape
    torch.Size([4, 8])
    """

    def __init__(
        self, linear, num_experts, backend=None, *, element_mode="single", layout=None
    ):
        backend = resolve_backend(backend)
        super().__init__(linear, backend, element_mode=element_mode, layout=layout)
        if not isinstance(num_experts, int) or num_experts < 1:
            raise ValueError("num_experts must be a positive integer.")
        self.num_experts = num_experts
        self.input_dim *= num_experts
        self.output_dim *= num_experts
        self.irreps_in = type(linear.irreps_in)(
            [(mul * num_experts, ir) for mul, ir in linear.irreps_in]
        )
        self.irreps_out = type(linear.irreps_out)(
            [(mul * num_experts, ir) for mul, ir in linear.irreps_out]
        )
        self.paths = [
            (sx * num_experts, sw, sy * num_experts, ci, co, dim, scale)
            for sx, sw, sy, ci, co, dim, scale in self.paths
        ]
        self.set_metadata()
