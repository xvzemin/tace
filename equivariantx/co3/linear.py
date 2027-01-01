"""Channel-linear maps in Cartesian tensor storage."""

import math
from typing import NamedTuple

import torch

from equivariantx.utils.layout import check_layout

from ..nn.element_linear import ElementLinear as ElementLinearBase
from ..nn.linear import LinearWeights, bias_indices
from ..o3.linear import MoEElementLinear as MoEElementLinearBase
from ..ops import resolve_backend
from ..ops.common.torch.linear import linear_layout
from ..ops.precision import validate_module_precision
from ..ops.torch.co3 import linear as torch_kernel
from .basis import ChangeOfBasis, Projector
from .irreps import Irreps


def configure_element_projection(layer, linear):
    if not isinstance(linear, Linear) or linear.output_basis != "cartesian":
        raise ValueError("Expected a co3.Linear with Cartesian output.")
    if isinstance(linear.projection, Projector):
        layer.projection = Projector(
            layer.irreps_out, backend=layer.backend, layout=layer.layout
        )


class ElementLinear(ElementLinearBase):
    """Mix Cartesian channels with element-dependent weights.

    Parameters
    ----------
    linear : Linear
        Cartesian-output map defining paths and optional STF projection.
    backend : {None, "torch", "cuda"}, optional
        Execution backend.
    element_mode : {"single", "pair"}, optional
        Index weights by one element (default) or by an ordered element pair.
    layout : {"mul_ir", "ir_mul"}, optional
        Feature layout. Defaults to the supplied map's layout.
    biases : bool or sequence of bool, optional
        Select invariant scalar output entries. Inherits the map's selection
        by default. Supply the corresponding bias table to :meth:`forward`.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co3
    >>> layer = co3.ElementLinear(co3.Linear("2x2e", "1x2e", project=True))
    >>> layer(torch.randn(3, 18), torch.randn(2, 2), torch.tensor([0, 1, 0])).shape
    torch.Size([3, 9])
    """

    def __init__(
        self, linear, backend=None, *, element_mode="single", layout=None, biases=None
    ):
        super().__init__(
            linear,
            resolve_backend(backend),
            element_mode,
            (getattr(linear, "layout", None) or "mul_ir") if layout is None else layout,
            biases=biases,
        )
        configure_element_projection(self, linear)


class MoEElementLinear(MoEElementLinearBase):
    """Apply element-indexed maps to independent Cartesian channel groups.

    Parameters
    ----------
    linear : Linear
        Cartesian-output map for one expert.
    num_experts : int
        Number of independently weighted channel groups in each irrep.
    backend : {None, "torch", "cuda"}, optional
        Execution backend.
    element_mode : {"single", "pair"}, optional
        Index weights by one element (default) or by an ordered element pair.
    layout : {"mul_ir", "ir_mul"}, optional
        Feature layout. Defaults to the supplied map's layout.
    biases : bool or sequence of bool, optional
        Select invariant scalar output entries. Inherits the map's selection
        by default. Supply the corresponding bias table to :meth:`forward`.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co3
    >>> layer = co3.MoEElementLinear(co3.Linear("2x2e", "1x2e"), 2)
    >>> layer(torch.randn(3, 36), torch.randn(2, 2, 2), torch.tensor([1, 1, 0])).shape
    torch.Size([3, 18])
    """

    def __init__(
        self,
        linear,
        num_experts,
        backend=None,
        *,
        element_mode="single",
        layout=None,
        biases=None,
    ):
        super().__init__(
            linear,
            num_experts,
            backend,
            element_mode=element_mode,
            layout=layout,
            biases=biases,
        )
        configure_element_projection(self, linear)


class Instruction(NamedTuple):
    i_in: int
    i_out: int
    path_shape: tuple
    path_weight: float


class Linear(LinearWeights, torch.nn.Module):
    """Mix channels of identical irreps.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in, irreps_out : Irreps or str
        Input and output representations. Entry partitions are retained.
    internal_weights : bool, optional
        Store trainable weights. Defaults to True unless shared_weights=False.
    shared_weights : bool, optional
        Share weights across leading feature dimensions. Defaults to True.
    instructions : list of tuple of int, optional
        Input/output entry pairs. Defaults to all equal-irrep pairs.
    biases : bool or sequence of bool, optional
        Enable all invariant scalar biases or select one flag per output
        entry. Partial selections display zero-based indices, e.g. ``bias=out[0, 2]``.
    path_normalization : {"element", "path"}, optional
        Normalize by input channel count or by incoming path count.
    weight_layout : {"list", "flat"}, optional
        Store one matrix per path (default), or a flat parameter tensor.
        External weights accept either layout.
    project : bool, optional
        Project outputs onto their symmetric traceless subspaces.
    output_basis : {"cartesian", "spherical"}, optional
        Output storage. Spherical output applies the transposed path matrix
        after channel mixing, including projection of raw Cartesian inputs.

    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        Native kernels fuse shared channel maps; CPU
        and general broadcasted parameters use Torch.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co3
    >>> layer = co3.Linear("2x1o", "3x1o")
    >>> layer(torch.randn(4, 6)).shape
    torch.Size([4, 9])
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        *,
        internal_weights=None,
        shared_weights=None,
        instructions=None,
        biases=False,
        path_normalization="element",
        weight_layout="list",
        project=False,
        output_basis="cartesian",
        backend=None,
        layout="mul_ir",
    ):
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        if path_normalization not in ("element", "path"):
            raise ValueError("path_normalization must be 'element' or 'path'.")
        if output_basis not in ("cartesian", "spherical"):
            raise ValueError("output_basis must be 'cartesian' or 'spherical'.")
        self.irreps_in = Irreps(irreps_in)
        cartesian_out = Irreps(irreps_out)
        self.irreps_out = (
            cartesian_out.spherical() if output_basis == "spherical" else cartesian_out
        )
        self.output_basis = output_basis
        self.path_normalization = path_normalization
        self.shared_weights = True if shared_weights is None else shared_weights
        self.internal_weights = (
            self.shared_weights if internal_weights is None else internal_weights
        )
        if self.internal_weights and not self.shared_weights:
            raise ValueError("Internal weights require shared_weights=True.")
        if instructions is None:
            instructions = [
                (i, j)
                for i, (_, a) in enumerate(self.irreps_in)
                for j, (_, b) in enumerate(cartesian_out)
                if a == b
            ]
        instructions = list(instructions)
        paths = []
        for i, j in instructions:
            if not 0 <= i < len(self.irreps_in) or not 0 <= j < len(cartesian_out):
                raise IndexError("Linear instruction index is out of range.")
            if self.irreps_in[i].ir != cartesian_out[j].ir:
                raise ValueError("Linear paths must connect identical irreps.")
            denominator = sum(
                self.irreps_in[k if path_normalization == "element" else i].mul
                for k, dest in instructions
                if dest == j
            )
            paths.append(
                Instruction(
                    i,
                    j,
                    (self.irreps_in[i].mul, cartesian_out[j].mul),
                    max(denominator, 1) ** -0.5,
                )
            )
        self.bias_indices = bias_indices(cartesian_out, biases)
        self.instructions = paths + [
            Instruction(-1, j, (cartesian_out[j].mul,), 1.0) for j in self.bias_indices
        ]
        self.weight_numel = sum(math.prod(ins.path_shape) for ins in paths)
        self.bias_numel = sum(cartesian_out[j].mul for j in self.bias_indices)
        self.init_weights(weight_layout)
        if self.internal_weights and self.bias_numel:
            self.bias = torch.nn.Parameter(torch.zeros(self.bias_numel))
        else:
            self.register_buffer("bias", torch.empty(0))
        self.slices_in = self.irreps_in.slices()
        groups = [[] for _ in cartesian_out]
        offset, bias_offset = 0, 0
        for ins in self.instructions:
            size = math.prod(ins.path_shape)
            section = (
                slice(bias_offset, bias_offset + size)
                if ins.i_in < 0
                else slice(offset, offset + size)
            )
            groups[ins.i_out].append((ins, section))
            if ins.i_in < 0:
                bias_offset += size
            else:
                offset += size
        self.groups = tuple(tuple(group) for group in groups)
        self.group_sections = []
        for group in self.groups:
            sections = [self.slices_in[ins.i_in] for ins, _ in group if ins.i_in >= 0]
            self.group_sections.append(
                slice(sections[0].start, sections[-1].stop)
                if sections
                and all(a.stop == b.start for a, b in zip(sections, sections[1:]))
                else None
            )
        self.cartesian_out = cartesian_out
        self.output_shapes = tuple((mul, ir.dim) for mul, ir in cartesian_out)
        self.channel_layout = linear_layout(
            [(ir.dim, mul) for mul, ir in self.irreps_in],
            [(ir.dim, mul) for mul, ir in cartesian_out],
            self.instructions,
        )
        self.layout = check_layout(layout)
        self.channel_metadata = repr((self.layout, self.channel_layout))
        if output_basis == "spherical":
            self.projection = ChangeOfBasis(
                cartesian_out, inverse=True, backend=backend, layout=layout
            )
        elif project:
            self.projection = Projector(cartesian_out, backend=backend, layout=layout)
        else:
            self.projection = torch.nn.Identity()
        connected = {ins.i_out for ins in self.instructions if all(ins.path_shape)}
        self.register_buffer(
            "output_mask",
            (
                torch.cat(
                    [
                        torch.full((item.dim,), float(i in connected))
                        for i, item in enumerate(self.irreps_out)
                    ]
                )
                if self.irreps_out
                else torch.empty(0)
            ),
            persistent=False,
        )

    def forward(self, features, weight=None, bias=None):
        """Apply channel-linear maps.

        Parameters
        ----------
        features : torch.Tensor
            Cartesian features of shape (..., irreps_in.dim).
        weight : torch.Tensor or sequence of torch.Tensor, optional
            Flat coefficients ending in ``weight_numel`` or matrices in
            non-bias instruction order. Unshared weights may carry leading
            batch dimensions. Omit to use the internal parameters.
        bias : torch.Tensor, optional
            Biases ending in ``bias_numel``. Leading dimensions broadcast
            when ``shared_weights=False``. Omit to use the internal parameters.

        Returns
        -------
        torch.Tensor
            Features of shape (..., irreps_out.dim) in the selected output basis.
        """
        weight = self.get_weights(weight, features)
        validate_module_precision(self, (features, weight, bias))
        if features.shape[-1] != self.irreps_in.dim:
            raise ValueError("The feature dimension does not match irreps_in.")
        if bias is None:
            bias = self.bias if self.bias_numel else features.new_empty(0)
        if weight.shape[-1] != self.weight_numel or bias.shape[-1] != self.bias_numel:
            raise ValueError("Weight or bias size does not match the instructions.")
        if self.shared_weights and (weight.ndim != 1 or bias.ndim != 1):
            raise ValueError("Shared weights and biases must be one-dimensional.")
        if self.backend == "cuda" and features.is_cuda:
            from ..ops.cuda.co3 import linear as cuda_kernel

            return cuda_kernel.linear(self, features, weight, bias)
        return torch_kernel.linear(self, features, weight, bias)
