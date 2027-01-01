"""Channel-linear maps for Cartesian O(2) tensors."""

import torch

from equivariantx import o2
from equivariantx.ops.common.torch.linear import linear_layout
from equivariantx.utils.layout import check_layout, feature_layout

from ..nn.element_linear import ElementLinear as ElementLinearBase
from ..nn.linear import LinearRepr, LinearWeights, flat_weights
from ..ops import resolve_backend
from ..ops.precision import validate_module_precision
from ..ops.torch.co2 import linear as torch_kernel
from .basis import ChangeOfBasis, Projector
from .irreps import Irreps


class Linear(LinearWeights, torch.nn.Module):
    """Mix channels carrying identical irreps.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in, irreps_out : Irreps or str
        Cartesian input and output representations.
    internal_weights, shared_weights : bool, optional
        Store parameters and share weights over leading dimensions.
    instructions : list of tuple of int, optional
        Input/output entry pairs. Defaults to all matching irreps.
    biases : bool or sequence of bool, optional
        Enable biases for all eligible outputs or per output entry. Only
        reflection- and time-even scalars admit biases. Partial selections
        display zero-based indices, e.g. ``bias=out[0, 2]``.
    path_normalization : {"element", "path"}, optional
        Normalize by input channel count or incoming path count.
    weight_layout : {"list", "flat"}, optional
        Store one matrix per path (default), or a flat parameter tensor.
        External weights accept either layout.
    project : bool, optional
        Project Cartesian outputs onto their STF subspaces.
    output_basis : {"cartesian", "circular"}, optional
        Cartesian mul_ir or compact circular ir_mul output storage.

    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        Native kernels fuse shared channel maps; CPU
        and general broadcasted parameters use Torch.

    Examples
    --------
    >>> from equivariantx import co2
    >>> linear = co2.Linear("4x0e+2x2m", "2x0e+3x2m")
    >>> x = linear.irreps_in.randn(5, -1)
    >>> linear(x).shape
    torch.Size([5, 14])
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
        layout=None,
    ):
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        if output_basis not in ("cartesian", "circular"):
            raise ValueError("output_basis must be 'cartesian' or 'circular'.")
        self.irreps_in = Irreps(irreps_in)
        self.cartesian_out = Irreps(irreps_out)
        self.irreps_out = (
            self.cartesian_out
            if output_basis == "cartesian"
            else self.cartesian_out.circular()
        )
        self.output_basis = output_basis
        self.input_dim = self.irreps_in.dim
        self.input_paths = tuple(
            (mul, ir.dim, section)
            for (mul, ir), section in zip(self.irreps_in, self.irreps_in.slices())
        )
        reference = o2.Linear(
            self.irreps_in.circular(),
            self.cartesian_out.circular(),
            internal_weights=internal_weights,
            shared_weights=shared_weights,
            instructions=instructions,
            biases=biases,
            path_normalization=path_normalization,
            weight_layout=weight_layout,
        )
        for name in (
            "instructions",
            "weight_numel",
            "weight_shape",
            "weight_shapes",
            "weight_layout",
            "bias_numel",
            "bias_indices",
            "internal_weights",
            "shared_weights",
            "path_normalization",
        ):
            setattr(self, name, getattr(reference, name))
        for name in ("weight", "bias"):
            value = getattr(reference, name)
            if isinstance(value, (torch.nn.Parameter, torch.nn.ParameterList)):
                setattr(self, name, value)
            else:
                self.register_buffer(name, value)
        self.channel_layout = linear_layout(
            [(ir.dim, mul) for mul, ir in self.irreps_in],
            [(ir.dim, mul) for mul, ir in self.cartesian_out],
            self.instructions,
        )
        self.layout = check_layout("mul_ir" if layout is None else layout)
        self.channel_metadata = repr((self.layout, self.channel_layout))
        if output_basis == "circular":
            self.projection = ChangeOfBasis(
                self.cartesian_out, inverse=True, backend=backend, layout=layout
            )
        elif project:
            self.projection = Projector(
                self.cartesian_out, backend=backend, layout=self.layout
            )
        else:
            self.projection = torch.nn.Identity()
        connected = {ins.i_out for ins in self.instructions if ins.path_weight}
        self.register_buffer(
            "output_mask",
            (
                torch.cat(
                    [
                        torch.full((entry.dim,), float(i in connected))
                        for i, entry in enumerate(self.irreps_out)
                    ]
                )
                if self.irreps_out
                else torch.empty(0)
            ),
            persistent=False,
        )

    def forward(self, features, weight=None, bias=None):
        """Apply the linear map with optional external parameters.

        Parameters
        ----------
        features : torch.Tensor
            Cartesian features of shape ``(..., irreps_in.dim)`` in ``mul_ir``
            layout.
        weight : torch.Tensor or sequence of torch.Tensor, optional
            Flat coefficients ending in ``weight_numel`` or matrices in
            non-bias instruction order. Leading dimensions broadcast with
            the input. Omit to use the internal parameters.
        bias : torch.Tensor, optional
            Biases ending in ``bias_numel``. Leading dimensions broadcast
            with the input. Omit to use the internal parameters.

        Returns
        -------
        torch.Tensor
            Features of shape ``(..., irreps_out.dim)`` in the selected
            ``output_basis``.
        """
        weight = self.get_weights(weight, features)
        validate_module_precision(self, (features, weight, bias))
        if features.shape[-1] != self.input_dim:
            raise ValueError("The feature dimension does not match irreps_in.")
        if bias is None:
            bias = self.bias if self.bias_numel else features.new_empty(0)
        if weight.shape[-1] != self.weight_numel or bias.shape[-1] != self.bias_numel:
            raise ValueError("Weight or bias size does not match the instructions.")
        if self.backend == "cuda" and features.is_cuda:
            from ..ops.cuda.co2 import linear as cuda_kernel

            return cuda_kernel.linear(self, features, weight, bias)
        return torch_kernel.linear(self, features, weight, bias)


class ElementLinear(ElementLinearBase):
    """Apply element-dependent channel maps to planar Cartesian tensors.

    Parameters
    ----------
    linear : Linear
        Cartesian-output map defining the paths, normalization and
        optional STF projection. Weights are supplied to :meth:`forward`.
    backend : {None, "torch", "cuda"}, optional
        Execution backend. CPU inputs use PyTorch.
    element_mode : {"pair", "single"}, optional
        Use an independent matrix for each ordered element pair (default) or
        for each element.
    layout : {"mul_ir", "ir_mul"}, optional
        Feature layout. Defaults to the supplied map's layout.
    biases : bool or sequence of bool, optional
        Select invariant scalar output entries. Inherits the map's selection
        by default. Supply the corresponding bias table to :meth:`forward`.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> linear = co2.Linear("2x0e + 2x2m", "3x0e + 1x2m")
    >>> layer = co2.ElementLinear(linear)
    >>> x = torch.randn(4, 10)
    >>> weight = torch.randn(2, 3, layer.weight_numel)
    >>> layer(x, weight, torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 2, 1])).shape
    torch.Size([4, 7])
    """

    def __init__(
        self, linear, backend=None, *, element_mode="pair", layout=None, biases=None
    ):
        if not isinstance(linear, Linear) or linear.output_basis != "cartesian":
            raise ValueError("Expected a co2.Linear with Cartesian output.")
        backend = resolve_backend(backend)
        super().__init__(
            linear,
            backend,
            element_mode,
            (getattr(linear, "layout", None) or "mul_ir") if layout is None else layout,
            biases=biases,
        )
        if isinstance(linear.projection, Projector):
            self.projection = Projector(
                self.irreps_out, backend=backend, layout=self.layout
            )


class MoEElementLinear(ElementLinear):
    """Apply independent planar Cartesian element maps to expert channels.

    Parameters
    ----------
    linear : Linear
        Cartesian output map for one expert, including any STF projection.
    num_experts : int
        Number of independently weighted channel groups per output entry.
    backend, element_mode, layout, biases
        As in :class:`ElementLinear`.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> layer = co2.MoEElementLinear(co2.Linear("0e", "0e"), 2, biases=True)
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
        if isinstance(linear.projection, Projector):
            self.projection = Projector(
                self.irreps_out, backend=self.backend, layout=self.layout
            )


class UuLinear(LinearRepr, torch.nn.Module):
    """Mix equivalent Cartesian O(2) copies channel-wise.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in, irreps_out : Irreps or str
        Representations.
    num_channel : int
        Shared channel count, dividing each input and output multiplicity.
    path_mode : {"sum", "expand"}, optional
        Sum paths or retain each input/output-copy path separately.

    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        Native kernels accept shared or per-node weights.
        CPU tensors and general broadcasts use Torch.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> layer = co2.UuLinear("2x1m", "4x1m", num_channel=2)
    >>> weights = torch.randn(4, layer.weight_numel)
    >>> layer(torch.randn(4, 4), weights).shape
    torch.Size([4, 8])
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        num_channel,
        *,
        path_mode="sum",
        backend=None,
        layout="mul_ir",
    ):
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        self.irreps_in = Irreps(irreps_in)
        reference = o2.UuLinear(
            self.irreps_in.circular(),
            Irreps(irreps_out).circular(),
            num_channel,
            path_mode=path_mode,
        )
        self.irreps_out = Irreps(reference.irreps_out)
        self.num_channel, self.path_mode = num_channel, path_mode
        self.instructions = reference.instructions
        self.weight_numel = reference.weight_numel
        self.weight_shape = (self.weight_numel,)
        self.slices = self.irreps_in.slices()

        from ..ops.common.torch.uu_linear import layout as uu_layout

        self.uu_metadata = uu_layout(
            "mul_ir",
            [(ir.dim, mul) for mul, ir in self.irreps_in],
            [(ir.dim, mul) for mul, ir in self.irreps_out],
            self.instructions,
            num_channel,
            path_mode,
        )
        self.layout = check_layout(layout)
        self.features_layout = feature_layout(
            self.irreps_in, self.layout, "mul_ir", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )

    def forward(self, features, weight):
        """Apply weights ordered as (copies_in, copies_out, num_channel)."""
        if self.features_layout is not None:
            features = self.features_layout(features)
        weight = flat_weights(
            weight, tuple(ins.path_shape for ins in self.instructions), features
        )
        validate_module_precision(self, (features, weight))
        if (
            features.shape[-1] != self.irreps_in.dim
            or weight.shape[-1] != self.weight_numel
        ):
            raise ValueError("Incorrect feature or weight dimension.")
        if self.backend == "cuda" and features.is_cuda:
            from ..ops.cuda.co2 import linear as cuda_kernel

            result = cuda_kernel.uu_linear(self, features, weight)
        else:
            result = torch_kernel.uu_linear(self, features, weight)
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )
