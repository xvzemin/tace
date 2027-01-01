"""Channel-wise contractions of planar Cartesian tensors."""

from collections import defaultdict
from functools import lru_cache

import torch

from equivariantx.utils.layout import check_layout, feature_layout

from ..o2.contraction import ContractionPaths, contraction_metadata
from ..ops import resolve_backend
from ..ops.common.torch.o2_contraction import Contraction
from ..ops.precision import validate_module_precision
from ..utils.layout import channel_permutation
from .basis import projector_matrix
from .irreps import Irrep, Irreps
from .tensor_product import coupling_entries


@lru_cache(maxsize=128)
def projected_entries(a, b, c):
    """Return Cartesian coupling entries including the sum-order STF projection."""
    entries = coupling_entries(a, b, c)
    if not a.m or not b.m or c.m != a.m + b.m:
        return entries
    matrix = projector_matrix(c.m).tolist()
    rows = defaultdict(float)
    for i, j, k, weight in entries:
        for o, coefficient in enumerate(matrix[k]):
            if coefficient:
                rows[i, j, o] += weight * coefficient
    return tuple((*key, w) for key, w in rows.items() if w)


class AsymmetricContraction(torch.nn.Module):
    """Contract independent planar STF features with external path weights.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in, irreps_out : co2.Irreps or str
        Cartesian representations with a common multiplicity.
    correlation : int
        Maximum polynomial degree.
    path_mode : {"sum", "expand"}, optional
        Sum or retain the independent paths within each output type.
    backend : {"torch", "cuda"}, optional
        Execution backend.

    Examples
    --------
    >>> from equivariantx import co2
    >>> import torch
    >>> layer = co2.AsymmetricContraction("4x1m", "4x0o", 2)
    >>> layer((torch.randn(3, 8), torch.randn(3, 8)), torch.ones(layer.weight_numel)).shape
    torch.Size([3, 4])
    """

    shared_inputs = False

    def __init__(
        self,
        irreps_in,
        irreps_out,
        correlation,
        *,
        path_mode="sum",
        backend=None,
        layout="mul_ir",
    ):
        super().__init__()
        self.backend = resolve_backend(backend)
        self.irreps_in = Irreps(irreps_in)
        labels = ContractionPaths(
            self.irreps_in.circular(),
            Irreps(irreps_out).circular(),
            correlation,
            path_mode=path_mode,
            shared=self.shared_inputs,
        )
        self.irreps_out = Irreps([(n, Irrep(ir)) for n, ir in labels.irreps_out])
        self.correlation = correlation
        self.weight_numel = labels.weight_numel
        self.num_paths = labels.num_paths
        self.order_num_paths = labels.order_num_paths
        self.num_channels = labels.num_channels
        self.weight_splits = tuple(n * self.num_channels for n in self.order_num_paths)
        inputs = tuple(ir for _, ir in self.irreps_in)
        outputs = tuple(Irrep(ir) for ir in labels._base_irreps_out.expanded())
        paths = tuple(
            tuple(
                p._replace(intermediates=tuple(Irrep(ir) for ir in p.intermediates))
                for p in level
            )
            for level in labels._paths_by_order
        )
        base_in = Irreps([(1, ir) for ir in inputs])
        base_out = Irreps([(1, ir) for ir in outputs])
        self.input_width, self.output_width = base_in.dim, base_out.dim
        self.input_dim, self.output_dim = self.irreps_in.dim, self.irreps_out.dim
        self.contraction = Contraction(
            inputs,
            paths,
            labels._path_scales,
            base_in.slices(),
            base_out.slices(),
            base_out.dim,
            shared=self.shared_inputs,
            coupling=projected_entries,
        )
        self.kernel_metadata = None
        if (
            self.backend == "cuda"
            and correlation <= 4
            and self.input_width <= 12
            and max((ir.m for ir in outputs), default=0) <= 4
            and labels.num_paths <= 64
        ):

            def angular_components(irreps):
                offset, coordinates = 0, []
                for ir in irreps:
                    coordinates.extend((offset + k, ir.dim) for k in range(ir.dim))
                    offset += self.num_channels * ir.dim
                return tuple(coordinates)

            self.kernel_metadata = contraction_metadata(
                inputs,
                paths,
                labels._path_scales,
                base_in.slices(),
                base_out.slices(),
                base_in.dim,
                base_out.dim,
                self.num_channels,
                shared=self.shared_inputs,
                coupling=projected_entries,
                component_layout=(
                    angular_components(inputs),
                    angular_components(outputs),
                ),
            )
        self.register_buffer(
            "input_order", channel_permutation(self.irreps_in), persistent=False
        )
        expanded = Irreps([(self.num_channels, ir) for ir in outputs])
        self.register_buffer(
            "output_order", channel_permutation(expanded).argsort(), persistent=False
        )
        self.layout = check_layout(layout)
        self.factors_layout = feature_layout(
            self.irreps_in, self.layout, "mul_ir", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )

    def forward(self, inputs, weight):
        """Evaluate the contraction with broadcastable leading dimensions."""
        if self.factors_layout is not None:
            inputs = tuple(self.factors_layout(x) for x in inputs)
        if isinstance(inputs, torch.Tensor) or len(inputs) != self.correlation:
            raise ValueError(f"Expected a sequence of {self.correlation} factors.")
        features = inputs[0]
        factors = inputs[:1] if self.shared_inputs else inputs
        validate_module_precision(self, (*factors, weight))
        if (
            any(x.shape[-1] != self.input_dim for x in factors)
            or weight.shape[-1] != self.weight_numel
        ):
            raise ValueError(
                "Features and weights must match the declared trailing dimensions."
            )
        leading = torch.broadcast_shapes(
            *(x.shape[:-1] for x in factors), weight.shape[:-1]
        )
        if self.kernel_metadata is not None and features.is_cuda:
            from ..ops.common.channel_product import polynomial_contraction

            result = polynomial_contraction(
                self.kernel_metadata,
                inputs,
                weight,
                leading,
                self.output_dim,
                shared=self.shared_inputs,
            )
            return (
                self.output_layout.inverse(result)
                if self.output_layout is not None
                else result
            )
        packed = tuple(
            x.index_select(-1, self.input_order)
            .expand(*leading, self.input_dim)
            .unflatten(-1, (self.input_width, self.num_channels))
            for x in factors
        )
        weights = weight.split(self.weight_splits, -1)
        weights = tuple(
            w.reshape(*w.shape[:-1], n, self.num_channels)
            for w, n in zip(weights, self.order_num_paths)
        )
        cuda = self.backend == "cuda" and features.is_cuda
        values = self.contraction(
            packed * self.correlation if self.shared_inputs else packed,
            weights,
            "cuda" if cuda else "torch",
            cuda,
            all_weights=weight.unflatten(-1, (self.num_paths, self.num_channels))
            if self.contraction.joint is not None
            else None,
        )
        result = values.flatten(-2).index_select(-1, self.output_order)
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )


class SymmetricContraction(AsymmetricContraction):
    """Contract repeated planar STF features.

    Parameters
    ----------
    irreps_in, irreps_out : Irreps or str
        Planar Cartesian input and requested output blocks in the selected layout.
        All blocks must have the same multiplicity.
    correlation : int
        Highest product order, including order one.
    path_mode : {"sum", "expand"}, optional
        Sum paths of each output type or keep them as separate features.
    backend : {None, "torch", "cuda"}, optional
        Execution backend.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> op = co2.SymmetricContraction("4x1m", "4x0e", 2)
    >>> op(torch.randn(3, 8), torch.ones(op.weight_numel)).shape
    torch.Size([3, 4])
    """

    shared_inputs = True

    def forward(self, features, weight):
        return super().forward((features,) * self.correlation, weight)
