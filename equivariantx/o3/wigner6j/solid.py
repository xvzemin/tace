"""Node tensor products for solid-harmonic translation."""

import math
from collections import defaultdict
from functools import lru_cache

import torch
from e3nn import o3
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from ...utils.layout import check_layout, feature_layout
from ..cgtp import TensorProduct
from ..harmonics import harmonic_irreps
from .tensor_product import recoupling_coefficient


@lru_cache(maxsize=None)
def translation_coefficient(a, b):
    """Coefficient of [S_a(x) x S_b(y)]_{a+b} in S_{a+b}(x+y)."""
    # On the y axis only the central component of each real harmonic survives.
    degree = a + b
    cg = o3.wigner_3j(a, b, degree, dtype=torch.float64, device="cpu")
    return (
        math.comb(degree, a)
        * math.sqrt((2 * degree + 1) / ((2 * a + 1) * (2 * b + 1)))
        / float(cg[a, b, degree])
    )


class DegreeTransfer(torch.nn.Module):
    """Aggregate channels of one intermediate degree with scalar edge weights."""

    def __init__(self, dim, routes, sections):
        super().__init__()
        self.dim = dim
        columns, weights, coefficients = [], [], []
        for block, offset, mul, scale in routes:
            section = sections[block]
            columns.extend(range(section.start, section.stop))
            weights.extend(range(offset, offset + mul))
            coefficients.extend([scale] * mul)
        self.register_buffer("columns", torch.tensor(columns), persistent=False)
        self.register_buffer("weights", torch.tensor(weights), persistent=False)
        self.coefficients = tuple(coefficients)
        self.register_buffer(
            "scale", torch.tensor(self.coefficients)[:, None], persistent=False
        )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.scale = self.scale.new_tensor(self.coefficients)[:, None]
        return self

    def forward(self, features, weights, source, target, num_nodes):
        values = features.index_select(1, self.columns).unflatten(1, (-1, self.dim))
        values = values * self.scale
        messages = values.index_select(0, source) * weights.index_select(
            1, self.weights
        ).unsqueeze(-1)
        return messages.new_zeros((num_nodes, values.size(1) * self.dim)).index_add(
            0, target, messages.flatten(1)
        )


class SolidHarmonicConv(torch.nn.Module):
    r"""Recouple a spherical-harmonic convolution into two node tensor products.

    Parameters
    ----------
    irreps_in, irreps_out : e3nn.o3.Irreps
        Source features and output blocks in the original CGTP path order.
    lmax : int
        Maximum edge harmonic degree.
    instructions : list of tuple
        Weighted uvu instructions, one independent output per path.
    cartesian : bool, optional
        Use Cartesian irreducible tensors for both node products.
    backend : {"torch", "cuda"}, optional
        Tensor product implementation.
    layout : {"mul_ir", "ir_mul"}, optional
        Storage order within each source and output block.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.o3 import RegularSolidHarmonics, SolidHarmonicConv
    >>> conv = SolidHarmonicConv("2x0e", "2x1o", 1, [(0, 1, 0, "uvu", True)])
    >>> solid = RegularSolidHarmonics(conv.irreps_in2, "component")
    >>> x, y = torch.randn(2, 3), torch.randn(2, 3)
    >>> index = torch.tensor([[0, 1], [0, 1]])
    >>> r = (x + y).norm(dim=-1, keepdim=True)
    >>> conv(torch.ones(2, 2), solid(x), solid(y), torch.ones(2, 2), r, index).shape
    torch.Size([2, 6])
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        lmax,
        instructions,
        *,
        cartesian=False,
        backend=None,
        layout="mul_ir",
    ):
        super().__init__()
        product = TensorProduct
        if cartesian:
            from ...co3 import TensorProduct as product

        inputs, outputs = o3.Irreps(irreps_in), o3.Irreps(irreps_out)
        harmonics = harmonic_irreps(lmax)
        source_blocks, source_paths, source_index = [], [], {}
        by_degree = defaultdict(list)
        degrees = []
        for i, ell, out, mode, weighted in instructions:
            mul, ir = inputs[i]
            target = outputs[out].ir
            if not weighted or mode != "uvu" or outputs[out].mul != mul:
                raise ValueError("Solid harmonics require weighted uvu paths.")
            # [h x [S_a x S_b]_ell]_L -> [[h x S_a]_k x S_b]_L.
            for a in range(ell + 1):
                b = ell - a
                for intermediate in ir * harmonics[a].ir:
                    if target not in intermediate * harmonics[b].ir:
                        continue
                    k = intermediate.l
                    racah = recoupling_coefficient(a, b, ir.l, ell, k, target.l)
                    if not racah:
                        continue
                    key = (i, a, k)
                    if key not in source_index:
                        source_index[key] = len(source_blocks)
                        source_paths.append((i, a, len(source_blocks), "uvu", False))
                        source_blocks.append((mul, intermediate))
                    # Both node products use bare 3j symbols. Restore the original
                    # component normalization and the two input permutations.
                    scale = (
                        (-1) ** (ell + target.l + a + k)
                        * translation_coefficient(a, b)
                        * racah
                        * math.sqrt(target.dim)
                    )
                    by_degree[k].append(
                        (source_index[key], len(degrees), mul, scale, b, out)
                    )
            degrees.extend([ell] * mul)

        options = dict(
            irrep_normalization="none",
            path_normalization="none",
            internal_weights=False,
            backend=backend,
        )
        self.source_product = product(
            inputs, harmonics, o3.Irreps(source_blocks), source_paths, **options
        )
        sections = self.source_product.irreps_out.slices()
        target_blocks, target_paths = [], []
        self.transfers = torch.nn.ModuleList()
        for routes in by_degree.values():
            dim = self.source_product.irreps_out[routes[0][0]].ir.dim
            self.transfers.append(
                DegreeTransfer(dim, [r[:4] for r in routes], sections)
            )
            for block, _, _, _, b, out in routes:
                target_paths.append((len(target_blocks), b, out, "uvu", False))
                target_blocks.append(source_blocks[block])
        self.target_product = product(
            o3.Irreps(target_blocks), harmonics, outputs, target_paths, **options
        )
        self.irreps_in1 = self.source_product.irreps_in1
        self.irreps_in2 = self.source_product.irreps_in2
        self.irreps_out = self.target_product.irreps_out
        self.layout = check_layout(layout)
        self.input_layout = feature_layout(
            self.irreps_in1, self.layout, "mul_ir", backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, "mul_ir", self.layout, backend
        )
        self.instructions = instructions
        self.weight_numel = len(degrees)
        self.register_buffer("degrees", torch.tensor(degrees), persistent=False)

    def forward(
        self, features, source_solid, target_solid, weights, distance, edge_index
    ):
        r"""Aggregate with effective weights :math:`w_{ij}/r_{ij}^{\ell}`.

        Parameters
        ----------
        features, source_solid, target_solid : torch.Tensor
            Source features and component-normalized regular solids for both
            endpoints. The two argument vectors must sum to the edge vector.
        weights, distance : torch.Tensor
            CGTP weights of shape (E, weight_numel) and distances of shape (E, 1).
        edge_index : torch.Tensor
            Source and target indices of shape (2, E).

        Returns
        -------
        torch.Tensor
            One row per target, in the original CGTP output order.
        """
        source, target = edge_index
        if self.input_layout is not None:
            features = self.input_layout(features)
        weights = weights * distance.clamp_min(1e-12).reciprocal().pow(self.degrees)
        # A data-dependent image count may be zero or one. Keep tensordot
        # off its singleton branch when tracing the source product.
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            features = torch.nn.functional.pad(features, (0, 0, 0, 2))
            source_solid = torch.nn.functional.pad(source_solid, (0, 0, 0, 2))
        values = self.source_product(features, source_solid)
        aggregated = torch.cat(
            [
                transfer(values, weights, source, target, target_solid.size(0))
                for transfer in self.transfers
            ],
            dim=-1,
        )
        out = self.target_product(aggregated, target_solid)
        return self.output_layout(out) if self.output_layout is not None else out
