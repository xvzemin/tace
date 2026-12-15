"""Symmetric and asymmetric O(2) many-body contractions."""

import math
from collections import Counter
from itertools import product
from typing import NamedTuple, Sequence

import torch

from equivariantx.utils.layout import check_layout, feature_layout

from ..ops import resolve_backend
from ..ops.precision import validate_module_precision
from .clebsch_gordan import clebsch_gordan_product, coupling_entries
from .irreps import Irrep, Irreps, IrrepsLike


class _Path(NamedTuple):
    leaves: tuple[int, ...]
    intermediates: tuple[Irrep, ...]
    output_index: int


def contraction_metadata(
    irreps_in,
    paths_by_order,
    scales_by_order,
    input_slices,
    output_slices,
    input_dim,
    output_dim,
    channels,
    shared=False,
    coupling=coupling_entries,
    component_layout=None,
):
    """Expand analytic coupling paths into scalar monomials with independent weights."""
    correlation = len(paths_by_order)
    rows, cache, weight_index = [], {}, 0
    for paths, scales in zip(paths_by_order, scales_by_order):
        for path, scale in zip(paths, scales):
            for order, leaf in enumerate(path.leaves):
                key = path.leaves[: order + 1], path.intermediates[: order + 1]
                if key in cache:
                    continue
                start = input_slices[leaf].start
                if not order:
                    cache[key] = tuple(
                        {(start + k,): 1.0} for k in range(irreps_in[leaf].dim)
                    )
                    continue
                previous = cache[path.leaves[:order], path.intermediates[:order]]
                result = [{} for _ in range(path.intermediates[order].dim)]
                for i, j, k, coefficient in coupling(
                    path.intermediates[order - 1],
                    irreps_in[leaf],
                    path.intermediates[order],
                ):
                    for monomial, value in previous[i].items():
                        indices = (*monomial, start + j)
                        if shared:
                            indices = tuple(sorted(indices))
                        result[k][indices] = (
                            result[k].get(indices, 0.0) + value * coefficient
                        )
                cache[key] = result
            output = output_slices[path.output_index].start
            for k, polynomial in enumerate(cache[path.leaves, path.intermediates]):
                for indices, coefficient in polynomial.items():
                    if coefficient:
                        rows.append(
                            (
                                (
                                    *indices,
                                    *([-1] * (correlation - len(indices))),
                                    weight_index,
                                    output + k,
                                ),
                                coefficient * scale,
                            )
                        )
            weight_index += 1
    dims = (*([input_dim] * correlation), weight_index, output_dim)
    if component_layout is None:
        return repr((channels, dims, tuple(rows)))
    inputs, outputs = component_layout
    strided = []
    for indices, coefficient in rows:
        coordinates = [
            inputs[i] if i >= 0 else (-1, 1) for i in indices[:correlation]
        ] + [(indices[-2] * channels, 1), outputs[indices[-1]]]
        offsets, strides = zip(*coordinates)
        strided.append((offsets, coefficient, channels, strides))
    return repr((0, tuple(channels * d for d in dims), tuple(strided)))


class ContractionPaths:
    """Enumerate O(2) coupling labels, output slots and normalization factors."""

    def __init__(self, irreps_in, irreps_out, correlation, *, path_mode, shared):
        self.shared_inputs = shared
        if shared:
            self.path_normalizations = {}
        self.irreps_in = Irreps(irreps_in)
        muls = {mul for mul, _ in self.irreps_in}
        if len(muls) != 1:
            raise ValueError("Input irreps must have one common multiplicity.")
        self.num_channels = muls.pop()
        self._input_irreps = tuple(ir for _, ir in self.irreps_in)
        requested_irreps_out = Irreps(irreps_out)
        if any(mul != self.num_channels for mul, _ in requested_irreps_out):
            raise ValueError(
                "AsymmetricContraction input and requested output entries must "
                "use the same multiplicity."
            )
        if not isinstance(correlation, int):
            raise TypeError("correlation must be an integer.")
        if correlation < 1:
            raise ValueError("correlation must be positive.")
        if path_mode not in ("sum", "expand"):
            raise ValueError("path_mode must be 'sum' or 'expand'.")
        self.correlation = correlation
        self.path_mode = path_mode

        output_types = []
        for _, ir in requested_irreps_out:
            if ir not in output_types:
                output_types.append(ir)
        self.irreps_out_types = Irreps([(self.num_channels, ir) for ir in output_types])
        allowed_outputs = set(output_types)
        filtered_states = tuple(
            tuple(
                (leaves, intermediates)
                for leaves, intermediates in states
                if intermediates[-1] in allowed_outputs
            )
            for states in self._enumerate_states()
        )

        if path_mode == "sum":
            base_irreps_out = Irreps(output_types)
            output_indices = {ir: index for index, ir in enumerate(output_types)}
            paths_by_order = [
                tuple(
                    _Path(leaves, intermediates, output_indices[intermediates[-1]])
                    for leaves, intermediates in states
                )
                for states in filtered_states
            ]
        else:
            output_counts = {ir: 0 for ir in output_types}
            for states in filtered_states:
                for _, intermediates in states:
                    output_counts[intermediates[-1]] += 1
            base_irreps_out = Irreps(
                [(output_counts[ir], ir) for ir in output_types if output_counts[ir]]
            )
            next_output_index = {}
            offset = 0
            for mul, ir in base_irreps_out:
                next_output_index[ir] = offset
                offset += mul
            paths_by_order = []
            for states in filtered_states:
                paths = []
                for leaves, intermediates in states:
                    ir_out = intermediates[-1]
                    paths.append(
                        _Path(leaves, intermediates, next_output_index[ir_out])
                    )
                    next_output_index[ir_out] += 1
                paths_by_order.append(tuple(paths))

        self._base_irreps_out = base_irreps_out
        self.output_is_contiguous = all(
            ir.dim == 1 or mul == 1 for mul, ir in base_irreps_out
        )
        self.irreps_out = Irreps(
            [(mul * self.num_channels, ir) for mul, ir in base_irreps_out]
        )
        self._paths_by_order = tuple(paths_by_order)
        self.order_num_paths = tuple(len(paths) for paths in self._paths_by_order)
        self.num_paths = sum(self.order_num_paths)
        self.weight_numel = self.num_paths * self.num_channels
        self.weight_shape = (self.weight_numel,)

        if path_mode == "sum":
            output_path_counts = [0] * base_irreps_out.num_irreps
            for paths in self._paths_by_order:
                for path in paths:
                    output_path_counts[path.output_index] += 1
            self._path_scales = tuple(
                tuple(output_path_counts[path.output_index] ** -0.5 for path in paths)
                for paths in self._paths_by_order
            )
        else:
            self._path_scales = tuple(
                tuple(1.0 for _ in paths) for paths in self._paths_by_order
            )
        if self.shared_inputs:
            self._path_scales = tuple(
                tuple(
                    scale * self.path_normalizations[path.leaves, path.intermediates]
                    for path, scale in zip(paths, scales)
                )
                for paths, scales in zip(self._paths_by_order, self._path_scales)
            )

        order_weight_slices = []
        offset = 0
        for num_paths in self.order_num_paths:
            width = num_paths * self.num_channels
            order_weight_slices.append(slice(offset, offset + width))
            offset += width
        self._order_weight_slices = tuple(order_weight_slices)
        self._base_input_slices = Irreps(self._input_irreps).slices()
        self._base_input_dim = sum(ir.dim for ir in self._input_irreps)
        self.input_dim = self.irreps_in.dim
        self.output_dim = self.irreps_out.dim
        self._base_output_slices = Irreps(base_irreps_out.expanded()).slices()

    def _enumerate_states(self):
        previous = tuple(
            (((index,), (ir,))) for index, ir in enumerate(self._input_irreps)
        )
        states_by_order = [previous]
        for _ in range(2, self.correlation + 1):
            current = []
            for leaves, intermediates in previous:
                for input_index, ir in enumerate(self._input_irreps):
                    for ir_out in intermediates[-1] * ir:
                        current.append(
                            (leaves + (input_index,), intermediates + (ir_out,))
                        )
            previous = tuple(current)
            states_by_order.append(previous)
        if self.shared_inputs:
            return self.symmetric_states(states_by_order)
        return tuple(states_by_order)

    def _coupling_tensor(self, path: _Path) -> torch.Tensor:
        first_ir = self._input_irreps[path.leaves[0]]
        coefficient = torch.eye(first_ir.dim, dtype=torch.float64)
        for order_index in range(1, len(path.leaves)):
            ir1 = path.intermediates[order_index - 1]
            ir2 = self._input_irreps[path.leaves[order_index]]
            pair = (
                clebsch_gordan_product(
                    torch.eye(ir1.dim, dtype=torch.float64),
                    ir1,
                    torch.eye(ir2.dim, dtype=torch.float64),
                    ir2,
                    path.intermediates[order_index],
                )
                .permute(1, 2, 0)
                .contiguous()
            )
            coefficient = torch.tensordot(
                coefficient,
                pair,
                dims=([-1], [0]),
            ).contiguous()
        return coefficient

    def symmetric_states(self, ordered_states):
        offsets = []
        offset = 0
        for ir in self._input_irreps:
            offsets.append(offset)
            offset += ir.dim
        result = []
        for states in ordered_states:
            selected, bases = [], {}
            for leaves, intermediates in states:
                if tuple(sorted(leaves)) != leaves:
                    continue
                ir = intermediates[-1]
                if ir not in self.irreps_out_types:
                    continue
                coordinates = tuple(
                    product(
                        *(
                            range(offsets[i], offsets[i] + self._input_irreps[i].dim)
                            for i in leaves
                        )
                    )
                )
                monomials = sorted({tuple(sorted(x)) for x in coordinates})
                locations = {x: i for i, x in enumerate(monomials)}
                coefficient = self._coupling_tensor(_Path(leaves, intermediates, 0))
                symmetric = coefficient.new_zeros(len(monomials), ir.dim)
                for indices, value in zip(coordinates, coefficient.reshape(-1, ir.dim)):
                    symmetric[locations[tuple(sorted(indices))]] += value
                # Frobenius metric of the symmetrized coefficient tensor.
                multiplicities = coefficient.new_tensor(
                    [
                        math.factorial(len(leaves))
                        / math.prod(math.factorial(n) for n in Counter(x).values())
                        for x in monomials
                    ]
                )
                vector = (symmetric / multiplicities.sqrt()[:, None]).flatten()
                norm = vector.norm()
                if norm < 1e-12:
                    continue
                orthogonal = vector / norm
                basis = bases.setdefault((leaves, ir), [])
                for _ in range(2):
                    for previous in basis:
                        orthogonal = (
                            orthogonal - torch.dot(previous, orthogonal) * previous
                        )
                length = orthogonal.norm()
                if length < 1e-10:
                    continue
                basis.append(orthogonal / length)
                selected.append((leaves, intermediates))
                self.path_normalizations[leaves, intermediates] = math.sqrt(
                    ir.dim
                ) / float(norm)
            result.append(tuple(selected))
        return tuple(result)


class AsymmetricContraction(ContractionPaths, torch.nn.Module):
    """Contract independent O(2) inputs into many-body features.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in : Irreps, str, or sequence
        Representation of every independent input. All entries must have one
        common multiplicity, which is interpreted as the channel count.
    irreps_out : Irreps, str, or sequence
        Requested output types. Their multiplicities must equal the common
        input multiplicity.
    correlation : int
        Highest correlation order to enumerate. The module consumes one
        independent input tensor for every order up to this value.
    algorithm : {"recursive", "dense"}
        Batched analytic coupling paths or precomputed generalized coupling
        tensors. Both use the same paths and external weights.
    path_mode : {"sum", "expand"}, optional
        ``"sum"`` accumulates equivalent paths into each requested output
        type with variance normalization. ``"expand"`` preserves every path
        as a separate output multiplicity.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        PyTorch operations or fused CUDA polynomial evaluation. CUDA requires
        ``algorithm="recursive"`` and float32 or float64 tensors.

    Notes
    -----
    Inputs and outputs use the selected layout. Weights are always
    supplied externally and are applied directly to the enumerated paths.
    ``weight_numel`` gives the required trailing weight dimension. Every path
    multiplies the time parities of its leaves; external weights are invariant.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o2
    >>> contraction = o2.AsymmetricContraction("2x1m", "2x0e+2x0o", 2, algorithm="recursive")
    >>> x, y = torch.randn(5, 4), torch.randn(5, 4)
    >>> weight = torch.randn(contraction.weight_numel)
    >>> contraction((x, y), weight).shape
    torch.Size([5, 4])
    """

    shared_inputs = False

    def __init__(
        self,
        irreps_in: IrrepsLike,
        irreps_out: IrrepsLike,
        correlation: int,
        *,
        algorithm: str = "recursive",
        path_mode: str = "sum",
        backend: str | None = None,
        layout="ir_mul",
    ) -> None:
        torch.nn.Module.__init__(self)
        super().__init__(
            irreps_in,
            irreps_out,
            correlation,
            path_mode=path_mode,
            shared=self.shared_inputs,
        )
        self.backend = resolve_backend(backend)
        self.register_buffer(
            "_basis_reference", torch.empty(0, dtype=torch.float64), persistent=False
        )
        self.set_algorithm(algorithm)
        self.layout = check_layout(layout)
        self.factors_layout = feature_layout(
            self.irreps_in, self.layout, "ir_mul", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "ir_mul", self.backend
        )

    def build_contraction(self):
        """Build the selected execution plan without changing the path basis."""
        arguments = (
            self._input_irreps,
            self._paths_by_order,
            self._path_scales,
            self._base_input_slices,
            self._base_output_slices,
        )
        from ..ops.common.torch.o2_contraction import Contraction

        self.contraction = Contraction(
            *arguments,
            self._base_irreps_out.dim,
            shared=self.shared_inputs,
            coupling=coupling_entries,
        ).to(self._basis_reference)
        if self.backend == "cuda":
            self.kernel_metadata = contraction_metadata(
                *arguments,
                self._base_input_dim,
                self._base_irreps_out.dim,
                self.num_channels,
                shared=self.shared_inputs,
            )

    def set_algorithm(self, algorithm: str) -> None:
        """Select a contraction order without changing paths or weights."""
        if algorithm not in ("recursive", "dense"):
            raise ValueError("algorithm must be 'recursive' or 'dense'.")
        if self.backend == "cuda" and algorithm != "recursive":
            raise ValueError("The CUDA backend requires algorithm='recursive'.")
        if algorithm == "dense" and not hasattr(self, "generalized_cg_1"):
            self._register_coupling_tensors()
        elif algorithm == "recursive":
            self.build_contraction()
            for order in range(1, self.correlation + 1):
                name = f"generalized_cg_{order}"
                if hasattr(self, name):
                    delattr(self, name)
        self.algorithm = algorithm

    def _register_coupling_tensors(self) -> None:
        input_dim = self._base_input_dim
        output_dim = self._base_irreps_out.dim
        for order_index, paths in enumerate(self._paths_by_order):
            order = order_index + 1
            coefficient = torch.zeros(
                (output_dim,) + (input_dim,) * order + (len(paths),),
                dtype=torch.float64,
            )
            for path_index, (path, scale) in enumerate(
                zip(paths, self._path_scales[order_index])
            ):
                compact = self._coupling_tensor(path)
                compact = compact.permute(
                    compact.ndim - 1,
                    *range(compact.ndim - 1),
                )
                coefficient[
                    (
                        self._base_output_slices[path.output_index],
                        *(self._base_input_slices[index] for index in path.leaves),
                        path_index,
                    )
                ] = compact * scale
            self.register_buffer(
                f"generalized_cg_{order}",
                coefficient.to(self._basis_reference),
                persistent=False,
            )

    def _flatten_output(self, features: torch.Tensor) -> torch.Tensor:
        if self.output_is_contiguous:
            return features.flatten(-2)
        outputs = []
        offset = 0
        for mul, ir in self._base_irreps_out:
            width = ir.dim * mul
            values = features[..., offset : offset + width, :].reshape(
                *features.shape[:-2], mul, ir.dim, self.num_channels
            )
            outputs.append(
                values.transpose(-3, -2).reshape(
                    *features.shape[:-2], ir.dim * mul * self.num_channels
                )
            )
            offset += width
        if outputs:
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        return features.flatten(-2)

    def _forward_dense(self, inputs, order_weights):
        from ..ops.torch.o2.contraction import dense

        return dense(self, inputs, order_weights)

    def forward(
        self,
        inputs: Sequence[torch.Tensor],
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate all correlation orders.

        Parameters
        ----------
        inputs : sequence of torch.Tensor
            Exactly ``correlation`` independent tensors with shape
            ``(..., irreps_in.dim)``. Leading dimensions must broadcast.
        weight : torch.Tensor
            External path weights with shape ``(..., weight_numel)``.
            Leading dimensions broadcast with all inputs.

        Returns
        -------
        torch.Tensor
            Contracted features with shape ``(..., irreps_out.dim)``.
        """
        if self.factors_layout is not None:
            inputs = tuple(self.factors_layout(x) for x in inputs)
        if isinstance(inputs, torch.Tensor) or len(inputs) != self.correlation:
            raise ValueError(
                f"Expected a sequence of {self.correlation} independent inputs."
            )
        checked = inputs[:1] if self.shared_inputs else inputs
        validate_module_precision(self, (checked, weight))
        for features in checked:
            if features.ndim < 1 or features.size(-1) != self.input_dim:
                raise ValueError(f"Input trailing dimension must be {self.input_dim}.")
            if features.is_complex():
                raise TypeError("AsymmetricContraction requires real inputs.")
        if weight.ndim < 1 or weight.size(-1) != self.weight_numel:
            raise ValueError(f"Weight trailing dimension must be {self.weight_numel}.")
        if weight.is_complex():
            raise TypeError("AsymmetricContraction requires real weights.")
        leading_shape = torch.broadcast_shapes(
            *(features.shape[:-1] for features in checked), weight.shape[:-1]
        )
        if self.backend == "cuda" and inputs[0].is_cuda:
            from ..ops.cuda.o2.contraction import evaluate
        else:
            from ..ops.torch.o2.contraction import evaluate
        result = evaluate(self, inputs, weight, leading_shape)
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def extra_repr(self) -> str:
        return (
            f"irreps_in={self.irreps_in}, irreps_out={self.irreps_out}, "
            f"correlation={self.correlation}, algorithm={self.algorithm!r}, "
            f"path_mode={self.path_mode!r}, backend={self.backend!r}, num_paths={self.num_paths}"
        )


class SymmetricContraction(AsymmetricContraction):
    """Contract powers of one O(2) feature tensor.

    Parameters
    ----------
    irreps_in, irreps_out : Irreps, str, or sequence
        Input and requested output representations with a common multiplicity.
    correlation : int
        Maximum polynomial degree.
    algorithm : {"recursive", "dense"}, optional
        Batched analytic coupling paths or precomputed generalized tensors.
    path_mode : {"sum", "expand"}, optional
        Sum paths into each output type or retain their multiplicities.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        PyTorch operations or fused CUDA polynomial evaluation.

    Notes
    -----
    Permutation-equivalent and linearly dependent paths are removed. Both
    algorithms use the same basis and externally supplied path weights.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o2
    >>> contraction = o2.SymmetricContraction("2x0e + 2x1m", "2x0e", 3)
    >>> x = contraction.irreps_in.randn(5, -1)
    >>> weight = torch.randn(contraction.weight_numel)
    >>> contraction(x, weight).shape
    torch.Size([5, 2])
    """

    shared_inputs = True

    def forward(self, features: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Evaluate symmetric powers with external path weights.

        Parameters
        ----------
        features : torch.Tensor
            Features of shape ``(..., irreps_in.dim)`` in the selected layout.
        weight : torch.Tensor
            Weights of shape ``(..., weight_numel)``. Leading dimensions
            broadcast with the features.

        Returns
        -------
        torch.Tensor
            Features of shape ``(..., irreps_out.dim)`` in the selected layout.
        """
        return super().forward((features,) * self.correlation, weight)
