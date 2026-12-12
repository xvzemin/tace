"""Couple spherical features to edge harmonics in a local frame."""

import math
from typing import Optional, Sequence

import torch
from e3nn import o3

from equivariantx.nn.linear import TensorProductWeights
from equivariantx.utils.layout import check_layout, feature_layout

from ..ops import resolve_backend
from ..ops.precision import validate_module_precision
from ..ops.torch.o2 import o3_tensor_product as torch_kernel
from .local_frame import LocalFrame


def execution(module, features):
    if getattr(module, "backend", "torch") == "cuda" and features.is_cuda:
        from ..ops.cuda.o2 import o3_tensor_product

        return o3_tensor_product
    return torch_kernel


def entry_components(frame: LocalFrame, index: int):
    """Locate magnetic components in regrouped spherical harmonic storage."""
    entry = frame._entries[index]
    slices = frame.local_irreps.slices()
    components = {}
    for m, (local_index, channel_slice) in enumerate(
        zip(entry.local_indices, entry.local_slices)
    ):
        mul, _ = frame.local_irreps[local_index]
        start = slices[local_index].start + channel_slice.start
        components[m] = start
        if m > 0:
            components[-m] = start + mul
    return components


class O3TensorProduct(TensorProductWeights, torch.nn.Module):
    r"""Couple O(3) features to directional spherical harmonics.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in1 : o3.Irreps or str
        Feature representation.
    irreps_in2 : o3.Irreps or str
        Edge spherical-harmonic representation. Each entry must have one
        channel, spatial parity :math:`p^\ell` for the specified vector parity,
        and even time parity.
    irreps_out : o3.Irreps or str
        Output representation.
    instructions : sequence of tuple
        Paths ``(i_in1, i_in2, i_out, mode, train[, path_weight])``.
        Supports channelwise ``"uvu"`` and channel-mixing ``"uvw"`` paths.
    in1_var, in2_var, out_var : sequence of float, optional
        Input and output variances used in path normalization.
    irrep_normalization : {"component", "norm", "none"}, optional
        Normalization of the irreducible coupling maps.
    path_normalization : {"element", "path", "none"}, optional
        Normalization across paths reaching the same output entry.
    internal_weights : bool, optional
        Store trainable weights internally. The default is inferred from
        ``shared_weights`` and the weighted instructions.
    shared_weights : bool, optional
        Share one weight vector across edges. Defaults to ``True``.
    normalization : {"component", "integral", "norm"}, optional
        Spherical-harmonic normalization. Defaults to ``"component"``.
    vector_parity : {-1, 1}, optional
        Spatial parity of the vector used to evaluate the harmonics.
        Defaults to ``-1`` (polar vector).
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CPU tensors use Torch.

    Notes
    -----
    The second input is implicit in the supplied frame. Its order-zero
    harmonic amplitude is included in the coupling coefficients. Frames use
    ``basis_change=False`` and must retain every required angular order.
    ``forward_scatter(..., vectors=...)`` instead evaluates the coupling
    without constructing a frame. Both forms preserve the requested paths.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import o2
    >>> layer = o2.O3TensorProduct("2x1o", "1o", "2x0e", [(0, 0, 0, "uvu", True)])
    >>> rotation, inverse = o2.WignerD(1, 1, method="recursive")(torch.randn(4, 3))
    >>> layer(torch.randn(4, 6), rotation, inverse).shape
    torch.Size([4, 2])
    """

    def __init__(
        self,
        irreps_in1: o3.Irreps,
        irreps_in2: o3.Irreps,
        irreps_out: o3.Irreps,
        instructions: Sequence[tuple],
        in1_var: Optional[Sequence[float]] = None,
        in2_var: Optional[Sequence[float]] = None,
        out_var: Optional[Sequence[float]] = None,
        irrep_normalization: str = "component",
        path_normalization: str = "element",
        internal_weights: Optional[bool] = None,
        shared_weights: Optional[bool] = None,
        *,
        normalization: str = "component",
        vector_parity: int = -1,
        backend: str | None = None,
        layout="ir_mul",
    ) -> None:
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        self.irreps_in1 = o3.Irreps(irreps_in1)
        self.irreps_in2 = o3.Irreps(irreps_in2)
        self.irreps_out = o3.Irreps(irreps_out)
        if vector_parity not in (-1, 1):
            raise ValueError("vector_parity must be -1 or 1.")
        if any(
            entry.mul != 1
            or entry.ir.p != vector_parity**entry.ir.l
            or getattr(entry.ir, "t", 1) != 1
            for entry in self.irreps_in2
        ):
            raise ValueError(
                "irreps_in2 must describe time-even edge spherical harmonics."
            )
        if any(ins[3] not in ("uvu", "uvw") for ins in instructions):
            raise ValueError("O3TensorProduct supports uvu and uvw paths.")
        if normalization not in ("component", "integral", "norm"):
            raise ValueError("normalization must be component, integral, or norm.")
        self.normalization = normalization

        # Resolve path conventions without building an executable CGTP.
        metadata = o3.TensorProduct(
            self.irreps_in1,
            self.irreps_in2,
            self.irreps_out,
            instructions,
            in1_var=in1_var,
            in2_var=in2_var,
            out_var=out_var,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            internal_weights=internal_weights,
            shared_weights=shared_weights,
            compile_left_right=False,
            compile_right=False,
        )
        self.instructions = metadata.instructions
        self.weight_numel = metadata.weight_numel
        self.weight_shape = (self.weight_numel,)
        self.internal_weights = metadata.internal_weights
        self.shared_weights = metadata.shared_weights
        if self.internal_weights and self.weight_numel:
            self.weight = metadata.weight
        else:
            self.register_buffer("weight", metadata.weight)
        self.register_buffer("output_mask", metadata.output_mask)

        self.local_frame_in = LocalFrame(
            self.irreps_in1, basis_change=False, backend=backend
        )
        output_frame = LocalFrame(
            self.irreps_out, reverse=True, basis_change=False, backend=backend
        )
        simplified_irreps_out = self.irreps_out.simplify()
        self.local_frame_out = LocalFrame(
            simplified_irreps_out, reverse=True, basis_change=False, backend=backend
        )
        self.lmax = max(self.local_frame_in.lmax, self.local_frame_out.lmax)
        # Adjacent equal irreps share a single rotation over their channels.
        # The public output still preserves the declared, unsimplified layout.
        output_index = []
        simplified_offset = 0
        entry_index = 0
        for entry in simplified_irreps_out:
            mul, ir = entry
            channel_offset = 0
            while channel_offset < mul:
                width = self.irreps_out[entry_index].mul
                output_index.extend(
                    simplified_offset + m * mul + channel_offset + channel
                    for m in range(ir.dim)
                    for channel in range(width)
                )
                channel_offset += width
                entry_index += 1
            simplified_offset += ir.dim * mul
        self._simplify_output = self.irreps_out != simplified_irreps_out
        self.register_buffer(
            "output_index",
            torch.tensor(output_index, dtype=torch.long),
            persistent=False,
        )
        self.input_dim = self.irreps_in1.dim
        self.local_output_dim = self.local_frame_out.output_dim
        self.num_harmonics = len(self.irreps_in2)
        self._has_unweighted = any(not ins.has_weight for ins in self.instructions)

        input_components = tuple(
            entry_components(self.local_frame_in, i)
            for i in range(len(self.irreps_in1))
        )
        output_components = tuple(
            entry_components(output_frame, i) for i in range(len(self.irreps_out))
        )
        contractions = {}
        offset = 0
        for ins in self.instructions:
            mul1, ir1 = self.irreps_in1[ins.i_in1]
            ir2 = self.irreps_in2[ins.i_in2].ir
            mul_out, ir_out = self.irreps_out[ins.i_out]
            width = math.prod(ins.path_shape)
            weight_indices = (
                list(range(offset, offset + width))
                if ins.has_weight
                else [self.weight_numel] * width
            )
            offset += width if ins.has_weight else 0
            if not mul1 or not mul_out or not ins.path_weight:
                continue
            key = (ins.connection_mode, mul1, mul_out)
            contraction = contractions.setdefault(
                key, dict(input=[], output=[], weight=[], scale=[], harmonic=[])
            )
            cg = o3.wigner_3j(ir1.l, ir2.l, ir_out.l, dtype=torch.float64)[:, ir2.l, :]
            pole = math.sqrt(2 * ir2.l + 1) if normalization != "norm" else 1.0
            if normalization == "integral":
                pole /= math.sqrt(4 * math.pi)
            # In the real basis, only equal absolute magnetic orders can couple.
            for m_out in range(-min(ir1.l, ir_out.l), min(ir1.l, ir_out.l) + 1):
                for m_in in sorted({m_out, -m_out}):
                    coefficient = float(cg[ir1.l + m_in, ir_out.l + m_out])
                    if coefficient == 0.0:
                        continue
                    input_start = input_components[ins.i_in1][m_in]
                    output_start = output_components[ins.i_out][m_out]
                    contraction["input"].extend(range(input_start, input_start + mul1))
                    contraction["output"].extend(
                        range(output_start, output_start + mul_out)
                    )
                    contraction["weight"].extend(weight_indices)
                    contraction["scale"].append(coefficient * pole * ins.path_weight)
                    contraction["harmonic"].append(ins.i_in2)

        self._contractions = tuple(contractions)
        self.scale_values = tuple(
            tuple(item["scale"]) for item in contractions.values()
        )
        for index, contraction in enumerate(contractions.values()):
            for name, values in contraction.items():
                self.register_buffer(
                    f"{name}_{index}",
                    torch.tensor(
                        values,
                        dtype=torch.get_default_dtype()
                        if name == "scale"
                        else torch.long,
                    ),
                    persistent=False,
                )

        torch_kernel.initialize(self, input_components, output_components)

        from .aligned.convolution import O2O3TensorProductConv

        self.convolution = O2O3TensorProductConv(self, backend=backend)
        self.layout = check_layout(layout)
        self.node_layout = feature_layout(
            self.irreps_in1, self.layout, "ir_mul", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "ir_mul", self.backend
        )
        self.local_in_layout = feature_layout(
            self.local_frame_in.irreps_out, self.layout, "ir_mul", self.backend
        )
        self.local_out_layout = feature_layout(
            self.local_frame_out.irreps_out, self.layout, "ir_mul", self.backend
        )
        self.init_instruction_weights()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for index, values in enumerate(getattr(self, "scale_values", ())):
            current = getattr(self, f"scale_{index}")
            setattr(
                self,
                f"scale_{index}",
                torch.tensor(values, dtype=torch.float64, device="cpu").to(current),
            )
        for name, value in getattr(self, "coefficient_data", {}).items():
            setattr(self, name, value.to(getattr(self, name), copy=True))
        return self

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({self.irreps_in1} x Y({self.irreps_in2}) "
            f"-> {self.irreps_out} | {self.weight_numel} weights)"
        )

    def forward_local(
        self,
        features: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        harmonic_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply the tensor product in the local frame.

        Parameters
        ----------
        features : torch.Tensor
            Local features with shape ``(..., local_frame_in.irreps_out.dim)``.
            Use the unadjusted spherical harmonic basis produced by
            ``local_frame_in``, not a frame with ``basis_change=True``.
        weight : torch.Tensor, optional
            External weights with shape ``(..., weight_numel)``. Leading
            dimensions broadcast with the features.
        harmonic_scale : torch.Tensor, optional
            Invariant amplitude for each spherical-harmonic entry, with shape
            ``(..., len(irreps_in2))``. Defaults to one.

        Returns
        -------
        torch.Tensor
            Features with shape ``(..., local_frame_out.irreps_out.dim)``.
        """
        if self.local_in_layout is not None:
            features = self.local_in_layout(features)
        result = self.forward_local_native(features, weight, harmonic_scale)
        return (
            self.local_out_layout.inverse(result)
            if self.local_out_layout is not None
            else result
        )

    def forward_local_native(
        self,
        features: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        harmonic_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        validate_module_precision(self, (features, weight, harmonic_scale))
        if features.ndim < 1 or features.shape[-1] != self.local_frame_in.output_dim:
            raise ValueError(
                f"Local feature trailing dimension must be {self.local_frame_in.output_dim}."
            )
        if weight is None:
            if not self.internal_weights and self.weight_numel:
                raise RuntimeError(
                    "Weights must be provided when internal_weights=False."
                )
        weight = self.get_weights(weight)
        if weight.ndim < 1 or weight.shape[-1] != self.weight_numel:
            raise ValueError(f"Expected {self.weight_numel} weights.")
        if harmonic_scale is not None and (
            harmonic_scale.ndim < 1 or harmonic_scale.shape[-1] != self.num_harmonics
        ):
            raise ValueError(
                "harmonic_scale must contain one value per harmonic entry."
            )
        return execution(self, features).local(self, features, weight, harmonic_scale)

    def forward(
        self,
        features: torch.Tensor,
        wigner: torch.Tensor,
        wigner_inv: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        harmonic_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Rotate features, apply the tensor product, and rotate back.

        Parameters
        ----------
        features : torch.Tensor
            Global features with shape ``(batch, ..., irreps_in1.dim)``.
        wigner : torch.Tensor
            Global-to-local matrices with shape ``(batch, local_dim, global_dim)``.
            They must align the harmonic direction to the positive y-axis and
            retain all orders of the input and output representations.
        wigner_inv : torch.Tensor
            Local-to-global matrices with shape ``(batch, global_dim, local_dim)``.
        weight : torch.Tensor, optional
            External weights with shape ``(..., weight_numel)`` in instruction
            order. Leading dimensions broadcast with the features.
        harmonic_scale : torch.Tensor, optional
            Invariant amplitudes with shape ``(..., len(irreps_in2))``.

        Returns
        -------
        torch.Tensor
            Global output with shape ``(batch, ..., irreps_out.dim)``.
        """
        if self.node_layout is not None:
            features = self.node_layout(features)
        result = self.forward_native(
            features, wigner, wigner_inv, weight, harmonic_scale
        )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def forward_native(
        self,
        features: torch.Tensor,
        wigner: torch.Tensor,
        wigner_inv: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        harmonic_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        validate_module_precision(
            self, (features, wigner, wigner_inv, weight, harmonic_scale)
        )
        return execution(self, features).forward(
            self, features, wigner, wigner_inv, weight, harmonic_scale
        )

    def forward_scatter(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        harmonic_scale: Optional[torch.Tensor] = None,
        *,
        radial_features: Optional[torch.Tensor] = None,
        radial_weight: Optional[torch.Tensor] = None,
        num_nodes: Optional[int] = None,
        vectors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Couple gathered features and accumulate directly at target nodes.

        Parameters
        ----------
        features : torch.Tensor
            Node features of shape ``(nodes, irreps_in1.dim)`` in flattened
            ``ir_mul`` order.
        edge_index : torch.Tensor
            Source and target node indices, with shape ``(2, edges)``.
        wigner : torch.Tensor, optional
            Packed degree-wise rotation matrices from
            :meth:`WignerD.forward_packed`. All required orders are retained.
            Not needed when vectors are supplied.
        weight : torch.Tensor, optional
            Path weights with shape ``(edges, weight_numel)``,
            ``(1, weight_numel)`` or ``(weight_numel,)``. Mutually exclusive
            with the radial projection arguments.
        harmonic_scale : torch.Tensor, optional
            Amplitude for each harmonic entry, with shape
            ``(edges, len(irreps_in2))`` or ``(1, len(irreps_in2))``.
        radial_features : torch.Tensor, optional
            Radial hidden features with shape ``(edges, channels)``.
        radial_weight : torch.Tensor, optional
            Final radial projection with shape ``(channels, weight_numel)``.
        num_nodes : int, optional
            Number of target nodes. Defaults to the input node count.
        vectors : torch.Tensor, optional
            Nonzero edge vectors, shape ``(edges, 3)`` or ``(1, 3)``. Evaluate
            the angular coupling from these directions. Geometry and harmonic
            amplitudes may be float64 when features are float32.

        Returns
        -------
        torch.Tensor
            Node features in the declared, unsimplified output layout.

        Notes
        -----
        Uses :class:`equivariantx.o2.O2O3TensorProductConv` with the selected
        backend and supports higher derivatives used in force training.
        """
        if self.node_layout is not None:
            features = self.node_layout(features)
        result = self.forward_scatter_native(
            features,
            edge_index,
            wigner,
            weight,
            harmonic_scale,
            radial_features=radial_features,
            radial_weight=radial_weight,
            num_nodes=num_nodes,
            vectors=vectors,
        )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def forward_scatter_native(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        harmonic_scale: Optional[torch.Tensor] = None,
        *,
        radial_features: Optional[torch.Tensor] = None,
        radial_weight: Optional[torch.Tensor] = None,
        num_nodes: Optional[int] = None,
        vectors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if features.ndim != 2 or features.size(1) != self.input_dim:
            raise ValueError("Expected two-dimensional node features in ir_mul layout.")
        if edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape (2, edges).")
        if edge_index.dtype not in (torch.int32, torch.int64):
            raise TypeError("edge_index must contain integer indices.")
        if edge_index.device != features.device:
            raise ValueError("edge_index and features must be on the same device.")
        edges = edge_index.size(1)
        required = sum((2 * l + 1) ** 2 for l in range(self.lmax + 1))
        if vectors is None and (
            wigner is None
            or wigner.ndim != 2
            or wigner.size(0) not in (1, edges)
            or wigner.size(1) < required
        ):
            raise ValueError(
                "Expected packed Wigner matrices covering all feature degrees."
            )
        if vectors is not None and (
            vectors.ndim != 2
            or vectors.size(0) not in (1, edges)
            or vectors.size(1) != 3
        ):
            raise ValueError("vectors must have shape (edges, 3) or (1, 3).")
        if radial_features is not None or radial_weight is not None:
            if weight is not None or radial_features is None or radial_weight is None:
                raise ValueError(
                    "Supply either weights or both radial projection arguments."
                )
            radial, projection = radial_features, radial_weight
            if radial.ndim != 2 or projection.shape != (
                radial.size(1),
                self.weight_numel,
            ):
                raise ValueError("Incompatible radial feature and projection shapes.")
        else:
            if weight is None:
                if not self.internal_weights and self.weight_numel:
                    raise RuntimeError("External tensor-product weights are required.")
            weight = self.get_weights(weight)
            radial = weight.unsqueeze(0) if weight.ndim == 1 else weight
            if radial.ndim != 2 or radial.size(1) != self.weight_numel:
                raise ValueError(
                    "Expected weights with trailing dimension weight_numel."
                )
            projection = features.new_empty((0, self.weight_numel))
        if radial.size(0) not in (1, edges):
            raise ValueError(
                "The radial batch dimension must be one or the edge count."
            )
        if harmonic_scale is None:
            harmonic_scale = features.new_ones((1, self.num_harmonics))
        if (
            harmonic_scale.ndim != 2
            or harmonic_scale.size(0) not in (1, edges)
            or harmonic_scale.size(1) != self.num_harmonics
        ):
            raise ValueError("Expected one amplitude per edge and harmonic entry.")
        for value in (radial, projection):
            if value.device != features.device or value.dtype != features.dtype:
                raise ValueError(
                    "Radial weights and features must share dtype and device."
                )
        geometry = vectors if vectors is not None else wigner
        for value in (geometry, harmonic_scale):
            if value.device != features.device or not (
                value.dtype == features.dtype
                or (features.dtype == torch.float32 and value.dtype == torch.float64)
            ):
                raise ValueError(
                    "Geometry must share the feature device and use feature precision "
                    "or float64 with float32 features."
                )
        return self.convolution(
            features,
            radial,
            projection,
            wigner,
            harmonic_scale,
            edge_index,
            features.size(0) if num_nodes is None else num_nodes,
            vectors=vectors,
        )
