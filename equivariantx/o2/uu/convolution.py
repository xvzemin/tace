"""Channelwise O(2) convolutions with optional frame-free evaluation."""

import math

import torch
from e3nn import o3

from equivariantx.o3.harmonics import RegularSolidHarmonics
from equivariantx.utils.layout import check_layout, feature_layout

from ...co2.spherical import SphericalCoupling
from ...ops import config, resolve_backend
from ...ops.precision import validate_module_precision
from ...ops.torch.o2.uu import convolution as torch_kernel
from ...ops.torch.o3.cgtp.convolution import angular_groups, directional_table
from ...utils.autograd import forward_ad_active
from ...utils.metadata import numeric_rows, parse_metadata
from ..aligned.convolution import O2O3TensorProductConv
from ..irreps import Irrep
from ..wigner import WignerD


class UuO2TensorProductConv(O2O3TensorProductConv):
    """Apply an externally weighted UuLinear and aggregate its global output.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    frame_in, frame_out : LocalFrame
        Input and output frames. Global entries must have multiplicity
        ``linear.num_channel``. Duplicate entries and both spatial and time
        parities are supported. The output frame determines inverse scaling
        when local orders are truncated.
    linear : UuLinear
        Channelwise map between the frames' local representations. Its
        instruction order, weight layout and path normalization are preserved.
    backend : {None, "cuda", "torch"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        CUDA fuses directional couplings and aggregation
        without storing edge messages. ``"torch"`` uses PyTorch operations
        and automatic differentiation for both aligned and transverse forms.
    radial_mode : {"last", "full"}, optional
        Retain hidden MLP activations or recompute the complete radial network.
        Defaults to ``"last"``; see :class:`O2O3TensorProductConv`.
    with_transverse : bool, optional
        Build the direction-only coupling tables. If False, directions are
        evaluated with packed Wigner matrices.

    Examples
    --------
    >>> import torch
    >>> import equivariantx as eqx
    >>> frame = eqx.o2.LocalFrame("2x0e + 2x1o")
    >>> linear = eqx.o2.UuLinear(frame.irreps_out, frame.irreps_out, num_channel=2)
    >>> layer = eqx.o2.UuO2TensorProductConv(frame, linear, frame, backend="torch")
    >>> features = torch.randn(3, frame.input_dim)
    >>> edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    >>> vectors = torch.randn(4, 3)
    >>> radial = torch.randn(4, 8)
    >>> projection = torch.randn(8, linear.weight_numel)
    >>> layer(features, radial, projection, None, torch.ones(4, 1),
    ...       edge_index, 3, vectors=vectors).shape
    torch.Size([3, 8])
    """

    def __init__(
        self,
        frame_in,
        linear,
        frame_out,
        *,
        backend=None,
        radial_mode="last",
        with_transverse=True,
        layout="ir_mul",
    ):
        backend = resolve_backend(backend)
        torch.nn.Module.__init__(self)
        if (
            frame_in.irreps_out != linear.irreps_in
            or frame_out.irreps_out != linear.irreps_out
        ):
            raise ValueError("UuLinear representations must match the local frames.")
        self.backend = backend
        if radial_mode not in ("last", "full"):
            raise ValueError("radial_mode must be last or full.")
        self.radial_mode = radial_mode
        self.method = "baseline"
        self.channel_mixing = False
        self.normalization = "norm"
        self.irreps_in = frame_in.irreps_in
        self.irreps_out = frame_out.irreps_in
        self.output_dim = self.irreps_out.dim
        self.output_sections = tuple(
            (section.start, section.stop - section.start)
            for section in self.irreps_out.slices()
        )
        self.instructions = linear.instructions
        self.weight_numel = linear.weight_numel
        self.num_harmonics = 1
        channels = linear.num_channel
        self.num_channel = channels
        if any(mul != channels for mul, _ in self.irreps_in + self.irreps_out):
            raise ValueError("Every global multiplicity must equal num_channel.")
        lmax = max(frame_in.lmax, frame_out.lmax)
        self.frame = WignerD(lmax, lmax, method="recursive", backend=backend)
        self.degree_offsets = tuple(
            sum((2 * k + 1) ** 2 for k in range(l)) for l in range(lmax + 1)
        )
        locations = []
        for frame in (frame_in, frame_out):
            entries = {ir: [] for _, ir in frame.irreps_out}
            for (_, ir), ir_slice in zip(frame.irreps_in, frame.irreps_in.slices()):
                parity = ir.p * (-1) ** ir.l
                for m in range(min(ir.l, frame.mmax) + 1):
                    local_ir = Irrep(m, parity if m == 0 else 0, getattr(ir, "t", 1))
                    if m == 0:
                        rows = ((ir.l, 1),)
                    elif frame.basis_change and parity == -1:
                        rows = ((ir.l - m, -1), (ir.l + m, 1))
                    else:
                        rows = ((ir.l + m, 1), (ir.l - m, 1))
                    entries[local_ir].append((ir_slice.start, ir.l, rows))
            locations.append(entries)

        self.path_data, self.sparse_paths = [], []
        scalar_paths = []
        offset = 0
        for ins in self.instructions:
            ir = linear.irreps_in[ins.i_in].ir
            inputs, outputs = locations[0][ir], locations[1][ir]
            for i, (start, l_in, rows_in) in enumerate(inputs):
                for j, (end, l_out, rows_out) in enumerate(outputs):
                    dim, dim_out = 2 * l_in + 1, 2 * l_out + 1
                    scale = ins.path_weight * math.sqrt(
                        dim_out / (2 * min(l_out, frame_out.mmax) + 1)
                    )
                    index = len(self.path_data)
                    if l_in == l_out == 0:
                        scalar_paths.append(index)
                    self.path_data.append(
                        (
                            "uvu",
                            (
                                start,
                                end,
                                channels,
                                channels,
                                dim,
                                dim_out,
                                self.degree_offsets[l_in],
                                self.degree_offsets[l_out],
                                offset + (i * len(outputs) + j) * channels,
                                0,
                            ),
                        )
                    )
                    self.sparse_paths.append(
                        tuple(
                            sorted(
                                (a, b, scale * pin * pout)
                                for (a, pin), (b, pout) in zip(rows_in, rows_out)
                                if scale
                            )
                        )
                    )
            offset += math.prod(ins.path_shape)
        self.has_unweighted = False
        metadata = (
            tuple(self.path_data),
            self.weight_numel,
            False,
            tuple(self.sparse_paths),
        )
        self.kernel_metadata = numeric_rows(*metadata, rows_at=0)
        # These weights are independent at each order, not CG slices of a
        # single spherical harmonic. Use the general angular-generator rule.
        self.direction_metadata = numeric_rows(
            *metadata, tuple(scalar_paths), rows_at=0
        )
        self.with_transverse = with_transverse
        if not with_transverse:
            self.weight_transforms = self.angular_groups = ()
            self.projection_basis = None
            return

        # Pole CG slices form an orthogonal basis for order-preserving maps.
        # Transform the radial projection, not the edge features or their weights.
        pairs = {}
        for index, (_, path) in enumerate(self.path_data):
            pairs.setdefault(path[:2], []).append(index)
        groups = {}
        for indices in pairs.values():
            path = self.path_data[indices[0]][1]
            l_in, l_out = (path[4] - 1) // 2, (path[5] - 1) // 2
            matrices = torch.zeros(
                len(indices), path[4], path[5], dtype=torch.float64, device="cpu"
            )
            for i, index in enumerate(indices):
                for a, b, value in self.sparse_paths[index]:
                    matrices[i, a, b] = value
            degrees, coefficients = [], []
            reconstruction = torch.zeros_like(matrices)
            for l in range(abs(l_in - l_out), l_in + l_out + 1):
                cg = o3.wigner_3j(l_in, l, l_out, dtype=torch.float64, device="cpu")
                pole = cg[:, l, :]
                values = (matrices * pole).sum((1, 2)) / pole.square().sum()
                if values.abs().max() > 1e-14:
                    degrees.append((l, cg))
                    coefficients.append(values)
                    reconstruction += values[:, None, None] * pole
            if not torch.allclose(matrices, reconstruction, atol=2e-12, rtol=2e-12):
                raise ValueError("The local map must commute with rotations about y.")
            transform = torch.stack(coefficients)
            groups.setdefault(transform.shape, []).append((indices, degrees, transform))

        self.transverse_couplings = torch.nn.ModuleDict()
        self.weight_transforms = []
        weight_paths = []
        transverse_paths = []
        offset = 0
        for index, group in enumerate(groups.values()):
            indices = [
                self.path_data[i][1][8] // channels
                for paths, _, _ in group
                for i in paths
            ]
            transform = torch.stack([values for _, _, values in group])
            self.register_buffer(
                f"weight_index_{index}",
                torch.tensor(indices, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                f"weight_transform_{index}",
                transform.to(torch.get_default_dtype()),
                persistent=False,
            )
            self.weight_transforms.append((tuple(transform.shape), transform.tolist()))
            for paths, degrees, transform in group:
                path = self.path_data[paths[0]][1]
                l_in, l_out = (path[4] - 1) // 2, (path[5] - 1) // 2
                for row, (l, cg) in zip(transform, degrees):
                    weight_paths.extend(
                        (
                            (self.path_data[i][1][8] // channels, offset // channels),
                            float(value),
                        )
                        for i, value in zip(paths, row)
                        if value != 0
                    )
                    name = f"{l_in}_{l}_{l_out}"
                    if name not in self.transverse_couplings:
                        self.transverse_couplings[name] = SphericalCoupling(
                            l_in, l, l_out, "norm"
                        )
                    transverse_paths.append(
                        (
                            path[0],
                            0,
                            path[1],
                            channels,
                            1,
                            path[4],
                            2 * l + 1,
                            path[5],
                            offset,
                            1.0,
                            tuple(
                                (a, b, c, float(cg[a, b, c]))
                                for a, b, c in cg.nonzero().tolist()
                            ),
                        )
                    )
                    offset += channels
        self.transverse_paths = tuple(transverse_paths)
        self.transverse_layout = (("uvu", channels),) * len(transverse_paths)
        self.transverse_weight_numel = offset
        self.weight_metadata = repr(
            (
                channels,
                (self.weight_numel // channels, offset // channels),
                tuple(weight_paths),
            )
        )
        n_in, n_out = self.weight_numel // channels, offset // channels
        use_matrix = (
            backend == "cuda"
            and channels >= 16
            and 0 < min(n_in, n_out)
            and max(n_in, n_out) <= config.UU_O2_DENSE_WEIGHT_ORDERS
        )
        self.register_buffer(
            "projection_basis",
            self.weight_basis().to(torch.get_default_dtype()) if use_matrix else None,
            persistent=False,
        )
        self.transverse_metadata = repr(
            (self.transverse_paths, offset, False, ("transverse", "norm"))
        )
        dimensions = sorted({path[6] for path in transverse_paths})
        self.angular_degrees = tuple(dim // 2 for dim in dimensions)
        self.shared_harmonics = (
            backend == "torch"
            and len(dimensions) > 1
            and self.angular_degrees[-1] <= config.UU_O2_SHARED_HARMONICS_DEGREE
            and channels >= 16
        )
        angular_paths = ()
        if self.shared_harmonics:
            starts = {dim: sum(dimensions[:i]) for i, dim in enumerate(dimensions)}
            angular_paths = tuple(
                (path[0], starts[path[6]], *path[2:]) for path in transverse_paths
            )
        self.angular_metadata = (
            repr((angular_paths, offset, False)) if angular_paths else ""
        )
        self.angular_basis = (
            RegularSolidHarmonics(self.angular_degrees, "norm", backend=backend)
            if self.shared_harmonics
            else None
        )
        self.angular_groups = (
            angular_groups(self, angular_paths)
            if self.angular_basis is not None
            else ()
        )
        self.layout = check_layout(layout)
        self.node_layout = feature_layout(
            self.irreps_in, self.layout, "ir_mul", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "ir_mul", self.backend
        )

    def weight_basis(self):
        """Return the fixed map from local path weights to directional weights."""
        if not self.with_transverse:
            raise ValueError("Directional weights require with_transverse=True.")
        _, (inputs, outputs), entries = parse_metadata(self.weight_metadata)
        basis = torch.zeros(outputs, inputs, dtype=torch.float64, device="cpu")
        for (i, j), coefficient in entries:
            basis[j, i] += coefficient
        return basis

    def _apply(self, fn, recurse=True):
        torch.nn.Module._apply(self, fn, recurse)
        if (
            self.projection_basis is not None
            and self.projection_basis.dtype == torch.float64
        ):
            self.projection_basis.copy_(self.weight_basis())
        for index, (_, values) in enumerate(self.weight_transforms):
            buffer = getattr(self, f"weight_transform_{index}")
            buffer.copy_(torch.tensor(values, dtype=buffer.dtype, device=buffer.device))
        for name, _, _, _, dx, dy, _, paths in self.angular_groups:
            buffer = getattr(self, name)
            if buffer.dtype == torch.float64:
                sizes = tuple(dict.fromkeys(dz for _, _, dz in paths))
                buffer.copy_(directional_table(dx, dy, sizes))
        return self

    def aligned_path(self, index, features):
        """Map one aligned order without storing a dense angular matrix."""
        dim = self.path_data[index][1][5]
        columns = {
            b: features[:, a] * scale for a, b, scale in self.sparse_paths[index]
        }
        if len(columns) == dim:
            return torch.stack([columns[i] for i in range(dim)], dim=1)
        zero = features.new_zeros((features.shape[0], features.shape[-1]))
        return torch.stack([columns.get(i, zero) for i in range(dim)], dim=1)

    def transform_weights(self, weights):
        """Express local order weights in the directional coupling basis."""
        if not self.with_transverse:
            raise ValueError("Directional weights require with_transverse=True.")
        if self.backend == "cuda" and weights.is_cuda:
            from ...ops.cuda.o2.uu import convolution as cuda_kernel

            return cuda_kernel.transform_weights(self, weights)
        return torch_kernel.transform_weights(self, weights)

    def forward_wigner(
        self,
        features,
        radial,
        projection,
        wigner,
        cutoff,
        edge_index,
        num_nodes,
        *,
        vectors=None,
        radial_network=None,
    ):
        """Evaluate the aligned convolution using packed Wigner-D matrices.

        With vectors, the PyTorch backend constructs differentiable matrices
        from them. CUDA uses the supplied matrices and generator derivatives.
        """
        if self.node_layout is not None:
            features = self.node_layout(features)
        result = self.forward_wigner_native(
            features,
            radial,
            projection,
            wigner,
            cutoff,
            edge_index,
            num_nodes,
            vectors=vectors,
            radial_network=radial_network,
        )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def forward_wigner_native(
        self,
        features,
        radial,
        projection,
        wigner,
        cutoff,
        edge_index,
        num_nodes,
        *,
        vectors=None,
        radial_network=None,
    ):
        if self.backend == "cuda" and features.is_cuda:
            from ...ops.cuda.o2.uu import convolution as cuda_kernel

            return cuda_kernel.wigner(
                self,
                features,
                radial,
                projection,
                wigner,
                cutoff,
                edge_index,
                num_nodes,
                vectors,
                radial_network,
            )
        return torch_kernel.wigner(
            self,
            features,
            radial,
            projection,
            wigner,
            cutoff,
            edge_index,
            num_nodes,
            vectors,
            radial_network,
        )

    def forward_transverse(
        self,
        features,
        radial,
        projection,
        cutoff,
        edge_index,
        num_nodes,
        vectors,
        *,
        radial_network=None,
    ):
        """Evaluate local order weights without constructing alignment matrices."""
        if self.node_layout is not None:
            features = self.node_layout(features)
        result = self.forward_transverse_native(
            features,
            radial,
            projection,
            cutoff,
            edge_index,
            num_nodes,
            vectors,
            radial_network=radial_network,
        )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def forward_transverse_native(
        self,
        features,
        radial,
        projection,
        cutoff,
        edge_index,
        num_nodes,
        vectors,
        *,
        radial_network=None,
    ):
        if not self.with_transverse:
            raise ValueError(
                "Direction-only contractions require with_transverse=True."
            )
        if vectors.dtype != features.dtype:
            return self.forward_wigner_native(
                features,
                radial,
                projection,
                None,
                cutoff,
                edge_index,
                num_nodes,
                vectors=vectors,
                radial_network=radial_network,
            )
        if radial_network is not None and not projection.numel():
            raise ValueError(
                "A streamed radial network requires its final linear weight "
                "as projection."
            )
        if projection.numel():
            if (
                self.projection_basis is not None
                and projection.is_cuda
                and self.backend == "cuda"
            ):
                from ...ops.cuda.o2.uu import convolution as cuda_kernel

                projection = cuda_kernel.transform_projection(self, projection)
            else:
                projection = self.transform_weights(projection)
        else:
            radial = self.transform_weights(radial)
            projection = projection.new_empty((0, self.transverse_weight_numel))
        if (
            self.shared_harmonics
            and self.backend == "torch"
            and features.is_cuda
            and not config.TORCH_REFERENCE
            and not forward_ad_active()
        ):
            return torch_kernel.transverse(
                self,
                features,
                radial,
                projection,
                cutoff,
                edge_index,
                num_nodes,
                vectors,
                radial_network,
            )
        return super().forward_transverse_native(
            features,
            radial,
            projection,
            cutoff,
            edge_index,
            num_nodes,
            vectors,
            radial_network=radial_network,
        )

    def forward(
        self,
        features,
        radial,
        projection,
        wigner,
        cutoff,
        edge_index,
        num_nodes,
        *,
        vectors=None,
        radial_network=None,
        edge_pairs=None,
    ):
        """Evaluate the convolution and its differentiable radial projection.

        Parameters
        ----------
        features : torch.Tensor
            Node features, ``(nodes, irreps_in.dim)``, in the selected layout.
        radial : torch.Tensor or tuple
            Radial features, ``(edges, channels)`` or ``(1, channels)``.
            With an empty projection, supply UuLinear weights directly.
            With ``radial_network``, ``(tensor, kind)`` partitions may use
            ``kind="edge"``, ``"source"`` or ``"target"``.
        projection : torch.Tensor
            Final radial weight matrix, ``(channels, weight_numel)``. An empty
            matrix of shape ``(0, weight_numel)`` selects direct path weights.
        wigner : torch.Tensor or None
            Packed full degree matrices, ``(edges, sum((2*l+1)**2))``. A
            leading dimension of one shares matrices across edges. Unused
            when vectors are supplied; pass None to avoid constructing frames.
        cutoff : torch.Tensor
            Scalar edge factors, ``(edges, 1)`` or ``(1, 1)``.
        edge_index : torch.Tensor
            Source and target indices, ``(2, edges)``.
        num_nodes : int
            Number of output nodes.
        vectors : torch.Tensor, optional
            Frame directions, ``(edges, 3)`` or ``(1, 3)``. When supplied,
            evaluate the same map without selecting a transverse basis.
            Otherwise use the supplied matrices as the rotation reference.
        radial_network : torch.nn.Module, optional
            Sequential network preceding ``projection``. CUDA streams its
            layers with the convolution and recomputes activations in backward.
            Supply a nonempty final projection when using this network.
        edge_pairs : equivariantx.utils.EdgePairs, optional
            Supply invariant radial inputs per undirected pair. Geometry and messages remain directed.

        Returns
        -------
        torch.Tensor
            Aggregated features, ``(num_nodes, irreps_out.dim)``, in ir_mul order.
        """
        if self.node_layout is not None:
            features = self.node_layout(features)
        result = self.forward_native(
            features,
            radial,
            projection,
            wigner,
            cutoff,
            edge_index,
            num_nodes,
            vectors=vectors,
            radial_network=radial_network,
            edge_pairs=edge_pairs,
        )
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def forward_native(
        self,
        features,
        radial,
        projection,
        wigner,
        cutoff,
        edge_index,
        num_nodes,
        *,
        vectors=None,
        radial_network=None,
        edge_pairs=None,
    ):
        if edge_pairs is not None:
            from ...ops.common.edge_pairs import reciprocal_weights

            radial, projection, radial_network = reciprocal_weights(
                self,
                edge_pairs,
                radial,
                projection,
                radial_network,
                edge_index,
                dtype=features.dtype,
            )
        validate_module_precision(
            self,
            (
                features,
                radial,
                projection,
                wigner,
                cutoff,
                edge_index,
                num_nodes,
                vectors,
                radial_network,
            ),
        )
        from ...ops.common.radial import cast_radial
        from ...ops.common.weights import (
            IndexedProjection,
            prepare_indexed,
            radial_policy,
        )

        radial = cast_radial(radial, features.dtype)
        projection = projection.to(features)
        cutoff = cutoff.to(features)
        if isinstance(radial_network, IndexedProjection):
            radial, radial_network = prepare_indexed(
                self, radial, radial_network, edge_index, projection
            )
        elif radial_network is not None and (
            radial_policy(self, radial_network) == "last" or config.TORCH_REFERENCE
        ):
            from ...ops.common.radial import radial_features

            radial = radial_features(radial_network, radial, edge_index, projection)
            radial_network = None
        if vectors is not None and not self.with_transverse:
            method = "generator" if self.frame.lmax >= 4 else "auto"
            wigner = self.frame.forward_packed(vectors, method=method).to(features)
            vectors = None
        if vectors is not None:
            return self.forward_transverse_native(
                features,
                radial,
                projection,
                cutoff,
                edge_index,
                num_nodes,
                vectors,
                radial_network=radial_network,
            )
        return self.forward_wigner_native(
            features,
            radial,
            projection,
            wigner,
            cutoff,
            edge_index,
            num_nodes,
            vectors=vectors,
            radial_network=radial_network,
        )
