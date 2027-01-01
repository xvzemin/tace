################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Lower the five-layer TACE-L graph without replacing learned parameters.

Only structural metadata is prepared at conversion. Angular and radial geometry
are recomputed from the caller's graph; no coordinate- or weight-dependent
tensor is cached across forwards or optimizer updates.
"""

from __future__ import annotations

import torch
from e3nn import o3

from equivariantx.nn.linear import weight_matrices
from equivariantx.ops.common.channel_product import channel_product
from equivariantx.utils.layout import permute
from equivariantx.utils.metadata import numeric_rows
from tace.execution.fusion.common import shared_parameter_copy
from tace.execution.fusion.matching import (
    canonical_component_harmonics,
    plain_element_lookups,
    require_native_messages,
)
from tace.execution.fusion.nonlinear_ace import product_metadata
from tace.execution.fusion.quadratic.element import TaceLElementLinear
from tace.models.linear import e3nnElementLinear, has_adapter, linear_weights
from tace.models.spherical.product import FullyConnectedSymmetricContraction
from tace.models.spherical.representation import NodeRepresentation

from ..memory import device_memory


def _column_order(irreps):
    return torch.cat(
        [
            torch.arange(mul * ir.dim).reshape(mul, ir.dim).T.reshape(-1) + sl.start
            for (mul, ir), sl in zip(irreps, irreps.slices())
        ]
    )


class _QuadraticACE(FullyConnectedSymmetricContraction):
    """One sparse angular contraction per channel, then indexed matrix maps."""

    native_square = None

    def bind_species(self, order, owners):
        from ..fusion.channel_matrix import species_matrices

        if self.native_square is None or not isinstance(self.linear, torch.nn.Identity):
            return
        blocks, weights = species_matrices(
            [p.eqx_linear.paths for p in self.coefs],
            [p.force_tables()[0] for p in self.coefs],
            owners,
        )
        self.bound_product = blocks, weights, order

    def prepare_paths(self):
        tp = self.aces[0].tp
        device = next(self.parameters()).device
        self.scalar_norms = ()
        if all(ir.is_scalar() for _, ir in tp.irreps_out):
            norms = []
            for i, ins in enumerate(tp.instructions):
                if ins.i_in1 != ins.i_in2 or i != ins.i_out:
                    raise ValueError(
                        "TACE-L invariant products require diagonal self paths"
                    )
                mul, ir = tp.irreps_in1[ins.i_in1]
                cg = o3.wigner_3j(ir.l, ir.l, 0, dtype=torch.float64)[:, :, 0]
                if not torch.allclose(cg, torch.eye(ir.dim, dtype=cg.dtype) * cg[0, 0]):
                    raise ValueError(
                        "Scalar coupling does not reduce to the irrep norm"
                    )
                sl = tp.irreps_in1.slices()[ins.i_in1]
                norms.append(
                    (sl.start, sl.stop, mul, ir.dim, float(cg[0, 0]) * ins.path_weight)
                )
            self.scalar_norms = tuple(norms)
        else:
            width, dims, paths = product_metadata(tp)
            self.cg_metadata = numeric_rows(width, dims, paths)
            self.cg_width = width * dims[2]
            for name, irreps in (("input", tp.irreps_in1), ("output", tp.irreps_out)):
                order = _column_order(irreps).to(device)
                self.register_buffer(f"{name}_order", order, persistent=False)
                self.register_buffer(
                    f"{name}_inverse", order.argsort(), persistent=False
                )

    def forward(self, node_feats, node_type, sc, batch, groups=None, species=None):
        features = self.linear_up(node_feats)
        if hasattr(self, "bound_product") or (
            species is not None
            and self.native_square is not None
            and isinstance(self.linear, torch.nn.Identity)
        ):
            from ..fusion.channel_matrix import grouped_product, joint_product

            if hasattr(self, "bound_product"):
                blocks, weights, order = self.bound_product
                output = joint_product(
                    features,
                    None,
                    None,
                    self.native_square,
                    blocks,
                    weights,
                    None,
                    order,
                )
            else:
                output = grouped_product(
                    features,
                    None,
                    None,
                    self.native_square,
                    [p.eqx_linear.paths for p in self.coefs],
                    [p.force_tables()[0] for p in self.coefs],
                    species,
                )
            bias = self.coefs[0].bias.view(self.coefs[0].num_elements, -1)
            output[:, : bias.size(1)] += bias[node_type]
            return self.apply_residual(output, sc, batch)
        tiled = (
            self.tiled_quadratic
            and not self.training
            and features.is_cuda
            and not self.scalar_norms
            and not any(weight.requires_grad for weight in self.coefs[1].weight)
        )
        if tiled:
            from ..fusion.quadratic.product import frozen_quadratic

            quadratic = frozen_quadratic(self, features, node_type)
        elif self.scalar_norms:
            quadratic = torch.cat(
                [
                    features[:, start:stop]
                    .reshape(features.shape[0], mul, dim)
                    .square()
                    .sum(-1)
                    * scale
                    for start, stop, mul, dim, scale in self.scalar_norms
                ],
                dim=-1,
            )
        elif self.native_square is not None and features.is_cuda:
            from ..fusion.quadratic.product_kernels import square

            quadratic = square(self.native_square, features)
        elif features.is_cuda:
            x = permute(features, self.input_order, self.input_inverse)
            y = channel_product(
                self.cg_metadata,
                "(((0, 0, 1), 2, 0, 0),)",
                [x, x.new_empty((0, self.cg_width))],
            )[0]
            quadratic = permute(y, self.output_inverse, self.output_order)
        else:
            quadratic = self.aces[0](features, features)
        output = self.coefs[0](features, node_type, groups) + (
            quadratic if tiled else self.coefs[1](quadratic, node_type, groups)
        )
        output = self.linear(output)
        return self.apply_residual(output, sc, batch)


class TaceLRepresentation(NodeRepresentation):
    """Use the static coupling/conditioning schedule of the released TACE-L."""

    def forward(self, data, graph):
        from ..fusion.quadratic.radial import (
            affine_heads,
            prepare_radial,
            project,
            radial_heads,
        )

        compact = "_bounded" in data
        types = graph.node_type
        index = data["edge_index"]
        local = graph.lmp_natoms[0] if graph.lmp else None
        local_types = types[:local]
        groups = None
        if (
            self.grouped_coefficients
            and not self.training
            and types.is_cuda
            and torch.version.hip is None
            and self.model_dtype in (torch.float32, torch.float64)
        ):
            from ..fusion.quadratic.element_grouped import grouping

            groups = grouping(local_types, self.num_elements)
        source_types, target_types = types[index[0]], types[index[1]]
        basis, cutoff = self.radial_basis(
            graph.edge_length, types, index, self.atomic_numbers
        )
        radial = self.edge_embedding(
            None, types, basis.to(self.model_dtype), index, None
        )
        if self.fused_geometry or (self.fused_geometry is None and self.training):
            from ..fusion.quadratic.angular import edge_attributes

            attrs = edge_attributes(
                graph.edge_vector, graph.edge_length, cutoff, self.model_dtype
            )
        else:
            attrs = self.o3_angular_basis(
                graph.edge_vector / graph.edge_length.clamp_min(1e-12)
            )
            attrs = attrs.to(self.model_dtype)
            if cutoff is not None:
                attrs = attrs * cutoff.to(self.model_dtype)

        # Node embedding and the first lift depend on the element only.
        # A ghost's first message uses its type, not communicated features.
        table = self.interactions[0].linear_up(self.node_embedding.element.weight)
        x = torch.nn.functional.embedding(types, table)
        descriptors = []
        for i, (inter, update, product) in enumerate(
            zip(
                self.interactions,
                self.edge_updates,
                self.products,
            )
        ):
            residual = None
            if i:
                residual = inter.resnetBB(x, local_types, groups)
                x = inter.linear_up(x)
                x = inter.handle_lammps(x, graph.lmp_data, graph.lmp_natoms, i)
            params = prepare_radial(inter, update)
            network = None
            total = None
            conv = inter.rejector
            inputs = conv.reshape_in(x)
            if not self.training and self.memory_mode == "recompute" and radial.is_cuda:
                from ..fusion.quadratic.recompute import streamed_heads

                weights, projection, network, total = streamed_heads(
                    params,
                    radial,
                    source_types,
                    target_types,
                    index,
                    local_types.shape[0],
                )
            elif not self.training and self.fused_projection:
                from ..fusion.quadratic.convolution import bias_convolution

                hidden, density = radial_heads(
                    params, radial, source_types, target_types
                )
                message = bias_convolution(
                    conv.eqx_tp,
                    inputs,
                    attrs,
                    hidden,
                    params.projection,
                    params.projection_bias,
                    index,
                    local_types.shape[0],
                )
            elif self.training and self.memory_mode == "stream" and not compact:
                hidden, density = radial_heads(
                    params, radial, source_types, target_types
                )
                weights = project(hidden, params.projection, params.projection_bias)
                projection = weights.new_empty((0, weights.shape[-1]))
            else:
                # EQX tiles the affine path projection inside both convolution
                # and VJP. Its scratch is bounded independently of edge count;
                # four full E-by-2688 matrices must never survive an MD step.
                weights, projection, density = affine_heads(
                    params, radial, source_types, target_types
                )
            if self.training or not self.fused_projection:
                message = conv.eqx_tp(
                    inputs,
                    attrs,
                    weights,
                    projection,
                    index,
                    num_nodes=local_types.shape[0],
                    radial_network=network,
                )
            message = conv.reshape_out(message)
            norm = inter.scatter_norm
            if total is None:
                total = density.new_zeros((local_types.shape[0], 1)).index_add(
                    0, index[1], density
                )
            x = inter.linear_down(message) / (total[:local] * norm.beta + norm.alpha)
            x = inter.linear_nonlinearity(inter.nonlinearity(x))
            x = product(x, local_types, residual, data["batch"], groups)
            descriptors.append(x)

        return {
            "descriptors": descriptors,
            "magnetic_radial_basis": None,
        }


def _validate(rep):
    from ..fusion.quadratic.radial import validate_radial

    def require(condition, message):
        if not condition:
            raise ValueError(f"Not a supported TACE-L architecture: {message}")

    require(
        isinstance(rep, NodeRepresentation), "expected spherical node representation"
    )
    require(rep.attenuation is None, "Attenuation is not a release option")
    require(
        plain_element_lookups(rep), "plain node and endpoint embedding lookups required"
    )
    if type(rep) is TaceLRepresentation:
        return
    require(
        (rep.num_channel, rep.num_layers, rep.num_elements) == (64, 5, 89),
        "expected C=64, five layers and 89 species",
    )
    require(
        len(rep.interactions) == len(rep.edge_updates) == len(rep.products) == 5,
        "expected five matching interaction/update/product blocks",
    )
    require(
        type(rep.edge_embedding).__name__ == "NonLinearEdgeEmbedding",
        "unexpected edge embedding",
    )
    require(
        not rep.use_magnetic_interaction and not hasattr(rep, "final_norm"),
        "extra embeddings/normalization",
    )
    require(not any(has_adapter(m) for m in rep.modules()), "low-rank adapters")
    require_native_messages(rep)
    for i, (inter, product) in enumerate(zip(rep.interactions, rep.products)):
        require(
            type(inter).__name__ == "O3CgtpInteraction"
            and type(product) is FullyConnectedSymmetricContraction
            and inter.num_hidden_channel == product.num_hidden_channel == 64
            and type(product.linear_up) is torch.nn.Identity
            and product.correlation == 2
            and len(product.aces) == 1
            and not product.agnostic
            and not product.use_generalized_cg
            and len(product.coefs) == 2
            and all(type(coef) is e3nnElementLinear for coef in product.coefs),
            "non-TACE-L interaction/product",
        )
        require(
            inter.edge_info.dims == [192, 128, 384 if i == 0 else 2688]
            and type(inter.scatter_norm).__name__ == "NoCutoffDensityScatterNorm",
            "unexpected radial network or normalization",
        )
        validate_radial(inter)
        require(
            tuple((m, ir.l) for m, ir in inter.rejector.irreps_in2)
            == tuple((1, l) for l in range(6)),
            "expected degrees zero through five",
        )
        require(
            not any(
                hasattr(inter, n) for n in ("norm1", "norm2", "resnetBA", "resnetAB")
            )
            and hasattr(inter, "resnetBB") == bool(i)
            and (
                not i
                or (
                    inter.resnet_linear_type == "aware"
                    and type(inter.resnetBB) is e3nnElementLinear
                )
            ),
            "unexpected residual path",
        )


def optimize(
    model,
    *,
    memory_mode="stream",
    fused_geometry=None,
    fused_projection=False,
    grouped_coefficients=False,
):
    """Return an independent adapter sharing the input model's parameter objects.

    Supports the released TACE-L graph in its native model precision. The
    eager/compile adapter, target properties, fidelity, and LAMMPS flags are
    retained. Conversion rejects incompatible architectures and changes no
    process-wide acceleration, precision or optimizer settings. For inference,
    `stream` retains the narrow radial head and projects paths in tiles;
    `recompute` also reevaluates that head inside each convolution/VJP tile.
    Both are shape-polymorphic and evaluate the same physical model.
    In training, `stream` materializes the last projection for speed and
    `recompute` tiles this projection for the forward and mixed derivatives.
    `fused_geometry=True` fuses all six FP64 harmonic degrees and their
    cutoff. By default this is enabled in training and disabled in evaluation.
    `fused_projection=True` uses a K=128 affine path projection on bounded
    edge tiles and is supported in `stream` mode.
    `grouped_coefficients=True` shares one GPU-side species permutation across
    frozen atom maps, without reordering atoms, neighbor lists or features.
    """
    if memory_mode not in ("stream", "recompute"):
        raise ValueError("memory_mode must be 'stream' or 'recompute'")
    if fused_projection and memory_mode != "stream":
        raise ValueError("fused_projection requires memory_mode='stream'")
    rep = getattr(getattr(model, "readout_fn", None), "representation", None)
    _validate(rep)
    from tace.execution.registry import require_cuda

    require_cuda(model)
    if fused_geometry is not False and not canonical_component_harmonics(
        getattr(rep, "o3_angular_basis", None), 5
    ):
        raise ValueError("Fused geometry requires canonical component harmonics l=0..5")
    if (
        isinstance(rep, TaceLRepresentation)
        and rep.memory_mode == memory_mode
        and rep.fused_geometry == fused_geometry
        and rep.fused_projection == fused_projection
        and rep.grouped_coefficients == grouped_coefficients
    ):
        return model
    result = shared_parameter_copy(model)
    rep = result.readout_fn.representation
    rep.memory_mode = memory_mode
    for product in rep.products:
        product.tiled_quadratic = memory_mode == "recompute"
    rep.fused_geometry = fused_geometry
    rep.fused_projection = bool(fused_projection)
    rep.grouped_coefficients = bool(grouped_coefficients)
    if isinstance(rep, TaceLRepresentation):
        return result
    rep.__class__ = TaceLRepresentation
    for product in rep.products:
        product.__class__ = _QuadraticACE
        product.prepare_paths()

    for module in rep.modules():
        if type(module) is e3nnElementLinear:
            module.__class__ = TaceLElementLinear
            module.prepare_plan()
    return result


# Incremental bytes per node, per edge and fixed workspace (inference, training).
WORKSPACE = ((192 << 10, 56 << 10, 0), (1 << 20, 160 << 10, 400 << 20))
KERNELS = "quadratic"
TASKS = {"inference", "training", "training_buckets", "lammps"}


def matches(model, *, task):
    """Check the five-layer quadratic CGTP architecture."""
    from ..fusion.matching import (
        canonical_component_harmonics,
        spherical_release_representation,
    )

    rep = spherical_release_representation(model)
    if rep is None or (rep.num_channel, rep.num_layers) != (64, 5):
        return False
    if not canonical_component_harmonics(getattr(rep, "o3_angular_basis", None), 5):
        raise ValueError("TACE-L requires canonical component harmonics l=0..5.")
    if type(rep) not in (NodeRepresentation, TaceLRepresentation):
        return False
    _validate(rep)
    if task == "lammps":
        from ..fusion.quadratic.tangent import supports_radial_embedding

        if not supports_radial_embedding(rep):
            raise ValueError(
                "The ML-IAP tangent kernel requires the eight-mode j0 and scaled SiLU embedding."
            )
    return True


def freeze(model, grouped):
    """Pack the immutable weights for conservative force evaluation."""
    from ..fusion.common import frozen_export_copy

    rep = model.readout_fn.representation
    device = next(rep.parameters()).device
    from ..fusion.quadratic.projection import edge_limit
    from ..fusion.quadratic.tangent import (
        _tangent_from_frozen,
        supports_radial_embedding,
    )

    if not supports_radial_embedding(rep):
        return model
    model = _tangent_from_frozen(frozen_export_copy(model))
    rep = model.readout_fn.representation
    rep.group_radial_rows = grouped
    if rep.group_radial_rows:
        rep.prepare_force_tables()

        # The frozen snapshot can share its instruction matrices with the forward table.
        for layer in tuple(rep.modules()):
            if (
                isinstance(layer, TaceLElementLinear)
                and linear_weights(layer) is layer.weight
            ):
                table, _ = layer.force_tables()
                layer.weight = torch.nn.ParameterList(
                    torch.nn.Parameter(view, requires_grad=False)
                    for view in weight_matrices(table, layer.weight_shapes)
                )
    budget = (
        min(16 << 30, device_memory(device)[0] // 4)
        if rep.group_radial_rows
        else 1 << 30
    )
    rep.projection_edge_limit = edge_limit(
        rep, device, max_bytes=budget, include_first=grouped
    )
    model._frozen_force_model = True
    return model
