################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Fused CGTP layers for joint energy, force and stress training."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from e3nn import o3

from equivariantx.nn import SigmaReparam
from equivariantx.nn.linear import LinearWeights
from equivariantx.ops.common.channel_product import local_product
from equivariantx.utils.metadata import independent_channel_groups
from tace.models.spherical.readout import ScalarReadOut
from tace.utils.env import memory_first

from ..matching import require_native_messages, tracing_rows
from .layout import channel_contiguous_metadata, ir_mul_order
from .packed_product import (
    angular_metadata,
    gate_components,
    packed_contract,
    packed_linear,
    packed_metadata,
)
from .product import product_contract
from .radial_projection import projected_heads


@dataclass(frozen=True)
class Architecture:
    """Static contract used to select the whole-model execution schedule."""

    layers: int
    channels: int
    elements: int
    parameters: int
    parameter_names: tuple[str, ...]


def transplant(kind, source):
    """Replace execution while preserving the copied module's registration."""
    result = kind.__new__(kind)
    result.__dict__ = source.__dict__.copy()
    return result


class LinearMap(LinearWeights, torch.nn.Module):
    """Apply each irrep matrix directly, without concatenating all weights."""

    normalize_weight = False
    factor_widths = ()

    def scalar_matrix(self):
        """Return the normalized matrix of a single scalar coupling."""
        from tace.models.linear import linear_weights

        (instruction,) = self.linear.instructions
        weight = linear_weights(self)[0]
        return weight.reshape(instruction.path_shape) * instruction.path_weight

    def forward(self, inputs, weight=None):
        from tace.models.linear import linear_weights

        from .layout_adjoint import ColumnSlices

        if weight is not None:
            raise ValueError("CGTP owns its linear weights")
        matrices = linear_weights(self)
        pieces = [[] for _ in self.irreps_out]
        input_slices = self.irreps_in.slices()
        input_blocks = None
        if os.environ.get("EQX_XL_LAYOUT_ADJOINTS", "1") == "1":
            input_blocks = ColumnSlices.apply(
                inputs, tuple(c * ir.dim for c, ir in self.irreps_in)
            )
        for matrix, instruction in zip(matrices, self.linear.instructions):
            ci, ir = self.irreps_in[instruction.i_in]
            co, _ = self.irreps_out[instruction.i_out]
            block = (
                input_blocks[instruction.i_in]
                if input_blocks is not None
                else inputs[:, input_slices[instruction.i_in]]
            )
            if getattr(self, "input_layout", "mul_ir") == "ir_mul":
                block = block.reshape(-1, ir.dim, ci)
            else:
                block = block.reshape(-1, ci, ir.dim).transpose(1, 2)
            matrix = matrix.reshape(ci, co)
            if self.normalize_weight:
                value = torch.matmul(block, matrix * instruction.path_weight)
            elif ci <= co:
                value = torch.matmul(block * instruction.path_weight, matrix)
            else:
                value = torch.matmul(block, matrix) * instruction.path_weight
            pieces[instruction.i_out].append(
                value
                if self.factor_widths
                else value.transpose(1, 2).reshape(inputs.shape[0], co * ir.dim)
            )
        outputs = []
        bias_offset = 0
        for (co, ir), terms in zip(self.irreps_out, pieces):
            if terms:
                value = terms[0]
                for term in terms[1:]:
                    value = value + term
            else:
                value = inputs.new_zeros((inputs.shape[0], co * ir.dim))
                if self.factor_widths:
                    value = value.reshape(-1, ir.dim, co)
            if ir.is_scalar() and self.bias is not None:
                value = value + self.bias[bias_offset : bias_offset + co]
                bias_offset += co
            outputs.append(value)
        if self.factor_widths:
            blocks = [
                ColumnSlices.apply(value, self.factor_widths) for value in outputs
            ]
            return tuple(torch.cat(parts, dim=1).flatten(1) for parts in zip(*blocks))
        if len(outputs) == 1:
            return outputs[0]
        return torch.cat(outputs, dim=-1)


class HeadReadout(ScalarReadOut):
    """Evaluate only the active hidden block of a scalar multi-head MLP."""

    tile = 256

    def forward(self, x, node_fidelity, node_type=None):
        from equivariantx.ops.common.torch.grouped import element_grouping
        from tace.models.linear import linear_weights

        first, last = self.linear2
        heads = self.num_fidelities
        slots, owners, blocks = element_grouping(node_fidelity, heads, 1, self.tile)
        instruction = first.linear.instructions[0]
        ci, co = instruction.path_shape
        x = x[:, :ci] * instruction.path_weight
        packed = x.new_zeros((blocks * self.tile, ci)).index_copy_(0, slots, x)
        matrix = (
            linear_weights(first)[0].reshape(ci, heads, co // heads).transpose(0, 1)
        )
        value = torch.bmm(
            packed.view(blocks, self.tile, ci), matrix.index_select(0, owners)
        )
        if first.bias is not None:
            value = value + first.bias.view(heads, 1, -1).index_select(0, owners)
        value = self.acts[0].acts[0](value)
        matrix = linear_weights(last)[0].reshape(heads, co // heads, heads)
        value = torch.bmm(value, matrix.index_select(0, owners))
        y = (
            value.flatten(0, 1).index_select(0, slots)
            * last.linear.instructions[0].path_weight
        )
        return y if last.bias is None else y + last.bias


def grouped_networks(networks, radial, *, hidden=True, input_width=None):
    """Evaluate matching scalar MLP stages across message-passing layers.

    Parameters
    ----------
    networks : sequence of MLPV2
        Networks with identity hidden normalization.
    radial : torch.Tensor
        Radial features of shape ``(edges, basis)``.
    hidden : bool, optional
        Omit each network's final linear projection. Defaults to True.
    input_width : int, optional
        Preserve the grouped reference network's zero-padded first-layer width.

    Returns
    -------
    torch.Tensor or list of torch.Tensor
        Batched features for matching stages, otherwise per-network features.
    """
    groups, outputs = {}, [None] * len(networks)
    for index, network in enumerate(networks):
        layers = tuple(network.mlp)[:-1] if hidden else tuple(network.mlp)
        signature = tuple(
            (
                type(layer).__name__,
                getattr(layer, "in_dim", None),
                getattr(layer, "out_dim", None),
                getattr(layer, "scale_factor", None),
            )
            for layer in layers
        )
        groups.setdefault(signature, []).append((index, layers))
    for entries in groups.values():
        if not entries[0][1]:
            for index, _ in entries:
                outputs[index] = radial
            continue
        first = [layers[0] for _, layers in entries]
        weights = torch.stack([m.get_weight() for m in first])
        inputs = radial
        if input_width is not None:
            padding = input_width - radial.shape[-1]
            inputs = torch.nn.functional.pad(inputs, (0, padding))
            weights = torch.nn.functional.pad(weights, (0, 0, 0, padding))
        values = torch.bmm(
            inputs.unsqueeze(0).expand(len(first), -1, -1).contiguous(), weights
        )
        if first[0].bias is not None:
            values = values + torch.stack([m.bias for m in first])[:, None, :]
        for stage in range(1, len(entries[0][1])):
            layers = [sequence[stage] for _, sequence in entries]
            layer = layers[0]
            if type(layer).__name__ == "mlpLinear":
                values = torch.bmm(
                    values, torch.stack([m.get_weight() for m in layers])
                )
                if layer.bias is not None:
                    values = values + torch.stack([m.bias for m in layers])[:, None, :]
            else:
                values = layer(values)
        if len(groups) == 1:
            return values
        for (index, _), value in zip(entries, values.unbind(0)):
            outputs[index] = value
    return outputs


def degree_projections(networks, radial):
    """Project all radial branches directly into convolution column order."""
    groups = {}
    values = {}
    for i, net in enumerate(networks):
        key = (
            net.out_features,
            tuple(net.active),
            tuple((head.mlp[-1].in_dim, head.mlp[-1].out_dim) for head in net.branches),
        )
        groups.setdefault(key, []).append(i)
    for degree, part in enumerate(radial.split(networks[0].in_features, -1)):
        ids = [i for i, net in enumerate(networks) if degree in net.active]
        if ids:
            heads = [
                networks[i].branches[networks[i].active.index(degree)] for i in ids
            ]
            hidden = grouped_networks(
                heads, part, input_width=max(networks[0].in_features)
            )
            partitions = [g for (_, active, _), g in groups.items() if degree in active]
            # One split lets the adjoint concatenate without zero-filling each slice.
            if isinstance(hidden, torch.Tensor) and ids == [
                i for group in partitions for i in group
            ]:
                parts = hidden.split([len(group) for group in partitions])
                for group, part in zip(partitions, parts):
                    values[degree, group[0]] = part
            else:
                for group in partitions:
                    values[degree, group[0]] = torch.stack(
                        [hidden[ids.index(i)] for i in group]
                    )
    result = [None] * len(networks)
    for (width, active, _), ids in groups.items():
        inputs, matrices, columns = [], [], []
        offset = 0
        for degree in active:
            heads = [
                networks[i].branches[networks[i].active.index(degree)].mlp[-1]
                for i in ids
            ]
            size = heads[0].out_dim
            inputs.append(values[degree, ids[0]])
            matrices.append(torch.stack([head.get_weight() for head in heads]))
            columns.append(
                torch.stack(
                    [
                        networks[i].inverse_order[offset : offset + size]
                        if networks[i].output_order is not None
                        else torch.arange(offset, offset + size, device=radial.device)
                        for i in ids
                    ]
                )
            )
            offset += size
        output = projected_heads(inputs, matrices, columns, width)
        for i, features in zip(ids, output.unbind(0)):
            result[i] = features
    return result


class OrderedNodeProduct(torch.nn.Module):
    """Ordered contraction with one permutation and disjoint projection adjoints."""

    def forward(self, node_feats, node_type, sc, batch):
        from tace.models.linear import linear_weights

        from .layout_adjoint import ColumnSlices

        layer = self.linear_up
        blocks = ColumnSlices.apply(
            node_feats, tuple(c * ir.dim for c, ir in layer.irreps_in)
        )
        pieces = [[] for _ in layer.irreps_out]
        for matrix, instruction in zip(
            linear_weights(layer), layer.linear.instructions
        ):
            ci, ir = layer.irreps_in[instruction.i_in]
            co, _ = layer.irreps_out[instruction.i_out]
            block = blocks[instruction.i_in].reshape(-1, ci, ir.dim).transpose(1, 2)
            value = torch.matmul(
                block, matrix.reshape(ci, co) * instruction.path_weight
            )
            pieces[instruction.i_out].append(value)
        factors = [[] for _ in range(self.correlation)]
        bias_offset = 0
        for (co, ir), terms in zip(layer.irreps_out, pieces):
            value = sum(terms[1:], terms[0])
            if ir.is_scalar() and layer.bias is not None:
                value = value + layer.bias[bias_offset : bias_offset + co]
                bias_offset += co
            widths = (self.num_hidden_channel,) * self.correlation
            if ir.is_scalar():
                widths += (self.num_paths * self.num_hidden_channel,)
            values = ColumnSlices.apply(value, widths)
            for index, part in enumerate(values[: self.correlation]):
                factors[index].append(part)
            if ir.is_scalar():
                gate = values[-1].squeeze(1)
        factors = [torch.cat(parts, dim=1) for parts in factors]
        weights = (
            F.silu(gate).unflatten(-1, (self.num_paths, self.num_hidden_channel))
            / self.path_counts[:, None]
        )
        result = self.linear(self.reshape(self.product(factors, weights)))
        return self.merge(result, sc)


class NodeProduct(torch.nn.Module):
    """Node product with directly projected invariant gates."""

    def forward(self, node_feats, node_type, sc, batch):
        projected = self.linear_up(node_feats)
        if getattr(self, "layout_adjoints", False):
            from .layout_adjoint import ColumnSlices, Permutation

            if self.linear_up.factor_widths:
                factor_blocks = projected
            else:
                projected = Permutation.apply(
                    projected, self.factor_index, self.factor_inverse_index
                )
                widths = (self.factor_dim,) * self.num_inputs
                factor_blocks = ColumnSlices.apply(projected, widths)
        else:
            projected = projected.index_select(-1, self.factor_index)
            factors = projected.reshape(
                node_feats.shape[0], self.num_inputs, self.factor_dim
            )
            factor_blocks = tuple(factors[:, i] for i in range(self.num_inputs))
        gate = F.silu(self.linear_gate(node_feats))
        if getattr(self, "layout_adjoints", False):
            gate_blocks = ColumnSlices.apply(gate, self.gate_partition_widths)
        else:
            gate_blocks = tuple(gate[:, start:stop] for start, stop in self.gate_slices)
        corr = factor_blocks[0]
        if (
            self.first_gate is not None
            and corr.is_cuda
            and (tracing_rows(corr) or corr.numel() >= 1 << 20)
        ):
            first_gated = local_product(self.first_gate, corr, gate_blocks[0])
        else:
            first_gated = corr * gate_blocks[0][:, self.gate_index_1]
        output = self.coefs[0](first_gated)
        for index, linear in enumerate(self.coefs[1:]):
            factor = factor_blocks[index + 1]
            gate_block = gate_blocks[index + 1]
            terminal = index == len(self.aces) - 1
            if terminal:
                metadata, output_dim = self.packed_products[0]
                gated = packed_contract(
                    metadata,
                    repr((((0, 1, 2, 3), 3, 0, 0),)),
                    [corr, factor, gate_block, corr.new_empty((0, output_dim))],
                )[0]
                output = output + packed_linear(linear, gated)
            else:
                metadata, output_dim = self.eqx_products[index]
                corr = product_contract(
                    metadata,
                    repr((((0, 1, 2), 2, 0, 0),)),
                    [corr, factor, corr.new_empty((0, output_dim))],
                )[0]
                expanded = gate_block.index_select(
                    -1, getattr(self, f"gate_index_{index + 2}")
                )
                output = output + linear(corr * expanded)
        output = self.linear(output)
        return self.merge(output, sc)


def radial_weights(network, features, stream):
    """Defer wide final projections to the tiled convolution and its adjoints."""
    layers = network.mlp
    last = layers[-1]
    if not stream or len(layers) == 1 or last.out_dim <= 4 * last.in_dim:
        return network(features), None
    for layer in tuple(layers)[:-1]:
        features = layer(features)
    projection = last.get_weight()
    if last.bias is not None:
        # Homogeneous coordinates keep the reduction dimension aligned.
        pad = 8 - last.in_dim % 8
        features = F.pad(features, (0, pad), value=1.0)
        bias = F.pad(last.bias[None], (0, 0, 0, pad - 1))
        projection = torch.cat((projection, bias))
    return features, projection


class Representation(torch.nn.Module):
    """Evaluate CGTP layers with fused radial and nonlinear-product execution."""

    def forward(self, data, graph):
        node_type, edge_index = graph.node_type, data["edge_index"]
        radial_map = data.get("oam_radial_map", data.get("edge_pair_inverse"))
        if radial_map is None:
            radial_index, length = edge_index, graph.edge_length
        else:
            representatives = data[
                "oam_radial_representatives"
                if "oam_radial_map" in data
                else "edge_pair_rows"
            ]
            radial_index = edge_index[:, representatives]
            length = graph.edge_length[representatives]
        basis, cutoff = self.radial_basis(
            length, node_type, radial_index, self.atomic_numbers
        )
        basis = basis.to(self.model_dtype)
        direction = graph.edge_vector / graph.edge_length.clamp_min(1e-12)
        norm = self.interactions[0].scatter_norm
        message_cutoff = norm.edge_weights(
            cutoff if radial_map is None else cutoff[radial_map],
            edge_index[1],
            node_type.size(0),
        ).to(self.model_dtype)
        if self.attenuation is not None:
            factor = self.attenuation(
                length, node_type, radial_index, self.atomic_numbers
            ).to(self.model_dtype)
            if radial_map is not None:
                factor = factor.index_select(0, radial_map)
            message_cutoff = message_cutoff * factor
        nodes = self.node_embedding(node_type, graph.node_fidelity)
        conv = self.interactions[0].rejector.eqx_tp
        amplitude = message_cutoff.expand(-1, conv.amplitude_dim)
        sections, offset = [], 0
        widths = [2 * degree + 1 for _, degree in conv.harmonic_entries]
        harmonics = conv.harmonics(direction).split(widths, -1)
        for (mul, _), harmonic in zip(conv.harmonic_entries, harmonics):
            sections.append(
                (
                    harmonic.to(nodes).unsqueeze(-1)
                    * amplitude[:, None, offset : offset + mul]
                ).flatten(1)
            )
            offset += mul
        attrs = torch.cat(sections, -1).to(nodes)
        if self.element_path_groups:
            features = degree_projections(
                [layer.edge_info for layer in self.interactions], basis
            )
        else:
            edge_features = self.edge_embedding(
                nodes, node_type, basis, radial_index, cutoff.to(self.model_dtype)
            )
            if radial_map is not None:
                edge_features = edge_features[radial_map]
            features = [
                update(nodes, node_type, edge_features, edge_index, message_cutoff)
                for update in self.edge_updates
            ]
        source_types, target_types = (
            node_type[radial_index[0]],
            node_type[radial_index[1]],
        )
        compressed = (
            bool(self.element_path_groups)
            and radial_map is not None
            and os.environ.get("EQX_XL_COMPRESSED_RADIAL", "1") == "1"
        )
        descriptors, element_offsets = [], {}
        for index, (inter, product) in enumerate(zip(self.interactions, self.products)):
            residual_bb = inter.resnetBB(nodes) if hasattr(inter, "resnetBB") else None
            residual_ba = inter.resnetBA(nodes) if hasattr(inter, "resnetBA") else None
            if hasattr(inter, "norm1"):
                nodes = inter.norm1(nodes)
            nodes = inter.linear_up(nodes)
            projection = None
            if self.element_path_groups:
                weights = features[index]
                group = self.element_path_groups[index]
                if group not in element_offsets:
                    table = self.edge_embedding.layer_weights(index)
                    element_offsets[group] = table[source_types] + table[target_types]
                weights = torch.add(weights, element_offsets[group], alpha=0.5)
                if radial_map is not None and not compressed:
                    weights = weights[radial_map]
            else:
                weights, projection = radial_weights(
                    inter.edge_info, features[index], self.stream_radial
                )
            from .edge import PACKED_EDGES, native_message

            message = native_message(
                inter.rejector,
                nodes,
                attrs,
                weights,
                edge_index,
                packed=PACKED_EDGES,
                radial_map=radial_map if compressed else None,
                projection=projection,
            )
            message = (
                packed_linear(inter.linear_down, message)
                if PACKED_EDGES
                else inter.linear_down(message)
            )
            message = inter.linear_nonlinearity(inter.nonlinearity(message))
            if residual_ba is not None:
                message = inter.merge(message, residual_ba)
            residual_ab = (
                inter.resnetAB(message) if hasattr(inter, "resnetAB") else None
            )
            if hasattr(inter, "norm2"):
                message = inter.norm2(message)
            shortcut = residual_bb if residual_bb is not None else residual_ab
            nodes = product(message, node_type, shortcut, data["batch"])
            if index == self.num_layers - 1 and hasattr(self, "final_norm"):
                nodes = self.final_norm(nodes)
            descriptors.append(nodes)
        return dict(
            descriptors=descriptors,
            magnetic_radial_basis=None,
        )


def validate(source):
    """Require the supported CGTP model and its native module boundaries."""
    if source.lmp or type(source.readout_fn).__name__ != "SphericalTACE":
        raise ValueError("CGTP requires a SphericalTACE training adapter")
    config = source.readout_fn.model_config
    les = config.get("long_range", {}).get("les", {})
    if les.get("enable") and (les.get("les_arguments") or {}).get("compute_bec"):
        raise ValueError("Born effective charges require the property adapter")
    targets = set(source.readout_fn.target_property)
    if targets != {"energy", "forces", "stress"} and not (
        targets == {"energy", "forces"} and hasattr(source.readout_fn, "polar")
    ):
        raise ValueError("CGTP requires E/F/S or a Polar E/F model")
    representation = source.readout_fn.representation
    if representation.use_magnetic_interaction:
        raise ValueError("Magnetic paths are outside the CGTP contract")
    from tace.models.spherical.edge import (
        ElementEdgeEmbedding,
        IdentityEdgeEmbedding,
        LinearEdgeEmbedding,
        NonLinearEdgeEmbedding,
    )
    from tace.models.spherical.node import (
        LinearNodeEmbedding,
        WanXiangNodeEmbedding,
    )

    if type(representation.node_embedding) not in (
        LinearNodeEmbedding,
        WanXiangNodeEmbedding,
    ):
        raise ValueError("CGTP requires a node embedding indexed by element")
    edge = type(representation.edge_embedding)
    if edge not in (
        ElementEdgeEmbedding,
        IdentityEdgeEmbedding,
        LinearEdgeEmbedding,
        NonLinearEdgeEmbedding,
    ):
        raise ValueError("The radial embedding must be independent of the node states")
    if representation.radial_basis.apply_cutoff:
        raise ValueError("The CGTP schedule requires a separate cutoff envelope")
    for module in source.modules():
        if hasattr(module, "ft_adapters") or type(module).__name__ == "GraphDropPath":
            raise ValueError(
                "low-rank and stochastic depth are outside the CGTP contract"
            )
        if isinstance(module, torch.nn.Dropout) and module.p:
            raise ValueError("Dropout is outside the CGTP contract")
        if type(module).__name__ == "e3nnLinear" and not isinstance(
            module.weight, torch.nn.ParameterList
        ):
            raise ValueError("CGTP requires independent channel matrices")
    for inter, product, update in zip(
        representation.interactions,
        representation.products,
        representation.edge_updates,
    ):
        if (
            type(inter).__name__ != "O3CgtpInteraction"
            or inter.resnet_linear_type != "identity"
        ):
            raise ValueError("CGTP requires CGTP interactions with identity residuals")
        if type(product).__name__ == "FullyConnectedAsymmetricContraction":
            if (
                not product.agnostic
                or product.use_generalized_cg
                or product.correlation not in (2, 3)
            ):
                raise ValueError(
                    "The packed CGTP product requires shared channel matrices and order 2 or 3"
                )
        elif type(product).__name__ == "AsymmetricContraction":
            if (
                product.correlation not in (2, 3)
                or product.gate_slice.start
                != product.correlation * product.num_hidden_channel
            ):
                raise ValueError(
                    "Ordered gates must follow the scalar factors at order 2 or 3"
                )
        else:
            raise ValueError("This product uses regional execution")
        if hasattr(inter, "conv_weights"):
            raise ValueError("Tabulated convolutions own their radial evaluation")
        if edge is ElementEdgeEmbedding:
            if (
                type(update).__name__ != "IdentityEdgeUpdate"
                or type(inter.edge_info).__name__ != "BatchMLPV2"
            ):
                raise ValueError(
                    "Element offsets require grouped radial projections without edge updates"
                )
            if any(
                head.mlp[-1].bias is not None
                or any(
                    type(op).__name__ not in ("mlpLinear", "ScaledSiLU", "Identity")
                    for op in head.mlp
                )
                for head in inter.edge_info.branches
            ):
                raise ValueError(
                    "Grouped radial projections require SiLU and a bias-free output"
                )
        elif (
            type(update).__name__ not in ("IdentityEdgeUpdate", "Element2EdgeUpdate")
            or type(inter.edge_info).__name__ != "MLPV2"
        ):
            raise ValueError("The convolution requires a static, scalar radial MLP")
        if type(inter.scatter_norm).__name__ != "CutoffScatterNorm":
            raise ValueError("CGTP requires cutoff scatter normalization")
        if inter.rejector.eqx_tp is None:
            raise ValueError("CGTP requires EQX CGTP convolution")
    convolutions = [inter.rejector.eqx_tp for inter in representation.interactions]
    signatures = {
        (c.harmonic_entries, c.normalization, c.normalize) for c in convolutions
    }
    if len(signatures) != 1 or convolutions[0].normalize:
        raise ValueError("The angular projection must be shared across layers")
    require_native_messages(representation)
    return Architecture(
        representation.num_layers,
        representation.num_channel,
        representation.num_elements,
        sum(p.numel() for p in source.parameters()),
        tuple(name for name, _ in source.named_parameters()),
    )


class CgtpTrainingModel(torch.nn.Module):
    """Execute CGTP models with live training parameters.

    Parameters
    ----------
    adapter : torch.nn.Module
        Property adapter produced by :meth:`from_tace`.
    architecture : Architecture
        Validated topology and parameter identities.
    """

    def __init__(self, adapter, architecture):
        super().__init__()
        self.readout_fn = adapter.readout_fn
        object.__setattr__(self, "adapter", adapter)
        self.architecture = architecture
        self.train(adapter.training)

    @classmethod
    def from_tace(cls, model, *, compile_joint=False):
        """Replace execution without changing parameters or checkpoint keys.

        Parameters
        ----------
        model : torch.nn.Module
            CUDA SphericalTACE adapter for the supported CGTP architecture.
            Parameters must already use matrix storage.

        Returns
        -------
        CgtpTrainingModel
            Model sharing the input's parameter objects.
        """
        from tace.execution.registry import require_cuda

        from ...training.padding import enable_padded_readout
        from .precision import require_tensors, validate_environment

        require_cuda(model)
        validate_environment()
        require_tensors((*model.parameters(), *model.buffers()))
        architecture = validate(model)
        memo = {id(p): p for p in model.parameters()}
        # The canonical checkpoint and the fused adapter share spectral state.
        memo.update(
            (id(buffer), buffer)
            for module in model.modules()
            if isinstance(module, SigmaReparam)
            for buffer in module.buffers()
        )
        readout = copy.deepcopy(model.readout_fn, memo)
        enable_padded_readout(readout)
        readout.oam_xl_gradient_schedule = "fused"
        persistent = set(model.readout_fn.state_dict())
        for path, child in readout.named_modules():
            for name in child._buffers:
                key = f"{path}.{name}" if path else name
                if key not in persistent:
                    child._non_persistent_buffers_set.add(name)

        def lower(parent):
            for name, child in tuple(parent.named_children()):
                lower(child)
                if type(child).__name__ == "e3nnLinear":
                    setattr(parent, name, transplant(LinearMap, child))

        lower(readout)
        for index, module in enumerate(readout.energy_readouts):
            if (
                type(module) is ScalarReadOut
                and module.last_layer
                and module.readout_type == "mlp"
                and module.num_fidelities >= 3
                and len(module.irreps_hidden) == 1
                and module.irreps_hidden[0].dim >= 256 * module.num_fidelities
                and module.irreps_out.dim == module.num_fidelities
                and module.irreps_in[0].ir.is_scalar()
                and all(
                    type(layer) is LinearMap and len(layer.linear.instructions) == 1
                    for layer in module.linear2
                )
            ):
                readout.energy_readouts[index] = transplant(HeadReadout, module)
        representation = transplant(Representation, readout.representation)
        groups, representatives = [], {}
        if type(representation.edge_embedding).__name__ == "ElementEdgeEmbedding":
            for layer in range(representation.num_layers):
                index = getattr(representation.edge_embedding, f"path_index_{layer}")
                key = None if index is None else tuple(index.cpu().tolist())
                groups.append(representatives.setdefault(key, layer))
        representation.element_path_groups = tuple(groups)
        representation.stream_radial = memory_first()
        representation.products = torch.nn.ModuleList(
            [
                transplant(OrderedNodeProduct, p)
                if type(p).__name__ == "AsymmetricContraction"
                else transplant(NodeProduct, p)
                for p in representation.products
            ]
        )
        contractions = {}
        for product in representation.products:
            if isinstance(product, OrderedNodeProduct):
                from .recursive import OrderedContraction

                inputs = o3.Irreps([(1, ir) for _, ir in product.irreps_hidden])
                outputs = o3.Irreps([(1, ir) for _, ir in product.irreps_coefs_out])
                key = (
                    str(inputs),
                    str(outputs),
                    product.num_hidden_channel,
                    product.correlation,
                )
                if key not in contractions:
                    contractions[key] = OrderedContraction(
                        inputs,
                        outputs,
                        product.num_hidden_channel,
                        correlation=product.correlation,
                    ).to(
                        device=product.factor_index.device,
                        dtype=product.product.w_0.dtype,
                    )
                product.product = contractions[key]
                product.linear_up.normalize_weight = True
                product.linear.normalize_weight = True
                continue
            # The ordinary fused product normalizes weights before each GEMM.
            for linear in (
                product.linear_up,
                product.linear_gate,
                *product.coefs,
                product.linear,
            ):
                linear.normalize_weight = True
            if not hasattr(product, "eqx_products"):
                from ..nonlinear_ace import build_product

                product.eqx_products = tuple(
                    (build_product(ace.tp), ace.irreps_out.dim) for ace in product.aces
                )
            orders = [ir_mul_order(linear.irreps_in) for linear in product.coefs]
            factor_order = orders[0]
            device = product.factor_index.device
            index = torch.cat(
                tuple(
                    i * product.factor_dim + factor_order
                    for i in range(product.num_inputs)
                )
            ).to(device)
            product.factor_index = product.factor_index[index]
            for degree, order in enumerate(orders, start=1):
                name = f"gate_index_{degree}"
                setattr(product, name, getattr(product, name)[order.to(device)])
            width = product.num_hidden_channel
            components = product.factor_dim // width
            gates = gate_components(product.gate_index_1.cpu(), width, components)
            first_gate = repr(
                (
                    width,
                    (components, product.gate_slices[0][1] // width, components),
                    tuple(((m, gate, m), 1.0) for m, gate in enumerate(gates)),
                )
            )
            product.first_gate = (
                first_gate if independent_channel_groups(first_gate) else None
            )
            for linear in product.coefs:
                linear.input_layout = "ir_mul"
            product.layout_adjoints = (
                os.environ.get("EQX_XL_LAYOUT_ADJOINTS", "1") == "1"
            )
            if product.layout_adjoints:
                index = product.factor_index
                if index.numel() != product.linear_up.irreps_out.dim or not torch.equal(
                    index.sort().values, torch.arange(index.numel(), device=device)
                ):
                    raise ValueError("Product factors must form a complete permutation")
                # Split adjacent channels in the GEMM output before packing irreps.
                if list(product.linear_up.irreps_out) == [
                    (width * product.num_inputs, ir)
                    for _, ir in product.coefs[0].irreps_in
                ] and all(mul == width for mul, _ in product.coefs[0].irreps_in):
                    product.linear_up.factor_widths = (width,) * product.num_inputs
                else:
                    product.register_buffer(
                        "factor_inverse_index", index.argsort(), persistent=False
                    )
                product.gate_partition_widths = tuple(
                    stop - start for start, stop in product.gate_slices
                )
            raw_products, product.packed_products = [], []
            for index, (metadata, width) in enumerate(product.eqx_products):
                terminal = index == len(product.aces) - 1
                start, stop = product.gate_slices[index + 1]
                mapping = getattr(product, f"gate_index_{index + 2}").cpu().tolist()
                if terminal:
                    blocks = [
                        mul * ir.dim // product.num_hidden_channel
                        for mul, ir in product.coefs[index + 1].irreps_in
                    ]
                    angular = angular_metadata(
                        product.aces[index].tp,
                        mapping,
                        stop - start,
                        blocks,
                        product.num_hidden_channel,
                    )
                    if angular is not None:
                        product.packed_products.append((angular, width))
                        continue
                metadata = channel_contiguous_metadata(
                    metadata,
                    (orders[index], orders[0], orders[index + 1]),
                    product.num_hidden_channel,
                )
                if terminal:
                    product.packed_products.append(
                        (
                            packed_metadata(metadata, mapping, stop - start, blocks),
                            width,
                        )
                    )
                else:
                    raw_products.append((metadata, width))
            product.eqx_products = tuple(raw_products)
        readout.representation = representation
        from tace.execution.compile.wrapper import CompileTensorModel

        from .adapter import CgtpCompileAdapter

        adapter = (
            CgtpCompileAdapter(readout)
            if compile_joint or isinstance(model, CompileTensorModel)
            else type(model)(readout)
        )
        adapter.reset_fidelity_idx(model.get_fidelity_idx())
        adapter.train(model.training)
        result = cls(adapter, architecture)
        before, after = dict(model.named_parameters()), dict(result.named_parameters())
        if before.keys() != after.keys() or any(
            before[k] is not after[k] for k in before
        ):
            raise RuntimeError(
                "Conversion changed parameter identity or checkpoint names"
            )
        return result

    def train(self, mode=True):
        super().train(mode)
        self.adapter.train(mode)
        return self

    def _apply(self, fn, recurse=True):
        # The adapter owns precision bookkeeping and compiled-cache invalidation.
        self.adapter._apply(fn, recurse)
        from .precision import require_tensors

        require_tensors((*self.parameters(), *self.buffers()))
        return self

    def get_fidelity_idx(self):
        return self.adapter.get_fidelity_idx()

    def reset_fidelity_idx(self, fidelity_idx=0):
        return self.adapter.reset_fidelity_idx(fidelity_idx)

    def get_target_property(self):
        return self.adapter.get_target_property()

    def prepare_property_data(self, data):
        return self.adapter.prepare_property_data(data)

    def forward(self, data):
        from .precision import validate_call

        validate_call(data)
        return self.adapter(data)

    def forward_loss(self, data, loss_fn):
        """Evaluate the complete joint training program for the original loss."""
        from .precision import validate_call

        validate_call(data)
        from .extensions import extension_identity

        extension_identity()
        if hasattr(self.adapter, "forward_loss"):
            if self.readout_fn.oam_xl_gradient_schedule == "fused":
                from torch._inductor import config

                from .program import MixedGradientPass

                with config.patch(MixedGradientPass.for_training(self.adapter)):
                    return self.adapter.forward_loss(data, loss_fn)
            return self.adapter.forward_loss(data, loss_fn)
        data = self.prepare_property_data(data)
        predictions = self.adapter(data)
        return predictions, loss_fn(predictions, data)
