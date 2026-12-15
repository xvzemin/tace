################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import math
from typing import Union

import torch
from e3nn import o3

import equivariantx as eqx
from equivariantx import co3, o2
from equivariantx.o3 import TransposeIrrepsLayout
from equivariantx.o3 import UuuSymmetricContraction as EqxUuuSymmetricContraction
from equivariantx.o3.cgtp import TensorProduct as EqxTensorProduct
from equivariantx.o3.generalized import HornerContraction
from equivariantx.utils import EdgePairs
from tace.utils.env import (
    acceleration_enabled,
    eqx_backend,
    memory_first,
    select_acceleration,
)
from tace.utils.torch_scatter import scatter_sum

from ..time_reversal import contains_time_odd_irreps
from ..utils import repr_without
from .paths import SymmetricProductPaths, generate_paths


class UuuTensorProduct(torch.nn.Module):
    def __init__(
        self,
        irreps_in1: o3.Irreps,
        irreps_in2: o3.Irreps,
        irreps_out: o3.Irreps,
        l1l2: Union[str, None] = None,
        l2l3: Union[str, None] = None,
        l3l1: Union[str, None] = None,
        trainable: bool = False,
        identical_inputs: bool = False,
        symmetric_paths: Union[SymmetricProductPaths, None] = None,
        instructions=None,
    ) -> None:
        super().__init__()

        if instructions is None:
            instructions, actual_irreps_out = generate_paths(
                irreps_out=irreps_out,
                irreps_in1=irreps_in1,
                irreps_in2=irreps_in2,
                l1l2=l1l2,
                l2l3=l2l3,
                l3l1=l3l1,
                e3nn_mode="uuu",
                trainable=trainable,
                identical_inputs=identical_inputs,
            )
            if symmetric_paths is not None:
                instructions, actual_irreps_out = symmetric_paths.filter(
                    instructions, actual_irreps_out, irreps_in2
                )
        else:
            if any(
                not 0 <= i < len(irreps_in1)
                or not 0 <= j < len(irreps_in2)
                or o3.Irrep(ir) not in irreps_in1[i].ir * irreps_in2[j].ir
                for i, j, ir in instructions
            ):
                raise ValueError("Invalid uuu coupling instruction.")
            actual_irreps_out = o3.Irreps(
                [(irreps_in1[i].mul, ir) for i, _, ir in instructions]
            )
            instructions = [
                (i, j, k, "uuu", trainable) for k, (i, j, _) in enumerate(instructions)
            ]

        tensor_product = (
            EqxTensorProduct
            if acceleration_enabled("eqx", kernel="product")
            else o3.TensorProduct
        )
        self.tp = tensor_product(
            irreps_in1,
            irreps_in2,
            actual_irreps_out,
            instructions,
            shared_weights=False,
            internal_weights=False,
        )

        self.irreps_in1 = irreps_in1
        self.irreps_in2 = irreps_in2
        self.irreps_out = actual_irreps_out
        self.instructions = instructions
        self.weight_numel = self.tp.weight_numel

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, ws: Union[torch.Tensor, None] = None
    ) -> torch.Tensor:
        return self.tp(x, y, ws)


class UvuTensorProduct(torch.nn.Module):
    def __init__(
        self,
        irreps_in1: o3.Irreps,
        irreps_in2: o3.Irreps,
        irreps_out: o3.Irreps,
        instructions: list[tuple],
        *,
        shared_weights: bool,
    ) -> None:
        super().__init__()

        irreps_in1 = o3.Irreps(irreps_in1)
        irreps_in2 = o3.Irreps(irreps_in2)
        irreps_out = o3.Irreps(irreps_out)
        if any(ins[3] != "uvu" for ins in instructions):
            raise ValueError("UvuTensorProduct only accepts uvu instructions")

        self.tp = o3.TensorProduct(
            irreps_in1,
            irreps_in2,
            irreps_out,
            instructions,
            shared_weights=shared_weights,
            internal_weights=False,
        )

        self.irreps_in1 = irreps_in1
        self.irreps_in2 = irreps_in2
        self.irreps_out = irreps_out
        self.instructions = self.tp.instructions
        self.weight_numel = self.tp.weight_numel
        self.shared_weights = shared_weights
        use_oeq = acceleration_enabled("oeq")
        oeq_compatible = all(mul == 1 for mul, _ in irreps_in2)
        oeq_compatible = oeq_compatible and all(ins[4] for ins in instructions)
        self.use_oeq = use_oeq and oeq_compatible

        if use_oeq and not oeq_compatible:
            logging.warning(
                "OEQ uvu tensor products require weighted instructions and "
                "multiplicity-one irreps_in2 for e3nn-compatible weight ordering. "
                "Falling back to e3nn."
            )

        if self.use_oeq:
            if contains_time_odd_irreps(
                irreps_in1,
                irreps_in2,
                irreps_out,
            ):
                raise ValueError(
                    "OEQ does not support time-reversal irreps. Disable OEQ and "
                    "use the native e3nn tensor product."
                )
            from ..backends.openequivariance import OeqTensorProduct

            self.fused_tp = OeqTensorProduct(
                irreps_in1=irreps_in1,
                irreps_in2=irreps_in2,
                irreps_out=irreps_out,
                instructions=instructions,
                shared_weights=shared_weights,
            )
            if self.fused_tp.weight_numel != self.weight_numel:
                raise RuntimeError(
                    "OEQ and e3nn generated different uvu tensor-product paths: "
                    f"{self.fused_tp.weight_numel} != {self.weight_numel}."
                )

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        if hasattr(self, "fused_tp"):
            return self.fused_tp(x, y, weights)
        return self.tp(x, y, weights)


class UvO2TensorProduct(torch.nn.Module):
    """Apply radial weighting and Linear--Gate--Linear in a local O(2) frame.

    Parameters
    ----------
    irreps_in, irreps_out : o3.Irreps or str
        Input and output representations in flattened ``mul_ir`` layout.
    """

    def __init__(
        self,
        irreps_in: o3.Irreps | str,
        irreps_out: o3.Irreps | str,
    ) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.local_frame_in = o2.LocalFrame(self.irreps_in)
        self.local_frame_out = o2.LocalFrame(self.irreps_out, reverse=True)
        self.reshape_in = TransposeIrrepsLayout(
            self.irreps_in,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("linear"),
        )
        self.reshape_out = TransposeIrrepsLayout(
            self.irreps_out,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("linear"),
        )
        local_irreps_in = self.local_frame_in.irreps_out
        local_irreps_out = self.local_frame_out.irreps_out
        hidden_irreps = local_irreps_out.filter(
            keep=lambda entry: local_irreps_in.count(entry.ir) > 0
        )
        irreps_scalars = hidden_irreps.filter(keep=lambda entry: entry.ir.m == 0)
        irreps_gated = hidden_irreps.filter(keep=lambda entry: entry.ir.m > 0)
        irreps_gates = (
            o2.Irreps([(irreps_gated.num_irreps, o2.Irrep("0ee"))])
            if irreps_gated.num_irreps
            else o2.Irreps()
        )
        gate = o2.Gate(
            irreps_scalars,
            [
                torch.nn.SiLU() if ir.is_scalar() else torch.nn.Tanh()
                for _, ir in irreps_scalars
            ],
            irreps_gates,
            [torch.nn.Sigmoid()] if len(irreps_gates) else [],
            irreps_gated,
            backend=eqx_backend("linear"),
        )
        self.linear_up = o2.Linear(
            local_irreps_in,
            gate.irreps_in,
            backend=eqx_backend("linear"),
        )
        self.gate = gate
        self.linear_down = o2.Linear(
            gate.irreps_out,
            local_irreps_out,
            backend=eqx_backend("linear"),
        )
        indices = []
        offset = 0
        for mul, ir in local_irreps_in:
            indices.append(torch.arange(offset, offset + mul).repeat(ir.dim))
            offset += mul
        self.weight_numel = offset
        self.register_buffer(
            "weight_index",
            torch.cat(indices) if indices else torch.empty(0, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        wigner: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Transform edge features using packed or dense Wigner matrices."""
        if weights.size(-1) != self.weight_numel:
            raise ValueError(f"Expected {self.weight_numel} radial weights.")
        local = self.local_frame_in.to_local(self.reshape_in(x), wigner)
        local = local * weights.index_select(-1, self.weight_index)
        local = self.linear_up(local)
        local = self.gate(local)
        local = self.linear_down(local)
        wigner_inv = wigner.transpose(-1, -2) if wigner.ndim == 3 else wigner
        return self.reshape_out.inverse(
            self.local_frame_out.to_global(local, wigner_inv)
        )


class O3CartesianTensorProductConv(torch.nn.Module):
    """Aggregate unprojected Cartesian tensor products at target nodes.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : o3.Irreps
        Spherical representation labels used to construct coupling paths.
    l1l2 : str, optional
        Selection rule for the two input angular degrees.

    Notes
    -----
    Node inputs are spherical and edge attributes are Cartesian. The output
    is Cartesian and must be projected after the subsequent channel linear.
    """

    supports_receiver_count = True

    def __init__(self, irreps_in1, irreps_in2, irreps_out, l1l2=None):
        super().__init__()
        self.irreps_in1 = o3.Irreps(irreps_in1)
        self.irreps_in2 = o3.Irreps(irreps_in2)
        self.instructions, self.irreps_out = generate_paths(
            irreps_in1=self.irreps_in1,
            irreps_in2=self.irreps_in2,
            irreps_out=o3.Irreps(irreps_out),
            l1l2=l1l2,
            e3nn_mode="uvu",
        )
        self.to_cartesian = co3.ChangeOfBasis(
            self.irreps_in1,
            backend=eqx_backend("conv"),
        )
        self.tp = co3.TensorProduct(
            self.irreps_in1,
            self.irreps_in2,
            self.irreps_out,
            self.instructions,
            internal_weights=False,
            shared_weights=False,
            project=False,
            backend=eqx_backend("product"),
        )
        self.weight_numel = self.tp.weight_numel

        self.eqx_tp = eqx.co3.CartesianTensorProductConv(
            self.tp,
            radial_mode="full" if memory_first() else "last",
            normalize=False,
            symmetric_inputs=True,
            input_basis="spherical",
            compact_output=True,
        )

    def forward(self, x, y, w, edge_index, num_nodes=None):
        """Convert nodes, contract gathered features, and sum raw edge tensors."""
        if acceleration_enabled("eqx", kernel="conv"):
            return self.forward_stream(
                x,
                y,
                w,
                w.new_empty((0, self.weight_numel)),
                edge_index,
                None,
                num_nodes=num_nodes,
            )
        x = self.to_cartesian(x)
        output = scatter_sum(
            self.tp(x[edge_index[0]], y, w),
            edge_index[1],
            dim=0,
            dim_size=x.size(0) if num_nodes is None else num_nodes,
        )
        return output.index_select(-1, self.eqx_tp.output_pack_index)

    def forward_stream(
        self,
        node_feats,
        edge_attrs,
        radial,
        projection,
        edge_index,
        edge_cutoff,
        edge_vector=None,
        radial_network=None,
        edge_pairs=None,
        num_nodes=None,
    ):
        """Contract Cartesian edge tensors and reduce directly to nodes."""
        if edge_cutoff is not None and edge_vector is None:
            edge_attrs = edge_attrs * edge_cutoff
        return self.eqx_tp(
            node_feats,
            edge_attrs,
            radial,
            projection,
            edge_index,
            num_nodes=num_nodes,
            vectors=edge_vector,
            amplitudes=edge_cutoff,
            radial_network=radial_network,
            edge_pairs=edge_pairs,
        )


def interaction_shells(lengths, radii, caps, edge_index, attrs, amplitudes, pairs):
    """Partition edges once, keeping reciprocal radial rows in the same shell."""
    from tace.execution.fusion.matching import tracing_rows

    if tracing_rows(edge_index) or (
        lengths.is_cuda and torch.cuda.is_current_stream_capturing()
    ):
        return None
    boundaries = radii[list(caps[:-1])].to(lengths)
    labels = torch.bucketize(lengths.detach().flatten(), boundaries, right=True)
    directed = labels if pairs is None else pairs.expand(labels)
    groups = []
    for i, cap in enumerate(caps):
        edges = (directed == i).nonzero().flatten()
        if not edges.numel():
            continue
        if pairs is None:
            rows, local_pairs = edges, None
        else:
            rows = (labels == i).nonzero().flatten()
            local_pairs = EdgePairs(
                torch.searchsorted(edges, pairs.representatives[rows]),
                torch.searchsorted(rows, pairs.inverse[edges]),
            )
        harmonics = attrs[edges, : (cap + 1) ** 2].split(
            [2 * j + 1 for j in range(cap + 1)], dim=1
        )
        scales = amplitudes[edges, : cap + 1].split(1, dim=1)
        values = torch.cat([y * c for y, c in zip(harmonics, scales)], dim=1)
        groups.append((i, rows, edge_index[:, edges], values, local_pairs))
    return groups


class O3TensorProductConv(torch.nn.Module):
    supports_receiver_count = True

    def __init__(
        self,
        irreps_in1: o3.Irreps,
        irreps_in2: o3.Irreps,
        irreps_out: o3.Irreps,
        l1l2: Union[str, None] = None,
        l2l3: Union[str, None] = None,
        l3l1: Union[str, None] = None,
        instructions: Union[list[tuple], None] = None,
    ) -> None:
        super().__init__()

        irreps_in1 = o3.Irreps(irreps_in1)
        irreps_in2 = o3.Irreps(irreps_in2)
        irreps_out = o3.Irreps(irreps_out)

        explicit_instructions = instructions is not None
        if instructions is None:
            instructions, actual_irreps_out = generate_paths(
                irreps_out=irreps_out,
                irreps_in1=irreps_in1,
                irreps_in2=irreps_in2,
                l1l2=l1l2,
                l2l3=l2l3,
                l3l1=l3l1,
                e3nn_mode="uvu",
            )
        else:
            actual_irreps_out = irreps_out

        self.tp = o3.TensorProduct(
            irreps_in1,
            irreps_in2,
            actual_irreps_out,
            instructions,
            shared_weights=False,
            internal_weights=False,
        )

        self.irreps_in1 = irreps_in1
        self.irreps_in2 = irreps_in2
        self.irreps_out = actual_irreps_out
        self.instructions = instructions
        self.weight_numel = self.tp.weight_numel

        self.eqx_tp = eqx.o3.O3TensorProductConv(
            self.tp,
            normalize=False,
            batch_paths=True,
            radial_mode="full" if memory_first() else "last",
        )
        self.reshape_in = TransposeIrrepsLayout(
            self.irreps_in1,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("conv"),
        )
        self.reshape_attrs = TransposeIrrepsLayout(
            self.irreps_in2,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("conv"),
        )
        self.reshape_out = TransposeIrrepsLayout(
            self.irreps_out,
            source="ir_mul",
            target="mul_ir",
            backend=eqx_backend("conv"),
        )
        backend = select_acceleration("eqx", "luna", "oeq", "cue", kernel="conv")
        self.use_luna = backend == "luna"
        self.use_oeq = backend == "oeq"
        self.use_cue = backend == "cue"
        self.use_aoti = acceleration_enabled("compile")
        if self.use_aoti and self.use_cue:
            logging.warning(
                "CUE and AOTI cannot be used simultaneously in TensorProductConv. "
                "Falling back to the native tensor product. "
                "Enable EQX or OEQ to use an accelerated convolution."
            )
            self.use_cue = False

        if self.use_luna:
            if not instructions or any(
                path[3] not in ("uvu", "uvw") or not path[4] for path in instructions
            ):
                raise ValueError("TACE_USE_LUNA requires weighted uvu or uvw paths.")
            from ..backends.lunaequivariance import LunaTensorProductConv

            self.fused_tp = LunaTensorProductConv(
                irreps_in1=self.irreps_in1,
                irreps_in2=self.irreps_in2,
                irreps_out=self.irreps_out,
                instructions=self.instructions,
            )
        elif self.use_oeq:
            if contains_time_odd_irreps(
                self.irreps_in1,
                self.irreps_in2,
                self.irreps_out,
            ):
                raise ValueError(
                    "OEQ does not support time-reversal irreps. Disable OEQ and "
                    "use the native e3nn tensor product."
                )
            from ..backends.openequivariance import OeqTensorProductConv

            self.fused_tp = OeqTensorProductConv(
                irreps_in1=self.irreps_in1,
                irreps_in2=self.irreps_in2,
                irreps_out=self.irreps_out,
                instructions=self.instructions,
            )
        elif self.use_cue and not explicit_instructions:
            if contains_time_odd_irreps(
                self.irreps_in1,
                self.irreps_in2,
                self.irreps_out,
            ):
                raise ValueError(
                    "CUE does not support time-reversal irreps. Disable CUE and "
                    "use the native e3nn tensor product."
                )
            from ..backends.cuequivariance import CueTensorProductConv

            self.fused_tp = CueTensorProductConv(
                irreps_in1=self.irreps_in1,
                irreps_in2=self.irreps_in2,
                irreps_out=self.irreps_out,
                l1l2=l1l2,
                l2l3=l2l3,
                l3l1=l3l1,
            )
        elif self.use_cue:
            logging.warning(
                "CUE scatter tensor products do not support explicit instructions. "
                "Falling back to e3nn for this tensor product."
            )
            self.use_cue = False

    def prepare_shells(self, schedule):
        """Restrict the radial projection and CG paths without changing output slots."""
        self.outer_shells = torch.nn.ModuleList()
        for _, cap in schedule[1:]:
            selected = [i for i, path in enumerate(self.instructions) if path[1] <= cap]
            tp = o3.TensorProduct(
                self.irreps_in1,
                self.irreps_in2[: cap + 1],
                self.irreps_out,
                [self.instructions[i] for i in selected],
                shared_weights=False,
                internal_weights=False,
                compile_left_right=False,
            )
            op = eqx.o3.O3TensorProductConv(
                tp,
                backend=self.eqx_tp.backend,
                normalize=False,
                batch_paths=True,
                radial_mode=self.eqx_tp.radial_mode,
            )
            width = self.weight_numel // len(self.instructions)
            columns = (
                torch.arange(self.weight_numel).view(-1, width)[selected].flatten()
            )
            op.register_buffer("columns", columns, persistent=False)
            self.outer_shells.append(op)

    def forward_shells(self, nodes, radial, projection, network, groups, **receiver):
        """Sum shells in the full path layout before the common output projection."""
        x = self.reshape_in(nodes)
        total = None
        for i, rows, index, attrs, pairs in groups:
            op = self.eqx_tp if i == 0 else self.outer_shells[i - 1]
            weights = projection if i == 0 else projection.index_select(1, op.columns)
            if isinstance(radial, tuple):
                features = ((radial[0][0][rows], radial[0][1]), *radial[1:])
            else:
                features = radial[rows]
            contribution = op(
                x,
                attrs,
                features,
                weights,
                index,
                radial_network=network,
                edge_pairs=pairs,
                **receiver,
            )
            total = contribution if total is None else total + contribution
        return self.reshape_out(total)

    @property
    def use_eqx(self) -> bool:
        return bool(acceleration_enabled("eqx", kernel="conv"))

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        w: torch.Tensor,
        edge_index: torch.Tensor,
        *,
        num_nodes: int | None = None,
        projection=None,
        bias=None,
        topology=None,
        edge_pairs=None,
    ) -> torch.Tensor:
        if self.use_luna:
            if projection is None:
                raise ValueError("TACE_USE_LUNA requires a fused final radial Linear.")
            if topology is None:
                topology = self.fused_tp.prepare_graph(
                    edge_index, x.size(0), y, edge_pairs
                )
            result = self.fused_tp(x, w, projection, bias, topology)
            return result if num_nodes is None else result[:num_nodes]
        if self.use_eqx:
            return self.forward_stream(
                x,
                y,
                w,
                w.new_empty((0, self.weight_numel)),
                edge_index,
                None,
                num_nodes=num_nodes,
            )
        if hasattr(self, "fused_tp"):
            result = self.fused_tp(x, y, w, edge_index)
            return result if num_nodes is None else result[:num_nodes]
        return scatter_sum(
            self.tp(x[edge_index[0]], y, w),
            edge_index[1],
            dim=0,
            dim_size=x.size(0) if num_nodes is None else num_nodes,
        )

    def forward_stream(
        self,
        node_feats,
        edge_attrs,
        radial,
        projection,
        edge_index,
        edge_cutoff,
        edge_vector=None,
        radial_network=None,
        edge_pairs=None,
        *,
        num_nodes=None,
    ):
        """Stream radial projection and optional preceding MLP with the CGTP."""
        if edge_cutoff is not None and edge_vector is None:
            edge_attrs = edge_attrs * edge_cutoff
        message = self.eqx_tp(
            self.reshape_in(node_feats),
            self.reshape_attrs(edge_attrs) if edge_vector is None else None,
            radial,
            projection,
            edge_index,
            num_nodes=num_nodes,
            vectors=edge_vector,
            amplitudes=edge_cutoff,
            radial_network=radial_network,
            edge_pairs=edge_pairs,
        )
        return self.reshape_out(message)


class O2TensorProductConv(torch.nn.Module):
    """Evaluate harmonic CGTP paths and sum spherical features at target nodes."""

    def __init__(self, irreps_in1, irreps_in2, irreps_out, *, l1l2=None):
        super().__init__()
        self.irreps_in1 = o3.Irreps(irreps_in1)
        self.irreps_in2 = o3.Irreps(irreps_in2)
        self.instructions, self.irreps_out = generate_paths(
            o3.Irreps(irreps_out),
            self.irreps_in1,
            self.irreps_in2,
            l1l2=l1l2,
            e3nn_mode="uvu",
        )
        self.tp = o2.O3TensorProduct(
            self.irreps_in1,
            self.irreps_in2,
            self.irreps_out,
            self.instructions,
            internal_weights=False,
            shared_weights=False,
            backend=eqx_backend("conv"),
        )
        self.eqx_tp = eqx.o2.O2O3TensorProductConv(
            self.tp,
            radial_mode="full" if memory_first() else "last",
        )
        self.weight_numel = self.tp.weight_numel
        self.reshape_in = TransposeIrrepsLayout(
            self.irreps_in1,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("conv"),
        )
        self.reshape_out = TransposeIrrepsLayout(
            self.irreps_out,
            source="ir_mul",
            target="mul_ir",
            backend=eqx_backend("conv"),
        )
        self.register_buffer(
            "harmonic_degrees",
            torch.tensor([ir.l for _, ir in self.irreps_in2]),
            persistent=False,
        )

    @staticmethod
    def _receiver_rows(node_feats, graph):
        # Lightweight non-LAMMPS callers may provide geometry only.
        if getattr(graph, "lmp_data", None) is not None:
            return graph.lmp_natoms[0]
        return node_feats.size(0)

    def forward(self, node_feats, conv_weights, edge_index, wigner, wigner_inv, graph):
        # Match the clamped direction normalization of the harmonic basis.
        harmonic_scale = (graph.edge_length / graph.edge_length.clamp_min(1e-12)).pow(
            self.harmonic_degrees
        )
        node_feats = self.reshape_in(node_feats)
        message = self.tp.forward_scatter(
            node_feats,
            edge_index,
            weight=conv_weights,
            harmonic_scale=harmonic_scale,
            num_nodes=self._receiver_rows(node_feats, graph),
            vectors=graph.edge_vector,
        )
        return self.reshape_out(message)

    def forward_stream(
        self,
        node_feats,
        radial,
        projection,
        edge_index,
        wigner,
        edge_cutoff,
        graph,
        *,
        radial_network=None,
        edge_pairs=None,
    ):
        """Evaluate the radial projection and fused angular convolution."""
        harmonic_scale = (graph.edge_length / graph.edge_length.clamp_min(1e-12)).pow(
            self.harmonic_degrees
        )
        if edge_cutoff is not None:
            harmonic_scale = harmonic_scale * edge_cutoff
        message = self.eqx_tp(
            self.reshape_in(node_feats),
            radial,
            projection,
            wigner,
            harmonic_scale,
            edge_index,
            self._receiver_rows(node_feats, graph),
            vectors=graph.edge_vector,
            radial_network=radial_network,
            edge_pairs=edge_pairs,
        )
        return self.reshape_out(message)


class UuO2TensorProductConv(torch.nn.Module):
    """Rotate source features, apply an externally weighted UuLinear, and scatter.

    Parameters
    ----------
    irreps_in, irreps_out : o3.Irreps
        Global input and output representations in flattened ``mul_ir`` layout.
    num_channel : int
        Multiplicity shared by every input and output entry.
    mmax : int
        Maximum retained local order.
    """

    supports_receiver_count = True

    def __init__(self, irreps_in, irreps_out, *, num_channel, mmax):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.num_channel = num_channel
        self.mmax = min(self.irreps_in.lmax, mmax)
        if any(mul != num_channel for mul, _ in self.irreps_in + self.irreps_out):
            raise ValueError("irreps_in/out multiplicity must equal num_channel.")
        self.local_frame_in = o2.LocalFrame(self.irreps_in, mmax=self.mmax)
        self.local_frame_out = o2.LocalFrame(
            self.irreps_out, mmax=self.mmax, reverse=True
        )
        self.reshape_in = TransposeIrrepsLayout(
            self.irreps_in,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("conv"),
        )
        self.reshape_out = TransposeIrrepsLayout(
            self.irreps_out,
            source="mul_ir",
            target="ir_mul",
            backend=eqx_backend("conv"),
        )
        self.local_irreps_in = self.local_frame_in.irreps_out
        self.local_irreps_out = self.local_frame_out.irreps_out
        self.linear = o2.UuLinear(
            self.local_irreps_in,
            self.local_irreps_out,
            num_channel,
            backend=eqx_backend("linear"),
        )
        self.weight_numel = self.linear.weight_numel
        self.eqx_tp = eqx.o2.UuO2TensorProductConv(
            self.local_frame_in,
            self.linear,
            self.local_frame_out,
            radial_mode="full" if memory_first() else "last",
            with_transverse=max(self.irreps_in.lmax, self.irreps_out.lmax) < 4,
        )

    def __repr__(self) -> str:
        return repr_without(self, "reshape_in", "reshape_out")

    def forward(
        self,
        node_feats,
        conv_weights,
        edge_index,
        wigner,
        wigner_inv,
        edge_cutoff,
        *,
        num_nodes=None,
    ):
        if edge_cutoff is None:
            raise ValueError("O2 convolution requires edge_cutoff.")
        node_feats = self.reshape_in(node_feats)
        message = self.local_frame_in.to_local(node_feats[edge_index[0]], wigner)
        message = self.linear(message, conv_weights)
        message = self.local_frame_out.to_global(message, wigner_inv) * edge_cutoff
        message = scatter_sum(
            message,
            edge_index[1],
            dim=0,
            dim_size=node_feats.size(0) if num_nodes is None else num_nodes,
        )
        return self.reshape_out.inverse(message)

    def forward_stream(
        self,
        node_feats,
        radial,
        projection,
        edge_index,
        wigner,
        edge_cutoff,
        graph,
        *,
        radial_network=None,
        edge_pairs=None,
        num_nodes=None,
    ):
        """Fuse rotations, local paths, radial projection, and gather/scatter."""
        vectors = graph.edge_vector if graph is not None else None
        if not self.eqx_tp.with_transverse and wigner is not None:
            # These matrices were constructed from this graph once for all layers.
            vectors = None
        if vectors is None and wigner is not None and wigner.ndim == 3:
            # Mixed interactions may still use order-major, truncated frames.
            # Keep their matrix derivatives, including the zero-padded rows.
            lmax = math.isqrt(wigner.size(-1)) - 1
            blocks = []
            for l in range(
                max(self.local_frame_in.lmax, self.local_frame_out.lmax) + 1
            ):
                retained = min(l, self.mmax)
                rows = [
                    l
                    if m == 0
                    else l + (2 * m - 1) * (lmax + 1) - m * m
                    if m > 0
                    else l + 2 * (-m) * (lmax + 1) - (-m) * (-m + 1)
                    for m in range(-retained, retained + 1)
                ]
                block = wigner[:, rows, l * l : (l + 1) ** 2]
                blocks.append(
                    torch.nn.functional.pad(
                        block, (0, 0, l - retained, l - retained)
                    ).flatten(1)
                )
            wigner = torch.cat(blocks, dim=1)
            vectors = None
        message = self.eqx_tp(
            self.reshape_in(node_feats),
            radial,
            projection,
            wigner,
            edge_cutoff,
            edge_index,
            node_feats.size(0) if num_nodes is None else num_nodes,
            vectors=vectors,
            radial_network=radial_network,
            edge_pairs=edge_pairs,
        )
        return self.reshape_out.inverse(message)


class Wigner6jTensorProductConv(torch.nn.Module):
    """Recouple a node--harmonic--node product before graph aggregation.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_in3 : o3.Irreps
        Node, edge-harmonic and additional node representations.
    irreps_mid, irreps_out : o3.Irreps
        Allowed standard intermediate and output irrep types.
    l1l2 : str, optional
        Angular selection rule for the first standard tensor product.
    """

    def __init__(
        self, irreps_in1, irreps_in2, irreps_in3, irreps_mid, irreps_out, l1l2=None
    ):
        super().__init__()
        instructions1, irreps_mid = generate_paths(
            irreps_mid, irreps_in1, irreps_in2, l1l2=l1l2, e3nn_mode="uvu"
        )
        instructions2, irreps_out = generate_paths(
            irreps_out, irreps_mid, irreps_in3, e3nn_mode="uvu"
        )
        self.eqx_tp = eqx.o3.Wigner6jTensorProductConv(
            irreps_in1,
            irreps_in2,
            irreps_in3,
            irreps_mid,
            irreps_out,
            instructions1,
            instructions2,
            internal_weights=False,
            shared_weights=False,
        )
        self.irreps_in1 = self.eqx_tp.irreps_in1
        self.irreps_in2 = self.eqx_tp.irreps_in2
        self.irreps_in3 = self.eqx_tp.irreps_in3
        self.irreps_out = self.eqx_tp.irreps_out
        self.weight_numel = self.eqx_tp.weight_numel1
        self.magnetic_weight_numel = self.eqx_tp.weight_numel2

    def forward(self, x1, x2, x3, weight1, weight2, edge_index):
        """Use EQX CUDA contractions when TACE_USE_EQX enables convolutions."""
        return self.eqx_tp(
            x1,
            x2,
            x3,
            edge_index,
            weight1,
            weight2,
            backend=eqx_backend("conv"),
        )


class UuuSymmetricContraction(EqxUuuSymmetricContraction):
    """Channel-wise symmetric contraction with external element weights.

    Parameters
    ----------
    irreps_in, irreps_out : o3.Irreps
        Input and output representations with equal multiplicities.
    entries : sequence of tuple
        Sparse ``(input_indices, path, output, coefficient)`` entries.
    num_paths : int
        Number of independent weight vectors.

    Notes
    -----
    Selects ``TACE_USE_EQX`` before ``TACE_USE_CUE`` at construction.
    CPU tensors and disabled acceleration use PyTorch operations.
    All backends retain the same external weights and coupling paths.
    """

    def __init__(self, irreps_in, irreps_out, entries, num_paths):
        backend = select_acceleration("eqx", "cue", kernel="product")
        torch.nn.Module.__init__(self)
        self.initialize(
            irreps_in,
            irreps_out,
            entries,
            num_paths,
            backend=eqx_backend("product") if backend == "eqx" else "torch",
            layout="mul_ir",
        )
        self.horner = HornerContraction(
            entries, self.input_dim, self.output_dim, num_paths, self.backend
        )
        self.use_eqx = backend == "eqx"
        self.use_cue = backend == "cue"
        if self.use_cue and self.has_terms:
            from ..backends.cuequivariance import CueUuuSymmetricContraction

            self.fused_tp = CueUuuSymmetricContraction(self)

    def forward(
        self, features: torch.Tensor, weight: torch.Tensor, node_type: torch.Tensor
    ) -> torch.Tensor:
        if self.use_cue and self.has_terms and features.is_cuda:
            return self.fused_tp(features, weight, node_type)
        return super().forward(features, weight, node_type)
