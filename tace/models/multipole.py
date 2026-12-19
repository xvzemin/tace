################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Latent long-range interactions via equivariant multipole transport."""

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
from e3nn import o3

import equivariantx as eqx
from equivariantx.ops.common.o3 import contraction
from tace.utils.env import eqx_backend

from .les import reciprocal_pairs
from .linear import e3nnLinear, torchLinear
from .spherical.default import check_multipole_powers
from .spherical.symmetric_contraction import mace_couplings

FMM_INPUTS = (
    "fmm_node_shifts",
    "fmm_node_leaf_cluster_edges",
    "fmm_modes",
    "fmm_leaf_cluster_mode_edges",
)


class MultipoleCollater:
    """Prepare multipole indices in data-loader workers before device transfer."""

    def __init__(self, collate, cutoff):
        self.collate = collate
        self.cutoff = cutoff

    def __call__(self, samples):
        from equivariantx.utils import undirected_edge_pairs

        batch = self.collate(samples)
        batch.update(multipole_graph(batch, self.cutoff))
        edges = batch["edge_index"]
        count = batch["positions"].size(0)
        rows, inverse = undirected_edge_pairs(
            edges, batch["edge_shifts"], num_nodes=count
        )
        # Root transfers follow the directed leaf pairs and have no reverse.
        tail = torch.arange(count, device=edges.device)
        batch["fmm_m2l_rows"] = torch.cat((rows, tail + edges.size(1)))
        batch["fmm_m2l_inverse"] = torch.cat((inverse, tail + rows.numel()))
        return batch


def reduce_rows(values, index, size):
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, index, values)


def translate(images, cells, batch):
    return torch.bmm(images[:, None], cells[batch]).squeeze(1)


def pad_rows(table):
    # Dynamic dimensions of size zero or one specialize a compiled graph.
    if len(table) < 2:
        return torch.nn.functional.pad(table, (0, 0, 0, 2 - len(table)))
    return table


@torch.no_grad()
def multipole_graph(data, cutoff):
    """Build integer support and reciprocal indices for a batch.

    Parameters
    ----------
    data : dict
        Atomic positions, batch indices, cells, periodic flags and directed edges.
    cutoff : float
        Short-range cutoff in angstroms.

    Returns
    -------
    dict of torch.Tensor
        Integer node shifts, node-to-leaf-cluster edges, reciprocal modes and
        leaf-cluster-to-mode edges.
        Edge tables store source, target, optional image shifts and a validity flag.

    Examples
    --------
    >>> data = dict(positions=torch.zeros(1, 3), batch=torch.zeros(1, dtype=torch.long),
    ...             lattice=torch.zeros(1, 3, 3), edge_index=torch.empty(2, 0, dtype=torch.long),
    ...             edge_shifts=torch.empty(0, 3, dtype=torch.long))
    >>> multipole_graph(data, 5.)["fmm_node_shifts"].shape
    torch.Size([1, 3])
    """
    cells, batch, positions = data["lattice"], data["batch"], data["positions"]
    pbc = data.get("pbc")
    if pbc is None:
        pbc = cells.ne(0).any((1, 2))[:, None].expand(-1, 3)
    if (pbc.any(1) & ~pbc.all(1)).any():
        raise ValueError("LLR requires isolated or fully periodic structures.")
    periodic = pbc.all(1)
    node_index = torch.arange(len(batch), device=batch.device)
    node_leaf_cluster_edge_shifts = data["edge_shifts"].long()
    source_node, target_leaf_cluster = data["edge_index"]
    node_leaf_cluster_edge_vector = (
        positions[source_node]
        - positions[target_leaf_cluster]
        - translate(node_leaf_cluster_edge_shifts.to(cells), cells, batch[source_node])
    )
    # Each node anchors one leaf cluster, with its own self-edge.
    node_leaf_cluster_cutoff = cutoff / 2
    within_leaf_cluster = (
        node_leaf_cluster_edge_vector.square().sum(-1) <= node_leaf_cluster_cutoff**2
    )
    node_leaf_cluster_edges = torch.cat(
        (
            source_node[:, None],
            target_leaf_cluster[:, None],
            node_leaf_cluster_edge_shifts,
        ),
        1,
    )[within_leaf_cluster]
    node_leaf_cluster_self_edges = torch.stack((node_index, node_index), 1)
    node_leaf_cluster_edges = torch.cat(
        (
            torch.nn.functional.pad(node_leaf_cluster_self_edges, (0, 3)),
            node_leaf_cluster_edges,
        )
    )
    node_leaf_cluster_edges = torch.nn.functional.pad(
        node_leaf_cluster_edges, (0, 1), value=1
    )

    node_shifts = torch.zeros_like(positions, dtype=torch.long)
    if periodic.any():
        basis = torch.where(
            periodic[:, None, None],
            cells,
            torch.eye(3, device=cells.device, dtype=cells.dtype),
        )
        node_shifts = (
            translate(positions, torch.linalg.inv(basis), batch).round().long()
        )
        modes, mode_batch, leaf_cluster_index, mode_index = reciprocal_pairs(
            cells, batch, periodic, cutoff
        )
        modes = torch.cat((mode_batch[:, None], modes), 1)
        leaf_cluster_mode_edges = torch.stack(
            (leaf_cluster_index, mode_index, torch.ones_like(mode_index)), 1
        )
    else:
        modes = batch.new_empty(0, 4)
        leaf_cluster_mode_edges = batch.new_empty(0, 3)

    return {
        "fmm_node_shifts": node_shifts,
        "fmm_node_leaf_cluster_edges": pad_rows(node_leaf_cluster_edges),
        "fmm_modes": pad_rows(modes),
        "fmm_leaf_cluster_mode_edges": pad_rows(leaf_cluster_mode_edges),
    }


class MultipoleTree(NamedTuple):
    """Directed edges between nodes, leaf clusters, root clusters and reciprocal modes.

    Each ``source_target_edge_index`` has shape ``(2, E)`` with sources in row 0
    and targets in row 1. Edge vectors point from the target to the source.
    """

    node_batch: torch.Tensor
    graph_periodic: torch.Tensor
    num_nodes_per_graph: torch.Tensor
    leaf_cluster_root_cluster_edge_index: torch.Tensor
    leaf_cluster_root_cluster_edge_vector: torch.Tensor
    root_cluster_radius: torch.Tensor
    node_leaf_cluster_edge_index: torch.Tensor
    node_leaf_cluster_edge_vector: torch.Tensor
    node_leaf_cluster_edge_weight: torch.Tensor
    leaf_cluster_radius: torch.Tensor
    leaf_cluster_leaf_cluster_edge_index: torch.Tensor
    leaf_cluster_leaf_cluster_edge_vector: torch.Tensor
    leaf_cluster_leaf_cluster_edge_cutoff: torch.Tensor
    leaf_cluster_mode_edge_index: torch.Tensor
    leaf_cluster_mode_edge_phase: torch.Tensor
    mode_square: torch.Tensor
    mode_cutoff: torch.Tensor
    graph_volume: torch.Tensor
    m2l_rows: torch.Tensor | None = None
    m2l_inverse: torch.Tensor | None = None


def standalone_graph(positions, batch, cells, pbc, cutoff):
    from tace.dataset.neighbour_list import get_neighborhood_batch

    num_nodes_per_graph = torch.bincount(batch, minlength=len(cells))
    ptr = torch.nn.functional.pad(num_nodes_per_graph.cumsum(0), (1, 0))
    order = batch.argsort(stable=True)
    edge_index, edge_shifts, _ = get_neighborhood_batch(
        positions[order].detach(), ptr, cutoff, pbc, cells.detach(), backend="ase"
    )
    return dict(
        positions=positions,
        batch=batch,
        lattice=cells,
        pbc=pbc,
        edge_index=order[torch.as_tensor(edge_index, device=batch.device)],
        edge_shifts=torch.as_tensor(edge_shifts, device=batch.device),
    )


def reciprocal_geometry(positions, cells, batch, periodic, cutoff, topology):
    basis = torch.where(
        periodic[:, None, None],
        cells,
        torch.eye(3, device=cells.device, dtype=cells.dtype),
    )
    # Cofactors keep strain derivatives in the joint training graph.
    a, b, c = basis.unbind(1)
    dual = torch.stack(
        (torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)),
        1,
    )
    det = (a * dual[:, 0]).sum(1)
    dual = dual / det[:, None, None]
    modes = topology["fmm_modes"]
    mode_batch = modes[:, 0]
    frequency = translate(modes[:, 1:].to(cells), dual, mode_batch)
    k2 = frequency.square().sum(1) * cutoff**2
    mode_cutoff = (1 - k2).clamp_min(0).pow(4)
    leaf_cluster_mode_edges = topology["fmm_leaf_cluster_mode_edges"]
    leaf_cluster_index, mode_index, edge_valid = leaf_cluster_mode_edges.unbind(1)
    wrapped_leaf_cluster_positions = positions - translate(
        topology["fmm_node_shifts"].to(cells), cells, batch
    )
    angle = (
        wrapped_leaf_cluster_positions[leaf_cluster_index] * frequency[mode_index]
    ).sum(1) * (2 * torch.pi)
    leaf_cluster_mode_edge_phase = (
        torch.stack((angle.cos(), angle.sin()), dim=1) * edge_valid[:, None]
    )
    return (
        leaf_cluster_mode_edges[:, :2].T,
        leaf_cluster_mode_edge_phase,
        k2,
        mode_cutoff,
        det.abs(),
    )


def multipole_tree(positions, batch, cells, pbc, cutoff, topology=None):
    """Construct smooth supports and long-range transport geometry.

    Parameters
    ----------
    positions : torch.Tensor
        Atomic positions in angstroms, shape (N, 3).
    batch : torch.Tensor
        Structure indices, shape (N,).
    cells : torch.Tensor
        Row lattice vectors in angstroms, shape (B, 3, 3).
    pbc : torch.Tensor or None
        Periodic axes, shape (B, 3). A nonzero cell implies periodicity if omitted.
    cutoff : float
        Short-range cutoff in angstroms.
    topology : dict, optional
        Directed edges and integer tables from the data loader.

    Returns
    -------
    MultipoleTree
        Differentiable supports, directed transfers and periodic structure factors.

    Examples
    --------
    >>> x = torch.tensor([[0., 0., 0.], [16., 0., 0.]])
    >>> tree = multipole_tree(x, torch.zeros(2, dtype=torch.long), x.new_zeros(1, 3, 3), None, 4.)
    >>> tree.node_leaf_cluster_edge_index.shape
    torch.Size([2, 2])
    """
    if pbc is None:
        pbc = cells.ne(0).any((1, 2))[:, None].expand(-1, 3)
    if topology is None:
        topology = standalone_graph(positions, batch, cells, pbc, cutoff)
    if "fmm_node_shifts" not in topology:
        topology = dict(topology, **multipole_graph(topology, cutoff))
    periodic = pbc.all(1)
    num_nodes, num_graphs = positions.size(0), cells.size(0)
    leaf_cluster_index = torch.arange(num_nodes, device=batch.device)
    root_cluster_index = batch
    leaf_cluster_root_cluster_edge_index = torch.stack(
        (leaf_cluster_index, root_cluster_index)
    )
    num_nodes_per_graph = reduce_rows(
        torch.ones_like(batch), batch, num_graphs
    ).clamp_min(1)
    # Only isolated structures use a centroid for the root cluster.
    isolated_leaf_cluster_positions = positions * (~periodic[root_cluster_index, None])
    isolated_root_cluster_positions = (
        reduce_rows(isolated_leaf_cluster_positions, root_cluster_index, num_graphs)
        / num_nodes_per_graph[:, None]
    )
    leaf_cluster_root_cluster_edge_vector = (
        isolated_leaf_cluster_positions
        - isolated_root_cluster_positions[root_cluster_index]
    )
    leaf_cluster_root_cluster_distance_sq = (
        leaf_cluster_root_cluster_edge_vector.square().sum(1)
    )
    root_cluster_radius = (
        cutoff**2
        + reduce_rows(
            leaf_cluster_root_cluster_distance_sq, root_cluster_index, num_graphs
        )
        / num_nodes_per_graph
    ).sqrt()

    # Normalize over all incident clusters for each node.
    node_leaf_cluster_edges = topology["fmm_node_leaf_cluster_edges"]
    node_index, leaf_cluster_index = (
        node_leaf_cluster_edges[:, 0],
        node_leaf_cluster_edges[:, 1],
    )
    node_leaf_cluster_edge_vector = (
        positions[node_index]
        - positions[leaf_cluster_index]
        - translate(node_leaf_cluster_edges[:, 2:5].to(cells), cells, batch[node_index])
    )
    node_leaf_cluster_distance_sq = node_leaf_cluster_edge_vector.square().sum(1)
    node_leaf_cluster_cutoff = cutoff / 2
    node_leaf_cluster_edge_cutoff = (
        1 - node_leaf_cluster_distance_sq * (1 / node_leaf_cluster_cutoff**2)
    ).clamp_min(0).pow(4) * node_leaf_cluster_edges[:, 5]
    node_leaf_cluster_edge_weight = (
        node_leaf_cluster_edge_cutoff
        / reduce_rows(node_leaf_cluster_edge_cutoff, node_index, num_nodes).clamp_min(
            1
        )[node_index]
    )
    leaf_cluster_variance = reduce_rows(
        node_leaf_cluster_edge_cutoff * node_leaf_cluster_distance_sq,
        leaf_cluster_index,
        num_nodes,
    ) / reduce_rows(
        node_leaf_cluster_edge_cutoff, leaf_cluster_index, num_nodes
    ).clamp_min(1)
    leaf_cluster_radius = (cutoff**2 + leaf_cluster_variance).sqrt()

    leaf_cluster_leaf_cluster_edge_index = topology["edge_index"]
    source_leaf_cluster, target_leaf_cluster = leaf_cluster_leaf_cluster_edge_index
    leaf_cluster_leaf_cluster_edge_vector = (
        positions[source_leaf_cluster]
        - positions[target_leaf_cluster]
        - translate(
            topology["edge_shifts"].to(cells), cells, batch[source_leaf_cluster]
        )
    )
    leaf_cluster_leaf_cluster_scaled_distance_sq = (
        leaf_cluster_leaf_cluster_edge_vector.square().sum(1) / cutoff**2
    ).clamp(0, 1)
    leaf_cluster_leaf_cluster_edge_cutoff = (
        4
        * leaf_cluster_leaf_cluster_scaled_distance_sq
        * (1 - leaf_cluster_leaf_cluster_scaled_distance_sq)
    ).pow(4)
    return MultipoleTree(
        batch,
        periodic,
        num_nodes_per_graph,
        leaf_cluster_root_cluster_edge_index,
        leaf_cluster_root_cluster_edge_vector,
        root_cluster_radius[:, None],
        torch.stack((node_index, leaf_cluster_index)),
        node_leaf_cluster_edge_vector,
        node_leaf_cluster_edge_weight,
        leaf_cluster_radius[:, None],
        leaf_cluster_leaf_cluster_edge_index,
        leaf_cluster_leaf_cluster_edge_vector,
        leaf_cluster_leaf_cluster_edge_cutoff,
        *reciprocal_geometry(positions, cells, batch, periodic, cutoff, topology),
        topology.get("fmm_m2l_rows"),
        topology.get("fmm_m2l_inverse"),
    )


@lru_cache(maxsize=6)
def reciprocal_kernel(dtype, output):
    scalar = "double" if dtype == torch.float64 else "float"
    body = (
        """
        scalar c = b[2*e], s = b[2*e+1];
        for (int j = t; j < width; j += blockDim.x)
            atomicAdd(out + node + j, c*a[mode+j] + s*a[mode+width+j]);
        """,
        """
        scalar c = b[2*e], s = b[2*e+1];
        for (int j = t; j < width; j += blockDim.x) {
            scalar h = a[node+j];
            atomicAdd(out + mode + j, c*h);
            atomicAdd(out + mode + width + j, s*h);
        }
        """,
        """
        scalar x = 0, y = 0;
        for (int j = t; j < width; j += blockDim.x) {
            scalar h = a[node+j];
            x += h*b[mode+j];
            y += h*b[mode+width+j];
        }
        for (int d = 16; d; d >>= 1) {
            x += __shfl_down_sync(0xffffffff, x, d);
            y += __shfl_down_sync(0xffffffff, y, d);
        }
        __shared__ scalar re[8], im[8];
        if (t%32 == 0) { re[t/32] = x; im[t/32] = y; }
        __syncthreads();
        if (t == 0) {
            x = y = 0;
            for (int i = 0; i < 8; ++i) { x += re[i]; y += im[i]; }
            out[2*e] = x;
            out[2*e+1] = y;
        }
        """,
    )[output]
    return f"""
    using scalar = {scalar};
    extern "C" __global__ void run(const scalar* a, const scalar* b,
        const long long* edges, scalar* out, int width) {{
        long long e = blockIdx.x;
        int t = threadIdx.x;
        long long node = edges[e]*width, mode = edges[gridDim.x+e]*(2LL*width);
        {body}
    }}
    """


def reciprocal_shape(a, edges, rows, output):
    if output == 2:
        return (edges.size(1), 2)
    if output == 1:
        return (rows, 2, a.size(-1))
    return (rows, a.size(-1))


@torch.library.custom_op(
    "tace_multipole::contract", mutates_args=(), device_types="cuda"
)
def reciprocal_contract(
    a: torch.Tensor, b: torch.Tensor, edges: torch.Tensor, rows: int, output: int
) -> torch.Tensor:
    from equivariantx.ops.common.cuda.runtime import kernels, runtime

    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            "Multipole transport requires matching float32 or float64 features."
        )
    if (
        edges.dtype != torch.int64
        or edges.size(0) != 2
        or a.device != b.device
        or a.device != edges.device
    ):
        raise ValueError("Expected int64 edge indices on the feature device.")
    shape = reciprocal_shape(a, edges, rows, output)
    result = a.new_empty(shape) if output == 2 else a.new_zeros(shape)
    if edges.size(1):
        a, b, edges = a.contiguous(), b.contiguous(), edges.contiguous()
        code = reciprocal_kernel(a.dtype, output)
        kernel = kernels([code], a.device)[code]
        args = [v.data_ptr() for v in (a, b, edges, result)] + [a.size(-1)]
        runtime().launch(
            [(kernel, args, edges.size(1), 1, 256, 0)],
            torch.cuda.current_stream(a.device).cuda_stream,
        )
    return result


@reciprocal_contract.register_fake
def fake_reciprocal_contract(a, b, edges, rows, output):
    return a.new_empty(reciprocal_shape(a, edges, rows, output))


def reciprocal_context(ctx, inputs, output):
    a, b, edges, _, ctx.output = inputs
    ctx.save_for_backward(a, b, edges)


def reciprocal_backward(ctx, grad):
    a, b, edges = ctx.saved_tensors
    # Each transpose contracts the other two factors (nodes, modes, phase).
    role = ctx.output
    da = db = None
    if ctx.needs_input_grad[0]:
        x, y = (b, grad) if role == 2 else (grad, b)
        da = reciprocal_contract(x, y, edges, a.size(0), 1 if role == 0 else 0)
    if ctx.needs_input_grad[1]:
        x, y = (grad, a) if role == 0 else (a, grad)
        db = reciprocal_contract(x, y, edges, b.size(0), 1 if role == 2 else 2)
    return da, db, None, None, None


reciprocal_contract.register_autograd(
    reciprocal_backward, setup_context=reciprocal_context
)


def scale_blocks(features, irreps, scale):
    return torch.cat(
        [
            block * scale[:, i : i + 1]
            for i, block in enumerate(
                features.split([mul * ir.dim for mul, ir in irreps], 1)
            )
        ],
        dim=1,
    )


def block_norms(features, irreps):
    blocks = features.square().split([mul * ir.dim for mul, ir in irreps], 1)
    return (1 + torch.stack([block.mean(1) for block in blocks], 1)).sqrt()


def radial_basis(x, modes, traces=0, *, far=False):
    # Blend the even Taylor series into sinc away from its removable singularity.
    t = (x * 1e5 - 1).clamp(0, 1)
    switch = t.pow(4) * (35 + t * (-84 + t * (70 - 20 * t)))
    frequency = math.pi * modes.to(x.dtype)
    z = frequency * x.clamp_min(1e-5).sqrt()
    square = frequency.square() * x.clamp_max(2e-5)
    series = 1 + square * (
        -1 / 6 + square * (1 / 120 + square * (-1 / 5040 + square / 362880))
    )
    basis = torch.lerp(series, z.sin() / z, switch.expand_as(series))
    if not traces:
        return basis
    # Successive trace sectors have the same degree and two more radial powers.
    base = 1 - x if far else x
    return torch.cat([basis, *(base.pow(s) for s in range(1, traces + 1))], dim=1)


class MultipoleInteraction(torch.nn.Module):
    """Transport equal-width O(3) blocks along directed node or cluster edges.

    Parameters
    ----------
    irreps : e3nn.o3.Irreps
        Hidden irreps with one block per degree and equal multiplicities.
    far : bool
        Use the regularized inverse-power kernel and source-target alignment gate.
    power : float
        Leading inverse power of the far kernel.
    traces : int
        Number of additional even radial powers.
    """

    def __init__(self, irreps, *, far=False, power=1.0, traces=0):
        super().__init__()
        self.irreps = irreps
        self.far = far
        self.power = power
        self.traces = traces
        self.width = irreps[0].mul
        harmonics = eqx.o3.harmonic_irreps(irreps.lmax)
        instructions = [
            (i, j, k, "uvu", True)
            for i, (_, a) in enumerate(irreps)
            for j, (_, b) in enumerate(harmonics)
            for k, (_, c) in enumerate(irreps)
            if c in a * b
        ]
        tp = o3.TensorProduct(
            irreps,
            harmonics,
            irreps,
            instructions,
            shared_weights=False,
            internal_weights=False,
        )
        self.conv = eqx.o3.O3TensorProductConv(
            tp,
            backend=eqx_backend("conv"),
            normalize=False,
            layout="mul_ir",
        )
        # Each output block selects its own copy of the gated harmonics.
        gated_paths = tuple(
            (path[0], path[1] + ins.i_out * self.conv.edge_dim, *path[2:])
            for path, ins in zip(self.conv.paths, tp.instructions, strict=True)
        )
        self.gated_metadata = repr((gated_paths, self.conv.weight_numel, False))
        self.value = e3nnLinear(irreps, irreps, bias=False)
        self.path_weight = torch.nn.Parameter(
            torch.randn(len(instructions), self.width)
        )
        self.radial = torch.nn.Sequential(
            torchLinear(8 + traces, 64),
            torch.nn.SiLU(),
            torchLinear(64, len(instructions) * self.width),
        )
        self.gate = torch.nn.Sequential(
            torchLinear(1 + (3 if far else 1) * len(irreps), 64),
            torch.nn.SiLU(),
            torchLinear(64, len(irreps)),
        )
        if far:
            one = o3.Irreps([(1, ir) for _, ir in irreps])
            self.query = e3nnLinear(irreps, one, bias=False)
            self.key = e3nnLinear(irreps, one, bias=False)
        self.register_buffer(
            "out_blocks",
            torch.tensor([k for _, _, k, *_ in instructions]),
            persistent=False,
        )
        self.register_buffer("modes", torch.arange(1, 9), persistent=False)

    def forward(
        self,
        node_or_cluster_feats,
        edge_index,
        edge_vector,
        edge_scale,
        num_targets,
        edge_cutoff=None,
        radial_rows=None,
        radial_inverse=None,
    ):
        source, target = edge_index
        u = edge_vector / edge_scale
        r2 = u.square().sum(1, keepdim=True)
        inverse = torch.rsqrt(1 + r2)
        if self.far:
            harmonic_vector, amplitude = eqx.o3.IrregularMultipoleBasis.kernel_inputs(
                u, inverse, self.power
            )
        else:
            harmonic_vector = u * inverse
        distance = r2 / (1 + r2)
        x = distance.to(node_or_cluster_feats.dtype)
        if radial_rows is not None:
            distance = distance.index_select(0, radial_rows)
        basis = radial_basis(distance, self.modes, self.traces, far=self.far).to(
            node_or_cluster_feats.dtype
        )
        radial = self.radial(basis).reshape(
            distance.size(0), len(self.out_blocks), self.width
        )
        norms = block_norms(node_or_cluster_feats, self.irreps)
        invariants = [x, norms[source]]
        if self.far:
            aligned = (
                self.query(node_or_cluster_feats)[target]
                * self.key(node_or_cluster_feats)[source]
            )
            invariant = torch.stack(
                [
                    part.sum(1) / math.sqrt(2 * ir.l + 1)
                    for part, (_, ir) in zip(
                        aligned.split([ir.dim for _, ir in self.irreps], 1), self.irreps
                    )
                ],
                dim=1,
            )
            invariants.extend((norms[target], invariant))
        gate = self.gate(torch.cat(invariants, dim=1)).sigmoid()
        if self.far:
            gate = gate * amplitude.to(gate.dtype)
        if edge_cutoff is not None:
            gate = gate * edge_cutoff[:, None].to(gate.dtype)
        weight = self.path_weight * (1 + radial.tanh())
        values = self.value(node_or_cluster_feats)
        if (
            values.is_cuda
            and self.conv.backend == "cuda"
            and self.width >= 32
            and not torch._C._are_functorch_transforms_active()
        ):
            if self.conv.features_layout is not None:
                values = self.conv.features_layout(values)
            attrs = self.conv.harmonics(harmonic_vector).to(values)
            attrs = (gate[:, :, None] * attrs[:, None, :]).flatten(1)
            result = contraction(
                self.gated_metadata,
                "(((0,1,2,3,4),False,((4,0),)),)",
                source,
                target,
                [
                    values,
                    weight.flatten(1),
                    weight.new_empty(0, self.conv.weight_numel),
                    attrs,
                    values.new_empty(1).expand(num_targets, self.conv.output_dim),
                ],
                pair_index=radial_inverse,
            )[0]
            layout = self.conv.output_layout
            return layout.inverse(result) if layout is not None else result
        if radial_inverse is not None:
            weight = weight.index_select(0, radial_inverse)
        weight = (weight * gate[:, self.out_blocks, None]).flatten(1)
        return self.conv(
            values,
            None,
            weight,
            weight.new_empty(0, self.conv.weight_numel),
            edge_index,
            num_nodes=num_targets,
            vectors=harmonic_vector,
        )


class KelvinResponse(torch.nn.Module):
    """Map multipoles to same-center local fields with a learned diagonal response."""

    def __init__(self, irreps, power=1.0):
        super().__init__()
        self.irreps = irreps
        self.value = e3nnLinear(irreps, irreps, bias=False)
        self.response = torch.nn.Sequential(
            torchLinear(3 + len(irreps), 64),
            torch.nn.SiLU(),
            torchLinear(64, len(irreps)),
        )
        self.register_buffer(
            "powers",
            torch.tensor([2 * ir.l + power for _, ir in irreps], dtype=torch.float64),
            persistent=False,
        )

    def forward(self, moments, radius, square):
        x = (square / (1 + square)).to(moments.dtype)
        inputs = torch.cat(
            (x, x.square(), x.pow(3), block_norms(moments, self.irreps)), dim=1
        )
        gate = self.response(inputs).sigmoid() * radius.pow(-self.powers.to(radius)).to(
            moments.dtype
        )
        return scale_blocks(self.value(moments), self.irreps, gate)


class MultipoleContraction(torch.nn.Module):
    """Form element-independent symmetric products of pooled cluster fields."""

    def __init__(self, irreps, correlation):
        super().__init__()
        angular = o3.Irreps([(1, ir) for _, ir in irreps])
        entries, counts = mace_couplings(
            angular, angular, correlation, identical_inputs=True
        )
        self.product = eqx.o3.UuuSymmetricContraction.from_entries(
            irreps, irreps, entries, sum(counts), backend=eqx_backend("product")
        )
        self.weight = torch.nn.Parameter(
            torch.cat(
                [torch.randn(1, count, irreps[0].mul) / count for count in counts],
                dim=1,
            )
        )
        self.linear = e3nnLinear(irreps, irreps, bias=False)

    def forward(self, fields):
        types = torch.zeros(fields.size(0), device=fields.device, dtype=torch.long)
        product = self.product(fields, self.weight, types)
        return fields + self.linear(product)


class LatentLongRange(torch.nn.Module):
    """Compute a long-range descriptor update and atomic energy by multipole transport.

    Parameters
    ----------
    irreps_in : e3nn.o3.Irreps
        Post-product node representation.
    cutoff : float
        Short-range radius in angstroms.
    num_channel : int
        Channels per multipole degree.
    Lmax : int
        Largest propagated angular degree.
    correlation : int
        Maximum degree of the symmetric polynomial on each cluster.
    num_fidelities : int
        Number of energy heads.
    embedding_channels : int, optional
        Width of the initial scalar embedding used to seed the monopoles.
    powers : sequence of float, optional
        Distinct positive inverse powers. Use (1,) for Coulomb transport or
        (1, 6, 8) for joint Coulomb and dispersion transport.

    Examples
    --------
    >>> import torch
    >>> from e3nn import o3
    >>> from tace.models.multipole import LatentLongRange, multipole_tree
    >>> x = torch.tensor([[0., 0., 0.], [20., 0., 0.]])
    >>> tree = multipole_tree(x, torch.zeros(2, dtype=torch.long), x.new_zeros(1, 3, 3), None, 4.)
    >>> layer = LatentLongRange(o3.Irreps("4x0e"), 4., 4, 1, 2, 1)
    >>> delta, energy = layer(torch.ones(2, 4), tree)
    >>> delta.shape, energy.shape
    (torch.Size([2, 4]), torch.Size([2, 1]))
    """

    def __init__(
        self,
        irreps_in,
        cutoff,
        num_channel,
        Lmax,
        correlation,
        num_fidelities,
        embedding_channels=None,
        *,
        powers=(1,),
    ):
        super().__init__()
        check_multipole_powers(powers)
        self.powers = tuple(powers)
        self.cutoff = cutoff
        self.irreps_in = irreps_in
        irreps = o3.Irreps(
            [(num_channel, ir) for _, ir in eqx.o3.harmonic_irreps(Lmax)]
        )
        self.irreps = irreps
        self.linear_up = e3nnLinear(irreps_in, irreps, bias=False)
        if embedding_channels is not None:
            self.monopole = torchLinear(embedding_channels, num_channel, bias=False)

        def transfer(power=None):
            far = power is not None
            traces = power != 1 if far else any(p != 1 for p in self.powers)
            return MultipoleInteraction(
                irreps,
                far=far,
                power=power if far else 1,
                traces=Lmax // 2 if traces else 0,
            )

        self.p2m = transfer()
        self.m2m = transfer()
        self.m2l = transfer(powers[0])
        self.l2l = transfer()
        self.l2p = transfer()
        self.product = MultipoleContraction(irreps, correlation)
        self.local_kelvin = KelvinResponse(irreps, powers[0])
        self.global_kelvin = KelvinResponse(irreps, powers[0])
        self.extra_kernels = torch.nn.ModuleList(
            torch.nn.ModuleList(
                [transfer(p), KelvinResponse(irreps, p), KelvinResponse(irreps, p)]
            )
            for p in powers[1:]
        )
        self.linear_down = e3nnLinear(irreps, irreps_in, bias=False)
        self.gate = torchLinear(2 * len(irreps), len(irreps))
        self.scalar = next(
            sl for (_, ir), sl in zip(irreps_in, irreps_in.slices()) if ir.is_scalar()
        )
        self.energy = torch.nn.Sequential(
            torchLinear(self.scalar.stop - self.scalar.start, 16, bias=False),
            torch.nn.SiLU(),
            torchLinear(16, num_fidelities, bias=False),
        )
        self.image_gain = torch.nn.Parameter(torch.full((Lmax,), 0.01))
        self.register_buffer(
            "dipole_mask",
            torch.tensor([ir.l == 1 for _, ir in irreps]),
            persistent=False,
        )
        if self.powers != (1,):
            # Gaussian mixture of the inverse powers, t = exp(-y), 0 <= y <= 24.
            nodes, weights = np.polynomial.legendre.leggauss(64)
            y = torch.from_numpy(12 * (nodes + 1))
            exponents = torch.tensor(self.powers, dtype=y.dtype)
            self.register_buffer("mode_rates", y.exp(), persistent=False)
            self.register_buffer(
                "mode_logits", torch.from_numpy(weights).log() + y, persistent=False
            )
            self.register_buffer(
                "mode_ratios",
                (0.5 * y[:, None] * (1 - exponents)).exp(),
                persistent=False,
            )

    def kernels(self):
        return ((self.m2l, self.local_kelvin, self.global_kelvin), *self.extra_kernels)

    def merge_fields(self, fields):
        if len(fields) == 1:
            return fields[0]
        return sum(fields) / math.sqrt(len(fields))

    def mode_filters(self, tree):
        if self.powers == (1,):
            return (tree.mode_cutoff,)
        x = tree.mode_square[:, None].clamp_max(1)
        logits = self.mode_logits.to(x) - x * self.mode_rates.to(x)
        ratios = logits.softmax(dim=1) @ self.mode_ratios.to(x)
        return tuple(
            tree.mode_cutoff if p == 1 else tree.mode_cutoff * ratios[:, i]
            for i, p in enumerate(self.powers)
        )

    def periodic_response(self, leaf_cluster_moments, tree):
        # Each nonzero reciprocal vector represents both signs.
        leaf_cluster_index, mode_index = tree.leaf_cluster_mode_edge_index
        leaf_cluster_mode_edge_phase = tree.leaf_cluster_mode_edge_phase.to(
            leaf_cluster_moments.dtype
        )
        fused = (
            leaf_cluster_moments.is_cuda
            and self.p2m.conv.backend == "cuda"
            and leaf_cluster_moments.dtype in (torch.float32, torch.float64)
            and not torch._C._are_functorch_transforms_active()
        )
        if fused:
            edges = tree.leaf_cluster_mode_edge_index.contiguous()
            mode_density = reciprocal_contract(
                leaf_cluster_moments,
                leaf_cluster_mode_edge_phase,
                edges,
                tree.mode_cutoff.size(0),
                1,
            )
        else:
            mode_density = reduce_rows(
                leaf_cluster_moments[leaf_cluster_index, None]
                * leaf_cluster_mode_edge_phase[:, :, None],
                mode_index,
                tree.mode_cutoff.size(0),
            )
        leaf_cluster_batch = tree.leaf_cluster_root_cluster_edge_index[1]
        # One volume factor cancels replication of the structure factors.
        volume_scale = (
            2 * self.cutoff**3 / tree.graph_volume[leaf_cluster_batch, None]
        ).to(leaf_cluster_moments.dtype)
        gain = torch.nn.functional.pad(self.image_gain, (1, 0)).to(
            leaf_cluster_moments.dtype
        )
        fields = []
        for (_, _, response), window in zip(self.kernels(), self.mode_filters(tree)):
            modes = mode_density * window[:, None, None].to(mode_density)
            if fused:
                field = reciprocal_contract(
                    modes,
                    leaf_cluster_mode_edge_phase,
                    edges,
                    leaf_cluster_moments.size(0),
                    0,
                )
            else:
                field = reduce_rows(
                    (modes[mode_index] * leaf_cluster_mode_edge_phase[:, :, None]).sum(
                        1
                    ),
                    leaf_cluster_index,
                    leaf_cluster_moments.size(0),
                )
            field = field * volume_scale
            fields.append(
                response(
                    field,
                    torch.ones_like(tree.leaf_cluster_radius),
                    torch.zeros_like(tree.leaf_cluster_radius),
                )
                + scale_blocks(field, self.irreps, gain[None, :])
            )
        if 1 not in self.powers:
            return self.merge_fields(fields)
        # Only the Coulomb dipole receives the surface correction.
        cutoff_volume = 4 * math.pi / 3 * self.cutoff**3
        surface_strength = cutoff_volume / (
            tree.graph_volume + tree.num_nodes_per_graph * cutoff_volume
        )
        root_cluster_moment_sum = reduce_rows(
            leaf_cluster_moments, leaf_cluster_batch, tree.num_nodes_per_graph.size(0)
        )
        root_cluster_surface_field = root_cluster_moment_sum * surface_strength[
            :, None
        ].to(leaf_cluster_moments.dtype)
        dipole = self.dipole_mask.to(leaf_cluster_moments.dtype)
        index = self.powers.index(1)
        fields[index] = (
            fields[index]
            + scale_blocks(root_cluster_surface_field, self.irreps, dipole[None, :])[
                leaf_cluster_batch
            ]
            * tree.graph_periodic[leaf_cluster_batch, None]
        )
        return self.merge_fields(fields)

    def forward(self, node_feats, tree: MultipoleTree, node_embedding=None):
        """Return an additive feature update and per-fidelity energy.

        Parameters
        ----------
        node_feats : torch.Tensor
            Node features in spherical storage, shape (N, irreps_in.dim).
        tree : MultipoleTree
            Hierarchy in the same order as the node features.
        node_embedding : torch.Tensor, optional
            Initial scalar features of shape (N, embedding_channels).

        Returns
        -------
        tuple of torch.Tensor
            Descriptor residual of the input shape and energies of shape (N, num_fidelities).
        """
        node_moments = self.linear_up(node_feats)
        if node_embedding is not None:
            node_moments = node_moments + torch.nn.functional.pad(
                self.monopole(node_embedding),
                (0, node_moments.size(1) - self.irreps[0].mul),
            )
        num_nodes = node_moments.size(0)
        num_leaf_clusters = tree.leaf_cluster_radius.size(0)
        num_root_clusters = tree.root_cluster_radius.size(0)
        leaf_cluster_index, root_cluster_index = (
            tree.leaf_cluster_root_cluster_edge_index
        )
        node_leaf_cluster_edge_scale = tree.leaf_cluster_radius[
            tree.node_leaf_cluster_edge_index[1]
        ]
        leaf_cluster_root_cluster_edge_scale = tree.root_cluster_radius[
            root_cluster_index
        ]
        cutoff = tree.leaf_cluster_radius.new_full((), self.cutoff)
        leaf_cluster_moments = self.p2m(
            node_moments,
            tree.node_leaf_cluster_edge_index,
            tree.node_leaf_cluster_edge_vector,
            node_leaf_cluster_edge_scale,
            num_leaf_clusters,
            tree.node_leaf_cluster_edge_weight,
        )
        counts = tree.num_nodes_per_graph[:, None].to(node_moments.dtype)
        root_cluster_moments = (
            self.m2m(
                leaf_cluster_moments,
                tree.leaf_cluster_root_cluster_edge_index,
                tree.leaf_cluster_root_cluster_edge_vector,
                leaf_cluster_root_cluster_edge_scale,
                num_root_clusters,
            )
            / counts
        )
        root_cluster_scale = tree.root_cluster_radius / cutoff
        kernels = self.kernels()
        root_cluster_response = self.merge_fields(
            [
                response(
                    root_cluster_moments,
                    root_cluster_scale,
                    root_cluster_scale.square() - 1,
                )
                for _, _, response in kernels
            ]
        )

        # M2L indexes leaf clusters first, followed by root clusters.
        num_clusters = num_leaf_clusters + num_root_clusters
        leaf_cluster_root_cluster_edge_scaled_distance_sq = (
            tree.leaf_cluster_root_cluster_edge_vector.square().sum(1) / cutoff.square()
        )
        leaf_cluster_root_cluster_edge_cutoff = (
            leaf_cluster_root_cluster_edge_scaled_distance_sq
            / (1 + leaf_cluster_root_cluster_edge_scaled_distance_sq)
        ).square() / tree.num_nodes_per_graph[root_cluster_index]
        cluster_cluster_edge_index = torch.cat(
            (
                tree.leaf_cluster_leaf_cluster_edge_index,
                torch.stack(
                    (leaf_cluster_index, root_cluster_index + num_leaf_clusters)
                ),
            ),
            dim=1,
        )
        cluster_cluster_edge_vector = torch.cat(
            (
                tree.leaf_cluster_leaf_cluster_edge_vector,
                tree.leaf_cluster_root_cluster_edge_vector,
            )
        )
        cluster_cluster_edge_cutoff = torch.cat(
            (
                tree.leaf_cluster_leaf_cluster_edge_cutoff,
                leaf_cluster_root_cluster_edge_cutoff,
            )
        )
        cluster_moments = torch.cat((leaf_cluster_moments, root_cluster_moments))
        cluster_fields = self.merge_fields(
            [
                m2l(
                    cluster_moments,
                    cluster_cluster_edge_index,
                    cluster_cluster_edge_vector,
                    cutoff,
                    num_clusters,
                    cluster_cluster_edge_cutoff,
                    tree.m2l_rows,
                    tree.m2l_inverse,
                )
                for m2l, _, _ in kernels
            ]
        )
        cluster_degree = reduce_rows(
            cluster_cluster_edge_cutoff.square(),
            cluster_cluster_edge_index[1],
            num_clusters,
        )
        cluster_fields = cluster_fields * torch.rsqrt(1 + cluster_degree[:, None]).to(
            node_moments.dtype
        )
        leaf_cluster_fields, root_cluster_fields = cluster_fields.split(
            (num_leaf_clusters, num_root_clusters)
        )

        root_cluster_fields = self.product(root_cluster_response + root_cluster_fields)
        root_cluster_leaf_cluster_edge_index = (
            tree.leaf_cluster_root_cluster_edge_index.flip(0)
        )
        root_cluster_leaf_cluster_edge_vector = (
            -tree.leaf_cluster_root_cluster_edge_vector
        )
        leaf_cluster_from_root_cluster = self.l2l(
            root_cluster_fields,
            root_cluster_leaf_cluster_edge_index,
            root_cluster_leaf_cluster_edge_vector,
            leaf_cluster_root_cluster_edge_scale,
            num_leaf_clusters,
        )
        leaf_cluster_scale = tree.leaf_cluster_radius / cutoff
        leaf_cluster_response = self.merge_fields(
            [
                response(
                    leaf_cluster_moments,
                    leaf_cluster_scale,
                    leaf_cluster_scale.square() - 1,
                )
                for _, response, _ in kernels
            ]
        )
        leaf_cluster_response = leaf_cluster_response * (
            1 - (cutoff / tree.leaf_cluster_radius).square()
        ).to(node_moments.dtype)
        leaf_cluster_fields = self.product(
            leaf_cluster_fields
            + leaf_cluster_from_root_cluster
            + leaf_cluster_response
            + self.periodic_response(leaf_cluster_moments, tree)
        )
        leaf_cluster_node_edge_index = tree.node_leaf_cluster_edge_index.flip(0)
        leaf_cluster_node_edge_vector = -tree.node_leaf_cluster_edge_vector
        node_response = self.l2p(
            leaf_cluster_fields,
            leaf_cluster_node_edge_index,
            leaf_cluster_node_edge_vector,
            node_leaf_cluster_edge_scale,
            num_nodes,
            tree.node_leaf_cluster_edge_weight,
        )
        node_gate = self.gate(
            torch.cat(
                (
                    block_norms(node_moments, self.irreps),
                    block_norms(node_response, self.irreps),
                ),
                1,
            )
        )
        node_update = self.linear_down(
            scale_blocks(node_response, self.irreps, node_gate.sigmoid())
        )
        node_active = (
            tree.num_nodes_per_graph[tree.node_batch] > 1
        ) | tree.graph_periodic[tree.node_batch]
        node_update = node_update * node_active[:, None]
        node_energy = self.energy(node_update[:, self.scalar])
        return node_update, node_energy


class MultipoleLayers(torch.nn.ModuleDict):
    """Apply latent long-range updates after selected products using a shared tree."""

    def __init__(self, representation, llr, cutoff, Lmax, num_fidelities):
        super().__init__()
        self.cutoff = cutoff
        for i in llr["layers"]:
            self[str(i)] = LatentLongRange(
                representation.irreps_outs[i],
                cutoff,
                llr["num_channel"] or representation.interactions[i].num_hidden_channel,
                Lmax,
                llr["correlation"],
                num_fidelities,
                embedding_channels=representation.num_channel,
                powers=llr["powers"],
            )

    def tree(self, data, lattice):
        return multipole_tree(
            data["positions"],
            data["batch"],
            lattice,
            data.get("pbc"),
            self.cutoff,
            data,
        )

    def forward(self, layer, nodes, tree, embedding, graph, extra):
        key = str(layer)
        if key not in self:
            return nodes
        update, energy = self[key](nodes, tree, embedding)
        selected = energy[graph.num_atoms_arange, graph.node_fidelity].double()
        extra["llr_energy"] = extra.get("llr_energy", 0) + selected
        return nodes + update
