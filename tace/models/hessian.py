################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

"""Direct Hessian geometry, acoustic sum rule and conservative curvature.

References
----------
* Hutchinson (1989), stochastic trace estimation with random signs.
  https://doi.org/10.1080/03610918908812806
* Pearlmutter (1994), Fast Exact Multiplication by the Hessian.
  https://doi.org/10.1162/neco.1994.6.1.147
* Burger et al. (2026), HIP: Hessian Interatomic Potentials without derivatives.
  https://doi.org/10.1038/s43588-026-01066-x
* Rodriguez et al. (2026), Projected Hessian Learning.
  https://doi.org/10.1088/2632-2153/aeac9b
* Yin et al. (2026), Hessian-informed training with stochastic projections.
  https://arxiv.org/abs/2603.25373
* Koker et al. (2026), PFT: Phonon Fine-tuning for Machine Learned Interatomic Potentials.
  https://proceedings.mlr.press/v306/koker26a.html
* Burger et al. (2026), Scaling Hessian Interatomic Potentials via Self-Distillation.
  https://arxiv.org/abs/2612.36853
"""

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from tace.dataset.neighbors import get_neighborhood
from tace.dataset.quantity import PROPERTIES, STATE_FIELDS, hessian_pair_indices


class AcousticSumRule(torch.nn.Module):
    """Remove the three rigid translations from a symmetric Cartesian Hessian."""

    def forward(
        self, hessian: torch.Tensor, data: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Project the Hessian independently for each structure.

        Parameters
        ----------
        hessian : torch.Tensor
            Symmetric blocks in eV/Å², shaped ``(..., N, N, 3, 3)``, or
            ``(sum_g N_g**2, 3, 3)`` in row-major atom-pair order with ``data``.
        data : dict of torch.Tensor, optional
            Packed graph metadata: atom offsets ``ptr``, node-to-graph indices
            ``batch``, and ordered atom pairs ``direct_hessian_pair_index``.

        Returns
        -------
        torch.Tensor
            Blocks of the same shape, with zero sums along both atom axes.
        """
        if data is None or statically_known_true(data["ptr"].numel() == 2):
            blocks = hessian
            if data is not None:
                n = data["batch"].numel()
                blocks = hessian.reshape(n, n, 3, 3)
            rows = blocks.mean(dim=-3)
            offset = rows - 0.5 * rows.mean(dim=-3, keepdim=True)
            return (
                blocks - (offset.unsqueeze(-3) + offset.mT.unsqueeze(-4))
            ).reshape_as(hessian)

        ptr, batch = data["ptr"], data["batch"]
        source, target = data["direct_hessian_pair_index"]
        counts = (ptr[1:] - ptr[:-1])[batch].to(hessian.dtype).view(-1, 1, 1)
        rows = (
            hessian.new_zeros((batch.numel(), 3, 3)).index_add_(0, source, hessian)
            / counts
        )
        totals = hessian.new_zeros((ptr.numel() - 1, 3, 3)).index_add_(0, batch, rows)
        # For symmetric H the column means are the transposes of the row means.
        offset = rows - 0.5 * totals[batch] / counts
        return hessian - (offset[source] + offset[target].mT)


def _uniform_pair_index(num_graphs, width, device):
    nodes = torch.arange(num_graphs * width, device=device).view(num_graphs, width)
    columns = nodes[:, None, :].expand(-1, width, -1)
    return torch.stack((columns.transpose(1, 2), columns)).reshape(2, -1)


def _molecular_hessian_pairs(positions, ptr, cutoff):
    size = positions.size(0)
    graphs = ptr.numel() - 1
    width = size // graphs
    uniform = graphs == 1 or (size % graphs == 0 and bool((ptr.diff() == width).all()))
    xyz = positions.to(torch.float64)
    tile = 131072  # Two FP64 coordinate gathers per CUDA tile: 6 MiB.
    if size * size > 4 * tile and (not uniform or xyz.is_cuda):
        bounds = range(0, size + 1, width) if uniform else ptr.tolist()
        sizes = [b - a for a, b in zip(bounds, bounds[1:])]
        total = sum(n * n for n in sizes)
        if total > 4 * tile:
            pairs = torch.empty((2, total), device=ptr.device, dtype=torch.long)
            mask = torch.empty(total, device=ptr.device, dtype=torch.bool)
            offset = 0
            for start, n in zip(bounds, sizes):
                end = offset + n * n
                indices = torch.arange(start, start + n, device=ptr.device)
                block = pairs[:, offset:end].view(2, n, n)
                block[0].copy_(indices[:, None])
                block[1].copy_(indices)
                if not xyz.is_cuda:
                    x = xyz[start : start + n]
                    keep = (
                        torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
                        < cutoff
                    )
                    mask[offset:end].copy_(keep.fill_diagonal_(False).reshape(-1))
                offset = end
            if xyz.is_cuda:
                for block, keep in zip(pairs.split(tile, 1), mask.split(tile)):
                    source, target = block
                    delta = xyz.index_select(0, target).sub_(
                        xyz.index_select(0, source)
                    )
                    keep.copy_(
                        (source != target)
                        & (torch.linalg.vector_norm(delta, dim=-1) < cutoff)
                    )
            return pairs, mask.nonzero().flatten()
    if uniform:
        pairs = _uniform_pair_index(graphs, width, ptr.device)
        x = xyz.view(graphs, width, 3)
        distances = torch.cdist(
            x, x, compute_mode="donot_use_mm_for_euclid_dist"
        ).reshape(-1)
    else:
        pairs = hessian_pair_indices(ptr)
        distances = torch.linalg.vector_norm(xyz[pairs[1]] - xyz[pairs[0]], dim=-1)
    return pairs, torch.nonzero((pairs[0] != pairs[1]) & (distances < cutoff)).flatten()


def prepare_direct_hessian_inputs(data, cutoff):
    """Prepare atom pairs and periodic neighbors for a Hessian readout.

    Parameters
    ----------
    data : dict or tace.dataset.graph.GraphBatch
        Graph inputs.
    cutoff : float or torch.Tensor
        Hessian interaction cutoff in angstroms.

    Returns
    -------
    dict
        A copy with all ordered pairs, edge-to-pair indices and lattice shifts.
        Neighbor selection uses detached geometry. Periodic images of an atom
        pair share one output index; diagonal blocks use the node readout.
    """
    data = dict(data.items())
    positions = data["positions"].detach()
    ptr = data["ptr"]
    pbc = data.get("pbc")
    if pbc is None or not pbc.any():
        pair_index, rows = _molecular_hessian_pairs(positions, ptr, cutoff)
        data["direct_hessian_pair_index"] = pair_index
        data["direct_hessian_edge_pairs"] = rows
        data["direct_hessian_edge_shifts"] = positions.new_zeros((rows.numel(), 3))
        return data

    data["direct_hessian_pair_index"] = (
        _uniform_pair_index(1, positions.size(0), ptr.device)
        if ptr.numel() == 2
        else hessian_pair_indices(ptr)
    )
    positions = positions.cpu().numpy()
    lattice = data["lattice"].detach().cpu().numpy()
    ptr = ptr.tolist()
    pbc = pbc.detach().cpu().numpy()
    cutoff = float(cutoff)
    pairs, shifts = [], []
    offset = 0
    for graph, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:])):
        edge_index, edge_shifts, _, _ = get_neighborhood(
            positions[start:stop], cutoff, pbc[graph], lattice[graph]
        )
        source, target = edge_index
        keep = source != target
        count = stop - start
        pairs.append(torch.as_tensor(offset + source[keep] * count + target[keep]))
        shifts.append(torch.as_tensor(edge_shifts[keep]))
        offset += count * count
    data["direct_hessian_edge_pairs"] = torch.cat(pairs).to(data["ptr"])
    data["direct_hessian_edge_shifts"] = torch.cat(shifts).to(data["positions"])
    return data


# Conservative Hessians from force derivatives.


def check_finite_difference(config, displacement):
    """The two displacements must evaluate the same deterministic potential."""
    if displacement is not None and (config.get("dropout") or {}).get(
        "stochastic_depth", 0
    ):
        raise ValueError(
            "Finite-difference Hessian training requires dropout.stochastic_depth=0."
        )


def hessian_subgraph(model, data, prefix="hessian"):
    """Select complete structures, including their original periodic edges."""
    graphs, nodes, edges = (
        data[f"{prefix}_{key}"] for key in ("graphs", "nodes", "edges")
    )
    sizes = data["ptr"].diff()[graphs]
    ptr = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))
    batch = torch.arange(len(graphs), device=graphs.device).repeat_interleave(
        sizes, output_size=len(nodes)
    )
    offsets = data["ptr"].clone()
    offsets[graphs] -= ptr[:-1]
    edge_index = data["edge_index"][:, edges]
    sub = {
        "ptr": ptr,
        "batch": batch,
        "edge_index": edge_index - offsets[data["batch"][edge_index[0]]],
        "edge_shifts": data["edge_shifts"][edges],
        "num_nodes": len(nodes),
    }
    for name in ("positions", "node_type", "atomic_numbers", "num_neighbors", "fixed"):
        if name in data:
            sub[name] = data[name][nodes]
    for name in ("pbc", "lattice", "fidelity_idx", *STATE_FIELDS):
        if name in data:
            sub[name] = data[name][graphs]
    for name in model.get_embedding_property():
        index = nodes if PROPERTIES[name]["scope"] == "per-atom" else graphs
        sub[name] = data[name][index]
    return model.prepare_property_data(sub)


def mixed_hessian(model, data, evaluate):
    """Reuse the labeled forward for both E/F/S and curvature, preserving batch order."""
    labeled = hessian_subgraph(model, data)
    if "hvp_directions" in data:
        labeled["hvp_directions"] = data["hvp_directions"]
    out = evaluate(labeled)
    replay = evaluate(hessian_subgraph(model, data, "replay"), curvature=False)

    def join(a, b, scope):
        value = a.new_empty((a.size(0) + b.size(0), *a.shape[1:]))
        value.index_copy_(0, data[f"hessian_{scope}"], a)
        return value.index_copy_(0, data[f"replay_{scope}"], b)

    for key in (
        "energy",
        "stress",
        "virials",
        "forces",
        "node_energy",
        "scalar_descriptor",
    ):
        if out.get(key) is not None:
            scope = "graphs" if key in ("energy", "stress", "virials") else "nodes"
            out[key] = join(out[key], replay[key], scope)
    if out.get("descriptors") is not None:
        out["descriptors"] = [
            join(a, b, "nodes")
            for a, b in zip(out["descriptors"], replay["descriptors"])
        ]
    return out


def force_at(model, data, positions, *, create_graph):
    """Differentiate only the energy on a fixed neighbor list."""
    displaced = dict(data, positions=positions.requires_grad_(True))
    graph = model.prepare_graph(displaced)
    energy = model.readout_fn(displaced, graph)["energy"]
    grad = torch.autograd.grad(
        energy.sum(), positions, create_graph=create_graph, allow_unused=True
    )[0]
    return -grad if grad is not None else positions * 0


def conservative_hessian(model, data, forces, positions, energy):
    """Compute curvature only where labels exist; keep dense inference unchanged."""
    probes = data.get("hvp_directions")
    if "hessian_graphs" in data:
        if not data["hessian_graphs"].numel():
            # A rank with no labels must still participate in the gradient reduction.
            width = 3 if probes is None else probes.shape[-1]
            return energy.reshape(-1)[:0].reshape(0, 3, width)
        geometry = hessian_subgraph(model, data)
        positions = geometry["positions"].detach()
        if "hvp_displacement" not in data:
            forces = force_at(model, geometry, positions, create_graph=True)
    else:
        geometry = data
    if probes is None:
        return packed_hessian(
            forces,
            positions,
            geometry["ptr"],
            create_graph=model.training,
            consume=data.get("_hessian_consumer"),
        )
    if "hvp_displacement" not in data:
        return hessian_products(
            forces, positions, probes.movedim(-1, 0), create_graph=model.training
        ).movedim(0, -1)

    return finite_difference_products(
        model,
        geometry,
        probes,
        data["hvp_displacement"],
        lambda batch: force_at(
            model, batch, batch["positions"], create_graph=model.training
        ),
    )


def finite_difference_products(model, data, probes, displacement, forces):
    """Evaluate the two signs together on identical, disconnected copies of the graph."""
    origin = data["positions"].detach()
    n = len(origin)
    ptr, batch, edges = data["ptr"], data["batch"], data["edge_index"]
    pair = {
        "num_nodes": 2 * n,
        "ptr": torch.cat((ptr, ptr[1:] + n)),
        "batch": torch.cat((batch, batch + ptr.numel() - 1)),
        "edge_index": torch.cat((edges, edges + n), dim=1),
    }
    fields = {
        "node_type",
        "atomic_numbers",
        "num_neighbors",
        "fixed",
        "edge_shifts",
        "lattice",
        "pbc",
        "fidelity_idx",
        *STATE_FIELDS,
        *model.get_embedding_property(),
    }
    for name in fields:
        if data.get(name) is not None:
            pair[name] = torch.cat((data[name], data[name]))
    pair["positions"] = torch.cat((origin, origin))
    pair = model.prepare_property_data(pair)
    products = []
    for direction in probes.unbind(-1):
        offset = displacement * direction
        positions = torch.cat((origin - offset, origin + offset))
        minus, plus = forces(dict(pair, positions=positions)).chunk(2)
        products.append((minus - plus) / (2 * displacement))
    return torch.stack(products, dim=-1)


def hessian_products(forces, positions, probes, *, create_graph=False):
    """Apply the energy Hessian to Cartesian directions of shape (K, N, 3)."""
    if probes.ndim != 3 or probes.shape[1:] != positions.shape or not len(probes):
        raise ValueError("Expected nonempty Hessian probes of shape (K, N, 3).")
    if not forces.requires_grad:
        return positions.expand_as(probes) * 0

    def product(probe):
        gradient = torch.autograd.grad(
            forces,
            positions,
            -probe,
            retain_graph=True,
            create_graph=create_graph,
            allow_unused=True,
        )[0]
        return gradient if gradient is not None else positions * 0

    if len(probes) == 1:
        return product(probes[0]).unsqueeze(0)
    if positions.is_cuda:
        # The CUDA adjoints already batch structures. Vmapping the probe axis
        # also replicates their saved edge and parameter workspaces.
        return torch.stack([product(probe) for probe in probes])
    try:
        return torch.vmap(product)(probes)
    except RuntimeError as error:
        # Custom adjoints without a batching rule can still evaluate one direction.
        if not any(
            key in str(error).lower()
            for key in ("vmap", "batchedtensor", "batching rule")
        ):
            raise
        return torch.stack([product(probe) for probe in probes])


def packed_hessian(forces, positions, ptr, *, create_graph=False, consume=None):
    """Differentiate independent structures in parallel, in atom-pair order."""

    def apply(probes):
        return hessian_products(forces, positions, probes, create_graph=create_graph)

    if consume is not None and not create_graph and getattr(consume, "replay", False):
        from tace.execution.replay import replay_hessian

        apply = replay_hessian(apply, positions)
    return assemble_hessian(positions, ptr, apply, consume=consume)


def assemble_hessian(positions, ptr, apply, *, consume=None):
    """Stream complete atom rows to a reducer, or pack them for prediction."""
    sizes = ptr.diff().tolist()
    # Each row probes the same local Cartesian index in every graph. Cross-graph
    # derivatives vanish, so this costs 3 max(N_g) rather than 3 sum(N_g) VJPs.
    maximum = max(sizes)
    local = torch.arange(len(positions), device=positions.device)
    if len(sizes) > 1:
        local = local - ptr[:-1].repeat_interleave(
            ptr.diff(), output_size=len(positions)
        )
    coordinates = local[:, None] * 3 + torch.arange(3, device=positions.device)
    blocks = [[] for _ in sizes] if consume is None else None
    for start in range(0, maximum, 4):
        rows = torch.arange(
            3 * start, 3 * min(start + 4, maximum), device=positions.device
        )
        probes = (rows[:, None, None] == coordinates).to(positions.dtype)
        values = apply(probes)
        offset = 0
        for i, (n, part) in enumerate(zip(sizes, values.split(sizes, dim=1))):
            if n > start:
                part = part[: 3 * (n - start)].reshape(-1, 3, n, 3)
                rows = part.transpose(1, 2)
                if consume is None:
                    blocks[i].append(rows.reshape(-1, 3, 3))
                else:
                    consume(i, offset, start, rows)
            offset += n * n
    if consume is not None:
        return None
    return torch.cat([part for graph in blocks for part in graph])


def compiled_hessian(data, evaluate):
    """Use the same directional graph for exported projections and dense Hessians."""
    result = {}
    positions, ptr = data["positions"], data["ptr"]
    probes = data.get("hvp_directions")
    nodes = data.get("hessian_nodes")
    if nodes is not None:
        # A fixed-shape package must keep the replay structures in the graph.
        if not len(nodes):
            result = evaluate(dict(data, hvp_direction=torch.zeros_like(positions)))
            result.pop("hvp")
            if probes is None:
                result["hessian"] = positions.new_empty(0, 3, 3)
            else:
                result["hvp"] = torch.empty_like(probes)
            return result
        sizes = ptr.diff()[data["hessian_graphs"]]
        ptr = torch.cat((ptr.new_zeros(1), sizes.cumsum(0)))

    def apply(directions):
        outputs = []
        for direction in directions.unbind(0):
            direction = direction.to(positions)
            if nodes is not None:
                direction = torch.zeros_like(positions).index_copy_(0, nodes, direction)
            values = evaluate(dict(data, hvp_direction=direction.contiguous()))
            response = values.pop("hvp")
            outputs.append(response if nodes is None else response[nodes])
            if not result:
                result.update(values)
        return torch.stack(outputs)

    if probes is not None:
        result["hvp"] = apply(probes.movedim(-1, 0)).movedim(0, -1)
        result["hessian"] = None
    else:
        result["hessian"] = assemble_hessian(
            positions if nodes is None else positions[nodes], ptr, apply
        )
    return result
