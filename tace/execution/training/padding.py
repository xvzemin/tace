################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Bounded graph shapes with exactly masked dummy atoms for E/F/S training.

The real ``ptr`` and graph labels are retained. Dummy atoms have no connection
to real atoms, contribute no energy, and are excluded from force-loss counts.
This module is specific to the validated energy/force/stress contract.
"""

from bisect import bisect_left

import torch

from tace.models.spherical.tace import SphericalTACE


def polar_storage(readout):
    """Estimate joint E/F/S activation bytes per node and directed edge."""
    representation = readout.representation
    # Per-layer FP32 peaks at L=4, scaled by the number of angular components.
    scale = (readout.model_config["Lmax"] + 1) ** 2 / 25
    nodes = sum(
        max(layer.num_channel, layer.num_hidden_channel)
        for layer in representation.products
    )
    edges = sum(layer.num_hidden_channel for layer in representation.interactions)
    return (8 << 10) * nodes * scale, 384 * edges * scale


class PaddedSphericalTACE(SphericalTACE):
    """Mask dummy energies before differentiating for forces and stress."""

    def readout_fn(self, data, graph, representation, edge_features):
        result = super().readout_fn(data, graph, representation, edge_features)
        valid = (
            torch.arange(data["positions"].shape[0], device=data["positions"].device)
            < data["ptr"][-1]
        )
        node_energy = torch.where(valid, result["node_energy"], 0)
        result["node_energy"] = node_energy
        result["energy"] = node_energy.new_zeros((data["ptr"].numel() - 1,)).index_add(
            0, data["batch"], node_energy
        )
        for key in ("les_energy", "polar_energy"):
            if result.get(key) is not None:
                result["energy"] = result["energy"] + result[key]
        return result


def enable_padded_readout(readout):
    """Change only the copied readout's execution; retain all parameters."""
    if set(readout.target_property) not in (
        {"energy", "forces"}, {"energy", "forces", "stress"}
    ):
        raise ValueError("Padded training requires energy and forces, optionally stress")
    if type(readout) is not SphericalTACE:
        raise TypeError("Padded execution requires the validated SphericalTACE readout")
    readout.__class__ = PaddedSphericalTACE
    readout.oam_xl_padded_batches = True


def block_slice(value, start, stop):
    # Avoid specializing compiled graphs to a slice's parent tensor.
    part = value[start:stop]
    return part if part.requires_grad else part.detach()


def graph_blocks(batch, parts, storage):
    """Slice packed E/F/S inputs at graph boundaries, retaining global loss counts."""
    ptr = batch["ptr"]
    graphs = ptr.numel() - 1
    if parts <= 1 or graphs <= 1:
        yield batch
        return
    edge_graph = batch["batch"][batch["edge_index"][1]]
    edges = torch.searchsorted(edge_graph, torch.arange(graphs + 1, device=ptr.device))
    offsets = torch.stack((ptr, edges), 1).tolist()
    node_bytes, edge_bytes = storage
    work = [n * node_bytes + e * edge_bytes for n, e in offsets]
    parts = min(graphs, parts)
    start = 0
    for step in range(1, parts + 1):
        stop = bisect_left(work, work[-1] * step / parts)
        stop = min(max(start + 1, stop), graphs - (parts - step))
        if step == parts:
            stop = graphs
        n, e = offsets[start]
        end, last = offsets[stop]
        block = {}
        for key, value in batch.items():
            if key == "ptr":
                block[key] = value[start : stop + 1] - n
            elif key == "batch":
                block[key] = value[n:end] - start
            elif key == "edge_index":
                block[key] = value[:, e:last] - n
            elif key == "edge_shifts":
                block[key] = block_slice(value, e, last)
            elif key in {
                "positions",
                "forces",
                "node_type",
                "atomic_numbers",
                "num_neighbors",
            }:
                block[key] = block_slice(value, n, end)
            elif key == "num_nodes":
                block[key] = end - n
            elif torch.is_tensor(value) and value.ndim:
                block[key] = block_slice(value, start, stop)
            else:
                block[key] = value
        yield block
        start = stop


def pad_batch(batch, node_multiple, edge_multiple, *, cutoff=6.0):
    """Round a batch's capacities without changing its physical graphs.

    At least 32 dummy atoms distribute the dummy edges and prevent a single
    exceptionally long CSR row. Dummy edges join disjoint atom pairs beyond
    ``cutoff``, independent of the physical cells.
    """
    if node_multiple < 1 or edge_multiple < 1:
        raise ValueError("Padding multiples must be positive")
    nodes, edges = batch["positions"].shape[0], batch["edge_index"].shape[1]
    padded_nodes = ((nodes + 32 + node_multiple - 1) // node_multiple) * node_multiple
    padded_edges = ((edges + edge_multiple - 1) // edge_multiple) * edge_multiple
    extra_nodes, extra_edges = padded_nodes - nodes, padded_edges - edges
    result = dict(batch)
    for key in (
        "edge_pair_rows",
        "edge_pair_inverse",
        "oam_radial_representatives",
        "oam_radial_map",
    ):
        result.pop(key, None)
    node_keys = {
        "atomic_numbers",
        "positions",
        "node_type",
        "num_neighbors",
        "forces",
        "batch",
    }
    for key in node_keys & batch.keys():
        value = batch[key]
        if value.shape[0] != nodes:
            raise ValueError(f"Unexpected node field shape: {key}")
        extra = value.new_zeros((extra_nodes, *value.shape[1:]))
        if key in {"atomic_numbers", "node_type", "batch"}:
            extra[:] = value[-1]
        elif key == "positions" and extra_edges:
            extra[1::2, 0] = cutoff + 1.0
        result[key] = torch.cat((value, extra))
    # Keep complete pairs even when the number of padding atoms is odd.
    dummy = torch.arange(extra_edges, device=batch["edge_index"].device) % (
        extra_nodes // 2 * 2
    )
    result["edge_index"] = torch.cat(
        (batch["edge_index"], torch.stack((dummy, dummy ^ 1)) + nodes), dim=1
    )
    shifts = batch["edge_shifts"].new_zeros((extra_edges, 3))
    result["edge_shifts"] = torch.cat((batch["edge_shifts"], shifts))
    result["num_nodes"] = padded_nodes
    return result


def padded_force_loss(loss):
    """Exclude trailing padding from the per-atom L2 force loss."""
    if "l2mae_forces" not in loss.loss_function_name:
        raise ValueError("Padding requires the original L2MAE force objective")
    for name, kwargs in zip(
        loss.loss_function_name, loss.loss_function_kwargs, strict=True
    ):
        if name == "l2mae_forces":
            kwargs["padded"] = True
    return loss
