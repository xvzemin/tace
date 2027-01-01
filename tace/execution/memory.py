################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""CUDA workspace admission for independent short-range potentials."""

import logging
from contextvars import ContextVar

import torch

from tace.dataset.quantity import STATE_FIELDS

STREAM_RADIAL = ContextVar("stream_radial", default=False)


def memory_first():
    """Whether the current operation is using the compact radial schedule."""
    return not torch.compiler.is_compiling() and STREAM_RADIAL.get()


def device_memory(device):
    """Account for reusable allocator blocks and the process allocation limit."""
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if fraction is not None and device.type == "cuda":
        total = int(total * fraction(device))
    return min(free, total - reserved), total


def available_bytes(device):
    """Return usable capacity including inactive allocator blocks."""
    free, _ = device_memory(device)
    return max(
        0,
        free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device),
    )


def is_cuda_allocation_error(error):
    """Return whether a CUDA operation failed to allocate memory."""
    return isinstance(error, torch.OutOfMemoryError) or any(
        message in str(error).lower()
        for message in (
            "cuda out of memory",
            "cuda error: out of memory",
            "cudaerrormemoryallocation",
            "cublas_status_alloc_failed",
        )
    )


class ActivationBudget:
    """Keep layer tapes only while the active reverse tile still fits."""

    def __init__(self, device, bytes_per_edge):
        self.device = device
        self.limit = torch.cuda.memory_allocated(device) + available_bytes(device) // 2
        self.bytes_per_edge = bytes_per_edge

    def can_save(self, tile):
        self.before = torch.cuda.memory_allocated(self.device)
        return self.before + self.bytes_per_edge * len(tile[4]) < self.limit

    def record(self, tile):
        used = torch.cuda.memory_allocated(self.device) - self.before
        self.bytes_per_edge = max(self.bytes_per_edge, used // max(1, len(tile[4])))


class Workspace:
    """Cache a node/edge workspace envelope for one device and derivative order."""

    def __init__(
        self, device, training, node_bytes, edge_bytes, fixed_bytes=0, *, dtype=None
    ):
        self.device = device
        self.dtype = dtype
        self.training = training
        self.node = node_bytes
        self.edge = edge_bytes
        self.fixed = fixed_bytes
        self.limit = 0
        self.checked = 0
        self.remaining = 0

    def cost(self, n, e):
        return self.node * n + self.edge * e

    def budget(self, n, e):
        size = self.cost(n, e)
        if size <= self.checked and self.remaining:
            self.remaining -= 1
            return self.limit if size > self.limit else 0
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            return 0
        if size:
            constrained = self.checked > self.limit
            available = available_bytes(self.device)
            usable = available - min(available // 16, 512 << 20) - self.fixed
            self.limit = max(1, usable)
            # Sample external memory pressure infrequently on repeated shapes.
            self.remaining = 255
            self.checked = max(size + size // 8, min(self.limit, 2 * size))
            if size > self.limit and not constrained:
                logging.info(
                    "CUDA %s: bounded workspace for %d nodes, %d edges (%.0f MiB available).",
                    "training" if self.training else "inference",
                    n,
                    e,
                    available / 2**20,
                )
        return self.limit if size > self.limit else 0


def workspace_costs(model, training):
    """Estimate bytes per node, per edge and the fixed derivative workspace."""
    from .released import RELEASES, program

    name = getattr(getattr(model, "execution_plan", None), "schedule", None)
    scale = 2 if model.get_model_dtype() == torch.float64 else 1
    if name in RELEASES:
        return tuple(scale * n for n in program(name).WORKSPACE[training])
    rep = getattr(getattr(model, "readout_fn", None), "representation", None)
    layers = len(getattr(rep, "interactions", ()))
    if not layers:
        return None
    if (
        training
        and getattr(model.readout_fn, "oam_xl_gradient_schedule", None) == "fused"
    ):
        # The joint force backward retains product and convolution intermediates
        # at their own widths, not at the residual width.
        nodes = sum(p.num_hidden_channel for p in rep.products)
        edges = sum(i.num_hidden_channel for i in rep.interactions)
        return scale * 3072 * nodes, scale * 768 * edges, 0
    lanes = getattr(rep, "num_channel", 64) * layers * (3 if training else 1)
    return scale * 256 * lanes, scale * 32 * lanes, 0


def workspace(model, data):
    """Return the plan and a nonzero budget only for a constrained CUDA batch."""
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return None, 0
    positions = data.get("positions")
    if (
        positions is None
        or not positions.is_cuda
        or torch.version.hip
        or getattr(model, "lmp", False)
        or "edge_index" not in data
        or "ptr" not in data
    ):
        return None, 0
    training = model.training
    device = positions.device
    plan = getattr(model, "_workspace", None)
    if (
        plan is None
        or plan.training != training
        or plan.device != device
        or plan.dtype != model.get_model_dtype()
    ):
        if (
            type(positions) is not torch.Tensor
            or torch.cuda.is_current_stream_capturing()
        ):
            return None, 0
        if (
            not hasattr(model, "get_target_property")
            or not set(model.get_target_property()) <= {"energy", "forces", "stress"}
            or not set(model.get_embedding_property()).issubset(STATE_FIELDS)
        ):
            return None, 0
        costs = workspace_costs(model, training)
        if not costs:
            return None, 0
        plan = model._workspace = Workspace(
            device, training, *costs, dtype=model.get_model_dtype()
        )
    n, e = positions.shape[0], data["edge_index"].shape[1]
    budget = plan.budget(n, e)
    if budget and (
        type(positions) is not torch.Tensor or torch.cuda.is_current_stream_capturing()
    ):
        return None, 0
    return plan, budget


def batches(data, plan, budget, *, labels=False):
    """Partition complete graphs without changing their order or dropping edges."""
    ptr = data["ptr"]
    if ptr.numel() <= 2:
        yield data
        return
    index = data["edge_index"]
    edge_graph = data["batch"][index[1]]
    count = ptr.numel() - 1
    counts = torch.bincount(edge_graph, minlength=count).tolist()
    order = torch.argsort(edge_graph, stable=True)
    cursor = 0
    offsets = ptr.tolist()
    start = 0
    while start < count:
        stop = start + 1
        edges = counts[start]
        while stop < count:
            nodes = offsets[stop + 1] - offsets[start]
            if plan.cost(nodes, edges + counts[stop]) > budget:
                break
            edges += counts[stop]
            stop += 1
        first = offsets[start]
        nodes = slice(first, offsets[stop])
        selected = order[cursor : cursor + edges]
        cursor += edges
        part = {
            "batch": data["batch"][nodes] - start,
            "ptr": ptr[start : stop + 1] - first,
            "positions": data["positions"][nodes],
            "edge_index": index.index_select(1, selected) - first,
            "edge_shifts": data["edge_shifts"].index_select(0, selected),
        }
        for key in ("node_type", "atomic_numbers", "energy_owner"):
            if data.get(key) is not None:
                part[key] = data[key][nodes]
        for key in ("lattice", "pbc", "fidelity_idx", *STATE_FIELDS):
            if data.get(key) is not None:
                part[key] = data[key][start:stop]
        if labels:
            for key, value in data.items():
                if key.startswith(("_loss_", "_valid_")):
                    part[key] = value
                elif key in ("forces", "fixed", "num_neighbors"):
                    part[key] = value[nodes]
                elif key in (
                    "energy",
                    "stress",
                    "entropy",
                    "source_idx",
                ) or key.endswith("_weight"):
                    part[key] = value[start:stop]
        if "edge_pair_rows" in data:
            from tace.models.utils import prepare_edge_pairs

            prepare_edge_pairs(part)
        yield part
        start = stop


def concatenate(outputs):
    """Restore graph and node outputs before evaluating a single batch loss."""
    if len(outputs) == 1:
        return outputs[0]

    def combine(values):
        first = values[0]
        if first is None:
            return None
        if isinstance(first, (list, tuple)):
            return type(first)(torch.cat(parts) for parts in zip(*values, strict=True))
        return torch.cat(values)

    return {key: combine([out[key] for out in outputs]) for key in outputs[0]}


def tiled_readout(model, data, graph, tile_size):
    """Evaluate all incoming edges per receiver, sharing node states across tiles."""
    from torch.utils.checkpoint import checkpoint

    name = model.execution_plan.schedule
    if name == "tace_7m":
        from .fusion.mixture.receiver import SevenReceiverTiles as Receiver
    elif name == "tace_l":
        from .fusion.quadratic.tiles import ReceiverTiles as Receiver
    else:
        from .fusion.rotary.receiver import RRAReceiver as Receiver

    receiver = Receiver(model, tile_size)
    frozen = getattr(model, "_frozen_force_model", False)
    if frozen and name == "tace_7m":
        receiver.prepare_inference()
        receiver.enable_capacity_tiles()
        if receiver.capacity_limit:
            receiver.capacity_limit = min(tile_size, receiver.capacity_limit)
    tiles = receiver.plan(graph.node_type, data["edge_index"])
    if frozen and receiver.geometry_bytes_per_edge:
        receiver.cache_geometry(
            tiles,
            graph.edge_vector,
            available_bytes(graph.edge_vector.device) // 4,
            checkpointed=True,
        )

    def update(i, tile, previous, vectors):
        local, nodes, edges = tile[:3]
        xs = previous[nodes] if i else None
        xc = previous[local] if i else None
        token = STREAM_RADIAL.set(True)
        try:
            return receiver.layer(i, tile, vectors[edges], xs, xc)[0]
        finally:
            STREAM_RADIAL.reset(token)

    descriptors = []
    previous = None
    for i in range(len(receiver.rep.interactions)):
        previous = torch.cat(
            [
                checkpoint(
                    update, i, tile, previous, graph.edge_vector, use_reentrant=False
                )
                for tile in tiles
            ]
        )
        descriptors.append(previous)
    rep = dict(descriptors=descriptors, magnetic_radial_basis=None)
    return model.readout_fn.readout_fn(data, graph, rep, None) | rep


def compact_forward(model, data, plan, budget):
    """Recompute training chunks without stepping the optimizer or changing the loss."""
    from torch.utils.checkpoint import checkpoint

    from .released import RELEASES

    tiled = (
        getattr(getattr(model, "execution_plan", None), "schedule", None) in RELEASES
    )

    def evaluate(block):
        token = STREAM_RADIAL.set(True)
        try:
            nodes = block["positions"].shape[0]
            size = plan.cost(nodes, block["edge_index"].shape[1])
            tile = 0
            if size > budget and model.training and torch.is_grad_enabled():
                # Force training retains derivatives of each tile. Spill the
                # saved tensors of an indivisible graph instead of duplicating them.
                with torch.autograd.graph.save_on_cpu(pin_memory=True):
                    return model._evaluate(dict(block), budget=budget)
            if not model.training and tiled and nodes > 1 and size > 2 * budget:
                tile = max(1, nodes * budget // size)
            return model._evaluate(dict(block), budget=budget, tile=tile)
        finally:
            STREAM_RADIAL.reset(token)

    # One chunk can coexist with the gradients accumulated by earlier chunks.
    if model.training:
        budget = max(
            1,
            budget
            - sum(
                p.numel() * p.element_size()
                for p in model.parameters()
                if p.requires_grad and p.grad is None
            ),
        )
    outputs = []
    for block in batches(data, plan, budget):
        if (
            model.training
            and torch.is_grad_enabled()
            and block is not data
            and plan.cost(len(block["positions"]), block["edge_index"].shape[1])
            <= budget
        ):
            outputs.append(checkpoint(evaluate, block, use_reentrant=False))
        else:
            outputs.append(evaluate(block))
    return concatenate(outputs)
