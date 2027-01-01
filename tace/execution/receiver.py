################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Tiled layer sweeps and reverse accumulation for local message-passing programs."""

import torch

from .domains import EnergyDomains, receiver_tiles
from .memory import ActivationBudget, available_bytes


class GeometryTile(tuple):
    """Keep geometry local to one evaluation and sum its layer cotangents."""

    def prepare(self, builder, vec, retain):
        self.builder = builder
        self.tape = {}
        self.geometry = builder(self, vec)
        if not retain:
            self.inputs = tuple(
                dict.fromkeys(
                    x for x in self.geometry if x is not None and x.is_floating_point()
                )
            )
            for value in self.inputs:
                value.requires_grad_()

    def backward(self, y, inputs, incoming, final):
        torch.autograd.backward(y, incoming, inputs=(*inputs, *self.inputs))
        if final:
            # Rebuild only once, so the forward tape never spans all tiles.
            outputs, grads = [], []
            seen = set()
            for leaf, value in zip(
                self.geometry, self.builder(self, inputs[0]), strict=True
            ):
                if (
                    leaf is not None
                    and leaf.grad is not None
                    and leaf not in seen
                    and value.requires_grad
                ):
                    outputs.append(value)
                    grads.append(leaf.grad)
                    seen.add(leaf)
            if outputs:
                torch.autograd.backward(outputs, grads, inputs=inputs[:1])
            self.geometry = self.inputs = ()
        return tuple(t.grad for t in inputs)


class LayerwiseReceiver:
    """Accumulate local energies and their derivatives in original COO order.

    Adapters supply per-layer ``state_widths``, consumed leading
    ``readout_widths``, a ``state_template`` for allocations, and the
    ``layer`` and ``readout`` callbacks. A layer reads sender and receiver
    states one hop away; its energy readout must be additive over centers.
    Retaining a layer's two tape values also requires an ``adjoint`` callback.
    """

    energy_domains = None
    geometry_bytes_per_edge = 0
    activation_bytes_per_edge = 0

    def cache_geometry(self, tiles, vectors, available, *, checkpointed=False):
        from torch.utils.checkpoint import checkpoint

        edge_bytes = (
            self.geometry_bytes_per_edge * self.state_template.element_size() // 4
        )
        for k, tile in enumerate(tiles):
            cost = len(tile[4]) * edge_bytes
            if not 0 < cost <= available:
                continue
            block = GeometryTile(tile)
            vec = vectors[tile[2]]
            if checkpointed:
                block.geometry = checkpoint(
                    self.shared_geometry, tile, vec, use_reentrant=False
                )
            else:
                block.prepare(self.shared_geometry, vec, self.retain_messages)
            tiles[k] = block
            available -= cost

    receiver_label = "receiver"

    def plan(self, types, index, num_local=None):
        return list(receiver_tiles(types, index, self.tile, num_local))

    def discard_tile_plan(self):
        """Release optional adapter workspaces before retrying as exact domains."""

    def full_graph_min_bytes(self, count, edges, vector_itemsize):
        """Lower bound on simultaneously live bytes in the full receiver reverse pass."""
        widths = self.state_widths
        # At an interior transition the input state and its dense cotangent
        # coexist with the incoming cotangent. Exclude possible readout aliases.
        lanes = max(
            (
                2 * a + b
                for i, (a, b) in enumerate(zip(widths, widths[1:]))
                if a > self.readout_widths[i] and b > self.readout_widths[i + 1]
            ),
            default=0,
        )
        # Global COO (2), tile-local COO (2), inverse source map (1);
        # original pair vectors and their accumulated derivatives.
        edge_bytes = edges * (5 * torch.int64.itemsize + 6 * vector_itemsize)
        return count * lanes * self.state_template.element_size() + edge_bytes

    @torch.enable_grad()
    def readout_adjoint(self, tile, vec, rows, n):
        """Read tile-local descriptors and return cotangents for consumed layers."""
        xs, active = [], []
        zero = None
        for x, width in zip(rows, self.state_widths, strict=True):
            if x is None:
                if zero is None:
                    zero = self.state_template.new_zeros(())
                xs.append(zero.expand(len(tile[-1]), width))
            else:
                if x.shape[1] < width:
                    x = torch.nn.functional.pad(x, (0, width - x.shape[1]))
                x = x.detach().requires_grad_()
                xs.append(x)
                active.append(x)
        v = vec.requires_grad_()
        energies = self.readout(tile, v, xs, n)
        if not energies.requires_grad:
            return energies.detach(), (None,) * len(xs), None
        gradients = torch.autograd.grad(energies.sum(), (*active, v), allow_unused=True)
        ds = iter(gradients[:-1])
        per_layer = tuple(next(ds) if x.requires_grad else None for x in xs)
        return energies.detach(), per_layer, gradients[-1]

    @staticmethod
    def seed(state, readout_grad):
        if state.shape == readout_grad.shape:
            return readout_grad
        grad = torch.zeros_like(state)
        grad[:, : readout_grad.shape[1]] = readout_grad
        return grad

    def domain_state_bytes(self, sizes):
        states = [
            size * width for size, width in zip(sizes, self.state_widths, strict=True)
        ]
        peak = max(
            sum(states[: i + 1]) + (states[i - 1] if i else 0)
            for i in range(len(states))
        )
        return (
            peak + sizes[-1] * sum(self.readout_widths)
        ) * self.state_template.element_size()

    def sweep(
        self,
        i,
        tiles,
        vec,
        count,
        previous,
        save_messages=False,
        tape=None,
        pending=None,
        interior=0,
    ):
        state = None
        messages = []
        for tile in tiles:
            local, nodes, edges = tile[:3]
            if pending is not None and local.stop > interior:
                pending.wait()
                pending = None
            v = vec[edges]
            xs = previous[nodes] if i else None
            xc = previous[local] if i else None
            if (
                tape is not None
                and isinstance(tile, GeometryTile)
                and tape.can_save(tile)
            ):
                inputs = (v, xs, xc) if i else (v,)
                for value in inputs:
                    value.requires_grad_()
                with torch.enable_grad():
                    x, y, denom = self.layer(i, tile, v, xs, xc)
                tile.tape[i] = (x, inputs)
                tape.record(tile)
            else:
                x, y, denom = self.layer(i, tile, v, xs, xc)
            if state is None:
                state = x.new_empty(count, x.shape[1])
            state[local] = x
            if save_messages:
                messages.append((y, denom))
        if pending is not None:
            pending.wait()
        return state, messages

    def prepare_elements(self, types):
        """Prepare optional element tables for the current structure."""

    def __call__(self, batch):
        self.prepare_elements(batch["node_type"])
        if batch.get("lmp_data") is not None:
            # All ranks must visit exactly the same exchange points. A local
            # retry or a prefix recomputation would change that sequence.
            return self.evaluate(batch, checkpoint=False)
        count = len(batch["node_type"])
        if self.energy_domains is not None:
            if self.energy_domains.count == count:
                return self.energy_domains.evaluate(self, batch)
            self.energy_domains = None
        if self.replay_prefix_at is None or count < self.replay_prefix_at:
            try:
                return self.evaluate(batch, checkpoint=False)
            except torch.OutOfMemoryError:
                if self.retain_messages:
                    raise
        # The failed evaluation's traceback and its tensor locals have been
        # released before starting another complete force evaluation.
        try:
            result = self.evaluate(batch, checkpoint=True)
        except torch.OutOfMemoryError:
            if count < 2:
                raise
        else:
            self.replay_prefix_at = (
                count
                if self.replay_prefix_at is None
                else min(count, self.replay_prefix_at)
            )
            return result
        self.discard_tile_plan()
        self.energy_domains = EnergyDomains(count)
        print(
            f"EQX {self.receiver_label} force graph: exact energy domains after prefix allocation failed "
            f"({count} atoms)",
            flush=True,
        )
        return self.energy_domains.evaluate(self, batch)

    @torch.no_grad()
    def evaluate(self, batch, checkpoint):
        z, vec = batch["node_type"], batch["edge_vector"].detach()
        exchange = batch.get("lmp_data")
        if exchange is not None:
            from tace.models.lammps import exchange_rows

        local_count = len(z) if exchange is None else exchange.nlocal
        index = batch["edge_index"]
        pending = undo = None
        interior = 0
        if hasattr(exchange, "interior_first") and local_count > self.tile:
            order, undo, interior = exchange.interior_first(index)
            z = torch.cat((z[order], z[local_count:]))
            index = undo[index]
        tiles = self.plan(z, index, local_count)
        tape = None
        if self.geometry_bytes_per_edge and vec.is_cuda and not checkpoint:
            room = available_bytes(vec.device) // 3 - self.domain_state_bytes(
                [len(z)] * len(self.state_widths)
            )
            self.cache_geometry(tiles, vec, room)
            if (
                self.activation_bytes_per_edge
                and not self.retain_messages
                and exchange is None
            ):
                tape = ActivationBudget(
                    vec.device,
                    self.activation_bytes_per_edge
                    * self.state_template.element_size()
                    // 4,
                )
        states, saved, prefixes = [], [], []
        layers = len(self.state_widths)
        for i in range(layers):
            state, blocks = self.sweep(
                i,
                tiles,
                vec,
                len(z),
                states[-1] if i else None,
                self.retain_messages,
                tape,
                pending,
                interior,
            )
            if exchange is not None:
                if state is None:
                    state = self.state_template.new_empty(len(z), self.state_widths[i])
                if i < layers - 1:
                    if undo is not None:
                        pending = exchange.begin_forward(state)
                    else:
                        state[local_count:].zero_()
                        state = exchange_rows(state, exchange.forward_exchange)
            if checkpoint:
                width = self.readout_widths[i]
                if i == layers - 1 and width == state.shape[1]:
                    prefixes.append(state)
                else:
                    prefixes.append(state[:, :width].clone())
                if 0 < i < layers - 2:
                    states[-1] = None
            states.append(state)
            saved.append(blocks)
        energy = vec.new_empty(local_count)
        forces = torch.zeros_like(vec)
        readout_grads = (
            prefixes
            if checkpoint
            else [
                x.new_zeros(len(z), width)
                for x, width in zip(states, self.readout_widths, strict=True)
            ]
        )
        for tile in tiles:
            local, _, edges = tile[:3]
            rows = (
                state[local] if width else None
                for state, width in zip(
                    prefixes if checkpoint else states, self.readout_widths, strict=True
                )
            )
            energies, d, dv = self.readout_adjoint(
                tile, vec[edges], rows, batch.get("global_count", len(z))
            )
            energy[local] = energies
            for dest, dx in zip(readout_grads, d):
                if dx is not None:
                    dest[local] = dx[:, : dest.shape[1]]
                elif checkpoint:
                    dest[local].zero_()
            if dv is not None:
                forces[edges] = dv
        if (
            not checkpoint
            and exchange is None
            and self.replay_first_at is not None
            and len(z) >= self.replay_first_at
        ):
            states[0] = None
        incoming = self.seed(states[-1], readout_grads.pop())
        for i in reversed(range(layers)):
            states.pop()
            previous = None
            if i:
                if states[-1] is None:
                    prior = None
                    for j, anchor in enumerate(states):
                        if anchor is not None:
                            prior = anchor
                        else:
                            prior, _ = self.sweep(j, tiles, vec, len(z), prior)
                    states[-1] = prior
                    del prior
                readout_grad = readout_grads.pop()
                try:
                    previous = self.seed(states[-1], readout_grad)
                except torch.OutOfMemoryError:
                    if (
                        exchange is not None
                        or checkpoint
                        or i < 2
                        or self.retain_messages
                        or states[0] is None
                    ):
                        raise
                    states[0] = None
                    self.replay_first_at = len(z)
                if previous is None:
                    previous = self.seed(states[-1], readout_grad)
            for k, tile in enumerate(tiles):
                local, nodes, edges = tile[:3]
                if isinstance(tile, GeometryTile) and i in tile.tape:
                    y, inputs = tile.tape.pop(i)
                    with torch.enable_grad():
                        grads = tile.backward(y, inputs, incoming[local], i == 0)
                else:
                    grads = self.reverse_layer(
                        i, tile, vec, states, incoming, saved[i], k
                    )
                if grads[0] is not None:
                    forces[edges] += grads[0]
                if i:
                    if grads[1] is not None:
                        previous.index_add_(0, nodes, grads[1])
                    if grads[2] is not None:
                        previous[local] += grads[2]
            saved.pop()
            if exchange is not None and i:
                previous = exchange_rows(previous, exchange.reverse_exchange)
            incoming = previous
        return energy[undo[:local_count]] if undo is not None else energy, forces

    def reverse_layer(self, i, tile, vec, states, incoming, blocks, k):
        local, nodes, edges = tile[:3]
        v = vec[edges].requires_grad_()
        xs = states[-1][nodes].detach().requires_grad_() if i else None
        xc = states[-1][local].detach().requires_grad_() if i else None
        with torch.enable_grad():
            if self.retain_messages:
                grads = self.adjoint(i, tile, v, xs, xc, incoming[local], *blocks[k])
            else:
                y = self.layer(i, tile, v, xs, xc)[0]
                if not y.requires_grad:
                    return None, None, None
                inputs = (v, xs, xc) if i else (v,)
                if isinstance(tile, GeometryTile):
                    grads = tile.backward(y, inputs, incoming[local], i == 0)
                else:
                    grads = torch.autograd.grad(
                        y, inputs, incoming[local], allow_unused=True
                    )
        return grads
