################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""ML-IAP execution of the five-layer 7M graph."""

from functools import partial

import torch

from tace.execution.inference.lammps.local_owner import LocalOwnerForceRunner
from tace.execution.inference.lammps.replay import replay_edge_capacity
from tace.interface.lammps.mliap import TACEAOTILammpsCalc

from ...released.tace_7m import optimize as optimize_tace_7m
from ..common import export_local_lammps, frozen_export_copy
from ..quadratic.receiver import TiledLammpsCalc
from .frozen import BatchedSeven, SevenDistanceTangent
from .receiver import SevenReceiverTiles
from .reciprocal import reuse_pairs
from .tangent import (
    projection_capacity,
    retain_projections,
    tangent_embedding,
)

MIN_RECIPROCAL_EDGES = 32_768


class SevenLammpsCalc(LocalOwnerForceRunner, TACEAOTILammpsCalc):
    """Run the single-rank frozen 7M package with its existing shape limits."""

    graph_max_atoms = 0
    graph_max_edges = 65_536


class SevenThroughputLammpsCalc(SevenLammpsCalc):
    """Reuse force projections while they fit the device workspace."""

    def __init__(self, *args, projection_bytes_per_edge):
        super().__init__(*args)
        self.projection_bytes_per_edge = projection_bytes_per_edge

    def _initialize_device(self, data):
        super()._initialize_device(data)
        from ...memory import available_bytes

        self.projection_budget = available_bytes(self.device) // 2
        self.retaining = None

    def local_forces(self, batch, n, e):
        replay = n <= self.graph_max_atoms and e <= self.graph_max_edges
        rows = replay_edge_capacity(e) if replay else e
        retain = (
            projection_capacity(rows) * self.projection_bytes_per_edge
            <= self.projection_budget
        )
        if self.retaining != retain:
            self.force_graph = None
            self.retaining = retain
        token = retain_projections.set(retain)
        pair_token = reuse_pairs.set(
            not replay
            and e >= MIN_RECIPROCAL_EDGES
            and 2 * projection_capacity(rows) * self.projection_bytes_per_edge
            <= self.projection_budget
        )
        try:
            return super().local_forces(batch, n, e)
        finally:
            reuse_pairs.reset(pair_token)
            retain_projections.reset(token)


class SevenCapacityLammpsCalc(TiledLammpsCalc):
    """Evaluate a compiled 7M graph or its recomputed receiver tiles."""

    model_label = "7M"

    def needs_tiles(self, data):
        rows = projection_capacity(data.npairs)
        # The batched reverse holds projected feature gradients alongside radial heads.
        required = (rows * 12_288 + data.nlocal * 192_000) * self.dtype.itemsize // 4
        return required + (2 << 30) > self.workspace_budget

    @staticmethod
    def build_receiver(model, *, tile, retain_messages):
        receiver = SevenReceiverTiles(model, tile=tile, retain_messages=False)
        receiver.prepare_inference()
        receiver.enable_capacity_tiles()
        return receiver


class AdaptiveSevenLammpsCalc(SevenThroughputLammpsCalc, SevenCapacityLammpsCalc):
    """Run the throughput graph until complete receiver tiles are needed."""

    def prepare_distributed(self, model):
        from tace.interface.lammps.mliap import EdgeForcesWrapper

        self.batched = EdgeForcesWrapper(model)

    def distributed_forces(self, batch):
        from mpi4py import MPI

        data = batch["lmp_data"]
        # All ranks must exchange the same representation (projected features
        # for the batched program, hidden states for receiver tiles).
        rows = projection_capacity(data.npairs)
        required = (rows * 12_288 + data.ntotal * 192_000) * self.dtype.itemsize // 4
        fits = data.nlocal > 1 and data.npairs > 0 and required < self.workspace_budget
        if not MPI.COMM_WORLD.allreduce(fits, op=MPI.LAND):
            return super().distributed_forces(batch)
        token = retain_projections.set(
            rows * self.projection_bytes_per_edge <= self.projection_budget
        )
        try:
            with torch.enable_grad():
                _, energies, forces = self.batched(batch)
            return energies.detach(), forces.detach()
        finally:
            retain_projections.reset(token)


def export_lammps(model, output, *, capacity, aoti_package=None):
    """Export a frozen OAM or OMat 7M energy and pair-force graph."""
    frozen = frozen_export_copy(optimize_tace_7m(model))
    rep = frozen.readout_fn.representation
    loader = SevenCapacityLammpsCalc

    if tangent_embedding(rep) is not None:
        rep.__class__ = SevenDistanceTangent
        norms = {
            (i.edge_info.mlp[1].eps, i.edge_info.mlp[4].eps) for i in rep.interactions
        }
        if not capacity and len(norms) == 1:
            rep.__class__ = BatchedSeven
            rep.prepare()
            rep.save_projection = True
            rep.reciprocal = True
            bytes_per_edge = (
                sum(i.edge_info.mlp[-1].get_weight().shape[1] for i in rep.interactions)
                * next(rep.parameters()).element_size()
            )
            loader = partial(
                AdaptiveSevenLammpsCalc, projection_bytes_per_edge=bytes_per_edge
            )
    return export_local_lammps(
        frozen,
        output,
        loader_class=loader,
        receiver_model=frozen,
        aoti_package=aoti_package,
    )
