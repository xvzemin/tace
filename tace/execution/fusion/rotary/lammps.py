################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""TECE-RRA inference with complete receiver neighborhoods."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tace.execution.inference.lammps.replay import replay_edge_capacity
from tace.execution.memory import available_bytes

from ...released.tece_rra import optimize as optimize_rra
from ..quadratic.receiver import TiledLammpsCalc
from .receiver import RRAReceiver


class RRACapacityLammpsCalc(TiledLammpsCalc):
    """Select compiled or receiver-tiled force evaluation for TECE-RRA."""

    model_label = "TECE-RRA"

    @staticmethod
    def build_receiver(model, *, tile, retain_messages):
        from .force import enable_saved_primals
        from .radial import RRARepresentation

        device = next(model.parameters()).device
        roomy = device.type == "cuda" and available_bytes(device) >= (24 << 30)
        rep = model.readout_fn.representation
        if roomy and isinstance(rep, RRARepresentation):
            enable_saved_primals(rep)
        limit = 1024 if roomy else 512
        return RRAReceiver(model, min(tile, limit), fold_products=True)

    def indexed_workspace(self, edges):
        return edges * 125_000 * self.dtype.itemsize + (3 << 30)

    def needs_tiles(self, data):
        return self.indexed_workspace(data.npairs) > self.workspace_budget


class StreamedRRALammpsCalc(RRACapacityLammpsCalc):
    """Use streamed attention before falling back to receiver tiles."""

    replay_atoms = 5_000
    replay_edges = 1 << 19
    bytes_per_edge = 96 << 10

    def _initialize_device(self, data):
        self.graph_max_atoms = self.replay_atoms
        self.graph_max_edges = self.replay_edges
        return super()._initialize_device(data)

    def needs_tiles(self, data):
        return (
            data.npairs * self.bytes_per_edge + data.nlocal * 96_000
        ) * self.dtype.itemsize // 4 + (3 << 30) > self.workspace_budget


class ThroughputRRALammpsCalc(StreamedRRALammpsCalc):
    """Select indexed or streamed attention using the local edge workspace.

    Parameters
    ----------
    package_path, streamed : str or Path
        Indexed and streamed force packages for the same checkpoint.
    saved : str or Path, optional
        Streamed force package retaining local product intermediates.
    primal_edge_limit : tuple of int, optional
        Retained edge rows for the coefficient and hidden projections, respectively.
    atomic_numbers : sequence of int
        Atomic numbers in model order.
    cutoff : float
        Interaction cutoff in angstroms.
    dtype : torch.dtype
        Model precision.
    """

    replay_atoms = 14_000
    replay_edges = 1 << 20
    bytes_per_edge = 64 << 10
    export_saved_primals = True
    saved = None
    primal_edge_limit = None
    graph_mode = "indexed"
    min_saved_edges = 32_768

    def __init__(
        self,
        package_path,
        atomic_numbers,
        cutoff,
        dtype,
        *,
        streamed,
        saved=None,
        primal_edge_limit=None,
    ):
        super().__init__(package_path, atomic_numbers, cutoff, dtype)
        path = Path(streamed)
        self.streamed = path.name, path.read_bytes()
        self.primal_edge_limit = primal_edge_limit
        if saved is not None:
            path = Path(saved)
            self.saved = path.name, path.read_bytes()

    def saved_workspace(self, nodes, edges):
        from .force import EDGE_TILE

        padded = replay_edge_capacity(edges)
        capacity = (padded + EDGE_TILE - 1) // EDGE_TILE * EDGE_TILE
        wide = capacity * (164 << 10)
        limit = self.primal_edge_limit
        if isinstance(limit, tuple) or (
            limit is not None and capacity <= limit * 4 // 3
        ):
            coeff, hidden = limit if isinstance(limit, tuple) else (limit, limit)
            # Four attention layers; other streaming allocations grow with local edges.
            wide = capacity * (44 << 10) + 16 * (
                min(capacity, coeff) * 3040 + min(capacity, hidden) * 3520
            )
        return (3 << 30) + (nodes * 96_000 + wide) * self.dtype.itemsize // 4

    def graph_for(self, data):
        indexed = self.graph_mode == "indexed" and (
            self.indexed_workspace(data.npairs) <= self.workspace_budget
        )
        if indexed and (self.saved is None or data.npairs < self.min_saved_edges):
            return "indexed"
        if (
            self.graph_mode != "streamed"
            and self.saved is not None
            and (
                self.saved_workspace(data.nlocal, data.npairs)
                < self.workspace_budget * 0.93
            )
        ):
            return "saved"
        return "indexed" if indexed else "streamed"

    def select_package(self, mode):
        self.graph_mode = mode
        if mode != "indexed":
            self.package_filename, self.package_bytes = (
                self.saved if mode == "saved" else self.streamed
            )
        print(f"EQX TECE-RRA force package: {self.package_filename}", flush=True)

    def _initialize_device(self, data):
        device = torch.as_tensor(data.elems).device
        self.workspace_budget = available_bytes(device)
        self.min_saved_edges = (
            1024
            if device.type == "cuda"
            and torch.cuda.get_device_capability(device) == (12, 0)
            else type(self).min_saved_edges
        )
        self.select_package(self.graph_for(data))
        return super()._initialize_device(data)

    def compute_forces(self, data):
        if self.initialized and self.receiver is None and self.graph_mode != "streamed":
            mode = self.graph_for(data)
            if mode != self.graph_mode:
                # Release the previous runner before loading a second force graph.
                torch.cuda.synchronize(self.device)
                self.force_graph = self.model = self.exported_forces = None
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
                self.graph_mode = mode
                self._initialize_device(data)
        return super().compute_forces(data)


def export_lammps(model, output, *, capacity, aoti_package=None):
    """Export a frozen TECE-RRA force package for one or more ranks."""
    from tace.execution.compile import export_lammps_aotinductor

    from ...released.tece_rra import enable_frozen_expansion
    from ..common import (
        export_local_lammps,
        frozen_export_copy,
        shared_parameter_copy,
    )
    from .frozen_product import FrozenBilinearProduct

    streamed = frozen_export_copy(model)
    indexed = optimize_rra(streamed)
    # optimize_rra is idempotent. Keep the receiver's product modules intact
    # when the input was already optimized, sharing only private frozen weights.
    if indexed is streamed:
        streamed = shared_parameter_copy(indexed)
    indexed.eval().requires_grad_(False)
    products = streamed.readout_fn.representation.products
    for i, product in enumerate(products):
        products[i] = FrozenBilinearProduct(product)
    options = dict(aoti_package=aoti_package, receiver_model=indexed)
    if capacity:
        return export_local_lammps(
            streamed, output, loader_class=StreamedRRALammpsCalc, **options
        )
    if (
        streamed.get_model_dtype() not in (torch.float32, torch.float64)
        or next(streamed.parameters()).device.type != "cuda"
    ):
        raise ValueError(
            "Single-rank TACE execution export requires FP32 or FP64 on CUDA."
        )
    native = shared_parameter_copy(indexed)
    native.readout_fn.representation.products = products
    enable_frozen_expansion(native)
    with TemporaryDirectory() as directory:
        secondary = export_lammps_aotinductor(
            streamed, Path(directory) / "rra-streamed.pt2", local_owners=True
        )
        saved = limit = None
        if ThroughputRRALammpsCalc.export_saved_primals:
            from .force import enable_saved_primals

            limit = enable_saved_primals(streamed.readout_fn.representation)
        if limit is not None:
            saved = export_lammps_aotinductor(
                streamed, Path(directory) / "rra-primal.pt2", local_owners=True
            )
        return export_local_lammps(
            native,
            output,
            loader_class=partial(
                ThroughputRRALammpsCalc,
                streamed=secondary,
                saved=saved,
                primal_edge_limit=limit,
            ),
            **options,
        )
