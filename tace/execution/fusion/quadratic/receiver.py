################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Layerwise receiver tiles for frozen ML-IAP inference."""

import io

import torch

from tace.execution.fusion.quadratic.lammps import (
    OAMLammpsCalc,
    RadialTangentLammpsCalc,
)
from tace.execution.memory import available_bytes, is_cuda_allocation_error
from tace.utils.precision import fixed_matmul

from .tiles import ReceiverTiles


class CapacityOAMLammpsCalc(OAMLammpsCalc):
    """Select the compiled or receiver-tiled force graph on one CUDA device."""

    model_label = "TACE-L"
    receiver_tangent = False
    domain_receiver_tangent = False
    distributed = False

    def attach_receiver(self, model):
        """Embed the frozen model used by the receiver-tiled evaluator."""
        from ...released.tace_l import optimize as optimize_tace_l
        from ..common import frozen_export_copy

        prepared = optimize_tace_l(model, fused_geometry=True, fused_projection=True)
        return self.attach_frozen_receiver(frozen_export_copy(prepared))

    def attach_frozen_receiver(self, frozen):
        """Embed an inference model for the receiver-tiled backend."""
        self.tf32 = (
            self.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32
        )
        buffer = io.BytesIO()
        torch.save(frozen, buffer)
        self.receiver_bytes = buffer.getvalue()
        return self

    @staticmethod
    def build_receiver(model, *, tile, retain_messages):
        """Create the layer evaluator for a local-owner tile."""
        return ReceiverTiles(model, tile=tile, retain_messages=retain_messages)

    def needs_tiles(self, data):
        return (
            data.npairs * 6144 + data.nlocal * 160000
        ) * self.dtype.itemsize // 4 + (2 << 30) > self.workspace_budget

    def _initialize_device(self, data):
        from mpi4py import MPI

        self.device = torch.as_tensor(data.elems).device
        self.workspace_budget = available_bytes(self.device)
        self.distributed = MPI.COMM_WORLD.Get_size() > 1
        if not self.distributed and not self.needs_tiles(data):
            self.receiver = None
            return super()._initialize_device(data)
        self.start_receiver(data)

    def start_receiver(self, data):
        self._validate_lammps_data(data, self.device)
        model = torch.load(
            io.BytesIO(self.receiver_bytes),
            map_location=self.device,
            weights_only=False,
        )
        retain = (
            data.nlocal * 110000 + data.npairs * 512 + (4 << 30)
            <= self.workspace_budget
        )
        small_tiles = (
            data.nlocal * 48000 + data.npairs * 224 > self.workspace_budget * 0.8
        )
        self.receiver = self.build_receiver(
            model, tile=1024 if small_tiles else 4096, retain_messages=retain
        )
        normal_tangent = self.receiver_tangent and retain and not small_tiles
        if type(self.receiver) is ReceiverTiles and (
            normal_tangent or self.domain_receiver_tangent
        ):
            from .tangent import radial_embedding

            weight = radial_embedding(self.receiver.rep)
            if normal_tangent:
                self.receiver.tangent_embedding = weight
            if self.domain_receiver_tangent:
                self.receiver.domain_tangent_embedding = weight
        if self.distributed:
            self.prepare_distributed(model)
            self.initialized = True
            print(
                f"EQX {self.model_label} force graph: distributed CUDA receiver "
                f"(device={self.device}, tile={self.receiver.tile})",
                flush=True,
            )
            return
        if not self.receiver.retain_messages and data.npairs:
            vectors = torch.as_tensor(data.rij)
            minimum = self.receiver.full_graph_min_bytes(
                data.nlocal, data.npairs, vectors.element_size()
            )
            if minimum > self.workspace_budget:
                from tace.execution.domains import EnergyDomains

                self.receiver.energy_domains = EnergyDomains(data.nlocal)
                print(
                    f"EQX {self.model_label}: exact energy domains (full-graph lower bound "
                    f"{minimum / 2**30:.2f} GiB exceeds device capacity)",
                    flush=True,
                )
        self.initialize_local_inputs(self.device, self.receiver.fidelity)
        self.initialized = True
        print(
            f"EQX {self.model_label} force graph: receiver tiles (retain_messages={self.receiver.retain_messages}, tile={self.receiver.tile})",
            flush=True,
        )

    def prepare_distributed(self, model):
        """Bind optional rank-local kernels to the frozen receiver weights."""

    def distributed_forces(self, batch):
        from mpi4py import MPI

        # A one-atom subdomain is not necessarily an isolated system.
        batch["global_count"] = MPI.COMM_WORLD.allreduce(batch["lmp_data"].nlocal)
        return self.receiver(batch)

    def compute_forces(self, data):
        with fixed_matmul(self.tf32):
            self.compute_receiver_forces(data)

    def compute_receiver_forces(self, data):
        if not self.initialized:
            self._initialize_device(data)
        elif self.receiver is None and self.needs_tiles(data):
            torch.cuda.synchronize(self.device)
            self.force_graph = self.model = None
            self.start_receiver(data)
        if self.receiver is None:
            return super().compute_forces(data)
        torch.cuda.synchronize(self.device)
        if self.distributed:
            self.exported_forces = None
            species = torch.as_tensor(data.elems, dtype=torch.int64)
            batch = self._prepare_batch(
                data, data.nlocal, data.ntotal - data.nlocal, species
            )
            energies, forces = self.distributed_forces(batch)
            self.write_local_results(data, energies, forces, data.nlocal)
            return
        if self.receiver.energy_domains is not None:
            from tace.execution.inference.lammps.compact import compute_domains

            self.exported_forces = None
            if compute_domains(self, data):
                return
        batch = self.local_inputs(data, data.nlocal, data.npairs)
        energies, forces = self.receiver(batch)
        self.write_local_results(data, energies, forces, data.nlocal)


class TiledLammpsCalc(CapacityOAMLammpsCalc):
    """Retry the compiled force calculation in tiles on a CUDA allocation failure."""

    def local_forces(self, batch, n, e):
        try:
            return super().local_forces(batch, n, e)
        except RuntimeError as exc:
            if not is_cuda_allocation_error(exc):
                raise
        # Unwind the entire compiled step before allocating the tiled model.
        # The parent writes to ML-IAP only once, after this function returns.
        self.force_graph = self.model = None
        print(
            f"EQX {self.model_label}: CUDA allocation failed; retrying with receiver tiles",
            flush=True,
        )
        self.receiver = self.build_receiver(
            torch.load(
                io.BytesIO(self.receiver_bytes),
                map_location=self.device,
                weights_only=False,
            ),
            tile=1024,
            retain_messages=False,
        )
        return self.receiver(batch)


class AdaptiveTangentLammpsCalc(RadialTangentLammpsCalc, TiledLammpsCalc):
    """Use the frozen tangent graph while its projections fit in memory."""

    receiver_tangent = True
    domain_receiver_tangent = True

    def needs_tiles(self, data):
        return (
            data.npairs * (56 << 10) + data.nlocal * (192 << 10)
        ) * self.dtype.itemsize // 4 + (2 << 30) > self.workspace_budget
