################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, Sequence, Tuple, Union

import torch
from ase.data import chemical_symbols

from tace.models.lammps import use_lammps_mliap_data
from tace.utils.precision import fixed_matmul

try:
    from lammps.mliap.mliap_unified_abc import MLIAPUnified
except ImportError as error:
    raise ImportError(
        "The TACE LAMMPS interface requires LAMMPS built with Python ML-IAP support."
    ) from error


class EdgeForcesWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        model.lmp = True
        model.flags.compute_forces = False
        model.flags.compute_stress = False
        model.flags.compute_virials = False
        model.flags.compute_edge_forces = True

        self.model = model.eval().requires_grad_(False)
        self.register_buffer("cutoff", model.readout_fn.cutoff)
        self.register_buffer("atomic_numbers", model.readout_fn.atomic_numbers)

    def forward(
        self, data: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        outs = self.model(data)
        node_energy = outs["node_energy"]
        pair_forces = outs["edge_forces"]
        total_energy = outs["energy"][0]

        if pair_forces is None:
            pair_forces = torch.zeros_like(data["edge_vector"])

        return total_energy, node_energy, pair_forces


class TACELammpsCalc(MLIAPUnified):
    """Evaluate an eager TACE model with LAMMPS ML-IAP/Kokkos.

    Parameters
    ----------
    model : torch.nn.Module
        Loaded TACE model with atomic energies and an interaction cutoff.
    """

    def __init__(self, model):
        super().__init__()

        self.model = EdgeForcesWrapper(model)
        self.element_types = [
            chemical_symbols[s] for s in model.readout_fn.atomic_numbers
        ]
        self.num_species = len(self.element_types)
        self.rcutfac = 0.5 * float(model.readout_fn.cutoff)
        self.nparams = 1
        self.ndescriptors = 1

        self.dtype = model.get_model_dtype()
        self.tf32 = (
            self.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32
        )
        self.device = torch.device("cpu")
        self.initialized = False

    def _initialize_device(self, data):
        device = torch.as_tensor(data.elems).device
        self._validate_lammps_data(data, device)
        self.device = device
        self.model = self.model.to(device)
        if type(self) is TACELammpsCalc and device.type == "cuda":
            from tace.execution.planner import enabled

            if enabled():
                from tace.execution.inference.lammps.distributed import lower_rank_local

                self.regional_layers = lower_rank_local(
                    self.model.model, backend="cuda"
                )
        logging.info(f"TACE model initialized on device: {device}")
        self.initialized = True

    @staticmethod
    def _validate_lammps_data(data, device):
        exchange_methods = ("forward_exchange", "reverse_exchange")
        if not all(hasattr(data, method) for method in exchange_methods):
            raise RuntimeError(
                "TACE requires the KOKKOS ML-IAP interface for ghost exchange. "
                "Run LAMMPS with '-k on g <Ng> -sf kk'."
            )
        if device.type != "cuda":
            raise RuntimeError(
                "TACE LAMMPS ML-IAP currently requires a CUDA KOKKOS backend. "
                "LAMMPS host-side ML-IAP ghost exchange is not supported."
            )

    def compute_forces(self, data):
        nlocal = data.nlocal
        ntotal = data.ntotal
        nghosts = ntotal - nlocal
        species = torch.as_tensor(data.elems, dtype=torch.int64)

        if not self.initialized:
            self._initialize_device(data)

        batch = self._prepare_batch(data, nlocal, nghosts, species)

        with fixed_matmul(self.tf32), torch.enable_grad():
            _, node_energy, pair_forces = self.model(batch)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self._update_lammps_data(data, node_energy, pair_forces, nlocal)

    def _prepare_batch(self, data, nlocal, nghosts, species):
        if data.npairs:
            edge_vector = torch.as_tensor(data.rij).to(self.device, torch.float64)
            edge_index = torch.empty(
                (2, data.npairs), dtype=torch.int64, device=self.device
            )
            # Kokkos exposes separate int32 arrays. Widen into the final COO
            # rows without first materializing two full-width temporaries.
            edge_index[0].copy_(torch.as_tensor(data.pair_j))
            edge_index[1].copy_(torch.as_tensor(data.pair_i))
        else:
            # ML-IAP exposes null edge arrays when there are no neighbors.
            edge_vector = torch.empty(0, 3, dtype=torch.float64, device=self.device)
            edge_index = torch.empty(2, 0, dtype=torch.int64, device=self.device)
        edge_vector.requires_grad_(True)
        batch = {
            "edge_vector": edge_vector,
            "node_type": species.to(self.device),
            "edge_index": edge_index,
            "batch": torch.zeros(nlocal, dtype=torch.int64, device=self.device),
            "ptr": torch.tensor([0, nlocal], dtype=torch.int64, device=self.device),
            "lmp_data": data,
            "natoms": (nlocal, nghosts),
        }
        if edge_vector.is_cuda:
            from tace.execution.inference.lammps.halo import (
                HaloExchange,
                device_communicator,
            )

            comm = device_communicator(edge_vector.device)
            if comm is not None:
                HaloExchange(comm, data, batch)
        return batch

    @staticmethod
    @torch.no_grad()
    def _update_lammps_data(data, node_energy, pair_forces, nlocal):
        skip_energy = getattr(data, "eflag", None) == 0
        needs_conversion = (
            pair_forces.dtype != torch.float64 or not pair_forces.is_contiguous()
        )
        pair_forces = pair_forces.to(dtype=torch.float64).contiguous()
        if pair_forces.is_neg():
            # ML-IAP consumes data_ptr(), which does not carry PyTorch's sign bit.
            pair_forces = pair_forces.resolve_neg()
            needs_conversion = True
        if not skip_energy:
            # Unknown APIs and any global/per-atom request retain both tallies.
            node_energy = node_energy.to(dtype=torch.float64).contiguous()
            eatoms = torch.as_tensor(data.eatoms)
            eatoms.copy_(node_energy[:nlocal])
            data.energy = node_energy[:nlocal].sum().item()
        elif needs_conversion and pair_forces.is_cuda and pair_forces.numel():
            # The model has already synchronized, but the bridge conversion
            # above can enqueue additional work after that barrier.
            torch.cuda.current_stream(pair_forces.device).synchronize()
        if pair_forces.numel():
            data.update_pair_forces(pair_forces)

    def compute_descriptors(self, data):
        pass

    def compute_gradients(self, data):
        pass


class TACEAOTILammpsCalc(TACELammpsCalc):
    """Evaluate an AOTInductor package with LAMMPS ML-IAP/Kokkos.

    Parameters
    ----------
    package_path : str or pathlib.Path
        Exported LAMMPS package.
    atomic_numbers : sequence of int
        Atomic numbers in model order.
    cutoff : float
        Neighbor cutoff in angstroms.
    dtype : torch.dtype
        Model precision.
    """

    local_owners = False
    single_threaded = False

    def __init__(
        self,
        package_path: Union[str, Path],
        atomic_numbers: Sequence[int],
        cutoff: float,
        dtype: torch.dtype,
    ) -> None:
        MLIAPUnified.__init__(self)
        package_path = Path(package_path)
        self.package_bytes = package_path.read_bytes()
        self.package_filename = package_path.name
        self.element_types = [chemical_symbols[int(z)] for z in atomic_numbers]
        self.num_species = len(self.element_types)
        self.rcutfac = 0.5 * float(cutoff)
        self.nparams = 1
        self.ndescriptors = 1
        self.dtype = dtype
        self.device = torch.device("cpu")
        self.model = None
        self.initialized = False

    def __getstate__(self):
        state = dict(self.__dict__)
        state["model"] = None
        state["device"] = torch.device("cpu")
        state["initialized"] = False
        return state

    def _initialize_device(self, data):
        from tace.execution.compile import load_lammps_aotinductor

        device = torch.as_tensor(data.elems).device
        self._validate_lammps_data(data, device)
        self.device = device
        with tempfile.TemporaryDirectory(prefix="tace-lammps-aoti-") as tmpdir:
            package_path = os.path.join(tmpdir, self.package_filename)
            with open(package_path, "wb") as package_file:
                package_file.write(self.package_bytes)
            self.model = load_lammps_aotinductor(
                package_path, device, single_threaded=self.single_threaded
            )
        if (
            self.model.metadata.get("tace_lammps_local_owners") == "1"
        ) != self.local_owners:
            raise ValueError(
                "LAMMPS wrapper and compiled package use different ghost layouts."
            )
        logging.info(f"TACE AOTI model initialized on device: {device}")
        self.initialized = True

    def compute_forces(self, data):
        nlocal = data.nlocal
        ntotal = data.ntotal
        nghosts = ntotal - nlocal
        species = torch.as_tensor(data.elems, dtype=torch.int64)

        if not self.initialized:
            self._initialize_device(data)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        batch = self._prepare_batch(data, nlocal, nghosts, species)
        with use_lammps_mliap_data(batch["lmp_data"]):
            _, node_energy, pair_forces = self.model(batch)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self._update_lammps_data(data, node_energy, pair_forces, nlocal)
