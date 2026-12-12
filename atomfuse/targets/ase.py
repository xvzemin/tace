"""ASE deployment for calculators with a single model."""

from contextlib import nullcontext

import torch
from ase.calculators.calculator import Calculator, all_changes

from .. import optimize


class _SpatialCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, potential, neighbor_skin, neighborlist_backend, device):
        super().__init__()
        from tace.dataset.neighbour_list import VerletNeighborList, get_neighborhood

        self.potential = potential
        self.neighborlist_backend, self.search_device = neighborlist_backend, device
        self.neighbors = (
            VerletNeighborList(neighbor_skin) if neighbor_skin else get_neighborhood
        )

    def _edges(self, data):
        with (
            torch.cuda.device(self.search_device)
            if self.neighborlist_backend == "alchemiops"
            else nullcontext()
        ):
            edges, shifts, _, _ = self.neighbors(
                positions=data["positions"],
                cutoff=self.potential.cutoff,
                pbc=data["pbc"][0],
                lattice=data["lattice"][0],
                max_neighbors=None,
                backend=self.neighborlist_backend,
            )
        return edges, shifts

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        out = self._evaluate(
            dict(
                positions=atoms.positions,
                lattice=atoms.cell.array[None],
                pbc=atoms.pbc[None],
                ptr=[0, len(atoms)],
                atomic_numbers=atoms.numbers,
            )
        )
        energy = out["energy"].item()
        self.results = dict(
            energy=energy,
            free_energy=energy,
            energies=out["node_energy"].cpu().numpy(),
            forces=out["forces"].cpu().numpy(),
            stress=out["stress"][0].cpu().numpy(),
        )


class DomainCalculator(_SpatialCalculator):
    """Compute ASE energies, forces and stress in bounded CUDA domains.

    Parameters
    ----------
    path : path-like
        FP32 CUDA potential exported with ``--backend atomfuse --domains``.
    devices : sequence, optional
        CUDA device indices. Defaults to the current device.
    max_centers : int, optional
        Maximum number of center atoms in a domain before adding its neighbors.
    neighbor_skin : float, optional
        Additional neighbor-search radius in angstroms. Zero rebuilds every frame.
    neighborlist_backend : str, optional
        TACE neighbor-list backend. Defaults to ``matscipy``; ``alchemiops``
        builds the graph on the first selected GPU.

    Examples
    --------
    >>> from ase.build import bulk
    >>> from atomfuse.targets.ase import DomainCalculator
    >>> atoms = bulk("Cu", cubic=True)
    >>> atoms.calc = DomainCalculator("oam-l-domains.pt2", devices=[0, 1])  # doctest: +SKIP
    >>> atoms.get_forces().shape  # doctest: +SKIP
    (4, 3)
    """

    def __init__(
        self,
        path,
        *,
        devices=None,
        max_centers=None,
        neighbor_skin=0.0,
        neighborlist_backend="matscipy",
    ):
        from .domains import DomainPotential

        potential = DomainPotential(path, devices=devices, max_centers=max_centers)
        super().__init__(
            potential, neighbor_skin, neighborlist_backend, potential.devices[0]
        )

    def _evaluate(self, data):
        data["edge_index"], data["edge_shifts"] = self._edges(data)
        return self.potential(data)


class ExchangeCalculator(_SpatialCalculator):
    """Compute one ASE structure on a CUDA device or an NCCL group.

    Parameters
    ----------
    path : path-like
        Frozen FP32 potential exported with ``--backend atomfuse --exchange``.
    group : torch.distributed.ProcessGroup, optional
        NCCL group with one process per CUDA device. Defaults to the world group,
        or the current GPU in a single process without a process group.
        All ranks must evaluate identical structures in the same order.
    neighbor_skin : float, optional
        Additional neighbor-search radius in angstroms. Defaults to zero.
    neighborlist_backend : str, optional
        TACE neighbor-list backend. Defaults to ``matscipy``; ``alchemiops``
        builds the graph on each rank's CUDA device. With zero skin the local
        edges and their periodic images stay on the device.

    Examples
    --------
    >>> from ase.build import bulk
    >>> from atomfuse.targets.ase import ExchangeCalculator
    >>> atoms = bulk("Cu", cubic=True) * (8, 8, 8)
    >>> atoms.calc = ExchangeCalculator("oam-l-exchange.pt2")  # doctest: +SKIP
    >>> atoms.get_forces().shape  # doctest: +SKIP
    (2048, 3)
    """

    def __init__(
        self, path, *, group=None, neighbor_skin=0.0, neighborlist_backend="matscipy"
    ):
        from .exchange import ExchangePotential

        potential = ExchangePotential(path, group=group)
        super().__init__(
            potential, neighbor_skin, neighborlist_backend, potential.device
        )
        self.device_graph = neighborlist_backend == "alchemiops" and not neighbor_skin

    def _evaluate(self, data):
        from atomfuse.execution.host_domains import DomainTopology

        if self.device_graph:
            return self.potential(data, gather=True)
        topology = DomainTopology(*self._edges(data), data["ptr"])
        return self.potential(data, topology=topology, gather=True)


def optimize_calculator(calculator, *, family, **options):
    """Replace an ASE calculator's model and invalidate its cached results.

    Supported frozen IEEE FP32 TACE energy, force and stress calculators own
    a weight snapshot. Keep its matmul policy fixed for its lifetime. TF32
    and explicit schedule overrides retain the ordinary adapter.

    Parameters
    ----------
    calculator : ase.calculators.calculator.Calculator
        Calculator with a writable ``model`` attribute.
    family : str
        Model adapter passed to :func:`atomfuse.optimize`.
    **options
        Keyword arguments for the adapter.

    Examples
    --------
    >>> from atomfuse.targets.ase import optimize_calculator
    >>> atoms.calc = optimize_calculator(calc, family="tace")  # doctest: +SKIP
    """
    frozen = (
        family == "tace"
        and options.get("task") in (None, "inference")
        and options.get("backend") in (None, "cuda")
        and not options.get("regional_only", False)
        and options.keys() <= {"task", "backend", "regional_only"}
    )
    if (
        frozen
        and not calculator.model.training
        and not any(p.requires_grad for p in calculator.model.parameters())
    ):
        options["frozen"] = True
    calculator.model = optimize(calculator.model, family=family, **options)
    calculator.reset()
    return calculator


def replay_calculator(path, *, device="cuda", **calculator_options):
    """Evaluate ASE frames using one frozen model and one CUDA Graph.

    Dynamic local AtomFuse exports can replay small changes in the number of
    edges. Other graph packages replay the first frame's tensor signatures.
    Use the creating thread and CUDA stream. Capture reserves GPU memory.

    Parameters
    ----------
    path : str or pathlib.Path
        Deterministic TACE graph ``.pt2`` supporting single-structure input.
    device : str or torch.device, optional
        CUDA device for the compiled model.
    **calculator_options
        Additional arguments to ``TACEAseCalc``.

    Examples
    --------
    >>> atoms.calc = replay_calculator("potential.pt2", device="cuda")  # doctest: +SKIP
    """
    from tace.interface.ase import TACEAseCalc

    from .torch import load_replay

    model = load_replay(path, device=device, matmul=calculator_options.get("matmul"))
    with torch.cuda.device(model.compile_device):
        return TACEAseCalc(model, device=model.compile_device, **calculator_options)
