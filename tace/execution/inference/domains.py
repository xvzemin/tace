################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Conservative inference over host-resident or file-backed spatial domains."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from weakref import ref

import numpy as np
import torch

from tace.dataset.quantity import STATE_FIELDS
from tace.execution.host_domains import DomainTopology, LocalTopology, split_centers
from tace.execution.memory import is_cuda_allocation_error
from tace.execution.registry import require_cuda

PACKED_ATOMS = 1024
PACKED_EDGES = 32_768


def host_array(value):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError(
                "Domain inputs must be on CPU; only the active domain is sent to CUDA."
            )
        return value.detach().numpy()
    return np.asarray(value)


class DomainPotential:
    """Evaluate independent center energies with a directed message-passing halo.

    Parameters
    ----------
    path : path-like
        Dynamic FP32/FP64 CUDA package produced with ``tace-export-eval --backend optimized --domains``.
    devices : sequence of int or torch.device, optional
        NVIDIA GPUs with the exported architecture. Defaults to the current device.
        Each device runs one domain at a time, including for a single crystal.
    max_centers : int, optional
        Maximum number of owned atoms per call, excluding halo atoms. Independent
        structures can share a call. On allocation failure, split between structures
        first, then between centers of a single structure.
    """

    def __init__(self, path, *, devices=None, max_centers=None):
        require_cuda()
        if max_centers is not None and (
            type(max_centers) is not int or max_centers < 1
        ):
            raise ValueError("max_centers must be a positive integer or None.")
        self.max_centers = max_centers
        if devices is None:
            devices = [torch.cuda.current_device()]
        self.devices = tuple(
            torch.device("cuda", d) if isinstance(d, int) else torch.device(d)
            for d in devices
        )
        if any(d.type != "cuda" for d in self.devices):
            raise ValueError("Domain inference requires CUDA devices.")
        self.devices = tuple(
            d
            if d.index is not None
            else torch.device("cuda", torch.cuda.current_device())
            for d in self.devices
        )
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError("Supply at least one device and name each GPU only once.")
        self.path = path
        from tace.execution.compile.aot import load_aotinductor

        program = load_aotinductor(path, self.devices[0], single_threaded=True)
        if (
            "energy_owner" not in program.input_keys
            or "tace_domain_depth" not in program.metadata
            or not {"node_energy", "forces", "stress"} <= set(program.output_keys)
        ):
            raise ValueError(
                "Expected an TACE execution domain package for energy, forces and stress."
            )
        self.programs = {self.devices[0]: program}
        self.depth = int(program.metadata["tace_domain_depth"])
        self.batched = (
            not program.fixed_inputs
            and program.metadata.get("tace_independent_efs") == "1"
            and int(program.metadata.get("tace_export_num_graphs", 1)) > 1
        )
        self.fidelity = program.fidelity_idx
        self.cutoff = program.cutoff
        self._lock = Lock()
        self._topology = None
        self._plans = {}
        self._retry_limit = None
        self._retry_graphs = None
        self._retry_shape = None

    @torch.inference_mode()
    def _run(self, device, topology, graph, core, targets, fields):
        from tace.execution.compile.aot import load_aotinductor

        positions, lattice, pbc, species, key, fidelities, state = fields
        if core is None:
            offsets = topology.ptr[graph.start : graph.stop + 1]
            nodes = slice(offsets[0], offsets[-1])
            index, shifts = topology.contiguous_edges(nodes.start, nodes.stop)
            ptr = offsets - nodes.start
            owned = None
        else:
            try:
                nodes, index, shifts, owned = topology.domain(
                    core,
                    graph.start,
                    self.depth,
                    device if isinstance(topology, LocalTopology) else targets,
                )
            except RuntimeError as exc:
                if len(core) == 1 or not is_cuda_allocation_error(exc):
                    raise
                return None
            ptr = np.array([0, len(nodes)], dtype=np.int64)
        n = int(ptr[-1])
        with torch.cuda.device(device):
            if device not in self.programs:
                self.programs[device] = load_aotinductor(
                    self.path, device, single_threaded=True
                )

            def tensor(a, dtype):
                a = np.asarray(a)
                if not (a.flags.c_contiguous and a.flags.writeable):
                    a = np.array(a, copy=True, order="C")
                return torch.from_numpy(a).to(device=device).to(dtype=dtype)

            try:
                result = self.programs[device](
                    {
                        "positions": tensor(positions[nodes], torch.float64),
                        "lattice": tensor(lattice[graph], torch.float64),
                        "pbc": tensor(pbc[graph], torch.bool),
                        key: tensor(species[nodes], torch.int64),
                        "edge_index": tensor(index, torch.int64),
                        "edge_shifts": tensor(shifts, torch.int64),
                        "batch": torch.zeros(n, device=device, dtype=torch.int64)
                        if len(ptr) == 2
                        else tensor(
                            np.repeat(np.arange(len(ptr) - 1), np.diff(ptr)),
                            torch.int64,
                        ),
                        "ptr": tensor(ptr, torch.int64),
                        "fidelity_idx": tensor(fidelities[graph], torch.int64),
                        **{
                            k: tensor(v[graph], torch.float64) for k, v in state.items()
                        },
                        "energy_owner": torch.ones(n, device=device, dtype=torch.bool)
                        if owned is None
                        else tensor(owned, torch.bool),
                    }
                )
                return (
                    nodes,
                    owned,
                    result["node_energy"].cpu(),
                    result["forces"].cpu(),
                    result["stress"].cpu(),
                )
            except RuntimeError as exc:
                if (
                    not is_cuda_allocation_error(exc)
                    or (n if core is None else len(core)) <= 1
                ):
                    raise
        return None

    def __call__(self, data, *, topology=None):
        """Evaluate the current graph without a global allocation on the GPU.

        Parameters
        ----------
        data : mapping of str to CPU tensors or arrays
            TACE graph with positions and row-vector cells in angstroms, PBC,
            element indices or atomic numbers, graph offsets and optional fidelity indices.
        topology : DomainTopology, optional
            Exact current connectivity, including periodic images, in the same atom
            order. Without prebuilt edges, construct complete local neighborhoods
            with a halo covering the model's full message-passing depth.
            Rebuild the topology if the active neighbors change.

        Returns
        -------
        dict of str to torch.Tensor
            CPU FP64 energy ``(B,)`` and node energies ``(N,)`` in eV, forces
            ``(N, 3)`` in eV/angstrom and stress ``(B, 3, 3)`` in eV/angstrom³.
        """
        with self._lock:
            return self._evaluate(data, topology)

    def _evaluate(self, data, topology):
        pos, cell, pbc, ptr = (
            host_array(data[k]) for k in ("positions", "lattice", "pbc", "ptr")
        )
        if "energy_owner" in data:
            raise ValueError(
                "DomainPotential assigns every atom to exactly one center domain."
            )
        key = "node_type" if "node_type" in data else "atomic_numbers"
        species = host_array(data[key])
        b, n = len(ptr) - 1, len(pos)
        if topology is None and "edge_index" not in data and "edge_shifts" not in data:
            if (
                ptr.ndim != 1
                or b < 1
                or ptr.dtype.kind not in "iu"
                or ptr[0] != 0
                or (np.diff(ptr) <= 0).any()
            ):
                raise ValueError("Expected increasing atom offsets starting at zero.")
            topology = LocalTopology(pos, cell, pbc, ptr, self.cutoff)
        elif topology is None:
            topology = DomainTopology(
                host_array(data["edge_index"]), host_array(data["edge_shifts"]), ptr
            )
        if (
            not np.array_equal(topology.ptr, ptr)
            or n != ptr[-1]
            or pos.shape != (n, 3)
            or cell.shape != (b, 3, 3)
            or pbc.shape != (b, 3)
            or species.shape != (n,)
            or species.dtype.kind not in "iu"
        ):
            raise ValueError(
                "Frame fields and topology must describe the same atoms and graph boundaries."
            )
        ptr = topology.ptr
        if data.get("batch") is not None:
            batch = host_array(data["batch"])
            if (
                batch.shape != (n,)
                or batch.dtype.kind not in "iu"
                or not np.array_equal(batch[ptr[:-1]], np.arange(b))
                or not np.array_equal(batch[ptr[1:] - 1], np.arange(b))
                or (batch[1:] < batch[:-1]).any()
            ):
                raise ValueError(
                    "batch must agree with the contiguous graph ranges in ptr."
                )
        fids = (
            host_array(data["fidelity_idx"])
            if data.get("fidelity_idx") is not None
            else np.full(b, self.fidelity)
        )
        if fids.shape != (b,) or fids.dtype.kind not in "iu":
            raise ValueError("fidelity_idx requires one integer per structure.")
        state = {
            k: host_array(data[k]).reshape(b)
            for k in STATE_FIELDS
            if data.get(k) is not None
        }
        fields = pos, cell, pbc, species, key, fids, state
        values = torch.empty(n, dtype=torch.float64)
        forces = torch.zeros(n, 3, dtype=torch.float64)
        stress = torch.zeros(b, 3, 3, dtype=torch.float64)
        if self._topology is None or self._topology() is not topology:
            self._topology, self._plans = ref(topology), {}
        # Only retain the allocation bound across similar frames, never their edges.
        streamed = isinstance(topology, LocalTopology)
        shape = n, b, None if streamed else int(topology.offsets[-1]).bit_length()
        if self._retry_shape != shape:
            self._retry_shape, self._retry_limit, self._retry_graphs = shape, None, None

        def domains():
            ndev = len(self.devices)
            if streamed:
                limit = min(self.max_centers or 16384, self._retry_limit or 16384)
                for g in range(b):
                    size = ptr[g + 1] - ptr[g]
                    for core in topology.centers(
                        g, min(limit, (size + ndev - 1) // ndev)
                    ):
                        yield slice(g, g + 1), core, None
                return
            ranges = (
                topology.graph_ranges(
                    ndev,
                    min(
                        PACKED_ATOMS,
                        self.max_centers or PACKED_ATOMS,
                        self._retry_limit or PACKED_ATOMS,
                    ),
                    PACKED_EDGES,
                )
                if self.batched and b >= ndev and b > 1
                else ((g, g + 1) for g in range(b))
            )
            for g, end in ranges:
                if end > g + 1:
                    yield slice(g, end), None, None
                    continue
                limit = self.max_centers
                size = ptr[g + 1] - ptr[g]
                if self._retry_limit is not None and size > self._retry_limit:
                    limit = min(limit or size, self._retry_limit)
                if limit is None:
                    parts = max(1, ndev // b + int(g < ndev % b))
                    if parts == 1:
                        yield slice(g, end), None, None
                        continue
                    if g not in self._plans:
                        self._plans[g] = topology.partition(pos, g, self.depth, parts)
                    for core, targets in self._plans[g]:
                        yield (
                            slice(g, end),
                            None if size == len(core) else core,
                            targets,
                        )
                    continue
                if size <= limit:
                    yield slice(g, end), None, None
                    continue
                stack = [np.arange(ptr[g], ptr[g + 1])]
                while stack:
                    ids = stack.pop()
                    if len(ids) > limit:
                        stack.extend(reversed(split_centers(pos, ids)))
                    else:
                        yield slice(g, end), ids, None

        work, retry = iter(domains()), deque()

        def next_domain():
            job = retry.popleft() if retry else next(work, None)
            if job is not None and self._retry_graphs:
                graph, core, _ = job
                split = graph.start + self._retry_graphs
                if core is None and split < graph.stop:
                    retry.appendleft((slice(split, graph.stop), None, None))
                    return slice(graph.start, split), None, None
            return job

        def collect(job, result):
            graph, core, _ = job
            if result is None:
                if graph.stop > graph.start + 1:
                    count = (graph.stop - graph.start + 1) // 2
                    self._retry_graphs = min(self._retry_graphs or count, count)
                    retry.appendleft(job)
                    return
                if core is None:
                    core = np.arange(ptr[graph.start], ptr[graph.stop])
                self._retry_limit = min(
                    self._retry_limit or len(core), (len(core) + 1) // 2
                )
                retry.extend((graph, part, None) for part in split_centers(pos, core))
                return
            nodes, owned, energies, local_forces, local_stress = result
            if owned is None:
                values[nodes], forces[nodes], stress[graph] = (
                    energies,
                    local_forces,
                    local_stress,
                )
                return
            # Atom IDs are unique inside this domain. Different domains may share halo atoms.
            values[nodes[owned]] = energies[owned].to(values.dtype)
            forces[nodes] += local_forces
            stress[graph] += local_stress

        if len(self.devices) == 1:
            while (job := next_domain()) is not None:
                collect(job, self._run(self.devices[0], topology, *job, fields))
        else:
            from tace.execution.compile.aot import package_precision

            # All workers share the CUDA matrix policy until the last one exits.
            with (
                package_precision(self.programs[self.devices[0]]),
                ThreadPoolExecutor(len(self.devices)) as pool,
            ):
                pending = deque()
                idle = deque(self.devices)
                while True:
                    while idle and (job := next_domain()) is not None:
                        device = idle.popleft()
                        pending.append(
                            (
                                device,
                                job,
                                pool.submit(self._run, device, topology, *job, fields),
                            )
                        )
                    if not pending:
                        break
                    device, job, future = pending.popleft()
                    collect(job, future.result())
                    idle.append(device)
        return {
            "energy": torch.stack(
                [values[ptr[g] : ptr[g + 1]].sum() for g in range(b)]
            ),
            "node_energy": values,
            "forces": forces,
            "stress": stress,
        }
