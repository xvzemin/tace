################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Rank-local frozen inference with one-hop feature and force exchange."""

import numpy as np
import torch
import torch.distributed as dist

from tace.execution.registry import require_cuda

from .domains import host_array


def _search_atoms(positions, cell, pbc, owned, cutoff):
    if pbc.any():
        from ase.geometry import complete_cell

        cell = complete_cell(cell)
        condition = np.linalg.cond(cell)
        if not np.isfinite(condition) or condition > 1e8:
            return None
        inverse = np.linalg.inv(cell)
        coord = (positions - positions[owned[0]]) @ inverse
        # A Cartesian ball of radius R has this half-width on each fractional axis.
        margin = cutoff * np.linalg.norm(inverse, axis=0)
    else:
        coord = positions - positions[owned[0]]
        condition, margin = 1.0, cutoff
    tile = coord[owned]
    lo, hi = tile.min(axis=0), tile.max(axis=0)
    delta = coord - (lo + 0.5 * (hi - lo))
    delta[:, pbc] -= np.rint(delta[:, pbc])
    tol = 32 * np.finfo(np.float64).eps * condition * (1 + np.abs(coord).max(axis=0))
    keep = (np.abs(delta) <= 0.5 * (hi - lo) + margin + tol).all(axis=1)
    return None if keep.all() else np.flatnonzero(keep)


def _device_rows(matrix, counts, images, owners, rank, parts, pbc):
    # Keep the original source -> target orientation, including periodic self images.
    n, capacity = matrix.shape
    valid = torch.arange(capacity, device=matrix.device) < counts[:, None]
    if parts > 1:
        owner = torch.cat((owners, owners.new_tensor([-1])))
        valid = valid & (owner[matrix.masked_fill(~valid, n)] == rank)
    src, slot = valid.nonzero(as_tuple=True)
    dst = matrix[src, slot].long()
    shifts = images[src, slot] * pbc.to(images.dtype)
    keep = (src != dst) | shifts.any(1)
    src, dst, shifts = src[keep], dst[keep], shifts[keep]
    order = dst.argsort(stable=True)
    src, dst, shifts = src[order], dst[order], shifts[order]
    owned = (owners == rank).nonzero().flatten()
    if parts == 1:
        return owned, torch.stack((src, dst)), shifts, owners.new_zeros(1).long()
    adjacent = torch.zeros(n, dtype=torch.bool, device=owners.device)
    adjacent[src] = True
    ghosts = (adjacent & (owners != rank)).nonzero().flatten()
    peers = owners[ghosts].long()
    ids = torch.cat((owned, ghosts[peers.argsort(stable=True)]))
    numbering = torch.empty_like(owners, dtype=torch.long)
    numbering[ids] = torch.arange(len(ids), device=ids.device)
    index = torch.stack((numbering[src], numbering[dst]))
    return ids, index, shifts, peers.bincount(minlength=parts)


def _geometry_rows(positions, cell, pbc, cutoff, rank, size, device):
    from tace.dataset.neighbour_list import alchemiops_neighbor_matrix
    from tace.execution.host_domains import spatial_owners

    positions, cell = (np.asarray(a, dtype=np.float64) for a in (positions, cell))
    pbc = np.asarray(pbc, dtype=bool)
    if not np.isfinite(positions).all() or not np.isfinite(cell).all():
        raise ValueError("Expected finite positions and cell.")
    if (pbc.all() and np.linalg.det(cell[0]) == 0) or (pbc.any() and not np.any(cell)):
        raise ValueError("A periodic structure requires a valid search cell.")
    owners = spatial_owners(positions, size)
    subset = None
    if size > 1:
        subset = _search_atoms(
            positions,
            cell[0],
            pbc[0],
            np.flatnonzero(owners == rank),
            cutoff,
        )
    if subset is not None:
        positions, owners = positions[subset], owners[subset]
    matrix = alchemiops_neighbor_matrix(
        positions,
        np.array([0, len(positions)]),
        cutoff,
        pbc,
        cell,
        device,
    )
    ids, edges, shifts, receive = _device_rows(
        *matrix,
        torch.as_tensor(owners, device=device),
        rank,
        size,
        torch.as_tensor(pbc[0], device=device),
    )
    if subset is not None:
        ids = torch.as_tensor(subset, device=device)[ids]
    return ids, edges, shifts, receive


class _GhostRows:
    def __init__(self, ids, receive, group):
        self.group = group
        self.receive = receive.tolist()
        self.local = len(ids) - sum(self.receive)
        self.single = len(self.receive) == 1
        if self.single:
            return
        counts = torch.as_tensor(receive, device=ids.device)
        requested = torch.empty_like(counts)
        dist.all_to_all_single(requested, counts, group=group)
        self.send = requested.tolist()
        requested_ids = ids.new_empty(sum(self.send))
        self.transfer(ids[self.local :], requested_ids, self.receive, self.send)
        self.rows = torch.searchsorted(ids[: self.local], requested_ids)

    def transfer(self, src, dst, outgoing, incoming):
        dist.all_to_all_single(dst, src, incoming, outgoing, group=self.group)

    def forward_exchange(self, features, output, width):
        output[: self.local].copy_(features[: self.local])
        if self.single:
            return
        self.transfer(
            features.index_select(0, self.rows),
            output[self.local :],
            self.send,
            self.receive,
        )

    def accumulate(self, features, owned):
        if self.single:
            owned.copy_(features[: self.local])
            return
        peers = features.new_empty((len(self.rows), features.shape[1]))
        self.transfer(features[self.local :], peers, self.receive, self.send)
        owned.copy_(features[: self.local]).index_add_(0, self.rows, peers)

    def reverse_exchange(self, gradients, output, width):
        self.accumulate(gradients, output[: self.local])
        output[self.local :].zero_()


class ExchangePotential:
    """Evaluate one potential across CUDA ranks with per-layer ghost exchange.

    Parameters
    ----------
    path : path-like
        Frozen FP32 package exported with ``--backend optimized --exchange``.
    group : torch.distributed.ProcessGroup, optional
        NCCL group, one process per GPU. Defaults to the initialized world group,
        or to the current CUDA device if no process group is initialized.

    Examples
    --------
    >>> from tace.execution.inference.exchange import ExchangePotential
    >>> model = ExchangePotential("potential-exchange.pt2")  # doctest: +SKIP
    >>> out = model(cpu_graph, topology=topology)  # doctest: +SKIP
    >>> out["forces"].shape == (len(out["node_ids"]), 3)  # doctest: +SKIP
    True
    """

    def __init__(self, path, *, group=None):
        from tace.execution.compile.aot import load_lammps_aotinductor

        require_cuda()
        self.group = group
        if dist.is_initialized():
            self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)
            if self.size > 1 and dist.get_backend(group) != "nccl":
                raise ValueError("Use an NCCL process group with one GPU per rank.")
        elif group is not None:
            raise ValueError("The supplied NCCL process group is not initialized.")
        else:
            self.rank, self.size = 0, 1
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.program = load_lammps_aotinductor(path, self.device, single_threaded=True)
        if (
            self.program.metadata.get("tace_lammps_local_owners") == "1"
            or self.program.model_dtype != torch.float32
            or self.program.metadata.get("tace_matmul") != "ieee"
        ):
            raise ValueError("Expected an IEEE FP32 package with ghost exchange.")
        self.cutoff = self.program.cutoff
        self.topology = None

    def _prepare(self, ids, edges, shifts, receive, n):
        local = len(ids) - int(receive.sum())
        valid = local >= 2 and edges.shape[1] >= 2
        if self.size > 1:
            flag = torch.tensor(int(valid), device=self.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
            valid = bool(flag.item())
        if not valid:
            raise ValueError(
                "Exchange requires at least two owned atoms and two incoming edges per rank. Use DomainPotential for smaller graphs."
            )
        self.node_ids = torch.as_tensor(ids, device=self.device)
        self.exchange = _GhostRows(self.node_ids, receive, self.group)
        self.ids = ids
        self.index = torch.as_tensor(edges, device=self.device).long()
        self.shifts = (
            shifts.to(dtype=torch.float64)
            if isinstance(shifts, torch.Tensor)
            else torch.tensor(shifts, device=self.device, dtype=torch.float64)
        )
        self.batch = self.index.new_zeros(local)
        self.ptr = self.index.new_tensor([0, local])
        self.count = n
        self.order = None

    def _collect(self, ids, values, forces):
        if self.size == 1:
            return {"node_energy": values, "forces": forces}
        n = self.count
        width = (n + self.size - 1) // self.size
        if self.order is None:
            local_ids = ids.new_full((width,), n)
            local_ids[: len(ids)] = ids
            all_ids = ids.new_empty(self.size * width)
            dist.all_gather_into_tensor(all_ids, local_ids, group=self.group)
            self.order = all_ids.argsort()[:n]
        local = values.new_zeros(width, 4)
        local[: len(ids), 0] = values
        local[: len(ids), 1:] = forces
        gathered = values.new_empty(self.size * width, 4)
        dist.all_gather_into_tensor(gathered, local, group=self.group)
        ordered = gathered.index_select(0, self.order)
        return {"node_energy": ordered[:, 0], "forces": ordered[:, 1:]}

    @torch.inference_mode()
    def __call__(self, data, *, topology=None, gather=False):
        """Evaluate one structure collectively on all ranks.

        Parameters
        ----------
        data : mapping
            Identical CPU positions ``(N, 3)`` and cell ``(1, 3, 3)`` in angstroms,
            PBC ``(1, 3)``, and atomic numbers or node types ``(N,)`` on each rank.
            Optional ``fidelity_idx`` has one entry.
        topology : DomainTopology, optional
            Current directed graph of this structure. If omitted, rebuild the
            AlchemiOps graph on CUDA from the input coordinates and cell.
            Pass a new topology when supplied connectivity changes.
        gather : bool, optional
            Return all atomic energies and forces in original atom order on
            every rank. All ranks must use the same setting.

        Returns
        -------
        dict of str to torch.Tensor
            Replicated energy ``(1,)`` in eV and stress ``(1, 3, 3)`` in eV/angstrom³.
            Rank-local ``node_ids``, atomic energies in eV and forces in eV/angstrom
            follow the same order on the rank's GPU. With ``gather=True``,
            atomic arrays are complete and ``node_ids`` is omitted.
        """
        from tace.models.lammps import use_lammps_mliap_data
        from tace.models.utils import stress_from_virials

        if torch.backends.cuda.matmul.allow_tf32:
            raise ValueError(
                "Set torch.set_float32_matmul_precision('highest') for IEEE FP32."
            )
        positions, cell, pbc = (
            host_array(data[k]) for k in ("positions", "lattice", "pbc")
        )
        key = "node_type" if "node_type" in data else "atomic_numbers"
        elements = host_array(data[key])
        n = len(positions)
        if (
            positions.shape != (n, 3)
            or cell.shape != (1, 3, 3)
            or pbc.shape != (1, 3)
            or elements.shape != (len(positions),)
            or elements.dtype.kind not in "iu"
        ):
            raise ValueError(
                "Expected one cell and one element per atom in the topology."
            )
        if (topology is not None and topology.ptr.tolist() != [0, n]) or (
            "ptr" in data and host_array(data["ptr"]).tolist() != [0, n]
        ):
            raise ValueError(
                "The frame and exchange topology must describe the same structure."
            )
        if topology is None:
            self._prepare(
                *_geometry_rows(
                    positions, cell, pbc, self.cutoff, self.rank, self.size, self.device
                ),
                n,
            )
            self.topology = None
            x = torch.as_tensor(positions, dtype=torch.float64, device=self.device)[
                self.node_ids
            ]
            types = torch.as_tensor(elements, dtype=torch.int64, device=self.device)[
                self.node_ids
            ]
        else:
            if self.topology is not topology:
                self._prepare(*topology.rank_rows(positions, self.rank, self.size), n)
                self.topology = topology
            x = torch.as_tensor(
                positions[self.ids], dtype=torch.float64, device=self.device
            )
            types = torch.as_tensor(
                elements[self.ids], dtype=torch.int64, device=self.device
            )
        cell = torch.as_tensor(cell, dtype=torch.float64, device=self.device)
        src, dst = self.index
        vector = torch.addmm(x[dst] - x[src], self.shifts, cell[0])
        inputs = dict(
            edge_vector=vector, edge_index=self.index, batch=self.batch, ptr=self.ptr
        )
        inputs[key] = types
        if data.get("fidelity_idx") is not None:
            inputs["fidelity_idx"] = torch.as_tensor(
                host_array(data["fidelity_idx"]), dtype=torch.int64, device=self.device
            )
        with use_lammps_mliap_data(self.exchange):
            _, values, edge_grad = self.program(inputs)
        force = (
            x.new_zeros(x.shape)
            .index_add_(0, src, edge_grad)
            .index_add_(0, dst, edge_grad, alpha=-1)
        )
        local = self.exchange.local
        owned = x.new_empty(local, 3)
        self.exchange.accumulate(force, owned)
        totals = torch.cat((values.sum().view(1), (vector.T @ edge_grad).reshape(9)))
        if self.size > 1:
            dist.all_reduce(totals, group=self.group)
        virial = totals[1:].reshape(1, 3, 3)
        stress = stress_from_virials(
            -0.5 * (virial + virial.mT), cell, torch.as_tensor(pbc, device=self.device)
        )
        ids = self.node_ids[:local]
        result = (
            self._collect(ids, values, owned)
            if gather
            else dict(node_ids=ids, node_energy=values, forces=owned)
        )
        return dict(energy=totals[:1], stress=stress, **result)
