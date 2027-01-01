################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""CPU and file-backed incoming edge rows for exact spatial energy domains."""

from pathlib import Path

import numpy as np

EDGE_BLOCK = 1 << 18


def search_atoms(positions, cell, pbc, owned, cutoff):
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


def morton_order(positions):
    """Interleave 21 bits per axis; coordinates themselves are never quantized."""
    xyz = np.asarray(positions, dtype=np.float64)
    xyz = xyz - xyz.min(axis=0)
    xyz /= np.maximum(xyz.max(axis=0), np.finfo(np.float64).tiny)
    xyz = (xyz * ((1 << 21) - 1)).astype(np.uint64)
    for shift, mask in (
        (32, 0x1F00000000FFFF),
        (16, 0x1F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        xyz = (xyz | (xyz << shift)) & mask
    x, y, z = xyz.T
    return (x | (y << 1) | (z << 2)).argsort(kind="stable")


def split_centers(positions, nodes, *, parts=2):
    """Bisect owned atoms along their longest Cartesian extent."""
    xyz = positions[nodes]
    axis = np.ptp(xyz, axis=0).argmax()
    mid = len(nodes) * (parts // 2) // parts
    order = np.argpartition(xyz[:, axis], mid)
    return nodes[order[:mid]], nodes[order[mid:]]


def center_parts(positions, nodes, parts):
    if parts == 1:
        yield nodes
        return
    left, right = split_centers(positions, nodes, parts=parts)
    yield from center_parts(positions, left, parts // 2)
    yield from center_parts(positions, right, parts - parts // 2)


def spatial_owners(positions, parts):
    """Assign each atom to one spatial rank, with counts differing by at most one."""
    n = len(positions)
    if not 1 <= parts <= n:
        raise ValueError("Expected at least one atom per rank.")
    owners = np.empty(n, dtype=np.int32)
    for rank, ids in enumerate(center_parts(positions, np.arange(n), parts)):
        owners[ids] = rank
    return owners


class LocalTopology:
    """Build a domain's incoming rows with a full message-passing halo."""

    def __init__(self, pos, lattice, pbc, ptr, cutoff, *, skin=0.0, previous=None):
        self.positions, self.lattice, self.pbc = pos, lattice, pbc
        self.ptr, self.cutoff, self.skin = np.asarray(ptr), cutoff, skin
        self.previous = previous or {}
        self.blocks, self.budget = {}, {}

    def centers(self, graph, limit):
        start, end = self.ptr[graph : graph + 2]
        positions = self.positions[start:end]
        if len(positions) <= limit:
            yield np.arange(start, end)
            return
        if self.pbc[graph].any():
            from ase.geometry import complete_cell

            cell = complete_cell(self.lattice[graph])
            scaled = positions @ np.linalg.inv(cell)
            scaled[:, self.pbc[graph]] %= 1
            positions = scaled @ cell
        order = morton_order(positions) + start
        for i in range(0, len(order), limit):
            yield np.sort(order[i : i + limit])

    def domain(self, core, graph, depth, device):
        from tace.dataset.neighbors import get_neighborhood_batch

        start, end = self.ptr[graph : graph + 2]
        pos = self.positions[start:end]
        cell, flags = self.lattice[graph], self.pbc[graph]
        rows = search_atoms(pos, cell, flags, core - start, self.cutoff * depth)
        if rows is None:
            rows = np.arange(len(pos))
        elif len(rows) == 1 and len(pos) > 1:
            rows = np.sort([rows[0], int(rows[0] == 0)])
        ptr = np.array([0, len(rows)])
        if self.skin:
            from tace.dataset.verlet import DeviceNeighborList
            from tace.execution.memory import available_bytes

            key = (device, graph, core[0])
            if device not in self.budget:
                self.budget[device] = (
                    1 << 30 if str(device) == "cpu" else available_bytes(device) // 8
                )
            search = self.previous.pop(key, None) or DeviceNeighborList(
                device, self.skin
            )
            index, shifts, _, _ = search(
                positions=pos[rows],
                cutoff=self.cutoff,
                pbc=flags,
                lattice=cell,
                backend="alchemiops",
            )
            if not isinstance(index, np.ndarray):
                index, shifts = index.cpu().numpy(), shifts.cpu().numpy()
                if search.verlet.nbytes <= self.budget[device]:
                    self.budget[device] -= search.verlet.nbytes
                    self.blocks[key] = search
        else:
            index, shifts, _ = get_neighborhood_batch(
                pos[rows], ptr, self.cutoff, pbc=flags, lattice=cell, device=device
            )
        topology = DomainTopology(index, shifts, ptr)
        nodes, index, shifts, owned = topology.domain(
            np.searchsorted(rows, core - start), 0, depth
        )
        return rows[nodes] + start, index, shifts, owned


class DomainTopology:
    """Store a directed, periodic graph by receiver, in RAM or in a directory.

    Parameters
    ----------
    edge_index : array-like
        CPU integer source and receiver rows of shape ``(2, E)``.
    edge_shifts : array-like
        Integer lattice image offsets of shape ``(E, 3)``, in unit cells.
    ptr : array-like
        CPU graph offsets of shape ``(B + 1,)``. No edge may cross a graph boundary.
    directory : path-like, optional
        New directory for memory-mapped topology arrays. No atom positions are stored.
    """

    def __init__(self, edge_index, edge_shifts, ptr, *, directory=None):
        index, shifts, ptr = map(np.asarray, (edge_index, edge_shifts, ptr))
        if index.ndim != 2 or index.shape[0] != 2 or index.dtype.kind not in "iu":
            raise ValueError("edge_index must be a (2, E) integer CPU array.")
        edges = index.shape[1]
        if shifts.shape != (edges, 3) or shifts.dtype.kind not in "iuf":
            raise ValueError(
                "edge_shifts must contain three lattice coefficients per edge."
            )
        if (
            ptr.ndim != 1
            or ptr.dtype.kind not in "iu"
            or len(ptr) < 2
            or ptr[0] != 0
            or np.any(ptr[1:] <= ptr[:-1])
        ):
            raise ValueError(
                "ptr must describe nonempty consecutive graphs starting at zero."
            )
        n = int(ptr[-1])
        offsets = np.zeros(n + 1, dtype=np.int64)
        smallest = largest = 0
        sorted_receivers = True
        last = -1
        blocks = range(0, edges, EDGE_BLOCK)
        for start in blocks:
            section = slice(start, start + EDGE_BLOCK)
            src, dst = index[:, section]
            if min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n:
                raise ValueError("Edge outside the declared atom array.")
            if len(ptr) > 2 and np.any(
                np.searchsorted(ptr[1:], src, side="right")
                != np.searchsorted(ptr[1:], dst, side="right")
            ):
                raise ValueError("An edge connects two different structures.")
            delta = shifts[section]
            if delta.dtype.kind == "f" and (
                not np.isfinite(delta).all()
                or not np.equal(delta, np.trunc(delta)).all()
            ):
                raise ValueError("Lattice image offsets must be finite integers.")
            smallest = min(smallest, int(delta.min()))
            largest = max(largest, int(delta.max()))
            sorted_receivers &= last <= int(dst[0]) and not np.any(dst[1:] < dst[:-1])
            last = int(dst[-1])
            np.add.at(offsets[1:], dst, 1)
        offsets.cumsum(out=offsets)
        shift_dtype = next(
            (
                t
                for t in (np.int8, np.int16, np.int32, np.int64)
                if np.iinfo(t).min <= smallest <= largest <= np.iinfo(t).max
            ),
            None,
        )
        if shift_dtype is None:
            raise ValueError("Lattice image offsets exceed int64 range.")
        path = Path(directory) if directory is not None else None
        if path is not None:
            path.mkdir(parents=True, exist_ok=False)

        def array(name, shape, dtype):
            if path is None:
                return np.empty(shape, dtype=dtype)
            return np.lib.format.open_memmap(
                path / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
            )

        self.sources = array(
            "sources",
            (edges,),
            np.int32 if n - 1 <= np.iinfo(np.int32).max else np.int64,
        )
        self.shifts = array("shifts", (edges, 3), shift_dtype)
        self.offsets, self.ptr = offsets, ptr.astype(np.int64, copy=True)
        cursor = None if sorted_receivers else offsets[:-1].copy()
        for start in blocks:
            section = slice(start, min(edges, start + EDGE_BLOCK))
            src, dst = index[:, section]
            if cursor is None:
                self.sources[section], self.shifts[section] = src, shifts[section]
            else:
                order = dst.argsort(kind="stable")
                target = dst[order]
                first = np.r_[0, 1 + np.flatnonzero(target[1:] != target[:-1])]
                unique = target[first]
                counts = np.diff(np.r_[first, len(target)])
                rows = np.arange(len(target)) + np.repeat(
                    cursor[unique] - first, counts
                )
                self.sources[rows], self.shifts[rows] = (
                    src[order],
                    shifts[section][order],
                )
                cursor[unique] += counts
        if path is not None:
            self.sources.flush()
            self.shifts.flush()
            np.save(path / "offsets.npy", self.offsets)
            np.save(path / "ptr.npy", self.ptr)
        for data in (self.offsets, self.ptr, self.sources, self.shifts):
            data.flags.writeable = False

    @classmethod
    def open(cls, directory):
        """Open a completed topology without loading its arrays into RAM."""
        topology = cls.__new__(cls)
        for key in ("ptr", "offsets", "sources", "shifts"):
            setattr(
                topology,
                key,
                np.load(
                    Path(directory) / (key + ".npy"), mmap_mode="r", allow_pickle=False
                ),
            )
        return topology

    def rows(self, targets):
        if targets[-1] - targets[0] + 1 == len(targets):
            offsets = self.offsets[targets[0] : targets[-1] + 2]
            return slice(offsets[0], offsets[-1]), np.diff(offsets)
        starts = self.offsets[targets]
        counts = self.offsets[targets + 1] - starts
        ends = np.cumsum(counts)
        edges = np.arange(ends[-1]) + np.repeat(starts + counts - ends, counts)
        return edges, counts

    def graph_ranges(self, parts, max_atoms, max_edges):
        """Yield contiguous ranges of independent graphs, bounded by atoms and edges."""
        atoms = self.ptr
        edges = self.offsets[atoms]
        graphs = len(atoms) - 1
        parts = min(graphs, parts)
        work = edges + atoms
        start = 0
        for rank in range(1, parts + 1):
            boundary = graphs
            if rank < parts:
                goal = int(work[-1]) * rank // parts
                right = int(work.searchsorted(goal))
                nearest = right - int(goal - work[right - 1] < work[right] - goal)
                boundary = min(max(start + 1, nearest), graphs - (parts - rank))
            while start < boundary:
                stop = min(
                    boundary,
                    atoms.searchsorted(atoms[start] + max_atoms, side="right") - 1,
                    edges.searchsorted(edges[start] + max_edges, side="right") - 1,
                )
                stop = max(start + 1, int(stop))
                yield start, stop
                start = stop

    def contiguous_edges(self, lo, hi):
        """Return local directed edges and image offsets for consecutive whole graphs."""
        offsets = self.offsets[lo : hi + 1]
        rows = slice(offsets[0], offsets[-1])
        index = np.empty((2, offsets[-1] - offsets[0]), dtype=self.sources.dtype)
        np.subtract(self.sources[rows], lo, out=index[0])
        index[1] = np.repeat(np.arange(hi - lo, dtype=index.dtype), np.diff(offsets))
        return index, self.shifts[rows]

    def receivers(self, core, graph, depth):
        lo, hi = self.ptr[graph : graph + 2]
        if len(core) == hi - lo:
            return np.arange(lo, hi)
        targets = frontier = np.sort(core)
        for _ in range(depth - 1):
            edges, _ = self.rows(frontier)
            frontier = np.setdiff1d(
                np.unique(self.sources[edges]), targets, assume_unique=True
            )
            if not len(frontier):
                break
            targets = np.union1d(targets, frontier)
        return targets

    def partition(self, positions, graph, depth, parts):
        """Choose disjoint centers using the actual number of incoming halo edges."""
        lo, hi = self.ptr[graph : graph + 2]
        ids = np.arange(lo, hi)
        count = self.offsets[hi] - self.offsets[lo]
        if parts == 1 or count < 16_384 or len(ids) < parts:
            return [(ids, None)]
        plan = []
        for core in center_parts(positions, ids, parts):
            targets = self.receivers(core, graph, depth)
            edges = np.sum(self.offsets[targets + 1] - self.offsets[targets])
            if edges >= 0.9 * count:
                return [(ids, None)]
            plan.append((core, targets))
        return plan

    def rank_rows(self, positions, rank, parts):
        """Pack owned receivers first and one-hop ghosts in peer rank order."""
        n = int(self.ptr[-1])
        if (
            len(self.ptr) != 2
            or positions.shape != (n, 3)
            or not 0 <= rank < parts <= n
        ):
            raise ValueError("Expected one structure with at least one atom per rank.")
        owners = spatial_owners(positions, parts)
        owned = np.flatnonzero(owners == rank)
        edges, counts = self.rows(owned)
        src = self.sources[edges]
        adjacent = np.zeros(n, dtype=bool)
        adjacent[src] = True
        ghosts = np.flatnonzero(adjacent & (owners != rank))
        peers = owners[ghosts]
        nodes = np.concatenate((owned, ghosts[peers.argsort(kind="stable")]))
        numbering = np.empty(n, dtype=self.sources.dtype)
        numbering[nodes] = np.arange(len(nodes), dtype=numbering.dtype)
        index = np.empty((2, len(src)), dtype=numbering.dtype)
        index[0] = numbering[src]
        index[1] = np.repeat(np.arange(len(owned)), counts)
        return nodes, index, self.shifts[edges], np.bincount(peers, minlength=parts)

    def domain(self, core, graph, depth, targets=None):
        lo, hi = self.ptr[graph : graph + 2]
        if targets is None:
            targets = self.receivers(core, graph, depth)
        if len(targets) == hi - lo:
            nodes = targets
            index, shifts = self.contiguous_edges(lo, hi)
        else:
            edges, counts = self.rows(targets)
            senders = self.sources[edges]
            nodes = np.union1d(targets, senders)
            if len(nodes) == 1 and hi - lo > 1:
                # Preserve the released graph-level isolated-atom affine rule.
                nodes = np.sort([nodes[0], lo if nodes[0] != lo else lo + 1])
            if nodes[-1] - nodes[0] + 1 == len(nodes):
                source, targets_local = senders - nodes[0], targets - nodes[0]
            else:
                source, targets_local = (
                    np.searchsorted(nodes, senders),
                    np.searchsorted(nodes, targets),
                )
            target = np.repeat(targets_local, counts)
            index = np.empty((2, len(source)), dtype=self.sources.dtype)
            index[0], index[1] = source, target
            shifts = self.shifts[edges]
        if len(nodes) == len(core):
            owned = np.ones(len(nodes), dtype=bool)
        else:
            owned = np.zeros(len(nodes), dtype=bool)
            owned[np.searchsorted(nodes, core)] = True
        return nodes, index, shifts, owned
