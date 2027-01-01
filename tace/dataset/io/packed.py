################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Lossless column layout for graphs grouped by central atom."""

from functools import lru_cache

import numpy as np
import torch

from .cache import GRAPH_HEADER, GRAPH_MAGIC, MAX_RECORD_BYTES

LABELS = {
    "total_charge": (1,),
    "total_spin": (1,),
    "energy": (1,),
    "forces": (None, 3),
    "stress": (1, 3, 3),
    "virials": (1, 3, 3),
}
OPTIONAL = (*LABELS, *(f"{k}_weight" for k in LABELS), "hessian_weight")
REQUIRED = {
    "num_nodes",
    "fixed",
    "entropy",
    "atomic_numbers",
    "positions",
    "lattice",
    "pbc",
    "edge_index",
    "edge_shifts",
    "num_neighbors",
    "fidelity_idx",
}
SHIFT_TABLE = np.indices((5, 5, 5), dtype=np.int64).reshape(3, -1).T.copy() - 2


@lru_cache(maxsize=1024)
def graph_layout(nodes, edges, mask, width):
    """Describe the columns from their actual dimensions and present fields."""
    columns = [
        ("entropy", "<f8"),
        ("lattice", "<f8", (1, 3, 3)),
        ("positions", "<f8", (nodes, 3)),
        ("fidelity_idx", "<i8", (1,)),
    ]
    for bit, name in enumerate(OPTIONAL, start=1):
        if mask & (1 << bit):
            shape = LABELS.get(name, (1,))
            columns.append((name, "<f8", (nodes, 3) if shape[0] is None else shape))
    columns.extend(
        [
            ("num_neighbors", "<u2", (nodes,)),
            ("atomic_numbers", "u1", (nodes,)),
            ("pbc", "?", (1, 3)),
            ("fixed", "?", (nodes,)),
        ]
    )
    columns.append(("edge_index", "u1" if nodes <= 256 else "<u2", (edges,)))
    if width:
        columns.append(("edge_shifts", "u1" if width == 1 else "i1", (edges, width)))
    return np.dtype(columns)


def pack_graph(graph, maximum):
    """Use CSR only when the original source order can be recovered exactly."""
    if not REQUIRED.issubset(graph) or graph.keys() - REQUIRED - set(OPTIONAL):
        return None
    n = graph["num_nodes"]
    if type(n) is not int or not 0 < n <= 65536:
        return None
    arrays = {}
    size = GRAPH_HEADER.size
    for key, t in graph.items():
        if key == "num_nodes":
            continue
        if not torch.is_tensor(t) or t.device.type != "cpu":
            return None
        size += t.numel() * t.element_size()
        if size > maximum:
            return None
        arrays[key] = t.detach().numpy()
    index, shifts = arrays["edge_index"], arrays["edge_shifts"]
    if index.ndim != 2 or index.shape[0] != 2:
        return None
    e = index.shape[1]
    if shifts.shape != (e, 3) or index.dtype != np.int64 or shifts.dtype != np.int64:
        return None
    lo, hi = shifts.min(initial=0), shifts.max(initial=0)
    if lo < -128 or hi > 127:
        return None
    width = 0 if lo == hi == 0 else 1 if lo >= -2 and hi <= 2 else 3
    # Bit zero identifies the mandatory per-atom constraint column.
    mask = 1 | sum(1 << bit for bit, k in enumerate(OPTIONAL, start=1) if k in graph)
    layout = graph_layout(n, e, mask, width)
    numbers, counts = arrays["atomic_numbers"], arrays["num_neighbors"]
    if (
        numbers.shape != (n,)
        or counts.shape != (n,)
        or numbers.dtype != np.int64
        or counts.dtype != np.int64
        or numbers.min() < 0
        or numbers.max() > 255
        or counts.min() < 0
        or counts.max() > 65535
        or counts.sum() != e
        or not np.array_equal(index[0], np.repeat(np.arange(n), counts))
        or index[1].min(initial=0) < 0
        or index[1].max(initial=0) >= n
    ):
        return None
    raw = bytearray(GRAPH_HEADER.size + layout.itemsize)
    GRAPH_HEADER.pack_into(raw, 0, GRAPH_MAGIC, n, e, mask, width)
    row = np.ndarray((), layout, buffer=raw, offset=GRAPH_HEADER.size)
    for name, array in arrays.items():
        if name in ("edge_index", "edge_shifts"):
            continue
        column = row[name]
        if column.shape != array.shape or (
            name not in ("atomic_numbers", "num_neighbors")
            and column.dtype != array.dtype
        ):
            return None
        column[...] = array
    row["edge_index"] = index[1]
    if width == 0:
        # Modular differences encode local runs without reordering neighbors.
        targets = row["edge_index"]
        np.subtract(targets[1:], targets[:-1], out=targets[1:])
    elif width == 1:
        row["edge_shifts"][:, 0] = shifts @ (25, 5, 1) + 62
    else:
        row["edge_shifts"] = shifts
    return raw


def unpack_graph(view, fields, numpy_views):
    """Decode only requested columns; keep the backing storage owned by the views."""
    _, n, e, mask, width = GRAPH_HEADER.unpack_from(view)
    if not (
        0 < n <= 65536
        and e <= MAX_RECORD_BYTES // 40
        and mask & 1
        and mask < 1 << (len(OPTIONAL) + 1)
        and width in (0, 1, 3)
    ):
        raise ValueError("Invalid CSR graph dimensions")
    layout = graph_layout(n, e, mask, width)
    if len(view) != GRAPH_HEADER.size + layout.itemsize:
        raise ValueError("Invalid CSR graph payload size")
    payload = view[GRAPH_HEADER.size :]
    row = np.ndarray((), layout, buffer=payload if numpy_views else bytearray(payload))
    result = {"num_nodes": n}
    for name in layout.names:
        if fields is not None and name not in fields:
            continue
        array = row[name]
        if name in ("atomic_numbers", "num_neighbors"):
            array = array.astype(np.int64)
        elif name == "edge_index":
            counts = row["num_neighbors"].astype(np.int64)
            if counts.sum() != e:
                raise ValueError("Invalid CSR neighbor counts")
            index = np.empty((2, e), dtype=np.int64)
            index[0] = np.repeat(np.arange(n), counts)
            if width:
                index[1] = array
            else:
                np.cumsum(array, dtype=array.dtype, out=index[1])
            if index[1].max(initial=0) >= n:
                raise ValueError("Invalid CSR target")
            array = index
        elif name == "edge_shifts":
            if width == 1:
                try:
                    array = SHIFT_TABLE.take(array[:, 0], axis=0)
                except IndexError as exc:
                    raise ValueError("Invalid periodic shift") from exc
            else:
                array = array.astype(np.int64)
        result[name] = array if numpy_views else torch.from_numpy(array)
    if width == 0 and (fields is None or "edge_shifts" in fields):
        zeros = np.zeros((e, 3), dtype=np.int64)
        result["edge_shifts"] = zeros if numpy_views else torch.from_numpy(zeros)
    return result
