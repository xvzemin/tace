################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from __future__ import annotations

from copy import copy
from typing import List, Optional

import ase
import numpy as np
import torch

from .element import TorchElement
from .io.records import (
    AtomicRecord,
    record_from_atoms,
    resolve_property,
    validate_fidelity,
)
from .neighbors import DEFAULT_NL_BACKEND, get_neighborhood
from .quantity import (
    PROPERTIES,
    STATE_FIELDS,
    BatchRule,
    KeySpecification,
    get_need_property,
)

DEFAULT_RULE = BatchRule()
GRAPH_RULES = {"edge_index": BatchRule(1, "nodes")}


class GraphData(dict):
    """Store one structure with attribute and key access.

    Parameters
    ----------
    **fields
        Node count ``num_nodes`` and tensors for the structure.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        if name.startswith("_"):
            super().__setattr__(name, value)
        else:
            self[name] = value

    @property
    def num_edges(self):
        return self["edge_index"].size(1) if "edge_index" in self else 0

    def apply(self, fn):
        for key, value in self.items():
            if torch.is_tensor(value):
                self[key] = fn(value)
        return self

    def to(self, device, non_blocking=False):
        return self.apply(lambda x: x.to(device=device, non_blocking=non_blocking))

    def clone(self):
        return copy(self).apply(torch.clone)


class GraphBatch(GraphData):
    """Pack structures into a disjoint graph with node assignments and offsets."""

    @property
    def num_graphs(self):
        return self.ptr.numel() - 1

    @classmethod
    def from_graphs(cls, graphs, *, rules=None, exclude_keys=()):
        """Concatenate graph fields and convert local indices to batch indices.

        Parameters
        ----------
        graphs : sequence of mappings
            Graphs with the same fields and explicit node counts.
        rules : dict of str to BatchRule, optional
            Per-field overrides for the rules in the property definitions.
        exclude_keys : iterable of str, optional
            Fields to omit.

        Returns
        -------
        GraphBatch
            A batch with ``ptr`` of shape (B + 1,) and ``batch`` of shape (N,).
        """
        if not graphs:
            raise ValueError("Cannot batch an empty sequence of graphs.")
        first = graphs[0]
        skip = {"num_nodes", *exclude_keys}
        keys = first.keys() - skip
        if keys & {"batch", "ptr"} or any(g.keys() - skip != keys for g in graphs):
            raise ValueError("Expected unbatched graphs with identical fields.")
        counts = np.fromiter((g["num_nodes"] for g in graphs), dtype=np.int64)
        ptr = np.concatenate(([0], counts.cumsum()))
        device = next((v.device for v in first.values() if torch.is_tensor(v)), "cpu")
        result = cls(
            num_nodes=int(ptr[-1]),
            ptr=torch.from_numpy(ptr).to(device),
            batch=torch.from_numpy(
                np.repeat(np.arange(len(graphs), dtype=np.int64), counts)
            ).to(device),
        )
        result._sizes = {}
        result._counts = counts.tolist()
        offsets = {"nodes": ptr[:-1].tolist()}
        rules = GRAPH_RULES if not rules else {**GRAPH_RULES, **rules}
        for name in first:
            if name in skip:
                continue
            values = [g[name] for g in graphs]
            value = values[0]
            if not torch.is_tensor(value):
                result[name] = values
                result._sizes[name] = (None, None, None)
                continue
            rule = rules.get(name) or PROPERTIES.get(name, {}).get(
                "batch", DEFAULT_RULE
            )
            dim = rule.dim if value.ndim else None
            shifts = None
            if rule.offset is not None:
                if rule.offset not in ("nodes", "edges") or value.dtype not in (
                    torch.int32,
                    torch.int64,
                ):
                    raise ValueError(
                        f"Invalid index offset for {name}: {rule.offset!r}"
                    )
                if rule.offset == "edges" and "edges" not in offsets:
                    offsets["edges"] = np.cumsum(
                        [0] + [g["edge_index"].size(1) for g in graphs[:-1]]
                    ).tolist()
                shifts = offsets[rule.offset]
            if dim is None:
                result[name] = torch.stack(values)
                sizes = None
            else:
                result[name] = torch.cat(values, dim=dim)
                sizes = [v.size(dim) for v in values]
            if shifts is not None:
                # Shift only the new storage, not the cached input tensors.
                batched = result[name]
                parts = (
                    batched.unbind() if dim is None else batched.split(sizes, dim=dim)
                )
                for part, shift in zip(parts, shifts):
                    if shift:
                        part.add_(shift)
            result._sizes[name] = (dim, sizes, shifts)
        return result

    def to_graphs(self):
        """Split the batch into structures with local indices."""
        graphs = [GraphData(num_nodes=n) for n in self._counts]
        for key, (dim, sizes, shifts) in self._sizes.items():
            values = self[key] if dim is None else self[key].split(sizes, dim=dim)
            for i, (graph, value) in enumerate(zip(graphs, values)):
                graph[key] = value - shifts[i] if shifts is not None else value
        return graphs


def as_tensor(value, dtype):
    # Read-only database views cannot safely back writable Torch tensors.
    if isinstance(value, np.ndarray) and not value.flags.writeable:
        value = value.copy()
    return torch.as_tensor(value, dtype=dtype)


def property_weight(record, name):
    value = record.info.get(f"{name}_weight", record.data.get(f"{name}_weight", 1.0))
    tensor = as_tensor(value, torch.float64)
    if tensor.numel() != 1 or not torch.isfinite(tensor).all() or tensor.item() < 0:
        raise ValueError(f"{name}_weight must be one finite, non-negative scalar")
    return tensor.reshape(1)


def shape_property(value, name, config, num_atoms, num_edges):
    scope = config["scope"]
    shape = config["shape"]["in_data"]
    counts = {
        "per-system": 1,
        "per-atom": num_atoms,
        "per-edge": num_edges,
        "per-pair": num_atoms**2,
    }
    count = counts[scope]
    if count is None:
        raise ValueError("Reading per-edge properties requires num_edges.")
    expected = (count,) + tuple(shape[1:])
    # ASE Voigt ordering: xx, yy, zz, yz, xz, xy.
    if name == "atomic_stresses" and tuple(value.shape) == (num_atoms, 6):
        order = torch.tensor([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
        value = value[:, order]
    elif config["shape"]["shape_fn"] is not None:
        # Already normalized system tensors need no further Voigt conversion.
        if (
            name not in {"stress", "direct_stress", "virials", "direct_virials"}
            or tuple(value.shape) != expected
        ):
            value = config["shape"]["shape_fn"](value, num_atoms=num_atoms)
    if tuple(value.shape) == expected:
        return value
    if scope == "per-system" and tuple(value.shape) == tuple(shape[1:]):
        return value.reshape(expected)
    if scope in {"per-edge", "per-pair", "per-atom"}:
        if value.ndim > 0 and value.shape[0] != count:
            raise ValueError(
                f"{scope} property requires {count} entries, got {value.shape[0]}."
            )
    raise ValueError(
        f"{scope} property {name} has shape {tuple(value.shape)}; expected {expected}."
    )


def read_properties(
    atoms: ase.Atoms | AtomicRecord,
    keyspec: KeySpecification,
    property_names: List[str],
    periodic_cell: bool,
    num_edges: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Resolve labels across ASE namespaces and enforce scope, shape and weights."""
    record = record_from_atoms(atoms)
    data = {}
    for name in property_names:
        try:
            config = PROPERTIES[name]
            value = resolve_property(record, name, keyspec)
            if not periodic_cell and name in {
                "stress",
                "direct_stress",
                "atomic_stresses",
            }:
                value = None
            present = value is not None
            weight = property_weight(record, name)
            if not present and name == "hessian":
                # A missing curvature label must not allocate a dense 3N x 3N array.
                zero = torch.zeros(1, dtype=torch.float64)
                data[name] = zero.expand(len(record) ** 2, 3, 3)
                data["hessian_weight"] = zero.clone()
                continue
            if not present:
                if config["scope"] == "per-edge" and num_edges is None:
                    raise ValueError("Reading per-edge properties requires num_edges.")
                value = config["default_value_fn"](
                    len(record), config["type"], num_edges=num_edges
                )
                weight = torch.zeros(1, dtype=torch.float64)
            if config["type"] == "float":
                value = as_tensor(value, torch.float64)
            elif config["type"] == "int":
                if name == "fidelity_idx":
                    value = validate_fidelity(value) if present else 0
                value = as_tensor(value, torch.int64)
            else:
                raise TypeError(f"Unsupported property type: {config['type']}")
            value = shape_property(value, name, config, len(record), num_edges)
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains NaN or infinite values.")
            if config["requires_periodic_cell"] and not periodic_cell:
                if present and weight.item() > 0:
                    raise ValueError(
                        f"{name} labels require a periodic direction and a non-singular cell; use {name}_weight=0 to ignore them."
                    )
                value = torch.zeros_like(value)
            data[name] = value
            data[f"{name}_weight"] = weight
        except (TypeError, ValueError, RuntimeError) as exc:
            raise RuntimeError(f"Failed to read property {name}: {exc}") from exc
    return data


def record_geometry(record):
    numbers = np.asarray(record.numbers)
    if numbers.ndim != 1 or numbers.dtype.kind not in "iu" or np.any(numbers <= 0):
        raise ValueError(
            "Atomic numbers must be a one-dimensional array of positive integers."
        )
    positions = np.asarray(record.positions, dtype=np.float64)
    lattice = np.asarray(record.cell, dtype=np.float64)
    pbc = np.asarray(record.pbc)
    if positions.shape != (len(numbers), 3) or not np.isfinite(positions).all():
        raise ValueError(
            "Positions must have shape (num_atoms, 3) and contain finite values."
        )
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        raise ValueError("The cell must have shape (3, 3) and contain finite values.")
    if pbc.shape != (3,) or not np.isin(pbc, (False, True)).all():
        raise ValueError("PBC must contain three boolean values.")
    pbc = tuple(bool(value) for value in pbc)
    volume = abs(np.linalg.det(lattice))
    if all(pbc) and volume == 0:
        raise ValueError("A fully periodic structure requires a non-singular cell.")
    return numbers, positions, lattice, pbc, bool(any(pbc) and volume > 0)


def from_record(
    element: TorchElement,
    record: AtomicRecord,
    cutoff: float,
    keyspec: KeySpecification,
    target_property: List[str],
    embedding_property: List[str],
    training: bool = True,
    neighborlist_backend: str = DEFAULT_NL_BACKEND,
    *,
    neighborhood=None,
    **kwargs,
):
    """Build one graph with an optional neighbor builder or precomputed edges."""
    if "dtype" in kwargs:
        raise TypeError(
            "Graph data always use float64; set the model dtype separately."
        )
    record = record_from_atoms(record)
    geometry = record_geometry(record)
    _, positions, lattice, pbc, _ = geometry
    if neighborhood is None or callable(neighborhood):
        builder = get_neighborhood if neighborhood is None else neighborhood
        neighborhood = builder(
            positions=positions,
            cutoff=cutoff,
            pbc=pbc,
            lattice=lattice,
            backend=neighborlist_backend,
        )
    properties = get_need_property(target_property, embedding_property, training)
    return assemble_graph(record, geometry, neighborhood, keyspec, properties)


def assemble_graph(record, geometry, neighborhood, keyspec, properties):
    """Combine validated geometry, neighbors and labels into one graph."""
    numbers, positions, _, _, periodic_cell = geometry
    edge_index, edge_shifts, pbc, lattice = neighborhood
    fidelity = resolve_property(record, "fidelity_idx", keyspec)
    fidelity = 0 if fidelity is None else validate_fidelity(fidelity)
    entropy = as_tensor(
        record.info.get("entropy", record.data.get("entropy", 1.0)), torch.float64
    )
    if entropy.numel() != 1 or not torch.isfinite(entropy).all():
        raise ValueError("entropy must be one finite scalar")
    if isinstance(edge_index, torch.Tensor):
        source = edge_index[0].long()
        counts = source.new_zeros(len(record)).index_add_(
            0, source, torch.ones_like(source)
        )
    else:
        counts = np.bincount(edge_index[0], minlength=len(record))
    data = {
        "entropy": entropy.reshape(()),
        "atomic_numbers": as_tensor(numbers, torch.int64),
        "fixed": torch.from_numpy(record.fixed_atoms()),
        "lattice": as_tensor(lattice, torch.float64).reshape(1, 3, 3),
        "pbc": torch.tensor([pbc], dtype=torch.bool),
        "positions": as_tensor(positions, torch.float64),
        "edge_index": as_tensor(edge_index, torch.int64),
        "edge_shifts": as_tensor(edge_shifts, torch.int64),
        "num_neighbors": as_tensor(counts, torch.int64),
        "fidelity_idx": torch.tensor([fidelity], dtype=torch.int64),
    }
    data.update(
        read_properties(
            record,
            keyspec,
            list(dict.fromkeys((*properties, *STATE_FIELDS))),
            periodic_cell,
            num_edges=edge_index.shape[1],
        )
    )
    return GraphData(num_nodes=len(record), **data)


def from_atoms(
    element: TorchElement,
    atoms: ase.Atoms,
    cutoff: float,
    keyspec: KeySpecification,
    target_property: List[str],
    embedding_property: List[str],
    training: bool = True,
    neighborlist_backend: str = DEFAULT_NL_BACKEND,
    **kwargs,
):
    """ASE compatibility adapter for :func:`from_record`."""
    return from_record(
        element,
        record_from_atoms(atoms),
        cutoff,
        keyspec,
        target_property,
        embedding_property,
        training,
        neighborlist_backend,
        **kwargs,
    )


def batch_geometry(geometry):
    """Pack validated geometry for one neighbor-search batch."""
    ptr = np.concatenate(
        ([0], np.cumsum([len(item[0]) for item in geometry], dtype=np.int64))
    )
    positions = np.concatenate([item[1] for item in geometry], axis=0)
    cells = np.stack([item[2] for item in geometry])
    pbc = np.asarray([item[3] for item in geometry], dtype=bool)
    return dict(positions=positions, ptr=ptr, pbc=pbc, lattice=cells)


def from_records(element, records, *, device=None, neighborhood=None, **options):
    """Build a graph batch, optionally using precomputed packed neighbors."""
    from .neighbors import get_neighborhood_batch

    records = [record_from_atoms(record) for record in records]
    if not records:
        return []
    if "dtype" in options:
        raise TypeError(
            "Graph data always use float64; set the model dtype separately."
        )
    validated = [record_geometry(record) for record in records]
    geometry = batch_geometry(validated)
    properties = get_need_property(
        options["target_property"],
        options["embedding_property"],
        options.get("training", True),
    )
    if neighborhood is None:
        neighborhood = get_neighborhood_batch(
            **geometry,
            cutoff=options["cutoff"],
            backend=options.get("neighborlist_backend", DEFAULT_NL_BACKEND),
            device=device,
        )
    edge_index, shifts, edge_ptr = neighborhood
    ptr, pbc, cells = geometry["ptr"], geometry["pbc"], geometry["lattice"]
    return [
        assemble_graph(
            record,
            validated[i],
            (
                edge_index[:, edge_ptr[i] : edge_ptr[i + 1]] - ptr[i],
                shifts[edge_ptr[i] : edge_ptr[i + 1]],
                tuple(pbc[i]),
                cells[i],
            ),
            options["keyspec"],
            properties,
        )
        for i, record in enumerate(records)
    ]
