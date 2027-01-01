################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import bisect
import hashlib
import json
import math
import operator
import os
import struct
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import lmdb
import numpy as np
import torch
import zstandard as zstd
from filelock import FileLock, Timeout
from torch.utils.data import Dataset

from tace.dataset.graph import GraphData
from tace.dataset.quantity import STATE_FIELDS

from .cache import (
    ARRAY_CODEC,
    FRAME_FILE,
    GRAPH_MAGIC,
    MAX_RECORD_BYTES,
    MIN_PACKED_RECORDS,
    RECORD_HEADER,
    RECORD_MAGIC,
    digest,
    frame_range,
    raw_record,
    read_cache_metadata,
    validate_stage,
    write_frames,
)
from .packed import pack_graph, unpack_graph

_ENCODERS = threading.local()
_COUNTS = struct.Struct("<qq")
_FORBIDDEN = {"node_attrs", "node_type"}
_INDEX_FIELDS = {"atomic_numbers", "edge_index", "edge_shifts", "fidelity_idx"}
_MIB = 1024 * 1024
DEFAULT_SHARD_SIZE = 100_000
DEFAULT_SHARD_BYTES = 2048 * _MIB
DEFAULT_MAX_BUFFER_BYTES = 64 * _MIB
DEFAULT_TRANSACTION_BYTES = 16 * _MIB
DEFAULT_MAP_SIZE = 64 * _MIB
DEFAULT_CACHE_BYTES = 128 * _MIB
DEFAULT_MAX_OPEN_SHARDS = 4096
try:
    import resource

    _descriptor_limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if _descriptor_limit != resource.RLIM_INFINITY:
        # Leave descriptors for other stores, worker queues and shared tensors.
        DEFAULT_MAX_OPEN_SHARDS = min(
            DEFAULT_MAX_OPEN_SHARDS, max(1, _descriptor_limit // 8)
        )
except ImportError:
    # Windows has no POSIX descriptor limit; LMDB owns native file handles.
    pass


def check_record_bytes(size, maximum):
    if maximum is not None and size > maximum:
        raise ValueError(
            f"A record requires at least {size} bytes, exceeding max_buffer_bytes={maximum}"
        )


def encode_array_record(mapping, kind, max_bytes=None):
    max_bytes = (
        MAX_RECORD_BYTES if max_bytes is None else min(max_bytes, MAX_RECORD_BYTES)
    )
    if kind == "graphs":
        raw = pack_graph(mapping, max_bytes)
        if raw is not None:
            return compress_record(raw, max_bytes)
    arrays, payloads = [], []
    offset = 0

    def pack(value, path):
        nonlocal offset
        if kind == "graphs" and path in STATE_FIELDS:
            value = torch.as_tensor(value, dtype=torch.float64).reshape(1)
        tensor = torch.is_tensor(value)
        if tensor or isinstance(value, np.ndarray):
            if tensor:
                if (
                    kind == "graphs"
                    and value.is_floating_point()
                    and value.dtype != torch.float64
                ):
                    raise ValueError(f"{path} uses {value.dtype}, not float64")
                if (
                    kind == "graphs"
                    and path in _INDEX_FIELDS
                    and value.dtype != torch.int64
                ):
                    raise ValueError(f"{path} must use int64 indices")
                itemsize = 8 if value.is_floating_point() else value.element_size()
                check_record_bytes(
                    RECORD_HEADER.size + offset + value.numel() * itemsize, max_bytes
                )
                if kind == "records" and value.is_floating_point():
                    value = value.to(dtype=torch.float64)
                value = value.detach().cpu().contiguous().numpy()
            array = np.asarray(value)
            if array.dtype.kind not in "biufcSU":
                raise TypeError(f"Unsupported array dtype at {path}: {array.dtype}")
            if array.dtype.kind == "f":
                if kind == "graphs" and array.dtype.itemsize != 8:
                    raise ValueError(f"{path} uses {array.dtype}, not float64")
                dtype = np.dtype("<f8")
            else:
                dtype = array.dtype.newbyteorder("<")
            if (
                kind == "graphs"
                and path in _INDEX_FIELDS
                and (array.dtype.kind != "i" or array.dtype.itemsize != 8)
            ):
                raise ValueError(f"{path} must use int64 indices")
            check_record_bytes(
                RECORD_HEADER.size + offset + array.size * dtype.itemsize, max_bytes
            )
            index_field = kind == "graphs" and path in {"edge_index", "edge_shifts"}
            if index_field and array.size:
                lo, hi = int(array.min()), int(array.max())
                if lo >= 0:
                    dtype = np.min_scalar_type(hi).newbyteorder("<")
                elif lo >= -128 and hi < 128:
                    dtype = np.dtype("i1")
                elif lo >= -32768 and hi < 32768:
                    dtype = np.dtype("<i2")
            array = np.ascontiguousarray(array.astype(dtype, copy=False)).reshape(
                array.shape
            )
            raw = array.tobytes(order="C")
            index = len(arrays)
            arrays.append(
                [dtype.str, list(array.shape), offset, len(raw), bool(tensor)]
            )
            payloads.append(raw)
            offset += len(raw)
            return ["i" if index_field else "a", index]
        if isinstance(value, np.floating):
            return pack(float(value), path)
        if isinstance(value, np.generic):
            scalar = value.item()
            if isinstance(scalar, np.generic):
                raise TypeError(f"Unsupported scalar dtype at {path}: {value.dtype}")
            return pack(scalar, path)
        if isinstance(value, Mapping):
            entries = []
            for key, item in value.items():
                if not isinstance(key, (str, int, float, bool)) and key is not None:
                    raise TypeError(
                        f"Unsupported mapping key at {path}: {type(key).__name__}"
                    )
                entries.append([key, pack(item, f"{path}.{key}")])
            return ["d", entries]
        if isinstance(value, (list, tuple)):
            return [
                "t" if isinstance(value, tuple) else "l",
                [pack(item, f"{path}[{i}]") for i, item in enumerate(value)],
            ]
        if kind == "records" and isinstance(value, float) and not math.isfinite(value):
            return [
                "nonfinite",
                "nan" if math.isnan(value) else "inf" if value > 0 else "-inf",
            ]
        if value is None or isinstance(value, (str, int, float, bool)):
            return ["s", value]
        if kind == "records":
            from ase.spacegroup import Spacegroup

            if isinstance(value, Spacegroup):
                return ["spacegroup", [int(value.no), int(value.setting)]]
        raise TypeError(f"Unsupported value at {path}: {type(value).__name__}")

    if kind == "graphs" and _FORBIDDEN.intersection(mapping):
        raise ValueError(
            "Graph stores must not contain model-dependent node_attrs/node_type"
        )
    fields = {name: pack(value, name) for name, value in mapping.items()}
    header = json.dumps(
        {"kind": kind, "fields": fields, "arrays": arrays},
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    check_record_bytes(RECORD_HEADER.size + len(header) + offset, max_bytes)
    raw = b"".join((RECORD_HEADER.pack(RECORD_MAGIC, len(header)), header, *payloads))
    return compress_record(raw, max_bytes)


def compress_record(raw, max_bytes):
    """Keep each compressed record independently seekable and checksummed."""
    if not hasattr(_ENCODERS, "compressor"):
        _ENCODERS.compressor = zstd.ZstdCompressor(level=3, write_checksum=True)
    encoded = _ENCODERS.compressor.compress(raw)
    check_record_bytes(len(encoded), max_bytes)
    return encoded


def decode_array_record(value, kind, fields=None, *, numpy_views=False):
    """Decode owned arrays, or borrow NumPy views for a transaction-local scan."""
    view = raw_record(value)
    if view[:8] == GRAPH_MAGIC:
        if kind != "graphs":
            raise ValueError(f"Expected {kind} record, found a graph")
        return unpack_graph(view, fields, numpy_views)
    payload_start = RECORD_HEADER.size + RECORD_HEADER.unpack_from(view)[1]
    header = json.loads(bytes(view[RECORD_HEADER.size : payload_start]))
    if (
        not isinstance(header, dict)
        or not isinstance(header.get("fields"), dict)
        or not isinstance(header.get("arrays"), list)
    ):
        raise ValueError("Invalid typed-array record metadata")
    if header.get("kind") != kind:
        raise ValueError(f"Expected {kind} record, found {header.get('kind')!r}")
    if kind == "graphs" and _FORBIDDEN.intersection(header["fields"]):
        raise ValueError("Model-dependent features are not allowed in graph stores")
    descriptors = header["arrays"]
    decoded = {}

    def unpack(node):
        tag, content = node
        if tag in ("a", "i"):
            if (
                not isinstance(content, int)
                or content < 0
                or content >= len(descriptors)
            ):
                raise ValueError("Invalid typed-array reference")
            if content in decoded:
                return decoded[content]
            dtype, shape, offset, nbytes, tensor = descriptors[content]
            dtype = np.dtype(dtype)
            if dtype.kind not in "biufcSU" or dtype.hasobject or dtype.itemsize <= 0:
                raise ValueError("Invalid typed-array dtype")
            if dtype.kind == "f" and dtype.itemsize != 8:
                raise ValueError("Stored floating point arrays must use float64")
            if not isinstance(shape, list) or any(
                type(n) is not int or n < 0 for n in shape
            ):
                raise ValueError("Invalid typed-array shape")
            count = math.prod(shape)
            if (
                type(offset) is not int
                or type(nbytes) is not int
                or type(tensor) is not bool
                or offset < 0
                or nbytes < 0
                or nbytes != count * dtype.itemsize
                or payload_start + offset + nbytes > len(view)
            ):
                raise ValueError("Invalid typed-array payload bounds")
            array = np.frombuffer(
                view, dtype=dtype, count=count, offset=payload_start + offset
            ).reshape(shape)
            if tag == "i":
                if dtype.kind not in "iu" or count > MAX_RECORD_BYTES // 8:
                    raise ValueError("Invalid graph indices")
                array = array.astype(np.int64)
            elif not array.dtype.isnative:
                array = array.astype(array.dtype.newbyteorder("="))
            elif not numpy_views:
                array = array.copy()
            result = torch.from_numpy(array) if tensor and not numpy_views else array
            decoded[content] = result
            return result
        if tag == "d":
            return {key: unpack(item) for key, item in content}
        if tag in {"l", "t"}:
            result = [unpack(item) for item in content]
            return tuple(result) if tag == "t" else result
        if tag == "s":
            return content
        if tag == "nonfinite" and kind == "records":
            if content not in {"nan", "inf", "-inf"}:
                raise ValueError("Invalid nonfinite scalar tag")
            return float(content)
        if tag == "spacegroup" and kind == "records":
            from ase.spacegroup import Spacegroup

            number, setting = content
            return Spacegroup(number, setting=setting)
        raise ValueError(f"Invalid typed-array node: {tag!r}")

    selected = None if fields is None else set(fields) | {"num_nodes"}
    return {
        name: unpack(node)
        for name, node in header["fields"].items()
        if selected is None or name in selected
    }


def encode_graph(graph, max_bytes=None):
    """Encode a model-independent FP64 graph without Python object serialization."""
    # Do not materialize the broadcast zero placeholder for unlabeled structures.
    hessian = graph.get("hessian")
    if (
        torch.is_tensor(hessian)
        and hessian.numel()
        and hessian.stride() == (0, 0, 0)
        and "hessian_weight" in graph
        and not graph["hessian_weight"].item()
        and not hessian[0, 0, 0].item()
    ):
        graph = dict(graph)
        del graph["hessian"]
    if "fixed" in graph:
        fixed = graph["fixed"]
        if (
            not torch.is_tensor(fixed)
            or fixed.dtype != torch.bool
            or fixed.shape != (graph["num_nodes"],)
        ):
            raise ValueError("fixed must be a bool tensor of shape (num_nodes,)")
    return encode_array_record(graph, "graphs", max_bytes=max_bytes)


def decode_graph(value, fields=None):
    needs_hessian = fields is None or "hessian" in fields
    only_values = (
        fields is not None and needs_hessian and "hessian_weight" not in fields
    )
    if only_values:
        fields = (*fields, "hessian_weight")
    graph = GraphData(**decode_array_record(value, "graphs", fields))
    if needs_hessian and "hessian_weight" in graph and "hessian" not in graph:
        if graph.hessian_weight.item():
            raise ValueError("Missing Hessian with nonzero label weight.")
        graph["hessian"] = graph.hessian_weight.new_zeros(1).expand(
            graph.num_nodes**2, 3, 3
        )
    if only_values:
        graph.pop("hessian_weight", None)
    return graph


def encode_record(record, max_bytes=None):
    return encode_array_record(
        record.to_dict() if hasattr(record, "to_dict") else dict(record),
        "records",
        max_bytes=max_bytes,
    )


def decode_record(value):
    from .records import AtomicRecord

    return AtomicRecord.from_dict(decode_array_record(value, "records"))


_ENVIRONMENTS = {}
_ENV_LOCK = threading.RLock()


def read_frame_bytes(frames, offset, size):
    if hasattr(os, "pread"):
        result = os.pread(frames.fileno(), size, offset)
    else:
        frames.seek(offset)
        result = frames.read(size)
    if len(result) != size:
        raise ValueError("Truncated compressed frame")
    return result


def read_frames(frames, values):
    """Coalesce consecutive frames without fetching gaps or a full shard."""
    start = 0
    while start < len(values):
        offset, size = frame_range(values[start][1])
        stop = start + 1
        while stop < len(values):
            following, length = frame_range(values[stop][1])
            if following != offset + size or size + length > _MIB:
                break
            size += length
            stop += 1
        block = read_frame_bytes(frames, offset, size)
        if stop == start + 1:
            yield block
        else:
            view = memoryview(block)
            for i in range(start, stop):
                pos, length = frame_range(values[i][1])
                yield view[pos - offset : pos - offset + length]
        start = stop


def close_entry(entry):
    if entry["frames"] is not None:
        entry["frames"].close()
    entry["txn"].abort()
    entry["env"].close()


def before_fork():
    _ENV_LOCK.acquire()
    # The parent also lazily reopens. A child never inherits a live LMDB handle.
    for entry in _ENVIRONMENTS.values():
        close_entry(entry)
    _ENVIRONMENTS.clear()


def after_fork_parent():
    _ENV_LOCK.release()


def after_fork_child():
    global _ENV_LOCK
    _ENV_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=before_fork,
        after_in_parent=after_fork_parent,
        after_in_child=after_fork_child,
    )


class GraphDatasetLMDB(Dataset):
    """A process-local, batch-readable view of immutable typed-array shards."""

    kind = "graphs"

    def __init__(
        self,
        lmdb_paths,
        in_memory=False,
        cache_size=0,
        shard_lengths=None,
        fields=None,
        cache_bytes=DEFAULT_CACHE_BYTES,
        max_open_shards=DEFAULT_MAX_OPEN_SHARDS,
        readahead=False,
    ):
        self.lmdb_paths = [Path(path).resolve() for path in lmdb_paths]
        self.in_memory = in_memory
        self.cache_size = max(0, int(cache_size))
        self.cache_bytes = max(0, int(cache_bytes))
        self.max_open_shards = max(1, int(max_open_shards))
        self.readahead = readahead
        self.prefetch = (
            not in_memory
            and not readahead
            and hasattr(os, "posix_fadvise")
            and hasattr(os, "POSIX_FADV_WILLNEED")
        )
        self.fields = None if fields is None else tuple(sorted(set(fields)))
        self.cache = OrderedDict()
        self._cached_bytes = 0
        self._opened = OrderedDict()
        self._pid = os.getpid()
        self.metadata = None
        self.indices = None
        self.sample_fingerprint = None
        self.data_list = []
        self.lengths = []
        self.length = 0
        if not in_memory:
            if shard_lengths is None:
                for shard in range(len(self.lmdb_paths)):
                    with _ENV_LOCK:
                        self.lengths.append(self._transaction(shard).stat()["entries"])
                self.close()
            else:
                if len(shard_lengths) != len(self.lmdb_paths):
                    raise ValueError(
                        "shard_lengths must match the number of LMDB paths"
                    )
                self.lengths = [operator.index(length) for length in shard_lengths]
            if any(length < 0 for length in self.lengths):
                raise ValueError("Shard lengths must be non-negative")
            self.length = sum(self.lengths)
        self._ends = np.cumsum(self.lengths, dtype=np.int64).tolist()

    @classmethod
    def from_directories(cls, directories, stage, *, allow_building=False, **kwargs):
        metadata = read_cache_metadata(
            directories, stage, allow_building=allow_building
        )
        if metadata is None:
            raise ValueError(f"No completed {cls.kind} store for {stage}")
        return cls.from_metadata(metadata, **kwargs)

    @classmethod
    def from_metadata(cls, metadata, **kwargs):
        """Open the sorted shards from a single metadata scan."""
        if metadata["kind"] != cls.kind:
            raise ValueError(f"Store contains {metadata['kind']}, not {cls.kind}")
        dataset = cls(
            metadata["paths"], shard_lengths=list(metadata["shards"].values()), **kwargs
        )
        dataset.metadata = metadata
        return dataset

    def __len__(self):
        return self.length if self.indices is None else len(self.indices)

    def _ensure_process(self):
        if self._pid != os.getpid():
            self._opened = OrderedDict()
            self.cache = OrderedDict()
            self._cached_bytes = 0
            self._pid = os.getpid()

    def _release(self, path):
        entry = _ENVIRONMENTS.get(path)
        if entry is not None:
            entry["owners"].discard(id(self))
            if not entry["owners"]:
                close_entry(entry)
                del _ENVIRONMENTS[path]
        self._opened.pop(path, None)

    def _transaction(self, shard):
        self._ensure_process()
        path = str(self.lmdb_paths[shard])
        entry = _ENVIRONMENTS.get(path)
        if entry is None:
            env = lmdb.open(
                path,
                readonly=True,
                create=False,
                lock=False,
                readahead=self.readahead,
                max_readers=512,
            )
            try:
                frames = self.lmdb_paths[shard] / FRAME_FILE
                file = frames.open("rb", buffering=0) if frames.exists() else None
                entry = {
                    "env": env,
                    "txn": env.begin(buffers=True),
                    "owners": set(),
                    "frames": file,
                }
            except BaseException:
                env.close()
                raise
            _ENVIRONMENTS[path] = entry
        entry["owners"].add(id(self))
        self._opened[path] = None
        self._opened.move_to_end(path)
        while len(self._opened) > self.max_open_shards:
            self._release(next(iter(self._opened)))
        return entry["txn"]

    def _index(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(
                f"Index {index} out of range for dataset of length {len(self)}"
            )
        return index

    def state_defaults(self, graph):
        """Fill absent per-structure state fields without changing stored graphs."""
        if self.fields is None and "positions" not in graph:
            return graph
        if (
            self.fields is not None
            and "hessian_weight" in self.fields
            and "hessian_weight" not in graph
        ):
            graph["hessian_weight"] = torch.tensor(
                [float("hessian" in graph)], dtype=torch.float64
            )
        for name in STATE_FIELDS:
            weight = f"{name}_weight"
            if weight not in graph and (self.fields is None or weight in self.fields):
                graph[weight] = torch.tensor(
                    [float(name in graph)], dtype=torch.float64
                )
            if name not in graph and (self.fields is None or name in self.fields):
                graph[name] = torch.zeros(1, dtype=torch.float64)
        return graph

    def _decode(self, value):
        return self.state_defaults(decode_graph(value, self.fields))

    def _project(self, graph):
        if self.fields is None:
            return self.state_defaults(graph)
        return self.state_defaults(
            GraphData(
                num_nodes=graph.num_nodes,
                **{
                    name: value
                    for name, value in graph.items()
                    if name in self.fields and name != "num_nodes"
                },
            )
        )

    def _remember(self, index, graph):
        if not self.cache_size or not self.cache_bytes:
            return
        size = (
            sum(
                value.numel() * value.element_size()
                for _, value in graph.items()
                if torch.is_tensor(value)
            )
            + 1024
        )
        if size > self.cache_bytes:
            return
        previous = self.cache.pop(index, None)
        if previous is not None:
            self._cached_bytes -= previous[1]
        self.cache[index] = (graph, size)
        self._cached_bytes += size
        while (
            len(self.cache) > self.cache_size or self._cached_bytes > self.cache_bytes
        ):
            _, (_, evicted_size) = self.cache.popitem(last=False)
            self._cached_bytes -= evicted_size

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def map_shard(self, shard, indices, decode):
        """Process increasing, unique shard-local records inside their transaction."""
        keys = [f"{i:09d}".encode("ascii") for i in indices]
        with _ENV_LOCK:
            txn = self._transaction(shard)
            frames = _ENVIRONMENTS[str(self.lmdb_paths[shard])]["frames"]
            if len(keys) == 1:
                value = txn.get(keys[0])
                if value is None:
                    raise IndexError(
                        f"Missing record in LMDB shard {self.lmdb_paths[shard]}"
                    )
                if frames:
                    value = read_frame_bytes(frames, *frame_range(value))
                return [decode(value)]
            with txn.cursor() as cursor:
                values = cursor.getmulti(keys)
            if len(values) != len(keys):
                raise IndexError(
                    f"Missing record in LMDB shard {self.lmdb_paths[shard]}"
                )
            if frames:
                return [decode(v) for v in read_frames(frames, values)]
            return [decode(value) for _, value in values]

    def prefetch_frames(self, groups):
        """Queue random byte ranges before waiting for the first disk read."""
        with _ENV_LOCK:
            for shard in sorted(groups):
                indices = sorted(groups[shard])
                if len(indices) > 1 and indices[-1] - indices[0] == len(indices) - 1:
                    continue
                txn = self._transaction(shard)
                entry = _ENVIRONMENTS[str(self.lmdb_paths[shard])]
                if entry["frames"] is None:
                    continue
                fd = entry["frames"].fileno()
                for index in indices:
                    value = txn.get(f"{index:09d}".encode("ascii"))
                    if value is None:
                        continue
                    offset, size = frame_range(value)
                    try:
                        os.posix_fadvise(fd, offset, size, os.POSIX_FADV_WILLNEED)
                    except OSError:
                        self.prefetch = False
                        return

    def __getitems__(self, indices):
        return self.read_batch(*self.plan_batch(indices))

    def plan_batch(self, indices):
        """Queue disk reads before resolving any one source of a mixed batch."""
        self._ensure_process()
        indices = [self._index(index) for index in indices]
        if self.indices is not None:
            indices = [int(self.indices[index]) for index in indices]
        if self.in_memory:
            return [self._project(self.data_list[index]) for index in indices], {}
        output = [None] * len(indices)
        groups = {}
        for position, index in enumerate(indices):
            cached = self.cache.get(index)
            if cached is not None:
                self.cache.move_to_end(index)
                output[position] = cached[0]
                continue
            shard = bisect.bisect_right(self._ends, index)
            local = index - (self._ends[shard - 1] if shard else 0)
            groups.setdefault(shard, {}).setdefault(local, []).append((position, index))
        if self.prefetch and 1 < len(indices) and len(groups) <= self.max_open_shards:
            self.prefetch_frames(groups)
        return output, groups

    def read_batch(self, output, groups):
        """Restore the original sample order, including repeated requests."""
        for shard in sorted(groups):
            requests = groups[shard]
            local_indices = sorted(requests)
            graphs = self.map_shard(shard, local_indices, self._decode)
            for local, graph in zip(local_indices, graphs):
                for position, index in requests[local]:
                    output[position] = graph
                self._remember(requests[local][0][1], graph)
        return output

    def project(self, fields):
        """Select decoded fields, or use ``None`` to reopen all stored fields."""
        if self.fields is not None and fields is not None:
            fields = set(fields).intersection(self.fields)
        dataset = type(self)(
            self.lmdb_paths,
            in_memory=self.in_memory,
            cache_size=self.cache_size,
            shard_lengths=self.lengths,
            fields=fields,
            cache_bytes=self.cache_bytes,
            max_open_shards=self.max_open_shards,
            readahead=self.readahead,
        )
        dataset.data_list, dataset.length = self.data_list, self.length
        dataset.metadata = self.metadata
        dataset.indices = self.indices
        dataset.sample_fingerprint = self.sample_fingerprint
        return dataset

    def select(self, indices):
        """Return an immutable view of increasing, unique sample indices.

        Selection is applied before sampling and preserves batched LMDB reads,
        field projection, and the original shard files.
        """
        indices = np.asarray(indices)
        if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
            raise ValueError(
                "Selection indices must be a one-dimensional integer array"
            )
        if indices.size and (
            indices[0] < 0
            or indices[-1] >= len(self)
            or np.any(indices[1:] <= indices[:-1])
        ):
            raise ValueError(
                "Selection indices must be increasing, unique and in range"
            )
        indices = indices.astype(np.int64, copy=True)
        selected = self.project(self.fields)
        selected.indices = indices if self.indices is None else self.indices[indices]
        selected.indices.flags.writeable = False
        fingerprint = hashlib.sha256()
        fingerprint.update(
            digest(
                [(path.name, n) for path, n in zip(self.lmdb_paths, self.lengths)]
            ).encode()
        )
        fingerprint.update(selected.indices)
        selected.sample_fingerprint = fingerprint.hexdigest()
        return selected

    def get_sizes(self, indices=None):
        """Read atom/edge counts without loading or decoding graph records."""
        if indices is None and not self.in_memory:
            output = np.empty((len(self), 2), dtype=np.int64)
            start = 0
            for path, length in zip(self.lmdb_paths, self.lengths):
                if length:
                    counts = np.memmap(
                        path / "counts.bin", mode="r", dtype="<i8", shape=(length, 2)
                    )
                    if self.indices is None:
                        output[start : start + length] = counts
                    else:
                        first, last = np.searchsorted(
                            self.indices, [start, start + length]
                        )
                        output[first:last] = counts[self.indices[first:last] - start]
                    del counts
                start += length
            return output
        indices = range(len(self)) if indices is None else indices
        indices = [self._index(index) for index in indices]
        if self.indices is not None:
            indices = [int(self.indices[index]) for index in indices]
        if self.in_memory:
            return np.asarray(
                [
                    (self.data_list[i].num_nodes, self.data_list[i].num_edges)
                    for i in indices
                ],
                dtype=np.int64,
            ).reshape(-1, 2)
        output = np.empty((len(indices), 2), dtype=np.int64)
        groups = {}
        for row, index in enumerate(indices):
            shard = bisect.bisect_right(self._ends, index)
            local = index - (self._ends[shard - 1] if shard else 0)
            groups.setdefault(shard, []).append((row, local))
        for shard, requests in groups.items():
            counts = np.memmap(
                self.lmdb_paths[shard] / "counts.bin",
                mode="r",
                dtype="<i8",
                shape=(self.lengths[shard], 2),
            )
            rows, local = zip(*requests)
            output[list(rows)] = counts[list(local)]
            del counts
        return output

    @property
    def num_nodes(self):
        return self.get_sizes()[:, 0]

    @property
    def num_edges(self):
        return self.get_sizes()[:, 1]

    def close(self):
        self._ensure_process()
        with _ENV_LOCK:
            for path in list(self._opened):
                self._release(path)

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(
            _opened=OrderedDict(), cache=OrderedDict(), _cached_bytes=0, _pid=None
        )
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class RecordDataset(GraphDatasetLMDB):
    """Random access to canonical raw records, independent of graph settings."""

    kind = "records"

    def _decode(self, value):
        return decode_record(value)

    def _project(self, record):
        return record

    def _remember(self, index, record):
        return

    def get_record(self, index):
        return self[index]

    def get_records(self, indices):
        return self.__getitems__(indices)


def write_store_locked(
    items,
    shard_dirs,
    stage,
    *,
    kind,
    shard_size=DEFAULT_SHARD_SIZE,
    max_buffer_bytes=DEFAULT_MAX_BUFFER_BYTES,
    transaction_bytes=DEFAULT_TRANSACTION_BYTES,
    shard_bytes=DEFAULT_SHARD_BYTES,
    cache_size=0,
    max_open_shards=DEFAULT_MAX_OPEN_SHARDS,
    map_size=DEFAULT_MAP_SIZE,
    progress=None,
    graph_config=None,
):
    if (
        shard_size <= 0
        or max_buffer_bytes <= 0
        or transaction_bytes <= 0
        or shard_bytes <= 0
    ):
        raise ValueError("Store size and byte budgets must be positive")
    directories = shard_dirs
    env = counts_stream = frames = None
    temporary = None
    build_id = uuid4().hex
    atomic_numbers, all_fields = set(), set()
    transaction_bytes = min(transaction_bytes, max_buffer_bytes)
    buffer, buffered_bytes = [], 0
    shard_index = shard_length = shard_total_bytes = 0
    shard_nodes = shard_edges = 0

    def flush():
        nonlocal buffer, buffered_bytes, frames
        if not buffer:
            return
        if (
            shard_length == len(buffer)
            and shard_length >= MIN_PACKED_RECORDS
            and kind == "graphs"
        ):
            frames = (temporary / FRAME_FILE).open("xb", buffering=_MIB)
        rows = [(key, value) for key, value, _, _ in buffer]
        if frames:
            rows = write_frames(frames, rows)
        for attempt in range(16):
            try:
                with env.begin(write=True) as txn:
                    with txn.cursor() as cursor:
                        consumed, added = cursor.putmulti(
                            rows,
                            append=True,
                        )
                        if consumed != len(buffer) or added != len(buffer):
                            raise RuntimeError(
                                "Failed to write all records in a transaction"
                            )
                break
            except lmdb.MapFullError:
                if attempt == 15:
                    raise
                env.set_mapsize(env.info()["map_size"] * 2)
        for _, _, nodes, edges in buffer:
            counts_stream.write(_COUNTS.pack(nodes, edges))
        written = len(buffer)
        buffer = []
        buffered_bytes = 0
        if progress is not None:
            progress(written)

    def finish_shard():
        nonlocal env, counts_stream, temporary, shard_index, frames
        nonlocal shard_length, shard_total_bytes, shard_nodes, shard_edges
        if env is None:
            return
        flush()
        counts_stream.flush()
        os.fsync(counts_stream.fileno())
        counts_stream.close()
        counts_stream = None
        env.sync()
        env.close()
        env = None
        metadata = {
            "kind": kind,
            "codec": ARRAY_CODEC,
            "dtype": "float64",
            "stage": stage,
            "length": shard_length,
            "atomic_numbers": sorted(atomic_numbers),
            "fields": sorted(all_fields),
            "counts": "counts.bin",
            "num_nodes": shard_nodes,
            "num_edges": shard_edges,
        }
        if frames:
            metadata["frame_bytes"] = frames.tell()
            frames.flush()
            os.fsync(frames.fileno())
            frames.close()
            frames = None
        if graph_config is not None:
            metadata["graph_config"] = {"cutoff": graph_config["cutoff"]}
        with (temporary / "metadata.json").open("w") as stream:
            json.dump(metadata, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        destination = (
            directories[shard_index % len(directories)]
            / f"{stage}_shard{build_id}_{shard_index:06d}.lmdb"
        )
        if destination.exists():
            raise FileExistsError(f"Refusing to replace existing shard {destination}")
        os.rename(temporary, destination)
        temporary = None
        atomic_numbers.clear()
        all_fields.clear()
        shard_index += 1
        shard_length = shard_total_bytes = shard_nodes = shard_edges = 0

    try:
        for item in items:
            if kind == "graphs":
                value = encode_graph(item, max_bytes=max_buffer_bytes)
                numbers = item["atomic_numbers"]
                nodes, edges = int(item.num_nodes), int(item.num_edges)
                fields = set(item.keys()) | {"num_nodes"}
            else:
                value = encode_record(item, max_bytes=max_buffer_bytes)
                numbers = item.numbers
                nodes, edges = len(item), 0
                fields = item.to_dict()
            if env is not None and (
                shard_length >= shard_size
                or shard_total_bytes + len(value) > shard_bytes
            ):
                finish_shard()
            atomic_numbers.update(numbers.tolist())
            all_fields.update(fields)
            if env is None:
                directory = directories[shard_index % len(directories)]
                temporary = Path(
                    tempfile.mkdtemp(
                        prefix=f".{stage}_shard{build_id}_{shard_index:06d}-",
                        suffix=".tmp",
                        dir=directory,
                    )
                )
                env = lmdb.open(
                    str(temporary),
                    map_size=max(int(map_size), _MIB),
                    subdir=True,
                    sync=True,
                    metasync=True,
                    max_readers=512,
                )
                counts_stream = (temporary / "counts.bin").open("wb")
            if buffer and buffered_bytes + len(value) > transaction_bytes:
                flush()
            key = f"{shard_length:09d}".encode("ascii")
            buffer.append((key, value, nodes, edges))
            buffered_bytes += len(value)
            shard_length += 1
            shard_total_bytes += len(value)
            shard_nodes += nodes
            shard_edges += edges
            if buffered_bytes >= transaction_bytes:
                flush()
        finish_shard()
        if not shard_index:
            raise ValueError(f"Cannot write an empty {stage} store")
    finally:
        if frames is not None:
            frames.close()
        if counts_stream is not None:
            counts_stream.close()
        if env is not None:
            env.close()
    dataset_class = GraphDatasetLMDB if kind == "graphs" else RecordDataset
    return dataset_class.from_directories(
        directories,
        stage,
        allow_building=True,
        cache_size=cache_size,
        max_open_shards=max_open_shards,
    )


def build_store(builder, shard_dirs, stage, *, kind, lock_timeout=86400, **kwargs):
    """Build once across jobs; waiters attach without consuming their iterators."""
    validate_stage(stage)
    try:
        lock_timeout = float(lock_timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError("lock_timeout must be a finite non-negative number") from exc
    if not math.isfinite(lock_timeout) or lock_timeout < 0:
        raise ValueError("lock_timeout must be a finite non-negative number")
    directories = [Path(directory).resolve() for directory in shard_dirs]
    if not directories or len(set(directories)) != len(directories):
        raise ValueError("shard_dirs must contain distinct directories")
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    control = min(directories)
    owner_path = control / f"{stage}.build.lock"
    failure_path = control / f"{stage}_failed.json"
    # Keep the native lock file: unlinking it can create two independently locked
    # inodes while another process is waiting. The owner marker is only metadata.
    lock = FileLock(str(control / f".{stage}.writer.lock"))
    try:
        lock.acquire(timeout=lock_timeout, poll_interval=0.1)
    except Timeout as exc:
        try:
            owner = owner_path.read_text()
        except OSError:
            owner = "owner metadata unavailable"
        raise TimeoutError(
            f"Timed out after {lock_timeout}s waiting for {stage} cache writer in "
            f"{control} ({owner}). The waiting process did not modify the cache."
        ) from exc
    try:
        metadata = read_cache_metadata(directories, stage)
        dataset_class = GraphDatasetLMDB if kind == "graphs" else RecordDataset
        if metadata is not None:
            return dataset_class.from_metadata(
                metadata,
                cache_size=kwargs.get("cache_size", 0),
                max_open_shards=kwargs.get("max_open_shards", DEFAULT_MAX_OPEN_SHARDS),
            )
        if failure_path.exists():
            try:
                failure = json.loads(failure_path.read_text())
                reason = failure.get("error", "unknown writer error")
            except (OSError, ValueError, AttributeError):
                reason = "unreadable writer failure metadata"
            raise RuntimeError(
                f"The previous {stage} cache writer failed: {reason}. "
                f"See {failure_path}. Partial files were preserved; use a new "
                "cache directory or explicitly move the failed build before retrying."
            )
        if owner_path.exists():
            raise RuntimeError(
                f"The previous {stage} writer was interrupted before publishing a "
                f"complete cache. See {owner_path}. Partial files were preserved; "
                "use a new cache directory or explicitly move the failed build."
            )
        owner_path.write_text(json.dumps({"pid": os.getpid(), "stage": stage}))
        remove_owner = False
        try:
            if any(
                any(directory.glob(f"{stage}_shard*.lmdb")) for directory in directories
            ):
                raise FileExistsError(
                    f"Existing {stage} shards must not be overwritten"
                )
            result = builder(directories, stage, kwargs)
            remove_owner = True
            return result
        except BaseException as exc:
            temporary = control / f"{stage}_failed.json.tmp-{os.getpid()}"
            try:
                temporary.write_text(
                    json.dumps(
                        {
                            "pid": os.getpid(),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                )
                os.replace(temporary, failure_path)
                remove_owner = True
            except OSError:
                pass
            raise
        finally:
            if remove_owner:
                owner_path.unlink(missing_ok=True)
    finally:
        lock.release()


def write_graphs(graphs, shard_dirs, stage, **kwargs):
    """Write losslessly compressed graphs with bounded, atomic shard publication."""
    return build_store(
        lambda directories, stage, options: write_store_locked(
            graphs, directories, stage, kind="graphs", **options
        ),
        shard_dirs,
        stage,
        kind="graphs",
        **kwargs,
    )


def write_records(records, shard_dirs, stage="source", **kwargs):
    """Compress complete raw namespaces for reuse with different graph requests."""
    return build_store(
        lambda directories, stage, options: write_store_locked(
            records, directories, stage, kind="records", **options
        ),
        shard_dirs,
        stage,
        kind="records",
        **kwargs,
    )


def build_graph_store(builder, shard_dirs, stage, **kwargs):
    """Build independent, ordered partitions without a parent shard manifest.

    ``builder(directories, build_stage, writer_options)`` writes partitions
    using stages ``f"{build_stage}_shard{part:06d}_part"`` in source order.
    A unique build prefix keeps that order when shards from different builds
    are collected into the same directory. Existing stores skip the builder.
    """

    def publish(directories, stage, options):
        completed = builder(directories, f"{stage}_shard{uuid4().hex}", options)
        if completed is not None:
            for _ in completed:
                pass
        return GraphDatasetLMDB.from_directories(
            directories,
            stage,
            allow_building=True,
            cache_size=options.get("cache_size", 0),
            max_open_shards=options.get("max_open_shards", DEFAULT_MAX_OPEN_SHARDS),
        )

    return build_store(publish, shard_dirs, stage, kind="graphs", **kwargs)
