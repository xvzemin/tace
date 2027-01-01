################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from __future__ import annotations

import bisect
import hashlib
import io
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import batched, islice
from pathlib import Path, PurePosixPath

import numpy as np

from equivariantx.ops.config import physical_cpu_count

from ..catalog import READERS
from ..quantity import PROPERTIES, get_need_property
from ..split import IndexedSource
from .mad2_0 import mad_records
from .matpes import MatPESSource
from .mptrj import MPtrjSource
from .oc20 import oc20_records
from .oc22 import oc22_record
from .records import (
    record_from_atoms,
    record_from_row,
    resolve_property,
    validate_fidelity,
)


def check_keys(
    atomsList, target_property, keyspec, embedding_property=None, training=True
):
    """Fill missing requested aliases without overwriting an explicit label."""
    names = get_need_property(target_property, embedding_property, training)
    for atoms in atomsList:
        record = record_from_atoms(atoms)
        for name in names:
            value = resolve_property(record, name, keyspec)
            if value is None:
                continue
            if PROPERTIES[name]["scope"] == "per-atom":
                atoms.arrays.setdefault(keyspec[name], np.asarray(value))
            else:
                atoms.info.setdefault(keyspec[name], value)
    return atomsList


class SourceSequence(Sequence):
    """Random access to structures and calculator-free atomic records."""

    atomic_numbers = None  # Optional source metadata; never trigger a data scan.

    def close(self):
        """Release open readers while retaining indexes for lazy, read-only reuse."""

    def _index(self, index):
        if not isinstance(index, (int, np.integer)) or isinstance(
            index, (bool, np.bool_)
        ):
            raise TypeError("Dataset indices must be integers")
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return index

    def get_record(self, index):
        return self.get_records([index])[0]

    def get_records(self, indices):
        indices = [self._index(index) for index in indices]
        try:
            return self._read_records(indices)
        except Exception as exc:
            message = f"Failed to read {getattr(self, 'path', type(self).__name__)} at structure indices {indices[:8]}: {exc}"
            if isinstance(exc, ValueError):
                raise ValueError(message) from exc
            raise RuntimeError(message) from exc

    def _atoms(self, record):
        return record.to_atoms()

    def __getitem__(self, index):
        if isinstance(index, slice):
            return IndexedSource(self, range(*index.indices(len(self))))
        return self._atoms(self.get_record(index))

    def getitems(self, indices):
        return [self._atoms(record) for record in self.get_records(indices)]

    __getitems__ = getitems

    def __iter__(self):
        for start in range(0, len(self), 128):
            yield from self.getitems(range(start, min(start + 128, len(self))))


class ASEFileSource(SourceSequence):
    """Read structures from an ASE-supported file.

    Parameters
    ----------
    path : path-like
        Source file. Its format is detected by ASE.
    """

    def __init__(self, path, *, decoder=None):
        from ase.io.formats import filetype

        self.path = str(Path(path).expanduser().resolve())
        self.format = filetype(self.path)
        self.decoder = decoder
        self._offsets = None
        self._length = None
        self._trajectory = None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_trajectory=None, _pid=None)
        return state

    def close(self):
        if self._trajectory is not None:
            self._trajectory.close()
            self._trajectory = None
        self._pid = None

    def _build_index(self):
        if self._length is not None:
            return
        try:
            if self.format in {"xyz", "extxyz"} and Path(self.path).suffix not in {
                ".gz",
                ".bz2",
                ".xz",
            }:
                offsets = []
                with open(self.path, "rb") as stream:
                    while True:
                        start = stream.tell()
                        line = stream.readline()
                        if not line:
                            break
                        if not line.strip():
                            continue
                        count = int(line)
                        if count < 0:
                            raise ValueError("Negative atom count in XYZ frame")
                        for _ in range(count + 1):
                            if not stream.readline():
                                raise ValueError("Truncated XYZ frame")
                        # ASE extended XYZ can append up to three VEC cell lines.
                        while True:
                            end = stream.tell()
                            line = stream.readline()
                            if not line.startswith(b"VEC"):
                                stream.seek(end)
                                break
                        offsets.append((start, end - start))
                self._offsets = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
                self._length = len(offsets)
            elif self.format == "traj":
                self._length = len(self._open_trajectory())
            else:
                from ase.io import iread

                self._length = sum(
                    1 for _ in iread(self.path, index=":", format=self.format)
                )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to index {self.path} ({self.format}): {exc}"
            ) from exc

    def _open_trajectory(self):
        if self._trajectory is None or self._pid != os.getpid():
            from ase.io.trajectory import TrajectoryReader

            self.close()
            self._trajectory = TrajectoryReader(self.path)
            self._pid = os.getpid()
        return self._trajectory

    def __len__(self):
        self._build_index()
        return self._length

    def _read_records(self, indices):
        from ase.io import read

        if self._offsets is not None:
            records = []
            with open(self.path, "rb") as stream:
                for index in indices:
                    offset, length = self._offsets[index]
                    stream.seek(int(offset))
                    frame = io.StringIO(stream.read(int(length)).decode("utf-8"))
                    records.append(
                        record_from_atoms(read(frame, index=0, format=self.format))
                    )
            return records
        if self.format == "traj":
            trajectory = self._open_trajectory()
            return [record_from_atoms(trajectory[index]) for index in indices]
        return [
            record_from_atoms(read(self.path, index=index, format=self.format))
            for index in indices
        ]

    @property
    def fast_random_access(self):
        return self.format == "traj" or (
            self.format in {"xyz", "extxyz"}
            and Path(self.path).suffix not in {".gz", ".bz2", ".xz"}
        )

    def iter_records(self):
        """One sequential decoder pass for formats without an offset index."""
        if self.decoder is not None:
            return self.decoder(self.path, self.ase_records)
        return self.ase_records()

    def ase_records(self):
        from ase.io import iread
        from ase.io.formats import open_with_compression

        with ExitStack() as stack:
            path = self.path
            if self.format in {"xyz", "extxyz"} and not self.fast_random_access:
                # ASE indexes XYZ frames before reading them. A backward seek
                # on a compressed stream otherwise replays the entire prefix.
                path = stack.enter_context(
                    tempfile.SpooledTemporaryFile(
                        max_size=64 * 1024**2, mode="w+t", encoding="utf-8"
                    )
                )
                with open_with_compression(self.path, "rt") as src:
                    shutil.copyfileobj(src, path, length=1024**2)
                path.seek(0)
            for atoms in iread(path, index=":", format=self.format):
                yield record_from_atoms(atoms)


class RecordSource(SourceSequence):
    def __init__(self, dataset, path):
        self.dataset, self.path = dataset, path

    def __len__(self):
        return len(self.dataset)

    def _read_records(self, indices):
        return self.dataset.get_records(indices)

    def close(self):
        self.dataset.close()


def cached_random_source(source, directory):
    """Materialize only non-random ASE formats in the typed raw-record store."""
    if (
        directory is None
        or not isinstance(source, ASEFileSource)
        or source.fast_random_access
    ):
        return source
    from .cache import read_cache_metadata
    from .store import RecordDataset, write_records

    stat = Path(source.path).stat()
    identity = {
        "path": source.path,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "format": source.format,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :24
    ]
    cache_directory = Path(directory) / f"source-{digest}"
    metadata = read_cache_metadata([cache_directory], "source")
    if metadata is None:
        dataset = write_records(
            source.iter_records(), [cache_directory], stage="source"
        )
    else:
        dataset = RecordDataset.from_metadata(metadata)
    return RecordSource(dataset, source.path)


# LMDB forbids opening the same file twice in a process. Share read-only handles;
# worker processes use their own PID key and never pickle live database handles.
_LMDB_HANDLES = OrderedDict()
_LMDB_LOCK = threading.RLock()


def close_inherited_lmdb_handles():
    global _LMDB_LOCK
    for environment in _LMDB_HANDLES.values():
        environment.close()
    _LMDB_HANDLES.clear()
    _LMDB_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=close_inherited_lmdb_handles)


class ASEDatabaseSource(SourceSequence):
    def __init__(self, path, *, lmdb=False):
        self.path = str(Path(path).expanduser().resolve())
        self.lmdb = lmdb
        self._ids = None
        self._sql_connection = None
        self._sql_db = None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_sql_connection=None, _sql_db=None, _pid=None)
        return state

    def close(self):
        if self._sql_connection is not None:
            self._sql_connection.close()
            self._sql_connection = None
        self._sql_db = None
        self._pid = None
        if self.lmdb:
            # Transactions hold this lock, and every reader resolves the shared
            # handle anew for each transaction. Other sources can reopen it.
            with _LMDB_LOCK:
                for key in list(_LMDB_HANDLES):
                    if key == (os.getpid(), self.path):
                        _LMDB_HANDLES.pop(key).close()

    def _lmdb(self):
        import lmdb

        key = (os.getpid(), self.path)
        with _LMDB_LOCK:
            if key not in _LMDB_HANDLES:
                _LMDB_HANDLES[key] = lmdb.open(
                    self.path,
                    subdir=False,
                    readonly=True,
                    lock=False,
                    meminit=False,
                    readahead=False,
                )
            _LMDB_HANDLES.move_to_end(key)
            while len(_LMDB_HANDLES) > 32:
                _, environment = _LMDB_HANDLES.popitem(last=False)
                environment.close()
            return _LMDB_HANDLES[key]

    @contextmanager
    def _lmdb_transaction(self):
        # Keep an environment alive for the whole transaction during LRU eviction.
        with _LMDB_LOCK:
            with self._lmdb().begin(write=False) as transaction:
                yield transaction

    def _sqlite(self):
        if self._sql_connection is None or self._pid != os.getpid():
            from urllib.parse import quote

            from ase.db.sqlite import SQLite3Database

            self.close()
            self._sql_db = SQLite3Database(self.path, use_lock_file=False, serial=True)
            self._sql_connection = sqlite3.connect(
                f"file:{quote(self.path)}?mode=ro", uri=True
            )
            # ASE row conversion queries external-table metadata through its
            # managed connection. Reuse this reader instead of opening a new
            # default (read/write) SQLite connection for every converted row.
            self._sql_db.connection = self._sql_connection
            self._sql_db.change_count = 0
            self._sql_db._initialize(self._sql_connection)
            self._pid = os.getpid()
        return self._sql_connection, self._sql_db

    def __len__(self):
        if self._ids is None:
            if self.lmdb:
                from ase_db_backends.aselmdb import decode_bytestream, encode_key

                with self._lmdb_transaction() as transaction:
                    next_id = transaction.get(encode_key("nextid"))
                    deleted = transaction.get(encode_key("deleted_ids"))
                    if next_id is None and transaction.stat()["entries"]:
                        raise ValueError(
                            f"{self.path}: missing ASE-LMDB nextid metadata"
                        )
                next_id = (
                    1
                    if next_id is None
                    else decode_bytestream(next_id, decompress=True, json_decode=True)
                )
                if (
                    not isinstance(next_id, int)
                    or isinstance(next_id, bool)
                    or next_id < 1
                ):
                    raise ValueError(f"{self.path}: invalid ASE-LMDB nextid metadata")
                deleted = (
                    []
                    if deleted is None
                    else decode_bytestream(deleted, decompress=True, json_decode=True)
                )
                self._ids = range(1, next_id)
                if deleted:
                    ids = np.arange(1, next_id, dtype=np.int64)
                    self._ids = ids[~np.isin(ids, deleted)]
            else:
                connection, _ = self._sqlite()
                self._ids = np.fromiter(
                    (
                        row[0]
                        for row in connection.execute(
                            "SELECT id FROM systems ORDER BY id"
                        )
                    ),
                    dtype=np.int64,
                )
        return len(self._ids)

    def _read_records(self, indices):
        if self.lmdb:
            from ase.db.row import AtomsRow
            from ase_db_backends.aselmdb import decode_bytestream, encode_key

            with self._lmdb_transaction() as transaction:
                records = []
                for index in indices:
                    row_id = int(self._ids[index])
                    payload = transaction.get(encode_key(str(row_id)))
                    if payload is None:
                        raise KeyError(f"Database row {row_id} no longer exists")
                    values = decode_bytestream(
                        payload, decompress=True, json_decode=True
                    )
                    records.append(record_from_row(AtomsRow(values)))
            return records
        connection, db = self._sqlite()
        # One SELECT per bounded chunk, retaining requested order and duplicates.
        ids = [int(self._ids[index]) for index in indices]
        rows = {}
        for start in range(0, len(ids), 900):
            chunk = ids[start : start + 900]
            query = (
                "SELECT * FROM systems WHERE id IN ("
                + ",".join("?" for _ in chunk)
                + ")"
            )
            for values in connection.execute(query, chunk):
                row = db._convert_tuple_to_row(values)
                rows[row.id] = row
        return [record_from_row(rows[row_id]) for row_id in ids]


class IndexedLMDBSource(ASEDatabaseSource):
    """Read zero-based integer keys using a release-specific decoder."""

    def __init__(self, path, *, decoder):
        super().__init__(path, lmdb=True)
        self.decoder = decoder

    def __len__(self):
        if self._ids is None:
            with self._lmdb_transaction() as txn:
                self._ids = range(
                    txn.stat()["entries"] - int(txn.get(b"length") is not None)
                )
        return len(self._ids)

    def _read_records(self, indices):
        with self._lmdb_transaction() as txn:
            return [self.decoder(txn.get(str(i).encode())) for i in indices]


class BoundSource(SourceSequence):
    """Apply source fidelity lazily, while keeping raw labels independent of targets."""

    def __init__(
        self, source, keyspec, target_property, embedding_property, fidelity_idx=None
    ):
        self.source, self.keyspec = source, keyspec
        self.path = source.path
        self.target_property, self.embedding_property = (
            target_property,
            embedding_property,
        )
        self.fidelity_idx = (
            None
            if fidelity_idx is None
            else validate_fidelity(fidelity_idx, context=f"{self.path}: fidelity_idx")
        )

    def __len__(self):
        return len(self.source)

    def close(self):
        self.source.close()

    def _read_records(self, indices):
        records = self.source.get_records(indices)
        return [self.bind(i, record) for i, record in zip(indices, records)]

    def iter_records(self):
        """Apply the same source head to sequential and indexed records."""
        for index, record in enumerate(self.source.iter_records()):
            yield self.bind(index, record)

    def bind(self, index, record):
        value = resolve_property(record, "fidelity_idx", self.keyspec)
        if value is not None:
            value = validate_fidelity(
                value, context=f"{self.path}: structure {index} fidelity_idx"
            )
        if self.fidelity_idx is not None:
            if value is not None and value != self.fidelity_idx:
                raise ValueError(
                    f"{self.path}: structure {index} (zero-based) has fidelity_idx={value}, but the data source specifies fidelity_idx={self.fidelity_idx}"
                )
            record.info[self.keyspec["fidelity_idx"]] = self.fidelity_idx
        return record

    def _atoms(self, record):
        return check_keys(
            [record.to_atoms()],
            self.target_property,
            self.keyspec,
            self.embedding_property,
        )[0]


class ConcatSource(SourceSequence):
    def __init__(self, sources):
        self.sources = list(sources)
        self._ends = np.cumsum([len(source) for source in self.sources], dtype=np.int64)

    def __len__(self):
        return int(self._ends[-1]) if len(self._ends) else 0

    def close(self):
        for source in self.sources:
            source.close()

    def _read_records(self, indices):
        groups = {}
        output = [None] * len(indices)
        for position, index in enumerate(indices):
            source_index = bisect.bisect_right(self._ends, index)
            offset = int(self._ends[source_index - 1]) if source_index else 0
            groups.setdefault(source_index, []).append((position, index - offset))
        for source_index, items in groups.items():
            records = self.sources[source_index].get_records(
                [item[1] for item in items]
            )
            for (position, _), record in zip(items, records):
                output[position] = record
        return output

    def getitems(self, indices):
        indices = [self._index(index) for index in indices]
        records = self.get_records(indices)
        return [
            self.sources[bisect.bisect_right(self._ends, index)]._atoms(record)
            for index, record in zip(indices, records)
        ]

    __getitems__ = getitems

    def __getitem__(self, index):
        if isinstance(index, slice):
            return IndexedSource(self, range(*index.indices(len(self))))
        return self.getitems([index])[0]


@dataclass
class SourceSpec:
    path: str
    reader: str = "auto"
    fidelity_idx: int | None = None
    member_dir: str = ""


ARCHIVES = (".tar", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".zip")
COMPRESSED_XYZ = (
    ".xyz.xz",
    ".xyz.gz",
    ".xyz.bz2",
    ".extxyz.xz",
    ".extxyz.gz",
    ".extxyz.bz2",
)
DATABASES = {".aselmdb": "aselmdb", ".db": "ase_db"}
STREAM_READERS = {"mptrj": MPtrjSource, "matpes": MatPESSource}
HOW_TO_READ = {
    "auto": None,
    "ase": ASEFileSource,
    "mad2.0": partial(ASEFileSource, decoder=mad_records),
    **STREAM_READERS,
    "oc22": partial(IndexedLMDBSource, decoder=oc22_record),
    "oc20": partial(ASEFileSource, decoder=oc20_records),
    "ase_db": ASEDatabaseSource,
    "aselmdb": partial(ASEDatabaseSource, lmdb=True),
}
READER_NAMES = HOW_TO_READ.keys() | READERS.keys()


def file_reader(path, reader):
    """Resolve the source-specific file format independently of the model head."""
    if reader in READERS:
        backend = READERS[reader].backend(path)
        if backend is None:
            raise ValueError(f"Unsupported file for {reader}: {path}")
        return backend
    if reader == "auto":
        return DATABASES.get(Path(path).suffix, "ase")
    return reader


def readable_file(path, reader):
    if reader in READERS:
        return READERS[reader].backend(path) is not None
    reader = file_reader(path, reader)
    if reader != "ase":
        return DATABASES.get(Path(path).suffix) == reader
    from ase.io.formats import UnknownFileTypeError, filetype, ioformats

    try:
        fmt = ioformats.get(filetype(str(path), read=False))
    except UnknownFileTypeError:
        return False
    return fmt is not None and fmt.can_read


def sequential_file(path, reader):
    """Prefer one pass for a trajectory that is expensive to seek."""
    reader = file_reader(path, reader)
    if reader != "ase":
        return reader in STREAM_READERS or reader in ("oc20", "mad2.0")
    return str(path).lower().endswith(COMPRESSED_XYZ)


def input_paths(value):
    """Resolve one path or a flat list of paths."""
    if isinstance(value, (str, Path)):
        value = [value]
    if (
        not isinstance(value, Sequence)
        or not value
        or not all(isinstance(p, (str, Path)) and str(p).strip() for p in value)
    ):
        raise ValueError("Expected a path or a nonempty list of paths")
    return [Path(p).expanduser().resolve() for p in value]


def discover_sources(filename, reader="auto", fidelity_idx=None):
    """Resolve deterministic unique files with automatic ASE format detection."""
    if not isinstance(reader, str) or reader not in READER_NAMES:
        raise ValueError(f"Unknown dataset reader: {reader!r}")
    found = set()
    for path in input_paths(filename):
        if not path.exists():
            # A directory inside an archive, e.g. structures.tar.gz/train.
            archive = next(
                (
                    p
                    for p in path.parents
                    if p.name.lower().endswith(ARCHIVES) and p.is_file()
                ),
                None,
            )
            if archive is None:
                raise FileNotFoundError(f"Path does not exist: {path}")
            found.add((str(archive), path.relative_to(archive).as_posix()))
            continue
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = (
                file
                for file in path.rglob("*")
                if file.is_file()
                and (
                    file.name.lower().endswith(ARCHIVES) or readable_file(file, reader)
                )
            )
        else:
            raise ValueError(f"Unsupported path type: {path}")
        found.update((str(file.resolve()), "") for file in files)
    if not found:
        raise FileNotFoundError("No dataset files found in the provided paths")
    return [
        SourceSpec(path, reader, fidelity_idx, directory)
        for path, directory in sorted(found)
    ]


def read_single_file(
    fpath,
    target_property,
    keyspec,
    embedding_property=None,
    reader="auto",
    fidelity_idx=None,
    *,
    record_cache_dir=None,
):
    source = HOW_TO_READ[file_reader(fpath, reader)](str(fpath))
    source = cached_random_source(source, record_cache_dir)
    return BoundSource(
        source, keyspec, target_property, embedding_property or [], fidelity_idx
    )


@contextmanager
def open_archive(path):
    """Open a sequential archive and report compressed bytes consumed."""
    with ExitStack() as stack:
        raw = stack.enter_context(open(path, "rb"))
        if path.lower().endswith(".zip"):
            yield stack.enter_context(zipfile.ZipFile(raw)), raw.tell
            return
        stream, mode, position = raw, "r|*", raw.tell
        if path.lower().endswith((".tar.gz", ".tgz")):
            try:
                import rapidgzip
            except ImportError:
                pass
            else:
                stream = stack.enter_context(
                    rapidgzip.open(raw, parallelization=physical_cpu_count())
                )
                mode = "r|"

                def position():
                    return stream.tell_compressed() // 8

        archive = stack.enter_context(
            tarfile.open(fileobj=stream, mode=mode, bufsize=1024 * 1024)
        )
        yield archive, position


def source_files(spec):
    """Yield readable files in archive order with their input byte offsets."""
    if not spec.path.lower().endswith(ARCHIVES):
        yield spec.path, None, None
        return
    zipped = spec.path.lower().endswith(".zip")
    found = False
    with open_archive(spec.path) as (archive, position):
        for entry in archive.infolist() if zipped else archive:
            if entry.is_dir() if zipped else not entry.isfile():
                continue
            member = PurePosixPath(entry.filename if zipped else entry.name)
            if spec.member_dir and (
                ".." in member.parts or not member.is_relative_to(spec.member_dir)
            ):
                continue
            name = member.name
            if not name or not readable_file(name, spec.reader):
                continue
            found = True
            with archive.open(entry) if zipped else archive.extractfile(entry) as src:
                yield name, src, position
    if not found:
        raise ValueError(
            f"{Path(spec.path) / spec.member_dir} has no readable {spec.reader} structures"
        )


@dataclass
class SourceBatches:
    """Sequential record batches for offline graph creation."""

    specs: list[SourceSpec]
    directory: Path
    keyspec: object
    targets: list
    embeddings: list
    limit: int | None = None

    @property
    def input_bytes(self):
        return sum(os.path.getsize(spec.path) for spec in self.specs)

    def members(self):
        """Transfer each indexed input and its temporary storage to the consumer."""
        self.directory.mkdir(parents=True, exist_ok=True)
        remaining = self.limit
        offset = 0
        for spec in self.specs:
            for path, stream, position in source_files(spec):
                with ExitStack() as cleanup:
                    tmp = cleanup.enter_context(
                        tempfile.TemporaryDirectory(dir=self.directory)
                    )
                    if stream is not None:
                        path = Path(tmp) / path
                        with path.open("xb") as dst:
                            shutil.copyfileobj(stream, dst, length=4 * 1024 * 1024)
                    # An independent compressed trajectory can be decoded in
                    # order by its graph writer, without a temporary record DB.
                    sequential = sequential_file(path, spec.reader)
                    source = read_single_file(
                        path,
                        self.targets,
                        self.keyspec,
                        self.embeddings,
                        spec.reader,
                        spec.fidelity_idx,
                        record_cache_dir=None if sequential else tmp,
                    )
                    cleanup.callback(source.close)
                    if sequential and remaining is not None:
                        from .store import write_records

                        records = islice(source.iter_records(), remaining)
                        source = RecordSource(
                            write_records(records, [Path(tmp) / "prefix"]), path
                        )
                        cleanup.callback(source.close)
                        sequential = False
                    n = None if sequential else len(source)
                    source.close()
                    if remaining is not None:
                        n = min(n, remaining)
                    if n is None or n:
                        end = offset + (
                            position()
                            if position is not None
                            else os.path.getsize(path)
                        )
                        yield source, n, end, cleanup.pop_all()
                if remaining is not None:
                    remaining -= n
                    if remaining == 0:
                        return
            offset += os.path.getsize(spec.path)

    def batches(self, batch_size, progress=None):
        for source, n, end, cleanup in self.members():
            with cleanup:
                if n is None:
                    n = 0
                    for batch in batched(source.iter_records(), batch_size):
                        n += len(batch)
                        yield batch
                    if progress is not None:
                        progress.member(n, end)
                    continue
                if progress is not None:
                    progress.member(n, end)
                for start in range(0, n, batch_size):
                    yield source.get_records(range(start, min(start + batch_size, n)))


def read_all_files(
    filename,
    target_property,
    keyspec,
    embedding_property=None,
    reader="auto",
    *,
    fidelity_idx=None,
    record_cache_dir=None,
    stream=False,
    limit=None,
):
    specs = discover_sources(filename, reader, fidelity_idx)
    if any(
        s.path.lower().endswith(ARCHIVES)
        or file_reader(s.path, s.reader) in STREAM_READERS
        or (stream and sequential_file(s.path, s.reader))
        for s in specs
    ):
        directory = Path(record_cache_dir or "graphCache/records")
        source = SourceBatches(
            specs, directory, keyspec, target_property, embedding_property or [], limit
        )
        if stream:
            return source
        from .store import write_records

        files = [(s, os.stat(s.path).st_mtime_ns) for s in specs]
        identity = repr((files, keyspec, limit))
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        records = (record for batch in source.batches(256) for record in batch)
        return RecordSource(write_records(records, [directory / f"archive-{key}"]), key)
    sources = [
        read_single_file(
            spec.path,
            target_property,
            keyspec,
            embedding_property,
            spec.reader,
            spec.fidelity_idx,
            record_cache_dir=record_cache_dir,
        )
        for spec in specs
    ]
    combined = ConcatSource(sources)
    if limit is not None and limit < len(combined):
        return IndexedSource(combined, range(limit))
    return combined
