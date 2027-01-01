################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import hashlib
import json
import re
import struct
from pathlib import Path

import zstandard as zstd

ARRAY_CODEC = "typed-array-zstd"
FRAME_FILE = "frames.zst"
FRAME_INDEX = struct.Struct("<QQ")
MIN_PACKED_RECORDS = 64
RECORD_HEADER = struct.Struct("<8s4xI")
RECORD_MAGIC = b"TACEARR\0"
GRAPH_HEADER = struct.Struct("<8sIIII")
GRAPH_MAGIC = b"TACECSR\0"
MAX_RECORD_BYTES = 2 << 30


def write_frames(stream, rows):
    """Store independently compressed frames and return their LMDB byte ranges."""
    offset = stream.tell()
    index = []
    for key, value in rows:
        size = len(value)
        index.append((key, FRAME_INDEX.pack(offset, size)))
        stream.write(value)
        offset += size
    return index


def frame_range(value):
    if len(value) != FRAME_INDEX.size:
        raise ValueError("Invalid compressed frame index")
    offset, size = FRAME_INDEX.unpack(value)
    if not 0 < size <= MAX_RECORD_BYTES:
        raise ValueError("Invalid compressed frame size")
    return offset, size


def raw_record(value):
    """Validate the binary envelope and return the original typed-array bytes."""
    try:
        size = zstd.frame_content_size(value)
        if not RECORD_HEADER.size <= size <= MAX_RECORD_BYTES:
            raise ValueError("Invalid compressed typed-array record size")
        view = memoryview(
            zstd.ZstdDecompressor().decompress(value, allow_extra_data=False)
        )
    except zstd.ZstdError as error:
        raise ValueError("Invalid compressed typed-array record") from error
    magic, header_size = RECORD_HEADER.unpack_from(view)
    if magic == GRAPH_MAGIC:
        if len(view) < GRAPH_HEADER.size:
            raise ValueError("Truncated graph record header")
        return view
    if magic != RECORD_MAGIC:
        raise ValueError("Invalid typed-array record")
    if header_size > len(view) - RECORD_HEADER.size:
        raise ValueError("Truncated typed-array record header")
    return view


def digest(config):
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()[:20]


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_stage(stage):
    if not isinstance(stage, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", stage):
        raise ValueError(f"Invalid dataset stage: {stage!r}")
    return stage


def graph_cache_directories(cfg, source=None):
    """Return graph directories without inspecting the original structures."""
    directories = (source or {}).get(
        "shard_dirs", cfg["dataset"].get("shard_dirs", ["graphCache"])
    )
    if not directories:
        raise ValueError("shard_dirs requires at least one directory")
    if isinstance(directories, (str, Path)):
        directories = [directories]
    return [Path(directory).expanduser() for directory in directories]


def read_cache_metadata(directories, stage: str, *, allow_building=False):
    """Combine metadata from completed LMDB shards in the supplied directories."""
    validate_stage(stage)
    directories = list(map(Path, directories))
    if not allow_building and any(
        (directory / f"{stage}.build.lock").exists()
        or (directory / f"{stage}_failed.json").exists()
        for directory in directories
    ):
        return None
    paths = sorted(
        (
            path
            for directory in directories
            for path in directory.glob(f"{stage}_shard*.lmdb")
        ),
        key=lambda path: path.name,
    )
    if not paths:
        return None
    metadata = None
    elements, fields = set(), None
    shards, shard_stats = {}, {}
    for path in paths:
        if path.name in shards:
            raise ValueError(f"Duplicate graph shard: {path.name}")
        try:
            current = json.loads((path / "metadata.json").read_text())
            kind = current["kind"]
            if (
                kind not in {"graphs", "records"}
                or not current["codec"]
                or current["dtype"] != "float64"
                or current["length"] <= 0
                or not (path / "data.mdb").is_file()
                or (
                    "frame_bytes" in current
                    and (path / FRAME_FILE).stat().st_size != current["frame_bytes"]
                )
                or (path / "counts.bin").stat().st_size != current["length"] * 16
            ):
                raise ValueError("Invalid shard format or incomplete data")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot read graph shard {path}: {exc}") from exc
        graph_config = current.get("graph_config")
        if graph_config is not None:
            graph_config = {"cutoff": graph_config.get("cutoff")}
        if metadata is None:
            metadata = {key: current[key] for key in ("kind", "codec", "dtype")}
            metadata["graph_config"] = graph_config
        elif current["kind"] != metadata["kind"]:
            raise ValueError(f"Incompatible shard format in {path}")
        elif graph_config != metadata["graph_config"]:
            raise ValueError(f"Different cutoffs in {path}")
        shards[path.name] = current["length"]
        shard_stats[path.name] = {
            key: current[key] for key in ("counts", "num_nodes", "num_edges")
        }
        elements.update(current["atomic_numbers"])
        fields = (
            set(current["fields"])
            if fields is None
            else fields.intersection(current["fields"])
        )
    metadata.update(
        paths=paths,
        shards=shards,
        shard_stats=shard_stats,
        atomic_numbers=sorted(elements),
        fields=sorted(fields),
        num_nodes=sum(item["num_nodes"] for item in shard_stats.values()),
        num_edges=sum(item["num_edges"] for item in shard_stats.values()),
    )
    return metadata
