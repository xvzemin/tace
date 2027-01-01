################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import math
import re
from bisect import bisect_right
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from .build import OnTheFlyGraphDataset, read_records
from .catalog import READERS, isolated_atom_state
from .graph import GraphData, from_record
from .io.cache import digest, file_digest, graph_cache_directories
from .io.read import READER_NAMES, input_paths, read_all_files
from .io.records import AtomicRecord
from .io.store import GraphDatasetLMDB
from .quantity import KeySpecification
from .sampler import validate_integer
from .split import IndexedSource, split_indices


def has_stage(source, stage):
    return source is not None and (
        source.get(stage) is not None
        or (
            stage == "valid"
            and (
                source.get("valid_ratio") is not None
                or source.get("valid_index") is not None
            )
        )
    )


def fidelity_names(cfg):
    """Return model heads in graph fidelity index order."""
    heads = cfg["model"]["config"].get("fidelity", [])
    if isinstance(heads, Mapping):
        return [heads["name"]]
    return [head["name"] for head in heads] or ["default"]


def source_fidelities(data, stage, heads=()):
    """Map each source to its model head in graph source index order."""
    field = {"train": "train", "val": "valid", "test": "test"}[stage]
    sources = {}
    for name, source in data.get("sources", {}).items():
        if has_stage(source, field):
            head = source.get("fidelity", heads[0] if len(heads) == 1 else name)
            sources[name] = head
            if stage == "train" and source.get("diatoms"):
                sources[f"{name}.diatoms"] = head
    if stage == "train":
        sources.update(
            (f"{head}.isolated", head)
            for head, n in data.get("isolated_atoms", {}).items()
            if n
        )
    return sources


def source_names(data, stage):
    """Return names in the same order as the graph source indices."""
    return list(source_fidelities(data, stage))


class SourceDataset(ConcatDataset):
    """Batch-read graphs with a source index independent of the fidelity.

    Parameters
    ----------
    datasets : list
        Indexed graph datasets in source order.
    counts : list of int, optional
        Number of draws per source in a complete training pass.
    identities : list, optional
        Source identities used to validate sampler checkpoints.
    loss_weights : list of dict, optional
        Multipliers of the per-property training weights for each source.
    """

    mask_padding = True

    def __init__(self, datasets, counts=None, identities=None, loss_weights=None):
        super().__init__(datasets)
        self.device = getattr(datasets[0], "device", None)
        self.loss_weights = loss_weights
        self.sampling_plan = None
        if counts is not None:
            self.sampling_plan = tuple(zip(map(len, datasets), counts, strict=True))
        self.sample_fingerprint = (
            self.sampling_plan,
            identities,
            [getattr(part, "sample_fingerprint", None) for part in datasets],
        )
        metadata = [getattr(part, "metadata", None) for part in datasets]
        self.metadata = None
        if all(metadata):
            self.metadata = {
                "atomic_numbers": sorted(
                    {z for m in metadata for z in m["atomic_numbers"]}
                ),
                "fields": sorted(
                    set.intersection(*(set(m["fields"]) for m in metadata))
                ),
            }

    def __getitem__(self, index):
        if isinstance(index, list):
            return self.__getitems__(index)
        if index >= len(self):
            raise IndexError(index)
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        groups = {}
        for row, index in enumerate(indices):
            if index >= len(self):
                index -= len(self)
            if index < 0:
                index += len(self)
            if not 0 <= index < len(self):
                raise IndexError(index)
            i = bisect_right(self.cumulative_sizes, index)
            local = index - (self.cumulative_sizes[i - 1] if i else 0)
            groups.setdefault(i, []).append((row, local))
        result = [None] * len(indices)
        pending = {}
        if len(groups) > 1:
            for i, group in groups.items():
                dataset = self.datasets[i]
                if isinstance(dataset, GraphDatasetLMDB) and dataset.prefetch:
                    pending[i] = dataset.plan_batch([j for _, j in group])
        for i, group in groups.items():
            rows, local = zip(*group)
            dataset = self.datasets[i]
            if i in pending:
                samples = dataset.read_batch(*pending.pop(i))
            elif hasattr(dataset, "__getitems__"):
                samples = dataset.__getitems__(local)
            else:
                samples = [dataset[j] for j in local]
            source_idx = torch.tensor([i])
            for row, sample in zip(rows, samples, strict=True):
                graph = GraphData(sample, source_idx=source_idx)
                if indices[row] >= len(self):
                    for key in sample:
                        if key == "entropy" or key.endswith("_weight"):
                            graph[key] = torch.zeros_like(sample[key])
                elif self.loss_weights:
                    for prop, factor in self.loss_weights[i].items():
                        key = f"{prop}_weight"
                        if key in sample:
                            graph[key] = sample[key] * factor
                result[row] = graph
        return result

    def get_sizes(self, indices=None):
        sizes = np.empty((len(self), 2), dtype=np.int32)
        offset = 0
        for part in self.datasets:
            stop = offset + len(part)
            if not len(part):
                continue
            if isinstance(part, OnTheFlyGraphDataset):
                # Online edges do not exist yet. Read counts without building graphs.
                sizes[offset:stop, 1] = 0
                for start in range(0, len(part), 1024):
                    end = min(start + 1024, len(part))
                    records = read_records(part.source, range(start, end))
                    sizes[offset + start : offset + end, 0] = [len(r) for r in records]
            elif hasattr(part, "get_sizes"):
                sizes[offset:stop] = part.get_sizes()
            else:
                for i, graph in enumerate(part, offset):
                    edges = graph.get("edge_index")
                    sizes[i] = (
                        graph["num_nodes"],
                        0 if edges is None else edges.shape[1],
                    )
            offset = stop
        return sizes if indices is None else sizes[indices]

    def close(self):
        for part in self.datasets:
            part.close()

    def project(self, fields):
        # The unaugmented training view is projected only for statistics.
        if all(
            isinstance(d, GraphDatasetLMDB) and not d.in_memory for d in self.datasets
        ):
            fields = set(fields)
            for part in self.datasets:
                if part.fields is not None:
                    fields.intersection_update(part.fields)
            combined = GraphDatasetLMDB(
                [path for d in self.datasets for path in d.lmdb_paths],
                shard_lengths=[n for d in self.datasets for n in d.lengths],
                fields=fields,
            )
            combined.metadata = self.metadata
            return combined
        return SourceDataset([part.project(fields) for part in self.datasets])


class SourceSplit:
    """A named split and its independent graph cache."""

    def __init__(self, parent, name, source, stage, fidelity):
        data = parent.cfg["dataset"]
        self.name = name
        self.fidelity = fidelity
        self.reader = source.get("reader", data.get("reader", "auto"))
        if not isinstance(self.reader, str) or (
            self.reader != "graph" and self.reader not in READER_NAMES
        ):
            raise ValueError(f"Unknown dataset reader: {self.reader!r}")
        preset = READERS.get(self.reader)
        defaults = preset.keys if preset else {}
        keys = {**data.get("keys", {}), **source.get("keys", {})}
        self.keyspec = KeySpecification({**defaults, **keys})
        self.stage = stage
        self.selection = {}
        if stage in ("train", "valid") and source.get("valid") is None:
            if source.get("valid_ratio") is not None:
                self.selection = dict(
                    ratio=source["valid_ratio"], seed=data.get("split_seed", 42)
                )
            elif source.get("valid_index") is not None:
                self.selection = {
                    k: Path(source[k]).expanduser().resolve()
                    for k in ("train_index", "valid_index")
                    if source.get(k) is not None
                }
        field = "train" if self.selection else stage
        self.files = input_paths(source[field])
        self.limit = source.get(f"{field}_limit")
        if self.limit is not None:
            self.limit = validate_integer(self.limit, f"{field}_limit", 1)
        if self.reader == "graph":
            if (
                parent.storage_mode != "lmdb"
                or self.selection
                or self.limit
                or self.keyspec
            ):
                raise ValueError(
                    "reader: graph requires complete LMDB splits without raw field mappings"
                )

        selection = {
            k: file_digest(value) if isinstance(value, Path) else value
            for k, value in self.selection.items()
        }
        # Cache by the decoder and effective fields, not the release's display name.
        cache_reader = preset.storage_format(self.files) if preset else self.reader
        cache_keys = {
            key: value
            for key, value in self.keyspec.items()
            if value is not None or key in keys or key in parent.target_property
        }
        self.identity = digest(
            [
                self.files,
                fidelity,
                cache_reader,
                cache_keys,
                self.limit,
                stage,
                selection,
            ]
        )
        self.shard_dirs = graph_cache_directories(parent.cfg, source)
        self.directories = (
            self.files
            if self.reader == "graph"
            else [path / name / self.identity for path in self.shard_dirs]
        )

    def read(self, parent):
        data = parent.cfg["dataset"]
        records = data.get("record_cache_dir", self.shard_dirs[0] / "records")
        dataset = read_all_files(
            self.files,
            parent.target_property,
            self.keyspec,
            parent.embedding_property,
            self.reader,
            fidelity_idx=self.fidelity,
            record_cache_dir=records,
            stream=not self.selection and parent.storage_mode != "on_the_fly",
            limit=self.limit,
        )
        if not self.selection:
            return dataset
        train, valid = split_indices(len(dataset), **self.selection)
        return IndexedSource(dataset, train if self.stage == "train" else valid)


def source_splits(parent):
    data = parent.cfg["dataset"]
    heads = fidelity_names(parent.cfg)
    if len(set(heads)) != len(heads):
        raise ValueError("Each model fidelity needs a unique name")
    for name, repeats in data.get("isolated_atoms", {}).items():
        if name not in heads:
            raise ValueError(f"Unknown isolated-atom fidelity {name!r}")
        if isinstance(repeats, Mapping):
            if set(repeats) != {"repeats"}:
                raise ValueError(f"isolated_atoms.{name} expects only 'repeats'")
            validate_integer(repeats["repeats"], f"isolated_atoms.{name}.repeats", 1)
        elif isinstance(repeats, float):
            if not 0 <= repeats <= 1:
                raise ValueError(f"isolated_atoms.{name} fraction must be in [0, 1]")
        else:
            validate_integer(repeats, f"isolated_atoms.{name}", 0)
    splits = {key: {} for key in ("train", "valid", "test", "diatoms")}
    options = (
        set(splits)
        | {f"{stage}_limit" for stage in splits}
        | {
            "fidelity",
            "keys",
            "reader",
            "shard_dirs",
            "repeats",
            "extra_per_batch",
            "loss_weights",
            "diatoms_repeats",
            "valid_ratio",
            "train_index",
            "valid_index",
        }
    )
    for name, source in data.get("sources", {}).items():
        if source is None:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid source name: {name!r}")
        if unknown := source.keys() - options:
            raise ValueError(f"Unknown options for {name}: {sorted(unknown)}")
        validate_integer(source.get("repeats", 1), f"{name}.repeats", 1)
        if "extra_per_batch" in source:
            validate_integer(source["extra_per_batch"], f"{name}.extra_per_batch", 1)
            if (
                not has_stage(source, "train")
                or source.get("repeats", 1) != 1
                or source.get("diatoms")
            ):
                raise ValueError(
                    f"{name}.extra_per_batch requires train without repeats or diatoms"
                )
        if "diatoms_repeats" in source and not source.get("diatoms"):
            raise ValueError(f"{name}.diatoms_repeats requires a separate diatoms file")
        head = source.get("fidelity", heads[0] if len(heads) == 1 else name)
        if head not in heads:
            raise ValueError(f"Unknown fidelity {head!r} for source {name}")
        if (
            sum(
                source.get(k) is not None
                for k in ("valid", "valid_ratio", "valid_index")
            )
            > 1
        ):
            raise ValueError(f"{name}: choose one of valid, valid_ratio or valid_index")
        if source.get("train_index") is not None and source.get("valid_index") is None:
            raise ValueError(f"{name}: train_index requires valid_index")
        ratio = source.get("valid_ratio")
        if ratio is not None and (
            not isinstance(ratio, (int, float)) or not 0 < ratio < 1
        ):
            raise ValueError(f"{name}: valid_ratio must be in (0, 1)")
        if source.get("train") is None and any(
            source.get(k) is not None for k in ("diatoms", "valid_ratio", "valid_index")
        ):
            raise ValueError(f"{name}: splitting or augmentation requires train")
        for stage, parts in splits.items():
            if has_stage(source, stage):
                parts[name] = SourceSplit(
                    parent, name, source, stage, heads.index(head)
                )
    if not splits["train"]:
        raise ValueError("At least one source must provide train data")
    return splits


def apportion(weights, count):
    """Allocate an integer count proportionally, preserving its exact sum."""
    quotas = np.asarray(weights, dtype=np.float64) / sum(weights) * count
    counts = np.floor(quotas).astype(np.int64)
    order = np.argsort(counts - quotas, kind="stable")
    counts[order[: count - counts.sum()]] += 1
    return counts.tolist()


def isolated_graphs(parent, fidelity, *, periodic):
    head = parent.cfg["model"]["config"]["fidelity"][fidelity]
    refs = {int(z): float(e) for z, e in (head.get("atomic_energy") or {}).items()}
    numbers = head.get("atomic_numbers") or parent.element.zs
    missing = set(numbers) - refs.keys()
    if missing or "energy" not in parent.target_property:
        raise ValueError(
            f"isolated_atoms.{head['name']} requires energy and explicit "
            f"fidelity.atomic_energy for all head elements, missing {sorted(missing)}"
        )
    if periodic and parent.graph_config["cutoff"] >= 20:
        raise ValueError("Isolated atoms require cutoff below the 20 Å box length")
    options = dict(parent.graph_options, keyspec=KeySpecification())
    dataset = GraphDatasetLMDB([], in_memory=True)
    for z in numbers:
        labels = {"energy": refs[z], "forces": np.zeros((1, 3))}
        if periodic:
            labels["stress"] = np.zeros((3, 3))
        record = AtomicRecord(
            np.array([z]),
            np.full((1, 3), 10.0),
            20.0 * np.eye(3),
            np.full(3, periodic, dtype=bool),
            info={"fidelity_idx": fidelity, **isolated_atom_state(head["name"], z)},
            results=labels,
        )
        neighborhood = (
            np.empty((2, 0), int),
            np.empty((0, 3), int),
            (periodic,) * 3,
            record.cell,
        )
        dataset.data_list.append(
            from_record(parent.element, record, neighborhood=neighborhood, **options)
        )
    dataset.length = len(dataset.data_list)
    return dataset


def isolated_sources(parent):
    """Build one unreplicated reference set per enabled head."""
    heads = fidelity_names(parent.cfg)
    splits = parent.splits["train"]
    original = parent.train_dataset.datasets
    sources = {}
    for name, repeats in parent.cfg["dataset"].get("isolated_atoms", {}).items():
        if not repeats:
            continue
        fidelity = heads.index(name)
        members = [
            i for i, split in enumerate(splits.values()) if split.fidelity == fidelity
        ]
        if not members:
            raise ValueError(f"isolated_atoms.{name} requires a training source")
        # Do not introduce periodic images into a molecular source.
        periodic = all(
            len(original[i]) and bool(original[i][0]["pbc"].all()) for i in members
        )
        sources[name] = (members, isolated_graphs(parent, fidelity, periodic=periodic))
    return sources


def training_sources(parent):
    data = parent.cfg["dataset"]
    splits = parent.splits["train"]
    settings = [data["sources"][name] for name in splits]
    original = parent.train_dataset.datasets
    datasets, identities, weights, pools = [], [], [], []
    extra = {}
    for split, cfg, raw in zip(splits.values(), settings, original, strict=True):
        part = parent.filter_training(raw)
        factors = cfg.get("loss_weights", {})
        if factors.keys() - set(parent.target_property) or not all(
            math.isfinite(w) and w >= 0 for w in factors.values()
        ):
            raise ValueError(f"Invalid {split.name}.loss_weights: {factors}")
        pool = {len(datasets): len(part)}
        if "extra_per_batch" in cfg:
            extra[len(datasets)] = cfg["extra_per_batch"]
            pool.clear()
        datasets.append(part)
        identities.append((split.name, split.identity))
        weights.append(factors)
        if cfg.get("diatoms") is not None:
            spec = parent.splits["diatoms"][split.name]
            pairs = parent.dataset("diatoms", spec)
            if hasattr(pairs, "get_sizes"):
                valid = (pairs.get_sizes()[:, 0] == 2).all()
            else:
                valid = all(graph.num_nodes == 2 for graph in pairs)
            if not valid:
                raise ValueError(
                    f"{split.name}.diatoms must contain only two-atom structures"
                )
            repeats = validate_integer(
                cfg.get("diatoms_repeats", 1),
                "diatoms_repeats",
                1,
            )
            pool[len(datasets)] = len(pairs) * repeats
            datasets.append(pairs)
            identities.append((split.name, spec.identity))
            weights.append(factors)
        pools.append(pool)

    counts = [0] * len(datasets)
    for name, (members, atoms) in parent.isolated_sources.items():
        repeats = data["isolated_atoms"][name]
        index = len(datasets)
        datasets.append(atoms)
        identities.append((name, "isolated"))
        weights.append({})
        if isinstance(repeats, Mapping):
            # A head-level repeat count is independent of its training sources.
            counts.append(len(atoms) * repeats["repeats"])
            continue

        counts.append(0)
        lengths = [
            0 if "extra_per_batch" in settings[i] else len(original[i]) for i in members
        ]
        if not sum(lengths):
            continue
        if isinstance(repeats, float) and sum(lengths) * repeats < len(atoms):
            copies = [n * repeats for n in lengths]
        else:
            if isinstance(repeats, float):
                repeats = round(sum(lengths) * repeats / len(atoms))
            copies = apportion(lengths, len(atoms) * repeats)
        for i, n in zip(members, copies, strict=True):
            if n:
                pools[i][index] = n

    quotas = []
    for cfg, pool in zip(settings, pools, strict=True):
        factor = cfg.get("repeats", 1)
        quotas.append(0)
        for index, n in pool.items():
            draws = round(n * factor)
            counts[index] += draws
            quotas[-1] += draws
    if not sum(counts):
        raise ValueError("No training structures remain after filtering")
    names = source_names(data, "train")
    if extra:
        logging.info(
            "Extra draws per global batch: %s", {names[i]: n for i, n in extra.items()}
        )
    logging.info("Training draws per pass: %s", dict(zip(splits, quotas, strict=True)))
    logging.info("Full pass composition: %s", dict(zip(names, counts, strict=True)))
    dataset = SourceDataset(datasets, counts, identities, weights)
    dataset.extra_per_batch = extra
    return dataset
