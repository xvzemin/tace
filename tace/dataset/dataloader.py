################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
from functools import partial
from typing import Dict, Sequence

import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader, default_collate

from .graph import GraphBatch
from .io.store import GraphDatasetLMDB, decode_array_record
from .sampler import EpochSampler, validate_integer


class StatisticsDataset(GraphDatasetLMDB):
    """Decode projected fields directly into tensor dictionaries."""

    def _decode(self, value):
        return decode_array_record(value, self.kind, self.fields)


def collate_graphs(samples, *, rules=None, exclude_keys=()):
    if isinstance(samples[0], dict) and "num_nodes" in samples[0]:
        return GraphBatch.from_graphs(samples, rules=rules, exclude_keys=exclude_keys)
    return default_collate(samples)


class GraphDataLoader(DataLoader):
    """Load batches of atomistic graphs.

    Parameters
    ----------
    dataset : Dataset
        Structures with a node count and tensor fields.
    rules : dict of str to BatchRule, optional
        Per-field concatenation and index offsets.
    exclude_keys : iterable of str, optional
        Fields to skip during batching.
    **kwargs
        Arguments to :class:`torch.utils.data.DataLoader`.
    """

    def __init__(self, dataset, *, rules=None, exclude_keys=(), **kwargs):
        self.rules = rules
        self.exclude_keys = tuple(exclude_keys)
        collate = collate_graphs
        if rules is not None or self.exclude_keys:
            collate = partial(
                collate_graphs, rules=rules, exclude_keys=self.exclude_keys
            )
        super().__init__(dataset, collate_fn=collate, **kwargs)


class StatisticsDataLoader(GraphDataLoader):
    """Load projected graph fields for statistics reductions.

    Parameters
    ----------
    dataset : Dataset
        Graph dataset. Disk LMDB fields are decoded directly into tensors.
    **kwargs
        Arguments to :class:`tace.dataset.dataloader.GraphDataLoader`.
    """

    def __init__(self, dataset, **kwargs):
        if (
            isinstance(dataset, GraphDatasetLMDB)
            and not dataset.in_memory
            and not kwargs.get("exclude_keys")
        ):
            source = dataset
            dataset = StatisticsDataset(
                source.lmdb_paths,
                shard_lengths=source.lengths,
                fields=source.fields,
                cache_size=0,
                max_open_shards=source.max_open_shards,
                readahead=True,
            )
            dataset.metadata = source.metadata
            dataset.indices = source.indices
            dataset.sample_fingerprint = source.sample_fingerprint
        super().__init__(dataset, **kwargs)


class EpochDataLoader(GraphDataLoader):
    """Graph loader with checkpointable, completed-update progress.

    Parameters
    ----------
    dataset : Dataset
        Graph dataset.
    sampler : EpochSampler
        Training sampler.
    **kwargs
        Arguments to :class:`tace.dataset.dataloader.GraphDataLoader`.
    """

    def __iter__(self):
        # Lightning sets the epoch after constructing the loader iterator.
        yield from super().__iter__()

    def mark_batch_complete(self):
        self.sampler.advance()

    def state_dict(self):
        return {"sampler": self.sampler.state_dict()}

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state["sampler"])


def build_graph_dataloader(
    config, dataset, *, training=False, seed=0, balance_pairs=False
):
    """Build a loader without bypassing batched dataset reads."""
    config = dict(config)
    source = getattr(dataset, "dataset", dataset)
    device = getattr(source, "device", None)
    if (
        device is not None
        and torch.device(device).type == "cuda"
        and config.get("num_workers", 0)
    ):
        raise ValueError("CUDA online graph construction requires num_workers=0.")
    global_batch = validate_integer(config.pop("global_batch"), "global_batch", 1)
    if training or getattr(dataset, "mask_padding", False):
        if not training and config.get("shuffle"):
            raise ValueError("Source evaluation requires shuffle=False")
        if config.get("sampler") is not None or config.get("batch_sampler") is not None:
            raise ValueError("Global batching cannot be combined with another sampler.")
        if config.get("in_order", True) is not True:
            raise ValueError("Training requires in_order=True for checkpoint recovery.")
        sampler = EpochSampler(
            dataset,
            shuffle=config.get("shuffle", False),
            seed=seed,
            global_batch=global_batch,
            drop_last=config.pop("drop_last", False),
            balance_pairs=balance_pairs,
        )
        if training:
            if not len(sampler):
                raise ValueError(
                    "drop_last would leave no training batches. Reduce global_batch or disable drop_last."
                )
            if config.get("_target_") not in {
                "tace.dataset.dataloader.GraphDataLoader",
                "tace.dataset.dataloader.EpochDataLoader",
            }:
                raise ValueError("Training requires a GraphDataLoader.")
            config["_target_"] = "tace.dataset.dataloader.EpochDataLoader"
            if sampler.rank == 0:
                logging.info(
                    "Training: %d draws, %d steps per epoch. Global batch: %d graphs across %d ranks, drop_last=%s.",
                    sampler.dataset_size,
                    len(sampler),
                    global_batch,
                    sampler.num_replicas,
                    sampler.drop_last,
                )
                if sampler.source_ends is not None:
                    logging.info(
                        "Polar load balancing: atoms, edges and per-source pair work."
                    )
        config.update(sampler=sampler, batch_size=None, shuffle=False)
    else:
        config["batch_size"] = global_batch
    # A new worker iterator after resume must not advance the model RNG.
    if training or getattr(dataset, "mask_padding", False):
        rank = getattr(config.get("sampler"), "rank", 0)
        config.setdefault("generator", torch.Generator().manual_seed(seed + rank))
    return instantiate(config, _partial_=True)(dataset=dataset)


def build_statistics_dataloader(
    cfg: Dict,
    dataset,
    target_property: Sequence[str] = (),
    neighbors: bool = True,
):
    """Build a large, deterministic loader containing only statistics inputs."""
    config = dict(cfg["dataset"]["train_dataloader"])
    statistics_config = cfg["dataset"].get("statistics_dataloader", {})
    config.update(statistics_config)
    # Large statistics batches should not inherit training-time prefetch queues.
    config["num_workers"] = statistics_config.get("num_workers", 0)
    if config["num_workers"]:
        config["prefetch_factor"] = statistics_config.get("prefetch_factor", 1)
    else:
        config.pop("prefetch_factor", None)
        config.pop("persistent_workers", None)
        config.pop("multiprocessing_context", None)
    config["shuffle"] = False
    config["drop_last"] = False
    # DataLoader draws its worker base seed even for a sequential, zero-worker pass.
    config["generator"] = torch.Generator().manual_seed(torch.initial_seed())
    config.setdefault(
        "pin_memory",
        str(cfg.get("misc", {}).get("device", "cpu")).startswith("cuda"),
    )

    required_keys = {
        "atomic_numbers",
        "fidelity_idx",
        "initial_noncollinear_magmoms",
        "num_nodes",
    }
    if neighbors:
        fields = (getattr(dataset, "metadata", None) or {}).get("fields", [])
        required_keys.add(
            "num_neighbors" if "num_neighbors" in fields else "edge_index"
        )
    if "energy" in target_property:
        required_keys.update(("energy", "energy_weight"))
    if "forces" in target_property:
        required_keys.update(("forces", "forces_weight"))
    if "direct_forces" in target_property:
        required_keys.update(("direct_forces", "direct_forces_weight"))
    if hasattr(dataset, "project"):
        dataset = dataset.project(required_keys)
        config.pop("exclude_keys", None)
    elif len(dataset):
        excluded_keys = set(config.get("exclude_keys") or ())
        excluded_keys.update(set(dataset[0].keys()) - required_keys)
        config["exclude_keys"] = sorted(excluded_keys - required_keys)
    if isinstance(dataset, GraphDatasetLMDB) and config.get("_target_") in {
        "tace.dataset.dataloader.GraphDataLoader",
        "tace.dataset.dataloader.StatisticsDataLoader",
    }:
        config["_target_"] = "tace.dataset.dataloader.StatisticsDataLoader"
    config["batch_size"] = validate_integer(
        config.pop("global_batch"), "global_batch", 1
    )
    return instantiate(config, _partial_=True)(dataset=dataset)
