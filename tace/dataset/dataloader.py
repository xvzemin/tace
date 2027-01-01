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

from tace.utils.env import training_devices

from .graph import GraphBatch
from .io.store import GraphDatasetLMDB, decode_array_record
from .sampler import EpochSampler, validate_integer
from .sources import SourceDataset


class StatisticsDataset(GraphDatasetLMDB):
    """Decode projected fields directly into tensor dictionaries."""

    def _decode(self, value):
        return decode_array_record(value, self.kind, self.fields)


def project_hessian(graph, num_vectors):
    """Project a labeled graph before packing, leaving the cache unchanged."""
    n = graph["num_nodes"]
    blocks = graph["hessian"].reshape(n, n, 3, 3)
    directions = blocks.new_empty(n, 3, num_vectors).bernoulli_(0.5)
    directions.mul_(2).sub_(1)
    return directions, torch.einsum("ijab,jbk->iak", blocks, directions)


def pack_hessians(batch, samples, num_vectors):
    """Keep only labeled structures in the curvature branch of a training batch."""
    valid = batch.hessian_weight.reshape(-1) > 0
    indices = valid.nonzero().flatten()
    if len(indices) != len(samples):
        # Build the maps in the loader, before transferring the batch to the GPU.
        nodes = valid[batch.batch]
        for key, mask in (
            ("graphs", valid),
            ("nodes", nodes),
            ("edges", nodes[batch.edge_index[0]]),
        ):
            batch[f"hessian_{key}"] = mask.nonzero().flatten()
            if len(indices):
                batch[f"replay_{key}"] = (~mask).nonzero().flatten()

    labeled = [samples[i] for i in indices.tolist()]
    if num_vectors:
        products = [project_hessian(g, num_vectors) for g in labeled]
        if products:
            directions, targets = zip(*products)
            batch["hvp_directions"] = torch.cat(directions)
            batch["hvp"] = torch.cat(targets)
        else:
            batch["hvp_directions"] = batch["hvp"] = batch.positions.new_empty(
                0, 3, num_vectors
            )
    else:
        batch["hessian"] = (
            torch.cat([g["hessian"] for g in labeled])
            if labeled
            else batch.positions.new_empty(0, 3, 3)
        )


def collate_graphs(samples, *, rules=None, exclude_keys=(), hvp_num_vectors=None):
    if isinstance(samples[0], dict) and "num_nodes" in samples[0]:
        if hvp_num_vectors is not None:
            # Ordinary replay graphs can come from stores built with E/F/S only.
            if any("hessian_weight" not in g for g in samples):
                samples = [
                    g
                    if "hessian_weight" in g
                    else dict(
                        g,
                        hessian_weight=g["positions"].new_tensor(
                            [float("hessian" in g)]
                        ),
                    )
                    for g in samples
                ]
            batch = GraphBatch.from_graphs(
                samples, rules=rules, exclude_keys=(*exclude_keys, "hessian")
            )
            pack_hessians(batch, samples, hvp_num_vectors)
            return batch
        return GraphBatch.from_graphs(samples, rules=rules, exclude_keys=exclude_keys)
    return default_collate(samples)


def training_batches(samples, *, extra_sources, pack):
    """Read both draws together, but pack the appended sources separately."""
    split = len(samples)
    while split and samples[split - 1]["source_idx"].item() in extra_sources:
        split -= 1
    return [pack(samples[:split]), pack(samples[split:])]


def evaluation_batches(samples, *, rules=None, exclude_keys=()):
    """Split a sampler step so unlabeled structures need no second derivatives."""
    ordinary, labeled = [], []
    for i, graph in enumerate(samples):
        weight = graph.get("hessian_weight", int("hessian" in graph))
        (labeled if weight > 0 else ordinary).append(i)

    def pack(indices):
        graphs = [samples[i] for i in indices]
        batch = collate_graphs(
            graphs, rules=rules, exclude_keys=exclude_keys, hvp_num_vectors=0
        )
        batch._input_order = indices
        return batch

    batches = [pack(ordinary)] if ordinary else []
    # A packed sweep costs 3 * max(N) backward calls, even for smaller graphs.
    # Bound the retained node/edge tape; never truncate a single structure.
    group, work = [], 0
    for i in sorted(labeled, key=lambda i: samples[i]["num_nodes"]):
        graph = samples[i]
        n = graph["num_nodes"]
        cost = graph["edge_index"].size(1) + 20 * n
        if group and (work + cost > 8192 or 4 * n > 5 * samples[group[0]]["num_nodes"]):
            batches.append(pack(group))
            group, work = [], 0
        group.append(i)
        work += cost
    if group:
        batches.append(pack(group))
    return batches


def disable_workers(options):
    """Run the loader in the current process without worker-only options."""
    options["num_workers"] = 0
    options.pop("prefetch_factor", None)
    options.pop("persistent_workers", None)
    options.pop("multiprocessing_context", None)
    options.pop("timeout", None)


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
    hvp_num_vectors : int, optional
        Training projections per labeled structure, or zero for full labels.
        Evaluation ignores the projection count and groups full labels separately.
        None leaves ordinary batches and unlabeled inference unchanged.
    **kwargs
        Arguments to :class:`torch.utils.data.DataLoader`.
    """

    def __init__(
        self, dataset, *, rules=None, exclude_keys=(), hvp_num_vectors=None, **kwargs
    ):
        source = getattr(dataset, "dataset", dataset)
        device = getattr(source, "device", None)
        if device is not None and torch.device(device).type == "cuda":
            # Online neighbor searches must run in the rank that owns the GPU.
            disable_workers(kwargs)
        self.rules = rules
        self.exclude_keys = tuple(exclude_keys)
        collate = collate_graphs
        if hvp_num_vectors is not None and not isinstance(self, EpochDataLoader):
            collate = partial(
                evaluation_batches, rules=rules, exclude_keys=self.exclude_keys
            )
        elif rules is not None or self.exclude_keys or hvp_num_vectors is not None:
            collate = partial(
                collate_graphs,
                rules=rules,
                exclude_keys=self.exclude_keys,
                hvp_num_vectors=hvp_num_vectors,
            )
        if isinstance(self, EpochDataLoader) and getattr(
            dataset, "extra_global_batch", None
        ):
            collate = partial(
                training_batches, extra_sources=dataset.extra_global_batch, pack=collate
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
    config, dataset, *, training=False, seed=0, hvp_num_vectors=None
):
    """Build a loader without bypassing batched dataset reads."""
    config = dict(config)
    if hvp_num_vectors is not None:
        config["hvp_num_vectors"] = hvp_num_vectors
    global_batch = config.pop("global_batch", None)
    global_max_atoms = config.pop("global_max_atoms", None)
    if (
        global_max_atoms is not None
        and len(dataset)
        and not getattr(dataset, "mask_padding", False)
    ):
        dataset = SourceDataset([dataset])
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
            global_max_atoms=global_max_atoms,
            drop_last=config.pop("drop_last", False),
        )
        if training:
            if not len(sampler):
                raise ValueError(
                    "drop_last would leave no training batches. Reduce the batch limit or disable drop_last."
                )
            if config.get("_target_") not in {
                "tace.dataset.dataloader.GraphDataLoader",
                "tace.dataset.dataloader.EpochDataLoader",
            }:
                raise ValueError("Training requires a GraphDataLoader.")
            config["_target_"] = "tace.dataset.dataloader.EpochDataLoader"
            if sampler.rank == 0:
                logging.info(
                    "Training: %d draws, %d batches in epoch %d. %s across %d ranks, drop_last=%s.",
                    sampler.dataset_size + len(sampler) * sampler.extra_count,
                    len(sampler),
                    sampler.epoch,
                    f"global_batch={global_batch}"
                    if global_batch is not None
                    else f"global_max_atoms={global_max_atoms}",
                    sampler.num_replicas,
                    sampler.drop_last,
                )
        config.update(sampler=sampler, batch_size=None, shuffle=False)
        # A new worker iterator after resume must not advance the model RNG.
        config.setdefault(
            "generator", torch.Generator().manual_seed(seed + sampler.rank)
        )
    else:
        if global_max_atoms is None:
            config["batch_size"] = validate_integer(global_batch, "global_batch", 1)
        elif global_batch is not None:
            raise ValueError("Set exactly one of global_batch and global_max_atoms.")
        else:
            validate_integer(global_max_atoms, "global_max_atoms", 1)
    return instantiate(config, _partial_=True)(dataset=dataset)


def build_statistics_dataloader(
    cfg: Dict,
    dataset,
    target_property: Sequence[str] = (),
    neighbors: bool = True,
):
    """Build a large, deterministic loader containing only statistics inputs."""
    config = dict(cfg["dataset"]["train_dataloader"])
    config.pop("global_max_atoms", None)
    # Statistics read projected fields and do not run the model.
    config["global_batch"] = 4096
    statistics_config = cfg["dataset"].get("statistics_dataloader", {})
    config.update(statistics_config)
    # Large statistics batches should not inherit training-time prefetch queues.
    config["num_workers"] = statistics_config.get("num_workers", 0)
    if config["num_workers"]:
        config["prefetch_factor"] = statistics_config.get("prefetch_factor", 1)
    else:
        disable_workers(config)
    config["shuffle"] = False
    config["drop_last"] = False
    # DataLoader draws its worker base seed even for a sequential, zero-worker pass.
    config["generator"] = torch.Generator().manual_seed(torch.initial_seed())
    config.setdefault("pin_memory", training_devices(cfg)[0].startswith("cuda"))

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
