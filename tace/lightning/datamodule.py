################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
from functools import cached_property

import torch.distributed as dist
from lightning.pytorch import LightningDataModule
from lightning.pytorch.trainer.states import TrainerFn

from equivariantx.utils import element_mapping
from tace.dataset.augmentation import AugmentedDataset, validate_augmentations
from tace.dataset.build import OnTheFlyGraphDataset, create_graphs, read_records
from tace.dataset.dataloader import (
    build_graph_dataloader,
    build_statistics_dataloader,
    collate_graphs,
)
from tace.dataset.element import build_element_lookup
from tace.dataset.filter import filter_graphs, filter_options
from tace.dataset.io.cache import (
    graph_cache_directories,
    read_cache_metadata,
)
from tace.dataset.io.store import GraphDatasetLMDB
from tace.dataset.neighbors import DEFAULT_NL_BACKEND
from tace.dataset.quantity import STATE_FIELDS, get_need_property
from tace.dataset.sampler import EpochSampler, validate_integer
from tace.dataset.sources import (
    SourceDataset,
    isolated_sources,
    source_splits,
    training_sources,
)
from tace.models.hessian import check_finite_difference
from tace.training.loss.registry import hvp_options
from tace.utils.env import training_devices


class GraphDataModule(LightningDataModule):
    """Read indexed structures and prepare reusable FP64 graph datasets.

    Parameters
    ----------
    cfg : dict
        Dataset, model, and loader configuration.
    element : TorchElement or None
        Configured chemical elements; inferred when absent.
    target_property, embedding_property : list of str
        Labels and input properties.
    """

    def __init__(
        self,
        cfg,
        element,
        target_property,
        embedding_property,
    ):
        super().__init__()
        self.cfg = cfg
        self.element = element
        self._elements_ready = False
        self.target_property = target_property
        loss = cfg.get("loss") or {}
        self.hvp_num_vectors, displacement = hvp_options(loss.get("terms", ()))
        if "hessian" not in target_property:
            self.hvp_num_vectors = None
        check_finite_difference(cfg["model"]["config"], displacement)
        self.train_dataset = self.val_dataset = self.test_dataset = None
        self._epoch_dataloader = None
        self._epoch_dataloader_state = None
        data = cfg["dataset"]
        self.storage_mode = data.get("storage_mode", "memory")
        self.filter_options = filter_options(data.get("filter"))
        self.splits = source_splits(self)
        self.embedding_property = list(embedding_property)
        self.augmentation = validate_augmentations(data.get("augmentation"))
        self.graph_batch = (data.get("graph_builder") or {}).get("global_batch")
        if self.graph_batch is not None:
            validate_integer(self.graph_batch, "graph_builder.global_batch", 1)
        model = cfg["model"]["config"]
        self.graph_options = dict(
            cutoff=float(model.get("cutoff", 6.0)),
            target_property=target_property,
            embedding_property=self.embedding_property,
            neighborlist_backend=data.get("neighborlist_backend", DEFAULT_NL_BACKEND),
        )
        self.graph_config = {"cutoff": self.graph_options["cutoff"]}
        if self.storage_mode not in ("lmdb", "memory", "on_the_fly"):
            raise ValueError(f"Unknown storage_mode: {self.storage_mode!r}")
        logging.info(
            "Graphs: backend=%s, storage=%s, cutoff=%g Å, devices=%s",
            self.graph_options["neighborlist_backend"],
            self.storage_mode,
            self.graph_options["cutoff"],
            ", ".join(self.graph_devices()),
        )
        if self.storage_mode == "on_the_fly":
            logging.info(
                "Online graph construction enabled; benchmark loader throughput before large-scale training."
            )

    def graph_devices(self):
        """Use the training devices for packed searches and CPU for CPU-only backends."""
        if self.graph_options["neighborlist_backend"] != "alchemiops":
            return ["cpu"]
        if self.trainer is not None:
            return [str(self.trainer.strategy.root_device)]
        devices = training_devices(self.cfg)
        return devices[:1] if self.storage_mode == "on_the_fly" else devices

    def cached_dataset(self, stage, directories=None, *, allow_missing_hessian=False):
        """Open canonical graph stores without reading their structure sources."""
        if self.storage_mode != "lmdb":
            return None
        directories = directories or self.shard_dirs
        metadata = read_cache_metadata(directories, stage)
        if metadata is None:
            return None
        if metadata["graph_config"] != self.graph_config:
            raise ValueError(
                "Cached graph cutoff differs from the model; "
                "use a different dataset.shard_dirs to rebuild."
            )
        properties = get_need_property(
            self.target_property, self.embedding_property, True
        )
        required = {"fixed", *properties} | {f"{name}_weight" for name in properties}
        optional = {
            field for name in STATE_FIELDS for field in (name, f"{name}_weight")
        }
        missing = required - set(metadata["fields"]) - optional
        if allow_missing_hessian and missing == {"hessian", "hessian_weight"}:
            logging.info("Reusing %s graphs without Hessian labels.", stage)
            missing.clear()
        if missing:
            raise ValueError(f"Graph shards lack required fields: {sorted(missing)}")
        # All stores are canonical graphs. Discard unrequested labels so we can
        # collate stores built for different property sets without extra copies.
        fields = {
            "atomic_numbers",
            "positions",
            "lattice",
            "pbc",
            "edge_index",
            "edge_shifts",
            "num_neighbors",
            "fidelity_idx",
            "entropy",
            "num_nodes",
        }
        fields.update(required)
        fields.update(optional)
        return GraphDatasetLMDB.from_metadata(metadata, fields=fields)

    @property
    def shard_dirs(self):
        """Graph directories, shared by training, validation, and test splits."""
        return graph_cache_directories(self.cfg)

    def prepare_data(self):
        # Lightning may call this only on rank zero. setup opens independent,
        # lightweight source indexes on each rank; no Atoms lists are broadcast.
        return None

    def dataset(self, stage, split=None):
        if split is None:
            return SourceDataset(
                [self.dataset(stage, part) for part in self.splits[stage].values()]
            )
        directories = split.directories
        options = dict(self.graph_options, keyspec=split.keyspec)

        def open_cache():
            return self.cached_dataset(
                stage,
                directories,
                allow_missing_hessian=(
                    split.reader == "graph"
                    or split.keyspec["hessian"] is None
                    or (len(self.splits[stage]) > 1 and "hessian" not in split.keyspec)
                ),
            )

        distributed = dist.is_available() and dist.is_initialized()
        # Only rank zero writes shared caches. The writer uses a filesystem lock
        # as well, so independent jobs cannot publish over one another.
        writer = not distributed or dist.get_rank() == 0
        result = None
        error = None
        if self.storage_mode != "lmdb" or writer:
            try:
                result = open_cache()
                cached = result is not None
                if result is None:
                    if split.reader == "graph":
                        raise FileNotFoundError(
                            f"No completed {stage} graph shards in {directories}"
                        )
                    devices = self.graph_devices()
                    result = create_graphs(
                        split.read(self),
                        self.element,
                        options,
                        stage,
                        directories,
                        storage_mode=self.storage_mode,
                        global_batch=self.graph_batch,
                        device=devices if len(devices) > 1 else devices[0],
                        graph_config=self.graph_config,
                        source_name=split.name,
                    )
                    if self.storage_mode == "lmdb":
                        # Another job may have published while this one waited
                        # for the writer lock. Validate that store as well.
                        result.close()
                        result = open_cache()
            except Exception as exc:
                if not distributed or self.storage_mode != "lmdb":
                    raise
                error = f"{type(exc).__name__}: {exc}"
        if distributed and self.storage_mode == "lmdb":
            status = [error]
            dist.broadcast_object_list(status, src=0)
            if status[0] is not None:
                raise RuntimeError(f"Graph preparation failed for {stage}: {status[0]}")
            if not writer:
                result = open_cache()
        if stage in ("test", "diatoms"):
            heads = self.cfg["model"]["config"].get("fidelity")
            if heads and heads[split.fidelity].get("atomic_numbers") is not None:
                self.dataset_elements(result, split)
        if writer:
            route = "lmdb cache" if cached else f"{split.reader} -> {self.storage_mode}"
            logging.info(
                "%s/%s: %s structures | %s",
                stage,
                split.name,
                f"{len(result):,}",
                route,
            )
        return result

    def setup(self, stage=None):
        if stage in (None, "fit", "validate"):
            if self.train_dataset is None:
                self.train_dataset = self.dataset("train")
            if self.splits["valid"] and self.val_dataset is None:
                self.val_dataset = self.dataset("valid")
            if not self._elements_ready:
                self.update_elements()
                self._elements_ready = True
        if (
            stage in (None, "test")
            and self.test_dataset is None
            and self.splits["test"]
        ):
            self.test_dataset = self.dataset("test")
        if self.storage_mode == "on_the_fly" and self.trainer is not None:
            # A spawned rank may inherit the parent's pre-fit statistics reader.
            device = self.graph_devices()[0]
            for split in (self.train_dataset, self.val_dataset, self.test_dataset):
                if split is not None:
                    split.device = device
                    for part in split.datasets:
                        part.device = device

    def dataset_elements(self, dataset, split):
        """Check the unfiltered source against its head's element set."""
        metadata = getattr(dataset, "metadata", None)
        if metadata is not None and "atomic_numbers" in metadata:
            present = set(metadata["atomic_numbers"])
        elif isinstance(dataset, OnTheFlyGraphDataset):
            present = set()
            source = dataset.source
            size = 256
            for start in range(0, len(source), size):
                indices = range(start, min(start + size, len(source)))
                for record in read_records(source, indices):
                    present.update(record.numbers.tolist())
        else:
            present = {z for graph in dataset for z in graph.atomic_numbers.tolist()}
        heads = self.cfg["model"]["config"].get("fidelity")
        if heads:
            head = heads[split.fidelity]
            numbers = head.get("atomic_numbers")
            if numbers == "auto":
                return present
            if numbers is not None and not present.issubset(numbers):
                raise ValueError(
                    f"{split.stage}/{split.name}: elements outside {head['name']} "
                    f"atomic_numbers: {sorted(present.difference(numbers))}"
                )
        return present

    def update_elements(self):
        present = set()
        config = self.cfg["model"]["config"]
        heads = config.get("fidelity", [])
        head_elements = {
            i: set()
            for i, head in enumerate(heads)
            if head.get("atomic_numbers") == "auto"
        }
        for stage, data in (("train", self.train_dataset), ("valid", self.val_dataset)):
            if data is not None:
                for dataset, split in zip(
                    data.datasets, self.splits[stage].values(), strict=True
                ):
                    elements = self.dataset_elements(dataset, split)
                    present.update(elements)
                    if split.fidelity in head_elements:
                        head_elements[split.fidelity].update(elements)
        configured = config.get("atomic_numbers")
        if configured is not None and not present.issubset(configured):
            raise ValueError(
                f"Configured elements omit dataset atomic numbers: {sorted(present - set(configured))}"
            )
        present.update(configured or [])
        if head_elements:
            from tace.dataset.statistics import resolve_atomic_references

            for index, numbers in head_elements.items():
                heads[index]["atomic_numbers"] = sorted(numbers)
            resolve_atomic_references(config)
        for fidelity in heads:
            present.update(element_mapping(fidelity.get("atomic_energy") or {}))
        if not present:
            raise ValueError("The training dataset contains no atoms.")
        self.element = build_element_lookup(sorted(present))

    def filter_training(self, dataset):
        return filter_graphs(
            dataset,
            self.filter_options,
            allow_empty=True,
            covalent_radii=(self.cfg["model"]["config"].get("special") or {}).get(
                "covalent_radii"
            ),
            graph_cutoff=self.graph_config["cutoff"],
            group=(
                dist.group.WORLD
                if dist.is_available() and dist.is_initialized()
                else None
            ),
        )

    @cached_property
    def isolated_sources(self):
        """Share the same reference graphs across training and validation."""
        return isolated_sources(self)

    def isolated_validation_batches(self):
        """Evaluate each head's elements once globally, independent of train repeats."""
        for head, (_, atoms) in self.isolated_sources.items():
            dataset = SourceDataset([atoms])
            sampler = EpochSampler(dataset, global_batch=len(atoms), shuffle=False)
            for indices in sampler:
                yield (
                    f"{head}.isolated",
                    collate_graphs(
                        dataset[indices],
                        hvp_num_vectors=0 if self.hvp_num_vectors is not None else None,
                    ),
                )

    def train_dataloader(self):
        if self._epoch_dataloader is not None:
            sampler = self._epoch_dataloader.sampler
            if self.trainer is not None and sampler.global_max_atoms is not None:
                sampler.set_epoch(self.trainer.current_epoch)
            return self._epoch_dataloader
        dataset = training_sources(self)
        if self.augmentation:
            dataset = AugmentedDataset(dataset, self.augmentation)
        loader = build_graph_dataloader(
            self.cfg["dataset"]["train_dataloader"],
            dataset,
            training=True,
            hvp_num_vectors=self.hvp_num_vectors,
            seed=self.cfg.get("misc", {}).get("global_seed", 42),
        )
        if self._epoch_dataloader_state is not None:
            loader.load_state_dict(self._epoch_dataloader_state)
        if self.trainer is not None and loader.sampler.global_max_atoms is not None:
            # Lightning caches len(loader) before setting the sampler epoch.
            # Refresh that limit while reusing the dataset and worker pool.
            self.trainer.reload_dataloaders_every_n_epochs = 1
        self._epoch_dataloader = loader
        self._epoch_dataloader_state = None
        return loader

    def state_dict(self):
        """Save committed sampling progress, including completed partial epochs."""
        state = (
            self._epoch_dataloader.state_dict()
            if self._epoch_dataloader is not None
            else self._epoch_dataloader_state
        )
        return {"epoch_dataloader": state} if state is not None else {}

    def load_state_dict(self, state):
        """Restore sampling before Lightning constructs or prefetches the loader."""
        if self.trainer is not None and self.trainer.state.fn != TrainerFn.FITTING:
            return
        loader_state = state.get("epoch_dataloader")
        if loader_state is None:
            return
        if self._epoch_dataloader is not None:
            self._epoch_dataloader.load_state_dict(loader_state)
        else:
            self._epoch_dataloader_state = loader_state

    def statistics_dataloader(self, first_fidelity=0):
        dataset = self.train_dataset
        if first_fidelity:
            dataset = SourceDataset(
                [
                    part
                    for part, split in zip(
                        dataset.datasets, self.splits["train"].values(), strict=True
                    )
                    if split.fidelity >= first_fidelity
                ]
            )
        return build_statistics_dataloader(self.cfg, dataset, self.target_property)

    def val_dataloader(self):
        return build_graph_dataloader(
            self.cfg["dataset"]["valid_dataloader"],
            self.val_dataset if self.val_dataset is not None else [],
            hvp_num_vectors=self.hvp_num_vectors,
        )

    def test_dataloader(self):
        if self.test_dataset is None:
            self.setup("test")
        return build_graph_dataloader(
            self.cfg["dataset"]["test_dataloader"],
            self.test_dataset if self.test_dataset is not None else [],
            hvp_num_vectors=self.hvp_num_vectors,
        )


def build_datamodule(
    cfg,
    atomic_numbers,
    target_property,
    embedding_property,
):
    element = (
        build_element_lookup(atomic_numbers) if atomic_numbers is not None else None
    )
    return GraphDataModule(cfg, element, target_property, embedding_property)
