################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from collections.abc import Mapping, Sequence
from copy import copy

import torch
from torch.utils.data import Dataset

from .quantity import PROPERTIES

TRANSFORM_RANKS = {"rotate_vectors": 1, "rotate_matrices": 2, "flip_sign": None}


def validate_augmentations(config):
    """Check the graph fields selected for each training transformation."""
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise TypeError("dataset.augmentation must map operations to field lists")
    operations = {}
    for operation, fields in config.items():
        if operation not in TRANSFORM_RANKS:
            raise ValueError(f"Unknown dataset.augmentation operation: {operation}")
        if isinstance(fields, str) or not isinstance(fields, Sequence):
            raise TypeError(f"dataset.augmentation.{operation} must be a list")
        rank = TRANSFORM_RANKS[operation]
        for name in fields:
            if name == "positions" and operation == "rotate_vectors":
                continue
            prop = PROPERTIES.get(name) if isinstance(name, str) else None
            if prop is None or prop["type"] != "float":
                raise ValueError(f"Invalid field for {operation}: {name}")
            if rank is not None and prop["rank"] != rank:
                raise ValueError(f"{operation} requires rank {rank} fields, got {name}")
        if len(set(fields)) != len(fields):
            raise ValueError(f"Duplicate fields in dataset.augmentation.{operation}")
        if fields:
            operations[operation] = tuple(fields)
    return operations


def random_rotation(reference: torch.Tensor, generator=None) -> torch.Tensor:
    sample_dtype = (
        torch.float32
        if reference.dtype in (torch.float16, torch.bfloat16)
        else reference.dtype
    )
    u1, u2, u3 = torch.rand(
        3, device=reference.device, dtype=sample_dtype, generator=generator
    )
    two_pi = 2 * torch.pi
    qx = torch.sqrt(1 - u1) * torch.sin(two_pi * u2)
    qy = torch.sqrt(1 - u1) * torch.cos(two_pi * u2)
    qz = torch.sqrt(u1) * torch.sin(two_pi * u3)
    qw = torch.sqrt(u1) * torch.cos(two_pi * u3)
    rotation = torch.stack(
        (
            torch.stack(
                (
                    1 - 2 * (qy.square() + qz.square()),
                    2 * (qx * qy - qz * qw),
                    2 * (qx * qz + qy * qw),
                )
            ),
            torch.stack(
                (
                    2 * (qx * qy + qz * qw),
                    1 - 2 * (qx.square() + qz.square()),
                    2 * (qy * qz - qx * qw),
                )
            ),
            torch.stack(
                (
                    2 * (qx * qz - qy * qw),
                    2 * (qy * qz + qx * qw),
                    1 - 2 * (qx.square() + qy.square()),
                )
            ),
        )
    )
    return rotation.to(reference.dtype)


class AugmentedDataset(Dataset):
    """Data augmentation when a training sample is read."""

    def __init__(self, dataset: Dataset, augmentations: Mapping):
        self.dataset = dataset
        self.augmentations = validate_augmentations(augmentations)
        self.vectors = self.augmentations.get("rotate_vectors", ())
        if "positions" in self.vectors:
            # Lattice rows are vectors. Fractional image shifts stay unchanged.
            self.vectors += ("lattice",)
        self.matrices = self.augmentations.get("rotate_matrices", ())
        self.signs = self.augmentations.get("flip_sign", ())
        self.fields = tuple(dict.fromkeys(self.vectors + self.matrices + self.signs))

    def __len__(self):
        return len(self.dataset)

    @property
    def sample_fingerprint(self):
        return self.augmentations, getattr(self.dataset, "sample_fingerprint", None)

    @property
    def sampling_plan(self):
        return getattr(self.dataset, "sampling_plan", None)

    @property
    def extra_global_batch(self):
        return getattr(self.dataset, "extra_global_batch", {})

    @property
    def mask_padding(self):
        return getattr(self.dataset, "mask_padding", False)

    def __getitem__(self, index):
        if isinstance(index, list):
            return self.__getitems__(index)
        return self.transform(self.dataset[index])

    def __getitems__(self, indices):
        if isinstance(indices[0], tuple):
            indices, seeds = zip(*indices)
        else:
            seeds = [None] * len(indices)
        graphs = (
            self.dataset.__getitems__(indices)
            if hasattr(self.dataset, "__getitems__")
            else [self.dataset[index] for index in indices]
        )
        return [
            self.transform(graph, seed)
            for graph, seed in zip(graphs, seeds, strict=True)
        ]

    def get_sizes(self, indices=None):
        """These transformations preserve the graph topology."""
        return self.dataset.get_sizes(indices)

    def transform(self, graph, seed=None):
        data = copy(graph)
        fields = {name: data[name] for name in self.fields if name in data}
        # Missing Hessians are expanded zero views, not dense 3N by 3N labels.
        if "hessian" in fields and not data.get("hessian_weight", 1):
            del fields["hessian"]
        if not fields:
            return data
        reference = next(iter(fields.values()))
        generator = (
            None
            if seed is None
            else torch.Generator(device=reference.device).manual_seed(seed)
        )

        if self.vectors or self.matrices:
            rotation = random_rotation(reference, generator)
            for name in self.vectors:
                if name in fields:
                    data[name] = data[name] @ rotation.mT
            for name in self.matrices:
                if name in fields:
                    data[name] = rotation @ data[name] @ rotation.mT

        if self.signs:
            draw = torch.rand((), device=reference.device, generator=generator)
            sign = torch.where(draw < 0.5, -1, 1)
            for name in self.signs:
                if name in fields:
                    data[name] = data[name] * sign

        return data
