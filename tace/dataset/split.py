################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from collections.abc import Sequence as SequenceABC

import numpy as np


class IndexedSource(SequenceABC):
    """A zero-copy subset retaining exactly the supplied sample order."""

    def __init__(self, source, indices):
        self.source = source
        indices = np.asarray(indices)
        if indices.size and (indices.ndim != 1 or indices.dtype.kind not in "iu"):
            raise TypeError(
                "Dataset split indices must be a one-dimensional integer sequence"
            )
        self.indices = indices.astype(np.int64, copy=False)
        if np.any(self.indices < 0) or np.any(self.indices >= len(source)):
            raise IndexError("Dataset split contains out-of-range indices")

    def __len__(self):
        return len(self.indices)

    def close(self):
        close = getattr(self.source, "close", None)
        if close is not None:
            close()

    def __getitem__(self, index):
        if isinstance(index, slice):
            return IndexedSource(self.source, self.indices[index])
        return self.source[int(self.indices[index])]

    def getitems(self, indices):
        indices = [int(self.indices[index]) for index in indices]
        method = getattr(self.source, "getitems", None)
        return method(indices) if method else [self.source[index] for index in indices]

    __getitems__ = getitems

    def get_records(self, indices):
        from .io.records import record_from_atoms

        indices = [int(self.indices[index]) for index in indices]
        method = getattr(self.source, "get_records", None)
        return (
            method(indices)
            if method
            else [record_from_atoms(self.source[index]) for index in indices]
        )

    def get_record(self, index):
        return self.get_records([index])[0]

    def __iter__(self):
        for start in range(0, len(self), 128):
            yield from self.getitems(range(start, min(start + 128, len(self))))


def split_indices(size, *, ratio=None, seed=None, train_index=None, valid_index=None):
    """Select disjoint training and validation indices in sampling order."""
    if ratio is not None:
        count = int(size * ratio)
        if not 0 < count < size:
            raise ValueError("valid_ratio must leave nonempty train and valid splits")
        order = np.random.default_rng(seed).permutation(size)
        return order[:-count], order[-count:]

    def read_index(path):
        indices = np.loadtxt(path, dtype=np.int64, ndmin=1)
        if (
            indices.ndim != 1
            or not indices.size
            or np.unique(indices).size != indices.size
        ):
            raise ValueError(f"{path}: expected a nonempty list of distinct indices")
        if indices.min() < 0 or indices.max() >= size:
            raise IndexError(f"{path}: out-of-range structure indices")
        return indices

    valid = read_index(valid_index)
    if train_index is None:
        train = np.delete(np.arange(size), valid)
        if not train.size:
            raise ValueError("Validation indices cover the entire training source")
    else:
        train = read_index(train_index)
        if np.intersect1d(train, valid, assume_unique=True).size:
            raise ValueError("train_index and valid_index overlap")
    return train, valid
