################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from numbers import Integral

import numpy as np
import torch.distributed as distributed
from torch.utils.data import DistributedSampler


def validate_integer(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def device_batches(global_batch, count):
    """Split a structure budget across active devices, omitting empty slots."""
    size = validate_integer(global_batch, "global_batch", 1)
    count = min(size, validate_integer(count, "device count", 1))
    base, extra = divmod(size, count)
    return [base + (rank < extra) for rank in range(count)]


def permutation(values, size, seed):
    """Permute draw slots without allocating an epoch-sized index array."""
    half = ((size - 1).bit_length() + 1) // 2
    mask = np.uint64((1 << half) - 1)
    keys = [
        np.uint64((seed + (i + 1) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1))
        for i in range(6)
    ]

    def feistel(x):
        left, right = x >> half, x & mask
        for key in keys:
            mixed = right + key
            mixed = (mixed ^ (mixed >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
            mixed = (mixed ^ (mixed >> 27)) * np.uint64(0x94D049BB133111EB)
            mixed ^= mixed >> 31
            left, right = right, left ^ (mixed & mask)
        return (left << half) | right

    slots = feistel(values)
    outside = slots >= size
    while outside.any():
        slots[outside] = feistel(slots[outside])
        outside = slots >= size
    return slots


class EpochSampler(DistributedSampler):
    """Distribute a shuffled global graph batch by atom and directed-edge load.

    Parameters
    ----------
    global_batch : int, optional
        Number of structures per batch across all ranks.
    global_max_atoms : int, optional
        Atom budget across all ranks, instead of a fixed structure count.
    drop_last : bool, optional
        Discard the incomplete global batch at the end of each epoch.
    """

    def __init__(
        self,
        dataset,
        *,
        global_batch=None,
        global_max_atoms=None,
        num_replicas=None,
        rank=None,
        seed=0,
        shuffle=True,
        drop_last=False,
    ):
        initialized = distributed.is_available() and distributed.is_initialized()
        if num_replicas is None:
            num_replicas = distributed.get_world_size() if initialized else 1
        if rank is None:
            rank = distributed.get_rank() if initialized else 0
        validate_integer(num_replicas, "num_replicas", 1)
        validate_integer(rank, "rank", 0)
        validate_integer(seed, "seed")
        if not isinstance(shuffle, bool):
            raise TypeError("shuffle must be a bool")
        if not isinstance(drop_last, bool):
            raise TypeError("drop_last must be a bool")
        super().__init__(dataset, num_replicas, rank, shuffle, seed, drop_last)
        if (global_batch is None) == (global_max_atoms is None):
            raise ValueError("Set exactly one of global_batch and global_max_atoms.")
        if global_batch is not None:
            global_batch = validate_integer(global_batch, "global_batch", 1)
        else:
            global_max_atoms = validate_integer(global_max_atoms, "global_max_atoms", 1)
        self.global_batch = global_batch
        self.global_max_atoms = global_max_atoms
        self.plan = getattr(dataset, "sampling_plan", None) or (
            (len(dataset), len(dataset)),
        )
        self.dataset_size = sum(draws for _, draws in self.plan)
        self.extra = getattr(dataset, "extra_global_batch", {})
        self.extra_count = sum(self.extra.values())
        if self.extra and global_batch is None:
            raise ValueError(
                "extra_global_batch requires global_batch, not global_max_atoms."
            )
        self.extra_sources = []
        offset = 0
        for i, (length, draws) in enumerate(self.plan):
            if i in self.extra:
                count = validate_integer(self.extra[i], "extra_global_batch", 1)
                if draws or count > length:
                    raise ValueError(
                        "extra_global_batch requires a separate source with enough eligible structures"
                    )
                self.extra_sources.append((offset, length, count))
            offset += length
        if not self.dataset_size or sum(n for n, _ in self.plan) != len(dataset):
            raise ValueError(
                "Training requires a nonempty source plan covering the dataset"
            )
        self.consumed = 0
        self.sizes = None
        if (num_replicas > 1 or global_max_atoms is not None) and hasattr(
            dataset, "get_sizes"
        ):
            self.sizes = dataset.get_sizes()
            if self.sizes is not None and self.sizes.shape != (len(dataset), 2):
                raise ValueError("Expected atom and edge counts for every graph")
        if global_max_atoms is not None and self.sizes is None:
            raise ValueError(
                "global_max_atoms requires atom counts for every structure."
            )
        self.offsets = None

    def __len__(self):
        if self.global_batch is not None:
            full, tail = divmod(self.dataset_size, self.global_batch)
            return full + int(bool(tail) and not self.drop_last)
        if self.offsets is None:
            self.offsets = np.fromiter(self.atom_offsets(), dtype=np.int64)
        return len(self.offsets) - 1

    def set_epoch(self, epoch):
        if self.epoch != epoch:
            self.epoch = validate_integer(epoch, "epoch", 0)
            self.consumed = 0
            self.offsets = None

    def atom_offsets(self):
        """Find contiguous batch boundaries without storing the epoch permutation."""
        yield 0
        budget = self.global_max_atoms
        used = 0
        chunk = 65536
        for start in range(0, self.dataset_size, chunk):
            stop = min(start + chunk, self.dataset_size)
            idx = self.indices(np.arange(start, stop, dtype=np.uint64), self.epoch)
            atoms = self.sizes[idx, 0]
            if atoms.max() > budget:
                i = int(atoms.argmax())
                raise ValueError(
                    f"Structure {idx[i]} has {atoms[i]} atoms, exceeding global_max_atoms={budget}."
                )
            # The previous batch may span a chunk boundary. Close it only
            # when the next structure would exceed the budget.
            prefix = np.cumsum(atoms, dtype=np.int64)
            base = -used
            while base + budget < prefix[-1]:
                end = int(prefix.searchsorted(base + budget, side="right"))
                yield start + end
                base = int(prefix[end - 1]) if end else 0
            used = int(prefix[-1]) - base
        if not self.drop_last or used == budget:
            yield self.dataset_size

    def indices(self, positions, epoch):
        slots = (
            permutation(positions, self.dataset_size, self.seed + epoch)
            if self.shuffle
            else positions
        )
        if all(n == d for n, d in self.plan):
            return slots.astype(np.int64)
        result = np.empty(len(slots), dtype=np.int64)
        start = offset = 0
        for length, draws in self.plan:
            if draws:
                mask = (slots >= start) & (slots < start + draws)
                result[mask] = (
                    offset + (slots[mask] - start + (epoch * draws) % length) % length
                )
            offset += length
            start += draws
        return result

    def partition(self, sizes, step):
        """Place large graphs first, minimizing the increase in squared load."""
        ranks = self.num_replicas
        loads = [[0.0, 0.0] for _ in range(ranks)]
        selected = []
        rank = (self.rank + step) % ranks
        normalized = sizes / np.maximum(sizes.sum(axis=0), 1)
        cost = normalized.sum(axis=1)
        order = np.argsort(-cost, kind="stable")
        for i, (a, e) in zip(order, normalized[order].tolist()):
            target = min(range(ranks), key=lambda g: loads[g][0] * a + loads[g][1] * e)
            loads[target][0] += a
            loads[target][1] += e
            if target == rank:
                selected.append(i)
        return np.sort(selected).astype(np.int64, copy=False)

    def rank_draws(self, indices, step, first):
        """Balance one forward pass, padding empty ranks with a masked graph."""
        if len(indices) < self.num_replicas:
            loc = np.array([self.rank % len(indices)])
        elif self.num_replicas > 1 and self.sizes is not None:
            loc = self.partition(self.sizes[indices], step)
        else:
            loc = slice(self.rank, None, self.num_replicas)
        draws = indices[loc]
        if self.rank >= len(indices):
            draws = draws + len(self.dataset)
        if not getattr(self.dataset, "augmentations", ()):
            return draws.tolist()
        epoch_size = self.dataset_size + len(self) * self.extra_count
        base = self.seed + self.epoch * epoch_size + first
        slots = np.arange(len(indices))[loc].tolist()
        return [
            (i, (base + slot) & ((1 << 64) - 1))
            for i, slot in zip(draws.tolist(), slots, strict=True)
        ]

    def __iter__(self):
        for step in range(self.consumed, len(self)):
            if self.global_batch is not None:
                first = step * self.global_batch
                stop = min(first + self.global_batch, self.dataset_size)
            else:
                first, stop = map(int, self.offsets[step : step + 2])
            positions = np.arange(first, stop, dtype=np.uint64)
            indices = self.indices(positions, self.epoch)
            start = first + step * self.extra_count
            draws = self.rank_draws(indices, step, start)
            if self.extra_sources:
                # The second pass has its own load balance and global budget.
                groups = []
                for offset, length, count in self.extra_sources:
                    pos = (self.epoch * len(self) + step) * count
                    slots = np.arange(pos, pos + count, dtype=np.uint64) % length
                    if self.shuffle:
                        slots = permutation(
                            slots, length, self.seed + self.epoch + offset + 1
                        )
                    groups.append(offset + slots.astype(np.int64))
                extra = np.concatenate(groups)
                draws.extend(self.rank_draws(extra, step, start + len(indices)))
            yield draws

    def advance(self):
        if self.consumed >= len(self):
            raise ValueError("No outstanding training batch")
        self.consumed += 1

    def state_dict(self):
        return {
            "dataset_fingerprint": getattr(self.dataset, "sample_fingerprint", None),
            "plan": self.plan,
            "extra_global_batch": self.extra,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "num_replicas": self.num_replicas,
            "global_batch": self.global_batch,
            "global_max_atoms": self.global_max_atoms,
            "epoch": self.epoch,
            "consumed": self.consumed,
        }

    def load_state_dict(self, state):
        for key, value in self.state_dict().items():
            if key not in ("epoch", "consumed") and (
                key not in state or value != state[key]
            ):
                raise ValueError(f"Cannot restore epoch sampler with changed {key}")
        epoch = validate_integer(state["epoch"], "epoch", 0)
        consumed = validate_integer(state["consumed"], "consumed", 0)
        self.set_epoch(epoch)
        if consumed > len(self):
            raise ValueError("Completed steps exceed epoch size")
        self.consumed = consumed
