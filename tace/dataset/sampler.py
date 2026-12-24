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
    global_batch : int
        Number of structures per step across all ranks.
    drop_last : bool, optional
        Discard the incomplete global batch at the end of each epoch.
    balance_pairs : bool, optional
        Balance estimated pair work per source within each global batch.
    """

    window = 32

    def __init__(
        self,
        dataset,
        *,
        global_batch,
        num_replicas=None,
        rank=None,
        seed=0,
        shuffle=True,
        drop_last=False,
        balance_pairs=False,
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
        self.global_batch = validate_integer(global_batch, "global_batch", 1)
        self.plan = getattr(dataset, "sampling_plan", None) or (
            (len(dataset), len(dataset)),
        )
        self.dataset_size = sum(draws for _, draws in self.plan)
        if not self.dataset_size or sum(n for n, _ in self.plan) != len(dataset):
            raise ValueError(
                "Training requires a nonempty source plan covering the dataset"
            )
        full, tail = divmod(self.dataset_size, self.global_batch)
        self.steps = full + int(bool(tail) and not drop_last)
        self.consumed = 0
        self.sizes = None
        if (num_replicas > 1 or shuffle) and hasattr(dataset, "get_sizes"):
            self.sizes = dataset.get_sizes()
            if self.sizes is not None and self.sizes.shape != (len(dataset), 2):
                raise ValueError("Expected atom and edge counts for every graph")
        self.source_ends = None
        if (
            balance_pairs
            and num_replicas > 1
            and len(self.plan) > 1
            and self.sizes is not None
        ):
            self.source_ends = np.cumsum([n for n, _ in self.plan], dtype=np.int64)

    def __len__(self):
        return self.steps

    def set_epoch(self, epoch):
        if self.epoch != epoch:
            self.epoch = validate_integer(epoch, "epoch", 0)
            self.consumed = 0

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

    def partition(self, sizes, step, indices=None):
        """Place large graphs first, minimizing the increase in squared load."""
        ranks = self.num_replicas
        loads = [[0.0, 0.0] for _ in range(ranks)]
        selected = []
        rank = (self.rank + step) % ranks
        normalized = sizes / np.maximum(sizes.sum(axis=0), 1)
        cost = normalized.sum(axis=1)
        if self.source_ends is not None:
            # At fixed cutoff the mode count scales with volume, estimated
            # within a source as N / mean_degree. Each mode visits N atoms.
            source = np.searchsorted(self.source_ends, indices, side="right")
            nodes, edges = sizes.astype(np.float64).T
            work = nodes**3 / np.maximum(edges, nodes).clip(1)
            totals = np.bincount(source, weights=work)
            work /= np.sqrt(totals[source] * totals.max()).clip(1)
            cost += work
            pair_load = [[0.0] * len(totals) for _ in range(ranks)]
            source, work = source.tolist(), work.tolist()
        order = np.argsort(-cost, kind="stable")
        for i, (a, e) in zip(order, normalized[order].tolist()):
            if self.source_ends is None:
                target = min(
                    range(ranks), key=lambda g: loads[g][0] * a + loads[g][1] * e
                )
            else:
                s, p = source[i], work[i]
                target = min(
                    range(ranks),
                    key=lambda g: (
                        loads[g][0] * a + loads[g][1] * e + pair_load[g][s] * p
                    ),
                )
                pair_load[target][s] += p
            loads[target][0] += a
            loads[target][1] += e
            if target == rank:
                selected.append(i)
        return np.sort(selected).astype(np.int64, copy=False)

    def batches(self, epoch, consumed):
        batch = self.global_batch
        width = self.window if self.shuffle else 1
        for start in range(consumed // width * width, self.steps, width):
            first = start * batch
            stop = min(self.dataset_size, min(start + width, self.steps) * batch)
            positions = np.arange(first, stop, dtype=np.uint64)
            indices = self.indices(positions, epoch)
            order = np.arange(len(indices))
            complete = len(order) // batch
            if self.sizes is not None and complete > 1:
                # Stratify full steps; keep the final partial step unbiased.
                n = complete * batch
                sizes = self.sizes[indices[:n]]
                cost = (sizes / np.maximum(sizes.sum(axis=0), 1)).sum(axis=1)
                rows = np.argsort(-cost, kind="stable").reshape(batch, complete)
                rows[1::2] = rows[1::2, ::-1]
                order[:n] = rows.T.reshape(-1)

            for step in range(max(start, consumed), min(start + width, self.steps)):
                offset = (step - start) * batch
                loc = order[offset : offset + batch]
                if len(loc) < self.num_replicas:
                    # Ranks without a real graph participate with one masked copy.
                    i = self.rank % len(loc)
                    idx = indices[loc[i : i + 1]]
                    if self.rank >= len(loc):
                        idx = idx + len(self.dataset)
                    loc = loc[i : i + 1]
                else:
                    if self.num_replicas > 1:
                        if self.sizes is None:
                            loc = loc[self.rank :: self.num_replicas]
                        else:
                            group = indices[loc]
                            loc = loc[self.partition(self.sizes[group], step, group)]
                    loc = np.sort(loc)
                    idx = indices[loc]
                if getattr(self.dataset, "augmentations", ()):
                    base = self.seed + epoch * self.dataset_size + first
                    yield [
                        (i, (base + d) & ((1 << 64) - 1))
                        for i, d in zip(idx.tolist(), loc.tolist())
                    ]
                else:
                    yield idx.tolist()

    def __iter__(self):
        return self.batches(self.epoch, self.consumed)

    def advance(self):
        if self.consumed >= self.steps:
            raise ValueError("No outstanding training batch")
        self.consumed += 1

    def state_dict(self):
        return {
            "dataset_fingerprint": getattr(self.dataset, "sample_fingerprint", None),
            "plan": self.plan,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "num_replicas": self.num_replicas,
            "global_batch": self.global_batch,
            "epoch": self.epoch,
            "consumed": self.consumed,
        }

    def load_state_dict(self, state):
        for key, value in self.state_dict().items():
            if key not in ("epoch", "consumed") and value != state[key]:
                raise ValueError(f"Cannot restore epoch sampler with changed {key}")
        epoch = validate_integer(state["epoch"], "epoch", 0)
        consumed = validate_integer(state["consumed"], "consumed", 0)
        if consumed > self.steps:
            raise ValueError("Completed steps exceed epoch size")
        self.epoch, self.consumed = epoch, consumed
