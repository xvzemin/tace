"""Distribute CPU tests across runners without changing their execution order."""

import os

import pytest


def shard_indices(items, index, count):
    # Stripe similar cases together so alternating CPU/CUDA or eager/Inductor
    # parameters don't put all the expensive work on the same runner.
    def group(i):
        name = items[i].nodeid
        return ("cuda" in name, "aoti" in name or "package" in name, "inductor" in name)

    order = sorted(range(len(items)), key=group)
    return set(order[index - 1 :: count])


def pytest_collection_modifyitems(config, items):
    index, count = map(int, os.environ["PYTEST_SHARD"].split("/"))
    if not 1 <= index <= count:
        raise pytest.UsageError("Expected PYTEST_SHARD to be 1/N through N/N")

    selected = shard_indices(items, index, count)
    skipped = [item for i, item in enumerate(items) if i not in selected]
    config.hook.pytest_deselected(items=skipped)
    items[:] = [item for i, item in enumerate(items) if i in selected]
