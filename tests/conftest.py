"""Shared numerical-test settings and isolation of process-wide state."""

import pytest
import torch

import equivariantx as eqx  # noqa: F401 - Load constants before importing legacy e3nn modules.
from equivariantx.tests.utils import aoti_threads as aoti_threads
from tace.utils.env import RUNTIME_ENV


def pytest_addoption(parser):
    group = parser.getgroup("TACE")
    group.addoption(
        "--foundation-model-dir", help="Directory of local foundation checkpoints."
    )
    group.addoption(
        "--run-mpi-mliap",
        action="store_true",
        help="Run ML-IAP tests with CUDA-aware MPI and GPU Kokkos LAMMPS.",
    )


@pytest.fixture(scope="session", autouse=True)
def torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch):
    dtype = torch.get_default_dtype()
    for name in RUNTIME_ENV:
        monkeypatch.delenv(name, raising=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        try:
            yield
        finally:
            torch.set_default_dtype(dtype)


@pytest.fixture
def double_precision():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(12)
