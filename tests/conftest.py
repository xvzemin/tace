"""Shared numerical-test settings and isolation of process-wide state."""

import pytest

import equivariantx as eqx  # noqa: F401 - Load constants before importing legacy e3nn modules.
from equivariantx.tests.utils import (
    aoti_threads,
    double_precision,
    isolated_state,
    torch_threads,
)
from tace.utils.env import RUNTIME_ENV


def pytest_addoption(parser):
    parser.getgroup("TACE").addoption(
        "--run-mpi-mliap",
        action="store_true",
        help="Run ML-IAP tests with CUDA-aware MPI and GPU Kokkos LAMMPS.",
    )


@pytest.fixture(autouse=True)
def reset_runtime_env(monkeypatch):
    for name in RUNTIME_ENV:
        monkeypatch.delenv(name, raising=False)
