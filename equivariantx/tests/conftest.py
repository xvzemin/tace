"""Numerical-test settings for EQX."""

import pytest
import torch

import equivariantx as eqx  # noqa: F401 - Load constants before importing legacy e3nn modules.
from equivariantx.tests.utils import (
    aoti_threads,
    double_precision,
    isolated_state,
    torch_threads,
)


@pytest.fixture
def wigner_3j():
    """Skip reference degrees absent from the installed e3nn CG table."""
    from e3nn import o3

    def coefficients(*args, **kwargs):
        try:
            return o3.wigner_3j(*args, **kwargs)
        except NotImplementedError as error:
            pytest.skip(str(error))

    return coefficients


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"
