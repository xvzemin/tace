"""Fixed covalent-radius tables and their shared scaling rule."""

import numpy as np
import pytest
from ase.data import covalent_radii

from tace.models.physical_prior import get_covalent_radii


def test_ase_radius_defaults():
    from tace.dataset.element import ATOMIC_COVALENT_RADII

    np.testing.assert_array_equal(get_covalent_radii(), covalent_radii)
    np.testing.assert_array_equal(ATOMIC_COVALENT_RADII, covalent_radii)


def test_pyykko_radius_indices_and_scaling():
    radii = get_covalent_radii("pyykko")
    assert radii.shape == (119,)
    np.testing.assert_array_equal(
        radii[[1, 2, 3, 6, 8, 26, 118]], [0.32, 0.46, 1.33, 0.75, 0.63, 1.16, 1.57]
    )
    np.testing.assert_allclose(
        get_covalent_radii("pyykko", 1.1), radii * 1.1, rtol=0, atol=1e-15
    )
    np.testing.assert_array_equal(
        get_covalent_radii("pyykko", 1.234567)[1:4], [0.3951, 0.5679, 1.6420]
    )
    radii[:] = 0
    assert get_covalent_radii("pyykko")[2] == 0.46


@pytest.mark.parametrize(
    "options",
    [
        {"type": "unknown"},
        {"type": None},
        {"scale": 0},
        {"scale": -1},
        {"scale": True},
        {"scale": float("inf")},
    ],
)
def test_invalid_radius_selection(options):
    with pytest.raises(ValueError, match="covalent_radii"):
        get_covalent_radii(**options)
