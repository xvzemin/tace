################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

# Register the operators and load legacy e3nn constants before importing models.
import equivariantx  # noqa: F401

from .adapter import TensorModel
from .cartesian import CartesianTACE
from .spherical import SphericalTACE


def __getattr__(name):
    if name == "CompileTensorModel":
        from tace.execution.compile import CompileTensorModel

        return CompileTensorModel
    raise AttributeError(name)


__all__ = ["CartesianTACE", "SphericalTACE", "TensorModel", "CompileTensorModel"]
