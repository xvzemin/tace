################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .muon import MuonOptimizer

__all__ = [
    "MuonOptimizer",
]


def __getattr__(name):
    if name == "MuonOptimizer":
        from .muon import MuonOptimizer

        globals()[name] = MuonOptimizer
        return MuonOptimizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
