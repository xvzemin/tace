################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from . import functions as functions
from . import special_fn as special_fn
from .registry import LOSS_FN
from .uncertainty import UncertaintyLoss
from .weighted_sum import WeightedSumLoss

BUILTIN_LOSSES = LOSS_FN.copy()

__all__ = ["WeightedSumLoss", "UncertaintyLoss"]
