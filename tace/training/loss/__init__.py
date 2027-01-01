################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from . import huber as huber
from . import l2mae as l2mae
from . import mae as mae
from . import mse as mse
from .registry import LOSS_FN
from .weighted import UncertaintyLoss, WeightedSumLoss

BUILTIN_LOSSES = LOSS_FN.copy()

__all__ = ["WeightedSumLoss", "UncertaintyLoss"]
