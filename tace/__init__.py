################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

__version__ = "0.2.5"

from .execution import optimize as optimize
from .utils.env import set_tf32

set_tf32()
