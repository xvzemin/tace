################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Register TACE-7M operators for compiled graphs."""

from importlib import import_module

for module in ("product", "radial_batch", "reciprocal", "tangent"):
    import_module(f".{module}", __package__)
