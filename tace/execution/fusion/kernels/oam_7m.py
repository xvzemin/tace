################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Register TACE-OAM-7M operators for compiled graphs."""

from importlib import import_module

for module in ("product", "radial_batch", "reciprocal", "tangent"):
    import_module(f"..mixture.{module}", __package__)
