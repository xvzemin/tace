################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from copy import deepcopy

import torch

from ...utils.env import select_acceleration
from ..spherical.prod import resolve_product_type
from ..spherical.tace import SphericalTACE
from .layers import cartesian_modules
from .local import RotationMatrices
from .prod import CARTESIAN_PRODUCT_TYPES, SPHERICAL_PRODUCT_TYPES


class CartesianTACE(SphericalTACE):
    """TACE with native Cartesian contractions and spherical-compatible weights.

    Parameters
    ----------
    **kwargs
        Configuration options accepted by :class:`tace.models.SphericalTACE`.
    """

    rank_two_dim = 9

    def __init__(self, **kwargs):
        if select_acceleration("eqx", "luna", kernel="conv") == "luna":
            raise ValueError("TACE_USE_LUNA requires spherical cgtp interactions.")
        if kwargs.get("long_range", {}).get("llr", {}).get("enable", False):
            raise ValueError("LLR requires spherical O(3) CGTP transport.")
        kwargs = deepcopy(kwargs)
        # Equivalent CGTP algorithms share paths; native storage uses ICTD.
        atomic = kwargs.get("atomic_basis", {})
        kinds = atomic.get("type", "cgtp")
        atomic["type"] = (
            ["cgtp" if kind in ("co3", "o2_cgtp") else kind for kind in kinds]
            if isinstance(kinds, list)
            else ("cgtp" if kinds in ("co3", "o2_cgtp") else kinds)
        )
        product = kwargs.get("product_basis", {})
        product["type"] = resolve_product_type(
            product.get("type", "cgtp"), SPHERICAL_PRODUCT_TYPES
        )
        super().__init__(**kwargs)
        cartesian_modules(self)
        representation = self.representation
        if representation.use_local_frame:
            representation.o2_angular_basis = RotationMatrices()
            representation._can_pack_wigner = False
            representation._can_skip_wigner = False
        if (
            hasattr(self, "pair_representation")
            and self.pair_representation.o2_angular_basis is not None
        ):
            self.pair_representation.o2_angular_basis = RotationMatrices()
        for name in (
            "o2_angular_basis",
            "o3_angular_basis",
            "co3_angular_basis",
            "solid_harmonics",
        ):
            angular_basis = getattr(representation, name, None)
            if angular_basis is not None:
                angular_basis.geometry_precision = True
        self.model_config["_target_"] = "tace.models.CartesianTACE"
        product = self.model_config["product_basis"]
        product["type"] = resolve_product_type(product["type"], CARTESIAN_PRODUCT_TYPES)
        from tace.utils.precision import configure_model_precision

        configure_model_precision(self, torch.get_default_dtype())
