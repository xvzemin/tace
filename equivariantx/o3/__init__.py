"""Spherical O(3) operators and Cartesian tensor decomposition."""

from e3nn.o3 import Irrep, Irreps

from . import cgtp, gtp, mtp, wigner6j
from .cgtp import (
    ElementwiseTensorProduct,
    FullTensorProduct,
    FullyConnectedTensorProduct,
    O3TensorProductConv,
    TensorProduct,
)
from .contraction import AsymmetricContraction, SymmetricContraction
from .gate import Gate
from .generalized import GeneralizedContraction
from .gtp import GauntTensorProduct, GauntTensorProductConv
from .harmonics import (
    IrregularMultipoleBasis,
    IrregularSolidHarmonics,
    RegularMultipoleBasis,
    RegularSolidHarmonics,
    SphericalHarmonics,
    harmonic_irreps,
    spherical_harmonics,
)
from .ictd import ICTD, path_matrices, w3j
from .layout import TransposeIrrepsLayout
from .linear import ElementLinear, Linear, MoEElementLinear
from .mtp import MatrixTensorProduct, MatrixTensorProductConv
from .paths import (
    ContractionInstruction,
    asymmetric_contraction_paths,
    symmetric_contraction_paths,
)
from .rotation import so3_generators
from .s2grid import S2Grid, s2_points
from .symmetric_contraction import (
    UuuFullyConnectedSymmetricContraction,
    UuuSymmetricContraction,
)
from .wigner6j import (
    SolidHarmonicConv,
    Wigner6jTensorProduct,
    Wigner6jTensorProductConv,
)

__all__ = [
    "Irrep",
    "Irreps",
    "TransposeIrrepsLayout",
    "SymmetricContraction",
    "AsymmetricContraction",
    "GeneralizedContraction",
    "ContractionInstruction",
    "asymmetric_contraction_paths",
    "symmetric_contraction_paths",
    "UuuSymmetricContraction",
    "UuuFullyConnectedSymmetricContraction",
    "cgtp",
    "TensorProduct",
    "FullyConnectedTensorProduct",
    "FullTensorProduct",
    "ElementwiseTensorProduct",
    "O3TensorProductConv",
    "gtp",
    "mtp",
    "wigner6j",
    "Wigner6jTensorProduct",
    "Wigner6jTensorProductConv",
    "SolidHarmonicConv",
    "so3_generators",
    "ICTD",
    "path_matrices",
    "w3j",
    "Gate",
    "ElementLinear",
    "Linear",
    "MoEElementLinear",
    "SphericalHarmonics",
    "RegularSolidHarmonics",
    "IrregularSolidHarmonics",
    "RegularMultipoleBasis",
    "IrregularMultipoleBasis",
    "spherical_harmonics",
    "harmonic_irreps",
    "S2Grid",
    "s2_points",
    "GauntTensorProduct",
    "GauntTensorProductConv",
    "MatrixTensorProduct",
    "MatrixTensorProductConv",
]
