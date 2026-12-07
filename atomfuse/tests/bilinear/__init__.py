"""Tests for TACE-specific gated product kernels."""

from atomfuse.models.tace.bilinear import BilinearContraction
from atomfuse.models.tace.ictd_bilinear import IctdBilinearContraction

GATED = {"o3": BilinearContraction, "co3": IctdBilinearContraction}
