"""Tests for TACE-specific gated product kernels."""

from tace.execution.fusion.bilinear import BilinearContraction
from tace.execution.fusion.ictd_bilinear import IctdBilinearContraction

GATED = {"o3": BilinearContraction, "co3": IctdBilinearContraction}
