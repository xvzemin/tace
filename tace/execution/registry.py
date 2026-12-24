################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""CUDA device checks and lazy registration of compiled TACE operations."""

REGISTRATION_MODULES = {
    "eqx": "equivariantx",
    "tace_fused": "tace.execution.fusion.kernels.tece",
    "tace_polar": "tace.execution.fusion.kernels.polar",
    "eqx_tace_product": "tace.execution.fusion.kernels.bilinear",
    "eqx_oam_l": "tace.execution.fusion.quadratic.radial",
    "eqx_oam_l_geometry": "tace.execution.fusion.quadratic.angular",
    "eqx_oam_l_product": "tace.execution.fusion.quadratic.product",
    "eqx_oam_l_conv": "tace.execution.fusion.quadratic.convolution",
    "eqx_oam_l_tangent": "tace.execution.fusion.quadratic.tangent",
    "eqx_oam_l_rows": "tace.execution.fusion.quadratic.radial_rows",
    "eqx_oam_l_element": "tace.execution.fusion.quadratic.element_grouped",
    "eqx_tace_7m": "tace.execution.fusion.kernels.oam_7m",
    "eqx_tece_rra": "tace.execution.fusion.rotary.force",
    "eqx_oam_xl": "tace.execution.fusion.kernels.oam_xl",
}


def require_cuda(device=None):
    """Require an NVIDIA CUDA runtime and, if supplied, a CUDA device or model."""
    import torch

    if isinstance(device, torch.nn.Module):
        from itertools import chain

        tensor = next(chain(device.parameters(), device.buffers()), None)
        device = tensor.device if tensor is not None else None
    if (
        (device is not None and torch.device(device).type != "cuda")
        or not torch.version.cuda
        or not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "This execution plan requires an NVIDIA CUDA device for execution. "
            "For CPU execution use EquivariantX or ordinary TACE."
        )
