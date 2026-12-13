################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""CUDA device checks and lazy registration of compiled TACE operations."""

REGISTRATION_MODULES = {
    "tace_fused": "fusion.kernels.tece",
    "eqx_tace_product": "fusion.kernels.bilinear",
    "eqx_oam_l": "fusion.quadratic.radial",
    "eqx_oam_l_geometry": "fusion.quadratic.angular",
    "eqx_oam_l_product": "fusion.quadratic.product",
    "eqx_oam_l_conv": "fusion.quadratic.convolution",
    "eqx_oam_l_tangent": "fusion.quadratic.tangent",
    "eqx_oam_l_rows": "fusion.quadratic.radial_rows",
    "eqx_oam_l_element": "fusion.quadratic.element_grouped",
    "eqx_tace_7m": "fusion.kernels.oam_7m",
    "eqx_tece_rra": "fusion.rotary.force",
    "eqx_oam_xl": "fusion.kernels.oam_xl",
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


def registration_module(operator):
    """Return the module that registers an exported TACE operator."""
    return f"{__package__}.{REGISTRATION_MODULES[operator.namespace]}"
