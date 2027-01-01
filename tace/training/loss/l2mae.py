################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch

from .hessian import hessian_loss, hvp_loss
from .reductions import expand_rows, tensor_loss, weighted_error
from .registry import register_free_forces, register_loss


def l2mae(pred, label, key, element_weights=None, *, per_atom=False):
    error, weight = weighted_error(pred, label, key, element_weights, per_atom=per_atom)
    if error.ndim == 1:
        return (error.abs() * expand_rows(weight, error)).mean()
    return (
        torch.linalg.vector_norm(error, dim=tuple(range(1, error.ndim))) * weight
    ).mean()


# Energy, forces, stress and virials


@register_loss
def l2mae_energy(pred, label):
    return l2mae(pred, label, "energy")


@register_loss
def l2mae_per_atom_energy(pred, label):
    return l2mae(pred, label, "energy", per_atom=True)


@register_loss
def l2mae_forces(pred, label, element_weights=None, padded=False):
    if not padded:
        return l2mae(pred, label, "forces", element_weights)
    error, weight = weighted_error(pred, label, "forces", element_weights)
    n = label["ptr"][-1]
    valid = torch.arange(error.shape[0], device=error.device) < n
    error = torch.where(valid[:, None], error, 1)
    return (torch.linalg.vector_norm(error, dim=-1) * weight * valid).sum() / n


l2mae_free_forces = register_free_forces(l2mae_forces)


@register_loss
def l2mae_stress(pred, label):
    return tensor_loss(pred, label, "stress", "l2mae")


@register_loss
def l2mae_voigt_stress(pred, label):
    return tensor_loss(pred, label, "stress", "l2mae", voigt=True)


@register_loss
def l2mae_virials(pred, label):
    return tensor_loss(pred, label, "virials", "l2mae")


@register_loss
def l2mae_per_atom_virials(pred, label):
    return tensor_loss(pred, label, "virials", "l2mae", per_atom=True)


@register_loss
def l2mae_direct_forces(pred, label, element_weights=None):
    return l2mae(pred, label, "direct_forces", element_weights)


@register_loss
def l2mae_direct_stress(pred, label):
    return tensor_loss(pred, label, "direct_stress", "l2mae")


@register_loss
def l2mae_voigt_direct_stress(pred, label):
    return tensor_loss(pred, label, "direct_stress", "l2mae", voigt=True)


@register_loss
def l2mae_per_atom_direct_virials(pred, label):
    return tensor_loss(pred, label, "direct_virials", "l2mae", per_atom=True)


# Hessians


@register_loss
def l2mae_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "l2mae", reduction)


@register_loss
def l2mae_diagonal_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "l2mae", reduction, block="diagonal")


@register_loss
def l2mae_off_diagonal_hessian(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "hessian", "l2mae", reduction, block="off_diagonal"
    )


@register_loss
def l2mae_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "direct_hessian", "l2mae", reduction)


@register_loss
def l2mae_diagonal_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "l2mae", reduction, block="diagonal"
    )


@register_loss
def l2mae_off_diagonal_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "l2mae", reduction, block="off_diagonal"
    )


@register_loss
def l2mae_hvp_hessian(
    pred, label, num_vectors=1, reduction="structure", displacement=None
):
    return hvp_loss(pred, label, "l2mae", num_vectors, reduction)


# Electrical properties


@register_loss
def l2mae_charges(pred, label, element_weights=None):
    return l2mae(pred, label, "charges", element_weights)


@register_loss
def l2mae_direct_dipole(pred, label):
    return l2mae(pred, label, "direct_dipole")


@register_loss
def l2mae_per_atom_direct_dipole(pred, label):
    return l2mae(pred, label, "direct_dipole", per_atom=True)


@register_loss
def l2mae_conservative_dipole(pred, label):
    return l2mae(pred, label, "conservative_dipole")


@register_loss
def l2mae_per_atom_conservative_dipole(pred, label):
    return l2mae(pred, label, "conservative_dipole", per_atom=True)


@register_loss
def l2mae_per_atom_polarization(pred, label):
    return l2mae(pred, label, "polarization")


@register_loss
def l2mae_direct_polarizability(pred, label):
    return l2mae(pred, label, "direct_polarizability")


@register_loss
def l2mae_per_atom_direct_polarizability(pred, label):
    return l2mae(pred, label, "direct_polarizability", per_atom=True)


@register_loss
def l2mae_conservative_polarizability(pred, label):
    return l2mae(pred, label, "conservative_polarizability")


@register_loss
def l2mae_per_atom_conservative_polarizability(pred, label):
    return l2mae(pred, label, "conservative_polarizability", per_atom=True)


@register_loss
def l2mae_born_effective_charges(pred, label, element_weights=None):
    return l2mae(pred, label, "born_effective_charges", element_weights)


# Magnetic properties


@register_loss
def l2mae_final_collinear_magmoms(pred, label, element_weights=None):
    return l2mae(pred, label, "final_collinear_magmoms", element_weights)


@register_loss
def l2mae_abs_final_collinear_magmoms(pred, label, element_weights=None):
    return l2mae(pred, label, "abs_final_collinear_magmoms", element_weights)


@register_loss
def l2mae_final_noncollinear_magmoms(pred, label, element_weights=None):
    return l2mae(pred, label, "final_noncollinear_magmoms", element_weights)


@register_loss
def l2mae_collinear_magnetic_forces(pred, label, element_weights=None):
    return l2mae(pred, label, "collinear_magnetic_forces", element_weights)


@register_loss
def l2mae_noncollinear_magnetic_forces(pred, label, element_weights=None):
    return l2mae(pred, label, "noncollinear_magnetic_forces", element_weights)


@register_loss
def l2mae_total_collinear_magmom(pred, label):
    return l2mae(pred, label, "total_collinear_magmom")


@register_loss
def l2mae_per_atom_total_collinear_magmom(pred, label):
    return l2mae(pred, label, "total_collinear_magmom", per_atom=True)


@register_loss
def l2mae_total_noncollinear_magmom(pred, label):
    return l2mae(pred, label, "total_noncollinear_magmom")


@register_loss
def l2mae_per_atom_total_noncollinear_magmom(pred, label):
    return l2mae(pred, label, "total_noncollinear_magmom", per_atom=True)
