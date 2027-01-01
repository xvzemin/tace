################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from .hessian import hessian_loss, hvp_loss
from .reductions import expand_rows, tensor_loss, weighted_error
from .registry import register_free_forces, register_loss


def mae(pred, label, key, element_weights=None, *, per_atom=False):
    error, weight = weighted_error(pred, label, key, element_weights, per_atom=per_atom)
    return (error.abs() * expand_rows(weight, error)).mean()


# Energy, forces, stress and virials


@register_loss
def mae_energy(pred, label):
    return mae(pred, label, "energy")


@register_loss
def mae_per_atom_energy(pred, label):
    return mae(pred, label, "energy", per_atom=True)


@register_loss
def mae_forces(pred, label, element_weights=None):
    return mae(pred, label, "forces", element_weights)


mae_free_forces = register_free_forces(mae_forces)


@register_loss
def mae_stress(pred, label):
    return tensor_loss(pred, label, "stress", "mae")


@register_loss
def mae_voigt_stress(pred, label):
    return tensor_loss(pred, label, "stress", "mae", voigt=True)


@register_loss
def mae_virials(pred, label):
    return tensor_loss(pred, label, "virials", "mae")


@register_loss
def mae_per_atom_virials(pred, label):
    return tensor_loss(pred, label, "virials", "mae", per_atom=True)


@register_loss
def mae_direct_forces(pred, label, element_weights=None):
    return mae(pred, label, "direct_forces", element_weights)


@register_loss
def mae_direct_stress(pred, label):
    return tensor_loss(pred, label, "direct_stress", "mae")


@register_loss
def mae_voigt_direct_stress(pred, label):
    return tensor_loss(pred, label, "direct_stress", "mae", voigt=True)


@register_loss
def mae_per_atom_direct_virials(pred, label):
    return tensor_loss(pred, label, "direct_virials", "mae", per_atom=True)


# Hessians


@register_loss
def mae_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "mae", reduction)


@register_loss
def mae_diagonal_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "mae", reduction, block="diagonal")


@register_loss
def mae_off_diagonal_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "mae", reduction, block="off_diagonal")


@register_loss
def mae_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "direct_hessian", "mae", reduction)


@register_loss
def mae_diagonal_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "mae", reduction, block="diagonal"
    )


@register_loss
def mae_off_diagonal_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "mae", reduction, block="off_diagonal"
    )


@register_loss
def mae_hvp_hessian(
    pred, label, num_vectors=1, reduction="structure", displacement=None
):
    return hvp_loss(pred, label, "mae", num_vectors, reduction)


# Electrical properties


@register_loss
def mae_charges(pred, label, element_weights=None):
    return mae(pred, label, "charges", element_weights)


@register_loss
def mae_direct_dipole(pred, label):
    return mae(pred, label, "direct_dipole")


@register_loss
def mae_per_atom_direct_dipole(pred, label):
    return mae(pred, label, "direct_dipole", per_atom=True)


@register_loss
def mae_conservative_dipole(pred, label):
    return mae(pred, label, "conservative_dipole")


@register_loss
def mae_per_atom_conservative_dipole(pred, label):
    return mae(pred, label, "conservative_dipole", per_atom=True)


@register_loss
def mae_per_atom_polarization(pred, label):
    return mae(pred, label, "polarization")


@register_loss
def mae_direct_polarizability(pred, label):
    return mae(pred, label, "direct_polarizability")


@register_loss
def mae_per_atom_direct_polarizability(pred, label):
    return mae(pred, label, "direct_polarizability", per_atom=True)


@register_loss
def mae_conservative_polarizability(pred, label):
    return mae(pred, label, "conservative_polarizability")


@register_loss
def mae_per_atom_conservative_polarizability(pred, label):
    return mae(pred, label, "conservative_polarizability", per_atom=True)


@register_loss
def mae_born_effective_charges(pred, label, element_weights=None):
    return mae(pred, label, "born_effective_charges", element_weights)


# Magnetic properties


@register_loss
def mae_final_collinear_magmoms(pred, label, element_weights=None):
    return mae(pred, label, "final_collinear_magmoms", element_weights)


@register_loss
def mae_abs_final_collinear_magmoms(pred, label, element_weights=None):
    return mae(pred, label, "abs_final_collinear_magmoms", element_weights)


@register_loss
def mae_final_noncollinear_magmoms(pred, label, element_weights=None):
    return mae(pred, label, "final_noncollinear_magmoms", element_weights)


@register_loss
def mae_collinear_magnetic_forces(pred, label, element_weights=None):
    return mae(pred, label, "collinear_magnetic_forces", element_weights)


@register_loss
def mae_noncollinear_magnetic_forces(pred, label, element_weights=None):
    return mae(pred, label, "noncollinear_magnetic_forces", element_weights)


@register_loss
def mae_total_collinear_magmom(pred, label):
    return mae(pred, label, "total_collinear_magmom")


@register_loss
def mae_per_atom_total_collinear_magmom(pred, label):
    return mae(pred, label, "total_collinear_magmom", per_atom=True)


@register_loss
def mae_total_noncollinear_magmom(pred, label):
    return mae(pred, label, "total_noncollinear_magmom")


@register_loss
def mae_per_atom_total_noncollinear_magmom(pred, label):
    return mae(pred, label, "total_noncollinear_magmom", per_atom=True)
