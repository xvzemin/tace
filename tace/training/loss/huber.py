################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch

from .hessian import hessian_loss, hvp_loss
from .labels import apply_element_weights
from .reductions import expand_rows, property_inputs, tensor_loss
from .registry import register_free_forces, register_loss


def huber(pred, label, key, element_weights=None, *, per_atom=False, delta=0.01):
    prediction, target, weight, count = property_inputs(
        pred, label, key, per_atom=per_atom
    )
    # Structure weights scale the residual. Element weights scale the penalty.
    rows = expand_rows(weight, target)
    target, prediction = rows * target, rows * prediction
    if count is not None:
        target, prediction = target / count, prediction / count
    penalty = torch.nn.functional.huber_loss(
        target, prediction, reduction="none", delta=delta
    )
    return apply_element_weights(penalty, label, element_weights).mean()


# Energy, forces, stress and virials


@register_loss
def huber_energy(pred, label, delta=0.01):
    return huber(pred, label, "energy", delta=delta)


@register_loss
def huber_per_atom_energy(pred, label, delta=0.01):
    return huber(pred, label, "energy", per_atom=True, delta=delta)


@register_loss
def huber_forces(pred, label, delta=0.01, element_weights=None):
    return huber(pred, label, "forces", element_weights, delta=delta)


huber_free_forces = register_free_forces(huber_forces)


@register_loss
def huber_stress(pred, label, delta=0.01):
    return tensor_loss(pred, label, "stress", "huber", delta=delta)


@register_loss
def huber_voigt_stress(pred, label, delta=0.01):
    return tensor_loss(pred, label, "stress", "huber", voigt=True, delta=delta)


@register_loss
def huber_virials(pred, label, delta=0.01):
    return tensor_loss(pred, label, "virials", "huber", delta=delta)


@register_loss
def huber_per_atom_virials(pred, label, delta=0.01):
    return tensor_loss(pred, label, "virials", "huber", per_atom=True, delta=delta)


@register_loss
def huber_direct_forces(pred, label, delta=0.01, element_weights=None):
    return huber(pred, label, "direct_forces", element_weights, delta=delta)


@register_loss
def huber_direct_stress(pred, label, delta=0.01):
    return tensor_loss(pred, label, "direct_stress", "huber", delta=delta)


@register_loss
def huber_voigt_direct_stress(pred, label, delta=0.01):
    return tensor_loss(pred, label, "direct_stress", "huber", voigt=True, delta=delta)


@register_loss
def huber_per_atom_direct_virials(pred, label, delta=0.01):
    return tensor_loss(
        pred, label, "direct_virials", "huber", per_atom=True, delta=delta
    )


# Hessians


@register_loss
def huber_hessian(pred, label, delta=0.01, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "huber", reduction, delta=delta)


@register_loss
def huber_diagonal_hessian(pred, label, delta=0.01, reduction="structure"):
    return hessian_loss(
        pred, label, "hessian", "huber", reduction, block="diagonal", delta=delta
    )


@register_loss
def huber_off_diagonal_hessian(pred, label, delta=0.01, reduction="structure"):
    return hessian_loss(
        pred, label, "hessian", "huber", reduction, block="off_diagonal", delta=delta
    )


@register_loss
def huber_direct_hessian(pred, label, delta=0.01, reduction="structure"):
    return hessian_loss(pred, label, "direct_hessian", "huber", reduction, delta=delta)


@register_loss
def huber_diagonal_direct_hessian(pred, label, delta=0.01, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "huber", reduction, block="diagonal", delta=delta
    )


@register_loss
def huber_off_diagonal_direct_hessian(pred, label, delta=0.01, reduction="structure"):
    return hessian_loss(
        pred,
        label,
        "direct_hessian",
        "huber",
        reduction,
        block="off_diagonal",
        delta=delta,
    )


@register_loss
def huber_hvp_hessian(
    pred, label, num_vectors=1, reduction="structure", displacement=None, delta=0.01
):
    return hvp_loss(pred, label, "huber", num_vectors, reduction, delta=delta)


# Electrical properties


@register_loss
def huber_charges(pred, label, delta=0.01, element_weights=None):
    return huber(pred, label, "charges", element_weights, delta=delta)


@register_loss
def huber_direct_dipole(pred, label, delta=0.01):
    return huber(pred, label, "direct_dipole", delta=delta)


@register_loss
def huber_per_atom_direct_dipole(pred, label, delta=0.01):
    return huber(pred, label, "direct_dipole", per_atom=True, delta=delta)


@register_loss
def huber_conservative_dipole(pred, label, delta=0.01):
    return huber(pred, label, "conservative_dipole", delta=delta)


@register_loss
def huber_per_atom_conservative_dipole(pred, label, delta=0.01):
    return huber(pred, label, "conservative_dipole", per_atom=True, delta=delta)


@register_loss
def huber_per_atom_polarization(pred, label, delta=0.01):
    return huber(pred, label, "polarization", delta=delta)


@register_loss
def huber_direct_polarizability(pred, label, delta=0.01):
    return huber(pred, label, "direct_polarizability", delta=delta)


@register_loss
def huber_per_atom_direct_polarizability(pred, label, delta=0.01):
    return huber(pred, label, "direct_polarizability", per_atom=True, delta=delta)


@register_loss
def huber_conservative_polarizability(pred, label, delta=0.01):
    return huber(pred, label, "conservative_polarizability", delta=delta)


@register_loss
def huber_per_atom_conservative_polarizability(pred, label, delta=0.01):
    return huber(pred, label, "conservative_polarizability", per_atom=True, delta=delta)


@register_loss
def huber_born_effective_charges(pred, label, delta=0.01, element_weights=None):
    return huber(pred, label, "born_effective_charges", element_weights, delta=delta)


# Magnetic properties


@register_loss
def huber_final_collinear_magmoms(pred, label, delta=0.01, element_weights=None):
    return huber(pred, label, "final_collinear_magmoms", element_weights, delta=delta)


@register_loss
def huber_abs_final_collinear_magmoms(pred, label, delta=0.01, element_weights=None):
    return huber(
        pred, label, "abs_final_collinear_magmoms", element_weights, delta=delta
    )


@register_loss
def huber_final_noncollinear_magmoms(pred, label, delta=0.01, element_weights=None):
    return huber(
        pred, label, "final_noncollinear_magmoms", element_weights, delta=delta
    )


@register_loss
def huber_collinear_magnetic_forces(pred, label, delta=0.01, element_weights=None):
    return huber(pred, label, "collinear_magnetic_forces", element_weights, delta=delta)


@register_loss
def huber_noncollinear_magnetic_forces(pred, label, delta=0.01, element_weights=None):
    return huber(
        pred, label, "noncollinear_magnetic_forces", element_weights, delta=delta
    )


@register_loss
def huber_total_collinear_magmom(pred, label, delta=0.01):
    return huber(pred, label, "total_collinear_magmom", delta=delta)


@register_loss
def huber_per_atom_total_collinear_magmom(pred, label, delta=0.01):
    return huber(pred, label, "total_collinear_magmom", per_atom=True, delta=delta)


@register_loss
def huber_total_noncollinear_magmom(pred, label, delta=0.01):
    return huber(pred, label, "total_noncollinear_magmom", delta=delta)


@register_loss
def huber_per_atom_total_noncollinear_magmom(pred, label, delta=0.01):
    return huber(pred, label, "total_noncollinear_magmom", per_atom=True, delta=delta)
