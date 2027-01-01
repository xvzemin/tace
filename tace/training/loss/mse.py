################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict

import torch

from .hessian import hessian_loss, hvp_loss
from .reductions import expand_rows, tensor_loss, weighted_error
from .registry import register_free_forces, register_loss


def mse(pred, label, key, element_weights=None, *, per_atom=False):
    error, weight = weighted_error(pred, label, key, element_weights, per_atom=per_atom)
    return (error.square() * expand_rows(weight, error)).mean()


# Energy, forces, stress and virials


@register_loss
def mse_energy(pred, label):
    return mse(pred, label, "energy")


@register_loss
def mse_per_atom_energy(pred, label):
    return mse(pred, label, "energy", per_atom=True)


@register_loss
def mse_forces(pred, label, element_weights=None):
    return mse(pred, label, "forces", element_weights)


mse_free_forces = register_free_forces(mse_forces)


@register_loss
def mse_stress(pred, label):
    return tensor_loss(pred, label, "stress", "mse")


@register_loss
def mse_voigt_stress(pred, label):
    return tensor_loss(pred, label, "stress", "mse", voigt=True)


@register_loss
def mse_virials(pred, label):
    return tensor_loss(pred, label, "virials", "mse")


@register_loss
def mse_per_atom_virials(pred, label):
    return tensor_loss(pred, label, "virials", "mse", per_atom=True)


@register_loss
def mse_direct_forces(pred, label, element_weights=None):
    return mse(pred, label, "direct_forces", element_weights)


@register_loss
def mse_direct_stress(pred, label):
    return tensor_loss(pred, label, "direct_stress", "mse")


@register_loss
def mse_voigt_direct_stress(pred, label):
    return tensor_loss(pred, label, "direct_stress", "mse", voigt=True)


@register_loss
def mse_per_atom_direct_virials(pred, label):
    return tensor_loss(pred, label, "direct_virials", "mse", per_atom=True)


@register_loss
def mse_curl_direct_forces(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Penalize one sampled antisymmetric entry of the force Jacobian."""
    forces = pred["direct_forces"].reshape(-1)
    positions = label["positions"]
    if not positions.requires_grad:
        raise RuntimeError(
            "positions must have requires_grad=True before model forward."
        )

    def partial(i, j):
        (row,) = torch.autograd.grad(forces[i], positions, create_graph=True)
        return row.reshape(-1)[j].squeeze(0).double()

    a = torch.randint(forces.numel(), (1,), device=forces.device)
    b = torch.randint(positions.numel(), (1,), device=forces.device)
    return (partial(a, b) - partial(b, a)).square()


# Hessians


@register_loss
def mse_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "mse", reduction)


@register_loss
def mse_diagonal_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "mse", reduction, block="diagonal")


@register_loss
def mse_off_diagonal_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "mse", reduction, block="off_diagonal")


@register_loss
def mse_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "direct_hessian", "mse", reduction)


@register_loss
def mse_diagonal_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "mse", reduction, block="diagonal"
    )


@register_loss
def mse_off_diagonal_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "mse", reduction, block="off_diagonal"
    )


@register_loss
def mse_hvp_hessian(
    pred, label, num_vectors=1, reduction="structure", displacement=None
):
    return hvp_loss(pred, label, "mse", num_vectors, reduction)


# Electrical properties


@register_loss
def mse_charges(pred, label, element_weights=None):
    return mse(pred, label, "charges", element_weights)


@register_loss
def mse_direct_dipole(pred, label):
    return mse(pred, label, "direct_dipole")


@register_loss
def mse_per_atom_direct_dipole(pred, label):
    return mse(pred, label, "direct_dipole", per_atom=True)


@register_loss
def mse_conservative_dipole(pred, label):
    return mse(pred, label, "conservative_dipole")


@register_loss
def mse_per_atom_conservative_dipole(pred, label):
    return mse(pred, label, "conservative_dipole", per_atom=True)


@register_loss
def mse_per_atom_polarization(pred, label):
    return mse(pred, label, "polarization")


@register_loss
def mse_direct_polarizability(pred, label):
    return mse(pred, label, "direct_polarizability")


@register_loss
def mse_per_atom_direct_polarizability(pred, label):
    return mse(pred, label, "direct_polarizability", per_atom=True)


@register_loss
def mse_conservative_polarizability(pred, label):
    return mse(pred, label, "conservative_polarizability")


@register_loss
def mse_per_atom_conservative_polarizability(pred, label):
    return mse(pred, label, "conservative_polarizability", per_atom=True)


@register_loss
def mse_born_effective_charges(pred, label, element_weights=None):
    return mse(pred, label, "born_effective_charges", element_weights)


# Magnetic properties


@register_loss
def mse_final_collinear_magmoms(pred, label, element_weights=None):
    return mse(pred, label, "final_collinear_magmoms", element_weights)


@register_loss
def mse_abs_final_collinear_magmoms(pred, label, element_weights=None):
    return mse(pred, label, "abs_final_collinear_magmoms", element_weights)


@register_loss
def mse_final_noncollinear_magmoms(pred, label, element_weights=None):
    return mse(pred, label, "final_noncollinear_magmoms", element_weights)


@register_loss
def mse_collinear_magnetic_forces(pred, label, element_weights=None):
    return mse(pred, label, "collinear_magnetic_forces", element_weights)


@register_loss
def mse_noncollinear_magnetic_forces(pred, label, element_weights=None):
    return mse(pred, label, "noncollinear_magnetic_forces", element_weights)


@register_loss
def mse_total_collinear_magmom(pred, label):
    return mse(pred, label, "total_collinear_magmom")


@register_loss
def mse_per_atom_total_collinear_magmom(pred, label):
    return mse(pred, label, "total_collinear_magmom", per_atom=True)


@register_loss
def mse_total_noncollinear_magmom(pred, label):
    return mse(pred, label, "total_noncollinear_magmom")


@register_loss
def mse_per_atom_total_noncollinear_magmom(pred, label):
    return mse(pred, label, "total_noncollinear_magmom", per_atom=True)
