################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, List, Optional

import torch

from .common import (
    apply_element_weights,
    hessian_loss,
    num_atoms_per_graph,
    polarization_error_per_atom,
    tensor_loss,
)
from .registry import register_loss


@register_loss
def l2mae_energy(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "energy"
    total_weight = label["entropy"] * label["energy_weight"]
    return torch.mean(torch.abs(label[key] - pred[key]) * total_weight)


@register_loss
def l2mae_energy_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "energy"
    total_weight = label["entropy"] * label["energy_weight"]
    num_atoms = num_atoms_per_graph(label)
    return torch.mean(torch.abs((label[key] - pred[key]) / num_atoms) * total_weight)


@register_loss
def l2mae_forces(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
    padded: bool = False,
) -> torch.Tensor:
    """Mean force-vector error; for trailing padded atoms use the real count in ``ptr[-1]``."""
    key = "forces"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["forces_weight"])[batch]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    if padded:
        count = label["ptr"][-1]
        valid = torch.arange(pred[key].shape[0], device=pred[key].device) < count
        error = torch.where(valid[:, None], pred[key] - label[key], 1)
        return (
            torch.linalg.vector_norm(error, dim=-1) * total_weight * valid
        ).sum() / count
    return torch.mean(
        torch.linalg.vector_norm(pred[key] - label[key], ord=2, dim=-1) * total_weight
    )


@register_loss
def l2mae_stress(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    return tensor_loss(pred, label, "stress", "l2mae")


@register_loss
def l2mae_voigt_stress(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    return tensor_loss(pred, label, "stress", "l2mae", voigt=True)


@register_loss
def l2mae_virials(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    return tensor_loss(pred, label, "virials", "l2mae")


@register_loss
def l2mae_virials_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    return tensor_loss(pred, label, "virials", "l2mae", per_atom=True)


@register_loss
def l2mae_direct_forces(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "direct_forces"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["direct_forces_weight"])[batch]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(
        torch.linalg.vector_norm(pred[key] - label[key], ord=2, dim=-1) * total_weight
    )


@register_loss
def l2mae_direct_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "direct_hessian", "l2mae", reduction)


@register_loss
def l2mae_direct_hessian_diagonal(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "l2mae", reduction, block="diagonal"
    )


@register_loss
def l2mae_direct_hessian_off_diagonal(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "direct_hessian", "l2mae", reduction, block="off_diagonal"
    )


@register_loss
def l2mae_hessian(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "l2mae", reduction)


@register_loss
def l2mae_hessian_diagonal(pred, label, reduction="structure"):
    return hessian_loss(pred, label, "hessian", "l2mae", reduction, block="diagonal")


@register_loss
def l2mae_hessian_off_diagonal(pred, label, reduction="structure"):
    return hessian_loss(
        pred, label, "hessian", "l2mae", reduction, block="off_diagonal"
    )


@register_loss
def l2mae_direct_stress(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    return tensor_loss(pred, label, "direct_stress", "l2mae")


@register_loss
def l2mae_voigt_direct_stress(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    return tensor_loss(pred, label, "direct_stress", "l2mae", voigt=True)


@register_loss
def l2mae_direct_virials_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    return tensor_loss(pred, label, "direct_virials", "l2mae", per_atom=True)


@register_loss
def l2mae_direct_dipole(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "direct_dipole"
    total_weight = label["entropy"] * label["direct_dipole_weight"]
    return torch.mean(
        torch.linalg.vector_norm(
            label[key] - pred[key],
            ord=2,
            dim=-1,
        )
        * total_weight
    )


@register_loss
def l2mae_direct_dipole_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "direct_dipole"
    total_weight = label["entropy"] * label["direct_dipole_weight"]
    num_atoms = (label["ptr"][1:] - label["ptr"][:-1]).view(-1, 1)
    return torch.mean(
        torch.linalg.vector_norm(
            (label[key] - pred[key]) / num_atoms,
            ord=2,
            dim=-1,
        )
        * total_weight
    )


@register_loss
def l2mae_conservative_dipole(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "conservative_dipole"
    total_weight = label["entropy"] * label["conservative_dipole_weight"]
    return torch.mean(
        torch.linalg.vector_norm(
            label[key] - pred[key],
            ord=2,
            dim=-1,
        )
        * total_weight
    )


@register_loss
def l2mae_conservative_dipole_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "conservative_dipole"
    total_weight = label["entropy"] * label["conservative_dipole_weight"]
    num_atoms = (label["ptr"][1:] - label["ptr"][:-1]).view(-1, 1)
    return torch.mean(
        torch.linalg.vector_norm(
            (label[key] - pred[key]) / num_atoms,
            ord=2,
            dim=-1,
        )
        * total_weight
    )


@register_loss
def l2mae_direct_polarizability(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "direct_polarizability"
    total_weight = label["entropy"] * label["direct_polarizability_weight"]
    return torch.mean(
        torch.linalg.vector_norm(
            label[key] - pred[key],
            ord=2,
            dim=(1, 2),
        )
        * total_weight
    )


@register_loss
def l2mae_direct_polarizability_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "direct_polarizability"
    total_weight = label["entropy"] * label["direct_polarizability_weight"]
    num_atoms = (label["ptr"][1:] - label["ptr"][:-1]).view(-1, 1, 1)
    return torch.mean(
        torch.linalg.vector_norm(
            (label[key] - pred[key]) / num_atoms,
            ord=2,
            dim=(1, 2),
        )
        * total_weight
    )


@register_loss
def l2mae_conservative_polarizability(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "conservative_polarizability"
    total_weight = label["entropy"] * label["conservative_polarizability_weight"]
    return torch.mean(
        torch.linalg.vector_norm(
            label[key] - pred[key],
            ord=2,
            dim=(1, 2),
        )
        * total_weight
    )


@register_loss
def l2mae_conservative_polarizability_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "conservative_polarizability"
    total_weight = label["entropy"] * label["conservative_polarizability_weight"]
    num_atoms = (label["ptr"][1:] - label["ptr"][:-1]).view(-1, 1, 1)
    return torch.mean(
        torch.linalg.vector_norm(
            (label[key] - pred[key]) / num_atoms,
            ord=2,
            dim=(1, 2),
        )
        * total_weight
    )


@register_loss
def l2mae_born_effective_charges(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "born_effective_charges"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["born_effective_charges_weight"])[batch]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(
        torch.linalg.vector_norm(
            label[key] - pred[key],
            ord=2,
            dim=(1, 2),
        )
        * total_weight
    )


@register_loss
def l2mae_polarization_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "polarization"
    total_weight = label["entropy"] * label["polarization_weight"]
    error = polarization_error_per_atom(pred, label, key)
    return torch.mean(torch.linalg.vector_norm(error, ord=2, dim=-1) * total_weight)


@register_loss
def l2mae_charges(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "charges"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["charges_weight"])[batch]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(torch.abs(pred[key] - label[key]) * total_weight)


@register_loss
def l2mae_final_collinear_magmoms(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "final_collinear_magmoms"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["final_collinear_magmoms_weight"])[batch]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(torch.abs(pred[key] - label[key]) * total_weight)


@register_loss
def l2mae_abs_final_collinear_magmoms(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "abs_final_collinear_magmoms"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["abs_final_collinear_magmoms_weight"])[
        batch
    ]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(torch.abs(pred[key] - label[key]) * total_weight)


@register_loss
def l2mae_final_noncollinear_magmoms(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "final_noncollinear_magmoms"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["final_noncollinear_magmoms_weight"])[
        batch
    ]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(
        torch.linalg.vector_norm(pred[key] - label[key], ord=2, dim=-1) * total_weight
    )


@register_loss
def l2mae_collinear_magnetic_forces(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "collinear_magnetic_forces"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["collinear_magnetic_forces_weight"])[batch]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(torch.abs(pred[key] - label[key]) * total_weight)


@register_loss
def l2mae_noncollinear_magnetic_forces(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
    element_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    key = "noncollinear_magnetic_forces"
    batch = label["batch"]
    total_weight = (label["entropy"] * label["noncollinear_magnetic_forces_weight"])[
        batch
    ]
    total_weight = apply_element_weights(total_weight, label, element_weights)
    return torch.mean(
        torch.linalg.vector_norm(pred[key] - label[key], ord=2, dim=-1) * total_weight
    )


@register_loss
def l2mae_total_collinear_magmom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "total_collinear_magmom"
    total_weight = label["entropy"] * label["total_collinear_magmom_weight"]
    return torch.mean(torch.abs(label[key] - pred[key]) * total_weight)


@register_loss
def l2mae_total_collinear_magmom_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "total_collinear_magmom"
    total_weight = label["entropy"] * label["total_collinear_magmom_weight"]
    num_atoms = label["ptr"][1:] - label["ptr"][:-1]
    return torch.mean(torch.abs((label[key] - pred[key]) / num_atoms) * total_weight)


@register_loss
def l2mae_total_noncollinear_magmom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "total_noncollinear_magmom"
    total_weight = label["entropy"] * label["total_noncollinear_magmom_weight"]
    return torch.mean(
        torch.linalg.vector_norm(label[key] - pred[key], ord=2, dim=-1) * total_weight
    )


@register_loss
def l2mae_total_noncollinear_magmom_per_atom(
    pred: Dict[str, torch.Tensor],
    label: Dict[str, torch.Tensor],
) -> torch.Tensor:
    key = "total_noncollinear_magmom"
    total_weight = label["entropy"] * label["total_noncollinear_magmom_weight"]
    num_atoms = (label["ptr"][1:] - label["ptr"][:-1]).unsqueeze(-1)
    return torch.mean(
        torch.linalg.vector_norm((label[key] - pred[key]) / num_atoms, ord=2, dim=-1)
        * total_weight
    )
