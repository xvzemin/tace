################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

"""Built-in penalties grouped by the shape and reduction of their targets."""

import torch

from .common import (
    apply_element_weights,
    hessian_loss,
    hvp_loss,
    num_atoms_per_graph,
    polarization_error_per_atom,
    tensor_loss,
)
from .registry import LOSS_FN, register_free_forces, register_loss

SYSTEM_PROPERTIES = (
    "energy",
    "direct_dipole",
    "conservative_dipole",
    "direct_polarizability",
    "conservative_polarizability",
    "total_collinear_magmom",
    "total_noncollinear_magmom",
)
ATOM_PROPERTIES = (
    "forces",
    "direct_forces",
    "born_effective_charges",
    "charges",
    "final_collinear_magmoms",
    "abs_final_collinear_magmoms",
    "final_noncollinear_magmoms",
    "collinear_magnetic_forces",
    "noncollinear_magnetic_forces",
)


def expand_rows(values, target):
    return values.reshape(-1, *(1,) * (target.ndim - 1))


def property_loss(
    pred,
    label,
    key,
    kind,
    *,
    atomic=False,
    per_atom=False,
    element_weights=None,
    delta=0.01,
    padded=False,
):
    weight = label["entropy"] * label[f"{key}_weight"]
    if atomic:
        weight = weight[label["batch"]]
    if key == "polarization":
        target = polarization_error_per_atom(pred, label)
        prediction = torch.zeros_like(target)
    else:
        target, prediction = label[key], pred[key]
    count = expand_rows(num_atoms_per_graph(label), target) if per_atom else None

    if kind == "huber":
        # Structure weights scale the residual. Element weights scale the penalty.
        rows = expand_rows(weight, target)
        target, prediction = rows * target, rows * prediction
        if count is not None:
            target, prediction = target / count, prediction / count
        penalty = torch.nn.functional.huber_loss(
            target, prediction, reduction="none", delta=delta
        )
        return apply_element_weights(penalty, label, element_weights).mean()

    error = prediction - target if atomic else target - prediction
    if count is not None:
        error = error / count
    weight = apply_element_weights(weight, label, element_weights)
    if padded:
        n = label["ptr"][-1]
        valid = torch.arange(error.shape[0], device=error.device) < n
        error = torch.where(valid[:, None], error, 1)
        return (torch.linalg.vector_norm(error, dim=-1) * weight * valid).sum() / n
    if kind == "l2mae" and error.ndim > 1:
        return (
            torch.linalg.vector_norm(error, dim=tuple(range(1, error.ndim))) * weight
        ).mean()
    penalty = error.square() if kind == "mse" else error.abs()
    return (penalty * expand_rows(weight, error)).mean()


def system_penalty(kind, key, **options):
    fn = (
        tensor_loss
        if key in ("stress", "direct_stress", "virials", "direct_virials")
        else property_loss
    )
    if kind == "huber":

        def loss(pred, label, delta=0.01):
            return fn(pred, label, key, kind, delta=delta, **options)
    else:

        def loss(pred, label):
            return fn(pred, label, key, kind, **options)

    return loss


def atomic_penalty(kind, key):
    if kind == "huber":

        def loss(pred, label, delta=0.01, element_weights=None):
            return property_loss(
                pred,
                label,
                key,
                kind,
                atomic=True,
                delta=delta,
                element_weights=element_weights,
            )
    elif key == "forces" and kind == "l2mae":

        def loss(pred, label, element_weights=None, padded=False):
            return property_loss(
                pred,
                label,
                key,
                kind,
                atomic=True,
                element_weights=element_weights,
                padded=padded,
            )
    else:

        def loss(pred, label, element_weights=None):
            return property_loss(
                pred, label, key, kind, atomic=True, element_weights=element_weights
            )

    return loss


def hessian_penalty(kind, key, block):
    if kind == "huber":

        def loss(pred, label, delta=0.01, reduction="structure"):
            return hessian_loss(
                pred, label, key, kind, reduction, block=block, delta=delta
            )
    else:

        def loss(pred, label, reduction="structure"):
            return hessian_loss(pred, label, key, kind, reduction, block=block)

    return loss


def projected_penalty(kind):
    if kind == "huber":

        def loss(
            pred,
            label,
            num_vectors=1,
            reduction="structure",
            displacement=None,
            delta=0.01,
        ):
            return hvp_loss(pred, label, kind, num_vectors, reduction, delta)
    else:

        def loss(pred, label, num_vectors=1, reduction="structure", displacement=None):
            return hvp_loss(pred, label, kind, num_vectors, reduction)

    return loss


def register_family(kind):
    def bind(name, fn):
        fn.__name__ = fn.__qualname__ = f"{kind}_{name}"
        return register_loss(fn)

    for key in SYSTEM_PROPERTIES:
        bind(key, system_penalty(kind, key))
        bind(f"per_atom_{key}", system_penalty(kind, key, per_atom=True))
    bind("per_atom_polarization", system_penalty(kind, "polarization"))

    for key in ATOM_PROPERTIES:
        loss = bind(key, atomic_penalty(kind, key))
        if key == "forces":
            register_free_forces(loss)

    for key in ("stress", "direct_stress"):
        bind(key, system_penalty(kind, key))
        bind(f"voigt_{key}", system_penalty(kind, key, voigt=True))
    bind("virials", system_penalty(kind, "virials"))
    for key in ("virials", "direct_virials"):
        bind(f"per_atom_{key}", system_penalty(kind, key, per_atom=True))
    for key in ("hessian", "direct_hessian"):
        for block in ("all", "diagonal", "off_diagonal"):
            name = key if block == "all" else f"{block}_{key}"
            bind(name, hessian_penalty(kind, key, block))
    bind("hvp_hessian", projected_penalty(kind))


for kind in ("mse", "mae", "huber", "l2mae"):
    register_family(kind)

# Named callables must also be resolvable in spawned workers.
globals().update(LOSS_FN)
