################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import copy

import torch

from tace.models.adapter import TensorModel
from tace.utils.precision import configure_model_precision, torch_default_dtype

from .io import create_model


def convert_cgtp(model: TensorModel, implementation: str = "auto") -> TensorModel:
    """Copy a model with an equivalent CGTP implementation.

    Parameters
    ----------
    model : TensorModel
        Eager TACE model, for example returned by ``load_tace``.
    implementation : {"auto", "o2", "o3", "co3", "w6j", "w6j_cgtp"}, optional
        By default, switch spherical interactions to aligned-frame ones and
        other CGTP implementations to spherical ones. Select ``"o2"`` or
        ``"o3"`` to convert all CGTP
        interactions to aligned-frame or spherical tensor products. Select
        ``"co3"`` for Cartesian ICTD contractions with spherical products.
        ``"w6j"`` or ``"w6j_cgtp"`` selects solid-harmonic node recoupling.

    Returns
    -------
    TensorModel
        Independent model with the same learned parameters, dtype, device,
        and training mode. The original model is unchanged.

    Notes
    -----
    Only ``cgtp``, ``w6j_cgtp``, ``o2_cgtp``, and ``co3`` interactions are converted. Their paths,
    weights, and normalization are identical; outputs and derivatives agree
    up to floating-point roundoff. Other interaction types are unchanged.
    Recreate any optimizer for the returned model before further training.
    """
    from tace.models.spherical.interaction import (
        O2CgtpInteraction,
        O3CgtpInteraction,
        O3IctdInteraction,
        O3Wigner6jInteraction,
    )

    kinds = {
        "o2": "o2_cgtp",
        "o3": "cgtp",
        "co3": "co3",
        "w6j": "w6j_cgtp",
        "w6j_cgtp": "w6j_cgtp",
    }
    if implementation != "auto" and implementation not in kinds:
        raise ValueError("Unknown CGTP implementation: " + str(implementation))
    if not isinstance(model, TensorModel):
        raise TypeError(
            "Conversion requires an eager TensorModel; use load_tace first."
        )
    config = copy.deepcopy(model.readout_fn.model_config)
    interactions = model.readout_fn.representation.interactions
    types = config["atomic_basis"]["type"]
    types = [types] * len(interactions) if isinstance(types, str) else list(types)
    selected = [
        index
        for index, interaction in enumerate(interactions)
        if type(interaction)
        in (
            O3CgtpInteraction,
            O2CgtpInteraction,
            O3IctdInteraction,
            O3Wigner6jInteraction,
        )
    ]
    if not selected:
        raise ValueError(
            "The model has no cgtp, w6j_cgtp, o2_cgtp or co3 interactions to convert."
        )
    for index in selected:
        if implementation == "auto":
            types[index] = (
                "o2_cgtp" if type(interactions[index]) is O3CgtpInteraction else "cgtp"
            )
        else:
            types[index] = kinds[implementation]
    config["atomic_basis"]["type"] = types
    config["target_property"] = model.get_target_property()
    config["embedding_property"] = model.get_embedding_property()
    source_state = model.state_dict()
    with (
        torch.random.fork_rng(devices=[]),
        torch_default_dtype(model.get_model_dtype()),
    ):
        converted = create_model(
            config,
            model.readout_fn.statistics,
            config["target_property"],
            config["embedding_property"],
            state_dict=source_state,
        )
    configure_model_precision(
        converted, model.get_model_dtype(), device=model.readout_fn.cutoff.device
    )
    parameters = dict(model.named_parameters())
    converted_parameters = dict(converted.named_parameters())
    if parameters.keys() != converted_parameters.keys() or any(
        parameters[name].shape != parameter.shape
        for name, parameter in converted_parameters.items()
    ):
        raise ValueError(
            "CGTP conversion must preserve all parameter names and shapes."
        )

    # Reuse matching state and retain freshly constructed implementation-specific buffers.
    converted_state = converted.state_dict()
    for name, value in source_state.items():
        if name.endswith(".block_weights") or (
            name in converted_state and converted_state[name].shape == value.shape
        ):
            converted_state[name] = value
    converted.load_state_dict(converted_state, strict=True)
    for name, parameter in converted_parameters.items():
        parameter.requires_grad_(parameters[name].requires_grad)
    converted.train(model.training)
    converted.reset_fidelity_idx(model.get_fidelity_idx())
    converted._set_lammps_mliap(model.lmp)
    converted.retain_graph = model.retain_graph
    converted.create_graph = model.create_graph
    return converted
