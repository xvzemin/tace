################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import math
from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
from typing import Any

from ...dataset.quantity import PROPERTIES
from ..layer_norm import NORMALIZATIONS
from ..merge import MERGES
from ..mlp import MLP
from ..physical_prior import get_covalent_radii
from ..radial import RadialBasis
from ..short_range import ZBLBasis

# Most defaults are suitable for general use. Some are no longer recommended,
# but must remain unchanged for compatibility with existing models and configurations.
# After merging defaults, raise on conflicting options instead of overriding them.
DEFAULT_MODEL_CONFIG = {
    "mmax": 2,
    "Lmax": 2,
    "lmax": 3,
    "parity": None,
    "num_channel": 64,
    "num_layers": 2,
    "max_neighbors": None,
    "mlp_type": "mlp_v1",
    "sigma_reparam": False,
    "target_property": ["energy", "forces"],
    "embedding_property": [],
    "fidelity": {
        "name": "PBE",
        "atomic_energy": None,
        "magnetic_scale": None,
    },
    "node_embedding": {
        "type": "linear",
    },
    "edge_embedding": {
        "type": "identity",
    },
    "edge_update": {
        "type": "identity",
    },
    "node_update": {},
    "radial_basis": {
        "bias": False,
        "radial_basis": "j0",
        "num_radial_basis": None,
        "max_eigenvalue": None,
        "use_interpolation": False,
        "num_mag_radial_basis": 10,
        "distance_transform": None,
        "cutoff_fn": "c2poly",
        "polynomial_cutoff": 5,
        "trainable": False,
        "apply_cutoff": True,
        "hidden": [64, 64, 64],
        "mlp_norm": None,
        "gaussian_width": 2.0,
    },
    "angular_basis": {
        "magnetic_Lmax": 2,
        "use_spin_orbit_coupling": True,
    },
    "atomic_basis": {
        "type": "cgtp",
        "cutoff": None,
        "l1l2": None,
        "scatter_norm": "avg_num_neighbors",
        "nonlinear": "gate",
        "edge_nonlinear": "gate",
        "use_target": True,
        "num_linears": 2,
        "num_head": None,
        "gate_m0": True,
        "scalar_act": None,
        "tensor_act": None,
        "num_hidden_channel": None,
        "bias": True,
    },
    "resnet": {
        "type": "BB",
        "merge_type": None,
        "linear_type": "aware",
        "use_first_resnet": False,
    },
    "layer_norm": {
        "pre_norm_type": None,
        "final_norm_type": None,
        "use_first_pre_norm": False,
        "eps": None,
    },
    "product_basis": {
        "type": "cgtp",
        "bias": True,
        "l1l2": None,
        "correlation": 2,
        "use_reduced_path": False,
        "return_components": None,
        "nonlinear": None,
        "scalar_act": None,
        "agnostic": False,
        "num_hidden_channel": None,
    },
    "readout_emlp": {
        "type": "mlp",
        "bias": False,
        "hidden": [16],
        "use_alllayer": False,
        "use_one_body_magmoms": True,
    },
    "scale_shift": {
        "enable": True,
        "scale_type": "rms_forces",
        "shift_type": None,
        "scale_trainable": False,
        "shift_trainable": False,
        "all_atoms": False,
        "scale_zbl": True,
    },
    "short_range": {
        "attenuation": {"enable": False},
        "nlh": {"enable": False, "type": "dpa4.5"},
        "zbl": {
            "enable": False,
            "type": None,
            "trainable": False,
            "cutoff_fn": None,
        },
    },
    "long_range": {
        "nemora": {
            "enable": False,
            "powers": [1],
            "num_channel": None,
            "Lmax": None,
            "correlation": 2,
            "layers": [0],
        },
        "les": {
            "enable": False,
            "les_arguments": {
                "sigma": 1.0,
                "dl": 2.0,
                "remove_self_interaction": True,
                "use_charge_conservation": False,
                "use_charge_reference": False,
                "use_dipole": False,
                "use_quad": False,
                "use_induced_charge": False,
                "use_induced_dipole": False,
                "use_anisotropic_polarizability": False,
                "make_alpha_positive": False,
                "make_kappa_positive": False,
                "compute_bec": False,
                "remove_mean": True,
                "epsilon_factor": 1.0,
                "is_periodic": None,
            },
        },
    },
    "universal_embedding": {
        "electric_field": {
            "enable": False,
            "normalizer": 1.0,
        },
        "magnetic_field": {
            "enable": False,
            "normalizer": 1.0,
        },
    },
    "special": {
        "covalent_radii": {"type": "ase", "scale": 1.0},
        "direct_hessian": {
            "cutoff": 16.0,
            "interaction_type": "cgtp",
        },
        "charges": {
            "method": "lagrangian",
        },
    },
    "dropout": {
        "use_first_dropout": False,
        "stochastic_depth": 0.0,
    },
}


MODEL_CONFIG_FIELDS = {
    **DEFAULT_MODEL_CONFIG,
    "_target_": None,
    "wrapper": {"_target_": None},
    "compile_backend": None,
    "cutoff": None,
    "atomic_numbers": None,
    "atomic_energies": None,
    "statistics": None,
}


def recursive_update(
    cfg: Mapping[str, Any],
    *,
    default: dict[str, Any] = DEFAULT_MODEL_CONFIG,
) -> dict[str, Any]:
    """Merge nested model defaults with user overrides, retaining extra keys."""
    result = {**default, **cfg}
    for key, value in default.items():
        if key not in cfg:
            result[key] = deepcopy(value)
        elif isinstance(value, dict) and isinstance(cfg[key], Mapping):
            result[key] = recursive_update(cfg[key], default=value)
        elif key == "fidelity" and isinstance(cfg[key], list):
            result[key] = [recursive_update(entry, default=value) for entry in cfg[key]]
    return result


def check_model_options(
    cfg, fields=MODEL_CONFIG_FIELDS, path="model.config", *, drop_unknown=False
):
    """Check model option names or remove obsolete keys from a saved configuration."""
    for key in tuple(cfg):
        name = f"{path}.{key}"
        if key not in fields:
            if drop_unknown:
                del cfg[key]
                continue
            raise ValueError(f"Unknown model option: {name}.")
        if not isinstance(fields[key], dict) or (
            not drop_unknown and name == "model.config.long_range.les.les_arguments"
        ):
            continue
        value = cfg[key]
        if name == "model.config.fidelity" and isinstance(value, list):
            for index, entry in enumerate(value):
                check_model_options(
                    entry, fields[key], f"{name}[{index}]", drop_unknown=drop_unknown
                )
        elif isinstance(value, Mapping):
            check_model_options(value, fields[key], name, drop_unknown=drop_unknown)


def get_invariant_property(ue: dict) -> list[str]:
    invariant_property = []
    for p, v in ue.items():
        if v["enable"] and PROPERTIES[p]["rank"] == 0:
            invariant_property.append(p)
    return invariant_property


def get_equivariant_property(ue: dict) -> list[str]:
    equivariant_property = []
    for p, v in ue.items():
        if v["enable"] and PROPERTIES[p]["rank"] > 0:
            equivariant_property.append(p)
    return equivariant_property


def resolve_layer_options(
    atomic: dict, product: dict, num_layers: int
) -> tuple[dict, dict]:
    """Resolve shared and per-layer interaction and product options."""
    atomic, product = dict(atomic), dict(product)
    for name, block, keys in (
        (
            "atomic_basis",
            atomic,
            (
                "type",
                "nonlinear",
                "edge_nonlinear",
                "num_hidden_channel",
                "use_target",
                "num_linears",
            ),
        ),
        (
            "product_basis",
            product,
            ("type", "correlation", "num_hidden_channel"),
        ),
    ):
        for key in keys:
            value = block[key]
            path = f"{name}.{key}"
            if isinstance(value, (int, str)) or value is None:
                value = [value] * num_layers
            if not isinstance(value, list):
                raise TypeError(
                    f"{path} must be a scalar or a list of per-layer values."
                )
            if len(value) != num_layers:
                raise ValueError(f"{path} requires one entry per layer.")
            if key == "use_target" and any(type(v) is not bool for v in value):
                raise ValueError(f"{path} must be a boolean per layer.")
            if key == "num_linears" and any(type(v) is not int or v < 1 for v in value):
                raise ValueError(f"{path} must be a positive integer per layer.")
            if key == "num_hidden_channel" and any(
                v is not None and (type(v) is not int or v <= 0) for v in value
            ):
                raise ValueError(f"{path} must be a positive integer or null.")
            if key in ("nonlinear", "edge_nonlinear") and any(
                v not in (None, "gate") for v in value
            ):
                raise ValueError(f"{path} must be null or 'gate' per layer.")
            block[key] = value
    if product["nonlinear"] not in (None, "bilinear_gate"):
        raise ValueError("product_basis.nonlinear must be null or 'bilinear_gate'.")
    return atomic, product


def check_interaction_cutoff(schedule, cutoff, lmax):
    """Validate increasing radial endpoints and decreasing edge degrees."""
    if not isinstance(schedule, (tuple, list)) or not schedule:
        raise ValueError(
            "atomic_basis.cutoff must be a nonempty list of [radius, lmax] pairs."
        )
    previous_radius, previous_degree = 0.0, None
    for i, entry in enumerate(schedule):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"atomic_basis.cutoff[{i}] must be [radius, lmax].")
        radius, degree = entry
        if (
            isinstance(radius, bool)
            or not isinstance(radius, Real)
            or not math.isfinite(radius)
            or radius <= previous_radius
        ):
            raise ValueError(
                "atomic_basis.cutoff radii must be finite, positive and strictly increasing."
            )
        if type(degree) is not int or degree < 1:
            raise ValueError("atomic_basis.cutoff degrees must be integers >= 1.")
        if i == 0 and degree != lmax:
            raise ValueError(
                "The first atomic_basis.cutoff degree must equal model.config.lmax."
            )
        if previous_degree is not None and degree >= previous_degree:
            raise ValueError("atomic_basis.cutoff degrees must be strictly decreasing.")
        previous_radius, previous_degree = radius, degree
    if previous_radius != cutoff:
        raise ValueError(
            "The last atomic_basis.cutoff radius must equal model.config.cutoff."
        )


def check_multipole_powers(powers):
    if (
        not isinstance(powers, (list, tuple))
        or not powers
        or any(
            type(p) not in (int, float) or not math.isfinite(p) or p <= 0
            for p in powers
        )
        or len(set(powers)) != len(powers)
    ):
        raise ValueError(
            "long_range.nemora.powers requires a nonempty list of distinct "
            "finite positive inverse powers."
        )


def check_model_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge model defaults, validate options, and resolve per-layer settings."""
    cfg = recursive_update(cfg)
    radial = cfg["radial_basis"]
    product_basis = cfg["product_basis"]
    if "mlp_type" in radial:
        raise ValueError("Set model.config.mlp_type instead of radial_basis.mlp_type.")
    if "multi_cutoff" in radial:
        raise ValueError(
            "Unsupported option radial_basis.multi_cutoff. Set model.config.cutoff instead."
        )
    if "jn_max_eigenvalue" in radial:
        raise ValueError(
            "Set radial_basis.max_eigenvalue instead of jn_max_eigenvalue."
        )
    for name in ("num_expert", "num_channel_per_expert", "use_shared_expert"):
        if name in product_basis:
            raise ValueError(f"product_basis.{name} is not configurable.")
    check_model_options(cfg)
    nemora = cfg["long_range"]["nemora"]
    if not isinstance(nemora, Mapping) or not isinstance(nemora["enable"], bool):
        raise ValueError("long_range.nemora.enable must be a boolean.")
    if nemora["enable"]:
        check_multipole_powers(nemora["powers"])
        if cfg["long_range"]["les"]["enable"]:
            raise ValueError("Select either long_range.nemora or long_range.les.")
        if "energy" not in cfg["target_property"]:
            raise ValueError("NEMORA requires energy in target_property.")
        layers = nemora["layers"]
        if (
            not isinstance(layers, list)
            or not layers
            or any(type(i) is not int or not 0 <= i < cfg["num_layers"] for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError(
                "long_range.nemora.layers requires unique zero-based product indices."
            )
        for name, minimum in (
            ("num_channel", 1),
            ("Lmax", 0),
            ("correlation", 1),
        ):
            if name in ("num_channel", "Lmax") and nemora[name] is None:
                continue
            if type(nemora[name]) is not int or nemora[name] < minimum:
                raise ValueError(
                    f"long_range.nemora.{name} must be an integer >= {minimum}."
                )
    radii = cfg["special"]["covalent_radii"]
    if not isinstance(radii, Mapping):
        raise ValueError("special.covalent_radii must contain type and scale.")
    get_covalent_radii(**radii)
    short_range = cfg["short_range"]
    for name in ("attenuation", "nlh", "zbl"):
        option = short_range[name]
        if not isinstance(option, Mapping) or not isinstance(option["enable"], bool):
            raise ValueError(f"short_range.{name}.enable must be a boolean.")
    zbl = short_range["zbl"]
    if short_range["nlh"]["type"] != "dpa4.5":
        raise ValueError("short_range.nlh.type must be 'dpa4.5'.")
    if short_range["nlh"]["enable"]:
        if zbl["enable"]:
            raise ValueError("Select either short_range.nlh or short_range.zbl.")
        if "energy" not in cfg["target_property"]:
            raise ValueError("NLH requires energy in target_property.")
    if zbl["cutoff_fn"] not in (None, "c2taylor", "c3taylor"):
        raise ValueError(
            "short_range.zbl.cutoff_fn must be null, 'c2taylor' or 'c3taylor'."
        )
    ZBLBasis.screening_initialization(zbl["type"])
    RadialBasis.check_radial_selection(
        radial["num_radial_basis"], radial["max_eigenvalue"]
    )
    if radial["radial_basis"] != "spb" and radial["use_interpolation"]:
        raise ValueError("use_interpolation requires radial_basis='spb'.")
    atomic_basis = cfg["atomic_basis"]

    if cfg["mlp_type"] not in MLP:
        raise ValueError("mlp_type must be 'mlp_v1' or 'mlp_v2'.")
    if not isinstance(cfg["sigma_reparam"], bool):
        raise TypeError("sigma_reparam must be a boolean.")
    if cfg["readout_emlp"]["type"] not in ("mlp", "glu"):
        raise ValueError("readout_emlp.type must be 'mlp' or 'glu'.")
    merge_type = cfg["resnet"]["merge_type"]
    if merge_type is not None and (
        not isinstance(merge_type, str) or merge_type not in MERGES
    ):
        raise ValueError(f"Unknown resnet.merge_type: {merge_type!r}.")
    norm = cfg["layer_norm"]
    for key in ("pre_norm_type", "final_norm_type"):
        if norm[key] is not None and norm[key] not in NORMALIZATIONS:
            raise ValueError(f"Unknown layer_norm.{key}: {norm[key]!r}.")
    eps = norm["eps"]
    if eps is not None and (
        isinstance(eps, bool)
        or not isinstance(eps, Real)
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("layer_norm.eps must be finite and positive or null.")
    atomic_basis, product_basis = resolve_layer_options(
        atomic_basis, product_basis, cfg["num_layers"]
    )
    cfg["atomic_basis"], cfg["product_basis"] = atomic_basis, product_basis
    if atomic_basis["cutoff"] is not None:
        check_interaction_cutoff(atomic_basis["cutoff"], cfg["cutoff"], cfg["lmax"])
    if radial["mlp_norm"] not in (None, "identity", "layer_norm", "rms_norm"):
        raise ValueError(
            "radial_basis.mlp_norm must be null, 'identity', 'layer_norm' or 'rms_norm'."
        )
    embedding = cfg["edge_embedding"]["type"]
    update = cfg["edge_update"]["type"]
    element_paths = embedding in ("element", "element2")
    if element_paths and update != "identity":
        raise ValueError("Element path embeddings require edge_update.type='identity'.")
    if radial["apply_cutoff"] is not False:
        for enabled, option in (
            ("uv_o2" in atomic_basis["type"], "atomic_basis.type='uv_o2'"),
            (element_paths, f"edge_embedding.type='{embedding}'"),
            (atomic_basis["scatter_norm"] == "cutoff", "scatter_norm='cutoff'"),
            (
                atomic_basis["cutoff"] is not None and len(atomic_basis["cutoff"]) > 1,
                "atomic_basis.cutoff",
            ),
        ):
            if enabled:
                raise ValueError(f"{option} requires radial_basis.apply_cutoff=false.")

    magnetic_lmax = cfg["angular_basis"]["magnetic_Lmax"]
    if not isinstance(magnetic_lmax, int) or magnetic_lmax < 1:
        raise ValueError("angular_basis.magnetic_Lmax must be a positive integer.")
    num_mag_radial_basis = radial["num_mag_radial_basis"]
    if not isinstance(num_mag_radial_basis, int) or num_mag_radial_basis < 1:
        raise ValueError("radial_basis.num_mag_radial_basis must be positive.")

    if cfg["max_neighbors"] is not None:
        raise ValueError(
            "TACE does not truncate neighbor lists. Set `max_neighbors: null`."
        )

    statistics = cfg["statistics"]
    cfg["atomic_numbers"] = sorted(
        {z for stats in statistics for z in stats["atomic_numbers"]}
    )
    cfg["avg_num_neighbors"] = sum(s["avg_num_neighbors"] for s in statistics) / len(
        statistics
    )

    if isinstance(cfg["fidelity"], Mapping):
        cfg["fidelity"] = [cfg["fidelity"]]
    magnetic_scales = []
    for idx, fidelity_config in enumerate(cfg["fidelity"]):
        magnetic_scale = fidelity_config.get("magnetic_scale")
        if magnetic_scale is None:
            stats = statistics[idx] if idx < len(statistics) else {}
            magnetic_scale = stats.get("max_noncollinear_magmoms_norm_by_element")
            if magnetic_scale is None:
                magnetic_scales = []
                break
            if isinstance(magnetic_scale, Mapping):
                magnetic_scale = {
                    z: 1.2
                    * float(magnetic_scale.get(z, magnetic_scale.get(str(z), 0.0)))
                    + 0.1
                    for z in cfg["atomic_numbers"]
                }
            else:
                magnetic_scale = 1.2 * float(magnetic_scale) + 0.1
        if isinstance(magnetic_scale, Mapping):
            values = {}
            for z in cfg["atomic_numbers"]:
                value = magnetic_scale.get(z, magnetic_scale.get(str(z)))
                if value is None:
                    raise ValueError(f"magnetic_scale is missing atomic number {z}")
                values[z] = float(value)
        elif isinstance(magnetic_scale, Real):
            values = {z: float(magnetic_scale) for z in cfg["atomic_numbers"]}
        else:
            raise TypeError(
                "fidelity.magnetic_scale must be null, a scalar, or an "
                "element-dependent mapping"
            )
        if any(not math.isfinite(value) or value <= 0.0 for value in values.values()):
            raise ValueError("all magnetic_scale values must be finite and positive")
        magnetic_scales.append(values)
    cfg["magnetic_scale"] = magnetic_scales or None

    cfg["atomic_energies"] = (
        [stats["atomic_energy"] for stats in statistics]
        if "energy" in cfg["target_property"]
        else None
    )

    universal_embedding = cfg["universal_embedding"]
    cfg["invariant_property"] = get_invariant_property(universal_embedding)
    cfg["equivariant_property"] = get_equivariant_property(universal_embedding)

    components = product_basis["return_components"]
    if components is not None:
        if not isinstance(components, list) or not all(
            isinstance(c, (int, str)) for c in components
        ):
            raise TypeError(
                "product_basis.return_components must be a list of degrees or irreps."
            )
        product_basis["return_components"] = [
            f"{c}{'o' if c % 2 else 'e'}" if isinstance(c, int) else c
            for c in components
        ]

    if (
        cfg["scale_shift"]["enable"]
        and not cfg["scale_shift"]["all_atoms"]
        and "energy" in cfg["target_property"]
    ):
        logging.warning(
            "scale_shift.all_atoms=False is a legacy option that can violate "
            "energy additivity and the dissociation limit by treating isolated "
            "atoms differently when evaluated alone. Do not use it for new "
            "models; set all_atoms=True."
        )
    if atomic_basis["scatter_norm"] == "no_cutoff_density":
        logging.warning(
            "scatter_norm='no_cutoff_density' is a legacy option that can "
            "cause energy jumps when neighbors cross the cutoff and break "
            "force/stress consistency. Do not use it for new models; use "
            "scatter_norm='density' instead."
        )

    return cfg
