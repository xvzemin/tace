"""Architecture requirements for the TACE-OAM-XL-v2 training plan."""

from collections.abc import Sequence

ARCHITECTURE = {
    "num_layers": 10,
    "num_channel": 128,
    "Lmax": 4,
    "lmax": 4,
    "mmax": 4,
    "mlp_type": "mlp_v2",
    "sigma_reparam": False,
    "node_embedding.type": "linear",
    "edge_embedding.type": "element",
    "edge_update.type": "identity",
    "radial_basis.radial_basis": "jn",
    "radial_basis.max_eigenvalue": 28.0,
    "radial_basis.distance_transform": "Attenuation",
    "radial_basis.hidden": [128, 128],
    "radial_basis.mlp_norm": "identity",
    "radial_basis.bias": False,
    "radial_basis.apply_cutoff": False,
    "radial_basis.trainable": False,
    "atomic_basis.type": "cgtp",
    "atomic_basis.num_hidden_channel": None,
    "atomic_basis.scatter_norm": "cutoff",
    "atomic_basis.nonlinear": "gate",
    "atomic_basis.l1l2": None,
    "atomic_basis.gate_m0": False,
    "product_basis.type": "nl_cgtp",
    "product_basis.num_hidden_channel": None,
    "product_basis.correlation": 3,
    "product_basis.use_reduced_path": True,
    "product_basis.l1l2": None,
    "product_basis.agnostic": True,
    "product_basis.return_components": ["0e", "1o", "2e"],
    "resnet.type": "BAB",
    "resnet.merge_type": None,
    "resnet.linear_type": "identity",
    "resnet.use_first_resnet": True,
    "layer_norm.pre_norm_type": "merge_rms_norm",
    "layer_norm.final_norm_type": "merge_rms_norm",
    "layer_norm.use_first_pre_norm": False,
    "readout_emlp.hidden": [512],
    "readout_emlp.type": "mlp",
    "readout_emlp.bias": True,
    "readout_emlp.use_alllayer": False,
}

# Model defaults for omitted options.
DEFAULTS = {
    "readout_emlp.type": "mlp",
    "sigma_reparam": False,
    "node_embedding.type": "linear",
    "edge_update.type": "identity",
    "radial_basis.bias": False,
    "radial_basis.trainable": False,
    "atomic_basis.l1l2": None,
    "atomic_basis.nonlinear": "gate",
    "product_basis.l1l2": None,
    "resnet.type": "BB",
    "resnet.use_first_resnet": False,
    "layer_norm.use_first_pre_norm": False,
    "readout_emlp.use_alllayer": False,
}


def architecture_mismatches(config):
    """List fields outside the supported OAM-v2 architectures.

    Parameters
    ----------
    config : mapping
        SphericalTACE model configuration. Optional fields use model defaults.

    Returns
    -------
    list of str
        Dotted configuration fields whose values are unsupported.

    Examples
    --------
    >>> architecture_mismatches({})[:2]
    ['num_layers', 'num_channel']
    """
    # The new ordered MACE contraction keeps the same E/F/S execution contract.
    current = dict(ARCHITECTURE)
    current.update(
        {
            "edge_embedding.type": "linear",
            "edge_update.type": "element2",
            "radial_basis.radial_basis": "j0",
            "radial_basis.mlp_norm": None,
            "radial_basis.bias": True,
            "atomic_basis.nonlinear": None,
            "product_basis.type": "asymmetric_contraction",
            "product_basis.use_reduced_path": False,
            "resnet.use_first_resnet": False,
        }
    )
    model = config.get("product_basis", {}).get("type")
    modern = model == "asymmetric_contraction" or (
        model == "nl_cgtp" and config.get("edge_update", {}).get("type") == "element2"
    )
    if modern and model == "nl_cgtp":
        current["product_basis.type"] = "nl_cgtp"
    architecture = current if modern else ARCHITECTURE
    mismatches = []
    les = config.get("long_range", {}).get("les", {})
    if les.get("enable") and (les.get("les_arguments") or {}).get("compute_bec"):
        mismatches.append("long_range.les.les_arguments.compute_bec")
    for path, expected in architecture.items():
        value = config
        for part in path.split("."):
            if not hasattr(value, "get") or part not in value:
                value = DEFAULTS.get(path)
                break
            value = value[part]
        if path == "readout_emlp.type":
            if value not in ("mlp", "glu"):
                mismatches.append(path)
            continue
        if path in ("layer_norm.pre_norm_type", "layer_norm.final_norm_type"):
            if value not in (None, expected):
                mismatches.append(path)
            continue
        if path == "radial_basis.distance_transform":
            if value not in (None, expected):
                mismatches.append(path)
            continue
        if modern and path == "edge_embedding.type":
            if value not in ("identity", "linear"):
                mismatches.append(path)
            continue
        if modern and path == "radial_basis.mlp_norm":
            if value not in (None, "identity", "layer_norm"):
                mismatches.append(path)
            continue
        if path == "resnet.merge_type":
            if value not in (None, "add", "scaled_add", "layerscale", "rezero"):
                mismatches.append(path)
            continue
        if path == "resnet.type":
            if value not in ("BB", "AB", "BAB"):
                mismatches.append(path)
            continue
        if path in ("num_layers", "num_channel"):
            if type(value) is not int or value <= 0:
                mismatches.append(path)
            continue
        if path.endswith(".num_hidden_channel"):
            per_layer = isinstance(value, Sequence) and not isinstance(
                value, (str, bytes)
            )
            widths = value if per_layer else (value,)
            if (per_layer and len(widths) != config.get("num_layers")) or any(
                width is not None and (type(width) is not int or width <= 0)
                for width in widths
            ):
                mismatches.append(path)
            continue
        if isinstance(expected, bool):
            configurable = path in (
                "layer_norm.use_first_pre_norm",
                "resnet.use_first_resnet",
                "sigma_reparam",
            ) or (modern and path == "radial_basis.bias")
            if not isinstance(value, bool) or (not configurable and value != expected):
                mismatches.append(path)
            continue
        if modern:
            if (
                path == "readout_emlp.hidden"
                and isinstance(value, Sequence)
                and not isinstance(value, str)
                and value
                and all(type(width) is int and width > 0 for width in value)
            ):
                continue
            if path == "product_basis.correlation" and value in (2, 3):
                continue
        if (
            path == "product_basis.type"
            and isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and len(value) == config.get("num_layers")
            and all(name == expected for name in value)
        ):
            continue
        if value != expected:
            mismatches.append(path)
    return mismatches
