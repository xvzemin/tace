"""Architecture requirements for the TACE-OAM-XL-v2 training plan."""

from collections.abc import Sequence

ARCHITECTURE = {
    "num_layers": 10,
    "num_channel": 128,
    "Lmax": 4,
    "lmax": 4,
    "mmax": 4,
    "mlp_type": "mlp_v2",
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
    "resnet.linear_type": "identity",
    "resnet.use_first_resnet": True,
    "layer_norm.pre_norm_type": "merge_rms_norm",
    "layer_norm.final_norm_type": "merge_rms_norm",
    "layer_norm.use_first_pre_norm": False,
    "readout_emlp.hidden": [512],
    "readout_emlp.bias": True,
    "readout_emlp.use_alllayer": False,
}

# Model defaults for omitted options.
DEFAULTS = {
    "node_embedding.type": "linear",
    "edge_update.type": "identity",
    "radial_basis.bias": False,
    "radial_basis.trainable": False,
    "atomic_basis.l1l2": None,
    "atomic_basis.nonlinear": "gate",
    "product_basis.l1l2": None,
    "resnet.use_first_resnet": False,
    "layer_norm.use_first_pre_norm": False,
    "readout_emlp.use_alllayer": False,
}


def architecture_mismatches(config):
    """List fields outside the supported ten-layer OAM-v2 architectures.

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
            "atomic_basis.num_hidden_channel": 64,
            "atomic_basis.nonlinear": None,
            "product_basis.type": "asymmetric_contraction",
            "product_basis.num_hidden_channel": 256,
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
        if isinstance(expected, bool):
            configurable = path == "layer_norm.use_first_pre_norm" or (
                modern and path in ("radial_basis.bias", "resnet.use_first_resnet")
            )
            if not isinstance(value, bool) or (not configurable and value != expected):
                mismatches.append(path)
            continue
        if modern:
            if path == "num_channel" and type(value) is int and value > 0:
                continue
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
        if path == "product_basis.type" or path.endswith(".num_hidden_channel"):
            names = (
                (expected,)
                if path == "product_basis.type"
                else (
                    (expected, config.get("num_channel"), None)
                    if modern
                    else (expected, ARCHITECTURE["num_channel"])
                )
            )
            if value in names or (
                isinstance(value, Sequence)
                and not isinstance(value, str)
                and len(value) == ARCHITECTURE["num_layers"]
                and all(name in names for name in value)
            ):
                continue
        if value != expected:
            mismatches.append(path)
    return mismatches
