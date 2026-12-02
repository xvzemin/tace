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
    "product_basis.type": "asymmetric_contraction",
    "product_basis.num_hidden_channel": None,
    "product_basis.num_gate_channel": None,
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

# Defaults whose omission is equivalent to the supported model configuration.
DEFAULTS = {
    "node_embedding.type": "linear",
    "edge_update.type": "identity",
    "radial_basis.bias": False,
    "radial_basis.trainable": False,
    "atomic_basis.l1l2": None,
    "atomic_basis.nonlinear": "gate",
    "product_basis.l1l2": None,
    "layer_norm.use_first_pre_norm": False,
    "readout_emlp.use_alllayer": False,
}


def architecture_mismatches(config):
    """List fields outside the reduced ten-layer OAM-v2 architecture.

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
    mismatches = []
    for path, expected in ARCHITECTURE.items():
        value = config
        for part in path.split("."):
            if not hasattr(value, "get") or part not in value:
                value = DEFAULTS.get(path)
                break
            value = value[part]
        if path == "product_basis.type" or path.endswith(
            (".num_hidden_channel", ".num_gate_channel")
        ):
            names = (
                (expected, "tace", "nl_cgtp")
                if path == "product_basis.type"
                else (None, ARCHITECTURE["num_channel"])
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
