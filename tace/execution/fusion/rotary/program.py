################################################################################
# Authors: Zemin Xu
# License: Apache-2.0, see tace/execution/LICENSE.md
################################################################################
"""Static expressions for the TECE-OAM-RRA interaction."""

from equivariantx.utils.metadata import parse_metadata

LINEARS = (
    "linear_up",
    "linear_down",
    "linear_coefs",
    "query_proj",
    "key_proj",
    "radial_proj",
)


def program_parameters(module):
    """Return effective linear weights in the program's parameter order."""
    replacements = {}
    for name in LINEARS:
        linear = getattr(module, name, None)
        if linear is not None and (
            hasattr(linear, "sigma_reparam") or hasattr(linear, "ft_adapters")
        ):
            replacements.update(
                (f"{name}.weight.{i}", weight)
                for i, weight in enumerate(linear.internal_linear_weights())
            )
    if not replacements:
        return tuple(module.parameters())
    return tuple(
        replacements.get(name, param)
        for name, param in module.named_parameters()
        if ".sigma_reparam." not in name and ".ft_adapters." not in name
    )


def activation(module):
    """Describe supported pointwise activations without capturing the module."""
    name = type(module).__name__
    if name == "ScaledActivation":
        inner = activation(module.activation)
        return None if inner is None else (inner[0], inner[1] * module.scale_factor)
    names = {
        "Identity": "identity",
        "SiLU": "silu",
        "Sigmoid": "sigmoid",
        "Tanh": "tanh",
    }
    name = name.removeprefix("Scaled")
    return (
        (names[name], float(getattr(module, "scale_factor", 1)))
        if name in names
        else None
    )


def metadata(module):
    """Serialize O(2) paths and their normalization."""
    scalar, tensor = activation(module.scalar_act), activation(module.tensor_act)
    if scalar is None or tensor is None or not module.use_radial_rotary_attention:
        return None
    parameters = [
        (name, p)
        for name, p in module.named_parameters()
        if ".sigma_reparam." not in name and ".ft_adapters." not in name
    ]
    names = tuple(name for name, _ in parameters)
    linears = []
    for name in LINEARS:
        linear = getattr(module, name, None)
        if linear is None:
            continue
        paths = tuple(
            (
                linear._input_slices[ins.i_in].start,
                linear.irreps_out[ins.i_out].ir.dim,
                *ins.path_shape,
                names.index(f"{name}.weight.{index}"),
                ins.path_weight,
            )
            for index, ins in enumerate(linear._weight_instructions)
        )
        linears.append(
            (
                name,
                names.index(name + ".bias") if linear.bias_numel else None,
                paths,
            )
        )
    return repr(
        (
            module.lmax,
            module.mmax,
            module.num_channel,
            module.num_head,
            module.EDGE_CHANNELS,
            module.gate_m0,
            module.attention_eps,
            module.attention_scale,
            module.temperature_min,
            module.temperature_max,
            scalar,
            tensor,
            tuple(linears),
            names.index("temperature_logit"),
            tuple(p.numel() for _, p in parameters),
            parse_metadata(module._eqx_update_metadata),
            parse_metadata(module._eqx_weight_metadata),
        )
    )
