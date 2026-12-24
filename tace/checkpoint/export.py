################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch


def export_tace(
    model: torch.nn.Module,
    name: str,
) -> None:
    """Save model weights, architecture and statistics as a .pt package."""
    from tace.models.conv_weights import radial_owners

    packed_heads = (
        {
            name: owner.conv_weights.pack()
            for name, _, owner, _ in radial_owners(model)
            if hasattr(owner, "conv_weights")
        }
        if any(hasattr(layer, "conv_weights") for layer in model.modules())
        else {}
    )
    state = model.state_dict()
    if packed_heads:
        state = {name: v for name, v in state.items() if ".conv_weights." not in name}
    torch.save(
        {
            "state_dict": state,
            **(
                {"finetune": model.finetune_config}
                if hasattr(model, "finetune_config")
                else {}
            ),
            **({"conv_weights": packed_heads} if packed_heads else {}),
            "cfg": model.readout_fn.model_config,
            "target_property": model.get_target_property(),
            "embedding_property": model.get_embedding_property(),
            "statistics": model.readout_fn.statistics,
            "dtype": {"model": str(model.get_model_dtype()).removeprefix("torch.")},
        },
        name if name.endswith(".pt") else name + ".pt",
    )
