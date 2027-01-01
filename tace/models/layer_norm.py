################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch

from equivariantx.nn import MergeLayerNorm, MergeRmsNorm
from equivariantx.ops.common.radial import channel_norm
from tace.utils.env import acceleration_enabled

NORMALIZATIONS = {"merge_layer_norm": MergeLayerNorm, "merge_rms_norm": MergeRmsNorm}


class TorchLayerNorm(torch.nn.LayerNorm):
    """Keep LayerNorm statistics differentiable for second-derivative losses.

    Training on a Hessian, polarizability or Born effective charges requires
    two energy derivatives with respect to positions or fields, followed by
    a parameter derivative. Native LayerNorm can miss terms in the last
    derivative even when the predicted response is correct because its saved
    mean and inverse standard deviation are detached. We recompute the mean
    and variance in the autograd graph, keeping the affine parameters and epsilon.
    Ordinary training and evaluation use PyTorch's native implementation.
    """

    requires_third_derivatives = False

    @staticmethod
    def normalize(
        input, normalized_shape, weight, bias, eps, *, requires_third_derivatives=False
    ):
        """Apply the same normalization to module parameters and fused radial slices."""
        if requires_third_derivatives:
            start = -len(normalized_shape)
            if input.shape[start:] == tuple(normalized_shape):
                return channel_norm(
                    input, weight, bias, eps, dim=tuple(range(start, 0))
                )
        return torch.nn.functional.layer_norm(
            input, normalized_shape, weight, bias, eps
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.normalize(
            input,
            self.normalized_shape,
            self.weight,
            self.bias,
            self.eps,
            requires_third_derivatives=self.training
            and self.requires_third_derivatives,
        )


class TorchRmsNorm(torch.nn.RMSNorm):
    """Use native PyTorch RMSNorm, including its higher derivatives."""


def load_norm_state(module, state, prefix, *args):
    """Translate saved TACE normalization entries before loading EQX parameters."""
    state.pop(prefix + "expand_index", None)
    weights = state.pop(prefix + "block_weights", None)
    legacy = state.pop(prefix + "balance_degree_weight", None)
    if legacy is not None:
        if legacy.shape != (1, sum(module.components)):
            raise ValueError(f"Invalid legacy normalization shape at {prefix}.")
        weights = torch.stack(
            [part[0, 0] for part in legacy.split(module.components, -1)]
        )
    if weights is not None and weights.shape != (len(module.channels),):
        raise ValueError(f"Invalid normalization block weights at {prefix}.")
    module.block_weights = (
        tuple(weights.tolist()) if weights is not None else module.default_block_weights
    )
    for old, new in (("affine_weight", "weight"), ("affine_bias", "bias")):
        if prefix + old in state:
            value = state.pop(prefix + old)
            if new == "weight" and (
                not module.uniform
                or value.shape != (len(module.channels), module.channels[0])
            ):
                raise ValueError(f"Invalid legacy affine weight shape at {prefix}.")
            state[prefix + new] = value.flatten() if new == "weight" else value


def save_norm_state(module, state, prefix, metadata):
    """Save block weights only when they differ from the analytic defaults."""
    if module.block_weights != module.default_block_weights:
        state[prefix + "block_weights"] = torch.tensor(
            module.block_weights, dtype=torch.float64, device="cpu"
        )


def get_normalization_layer(
    norm_type: str, irreps, *, eps: float | None = None, **kwargs
) -> torch.nn.Module:
    """Build the selected feature normalization."""
    if eps is not None:
        kwargs["eps"] = eps
    kwargs.setdefault("backend", None if acceleration_enabled("eqx") else "torch")
    try:
        norm_cls = NORMALIZATIONS[norm_type]
    except KeyError:
        raise ValueError(f"Unknown normalization: {norm_type!r}.") from None
    module = norm_cls(irreps, **kwargs)
    module.register_load_state_dict_pre_hook(load_norm_state)
    module.register_state_dict_post_hook(save_norm_state)
    return module
