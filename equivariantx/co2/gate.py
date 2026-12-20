"""Normalized scalar activations and Cartesian O(2) gates."""

import torch

from equivariantx import o2
from equivariantx.utils.layout import check_layout, feature_layout

from ..ops import resolve_backend
from ..ops.precision import validate_module_precision
from ..ops.torch.co2 import gate as torch_kernel
from ..ops.torch.nn.activation import scalar_blocks, scalars
from .irreps import Irreps


class Activation(torch.nn.Module):
    """Apply normalized scalar activations in Cartesian storage.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in : Irreps or str
        Input representations. Non-scalars require a None activation.
    acts : sequence of callable or None
        One activation per entry, respecting reflection and time parity.
    backend : {None, "torch", "cuda"}, optional
        Execution provider for stateless scalar activations.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> layer = co2.Activation("2x0e + 1x1m", [torch.tanh, None])
    >>> layer(torch.randn(4, 4)).shape
    torch.Size([4, 4])
    """

    def __init__(self, irreps_in, acts, *, backend=None, layout="mul_ir"):
        super().__init__()
        self.backend = resolve_backend(backend)
        self.irreps_in = Irreps(irreps_in)
        self.activation = o2.Activation(
            self.irreps_in.circular(), acts, backend="torch"
        )
        self.irreps_out = Irreps(self.activation.irreps_out)
        self.sizes = tuple(entry.dim for entry in self.irreps_in)
        self.scalar_blocks = scalar_blocks(self.sizes, self.activation.acts)
        self.layout = check_layout(layout)
        self.features_layout = feature_layout(
            self.irreps_in, self.layout, "mul_ir", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )

    def forward(self, features):
        """Activate STF features with trailing size irreps_in.dim."""
        if self.features_layout is not None:
            features = self.features_layout(features)
        validate_module_precision(self, (features,))
        result = scalars(self, features, torch_kernel.activate)
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def extra_repr(self):
        return f"{self.irreps_in} -> {self.irreps_out}"


class Gate(torch.nn.Module):
    """Apply scalar activations and scalar-tensor gates.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_scalars, irreps_gates : Irreps or str
        Scalar features and scalar gates before activation.
    act_scalars, act_gates : sequence of callable or None
        Normalized activations for each scalar and gate entry.
    irreps_gated : Irreps or str
        STF representations multiplied by the activated gates.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        PyTorch operations or fused CUDA evaluation, including derivatives.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co2
    >>> gate = co2.Gate("2x0e", [torch.tanh], "3x0e", [torch.sigmoid], "3x2m")
    >>> x = co2.Irreps(gate.irreps_in).randn(5, -1)
    >>> gate(x).shape
    torch.Size([5, 14])
    """

    def __init__(
        self,
        irreps_scalars,
        act_scalars,
        irreps_gates,
        act_gates,
        irreps_gated,
        *,
        backend=None,
        layout="mul_ir",
    ):
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        reference = o2.Gate(
            Irreps(irreps_scalars).circular(),
            act_scalars,
            Irreps(irreps_gates).circular(),
            act_gates,
            Irreps(irreps_gated).circular(),
            backend="torch",
        )
        self.irreps_in, self.irreps_out = map(
            Irreps, (reference.irreps_in, reference.irreps_out)
        )
        self.act_scalars = reference.act_scalars
        self.act_gates = reference.act_gates
        self.irreps_scalars = Irreps(reference.irreps_scalars)
        self.irreps_gates = Irreps(reference.irreps_gates)
        self.irreps_gated = Irreps(reference.irreps_gated)
        self._scalar_locations = reference._scalar_locations
        self._gate_locations = reference._gate_locations
        self._gated_locations = reference._gated_locations
        self._paths = reference._paths
        self.sizes = tuple(entry.dim for entry in self.irreps_in)
        if backend == "cuda":
            from ..ops.common.gate import gate_program

            self.cuda_program = gate_program(self, cartesian=True)
        self.layout = check_layout(layout)
        self.features_layout = feature_layout(
            self.irreps_in, self.layout, "mul_ir", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )

    def forward(self, features):
        """Apply scalar activations and gate STF tensors.

        Parameters
        ----------
        features : torch.Tensor
            STF features of shape ``(..., irreps_in.dim)`` in the selected layout.

        Returns
        -------
        torch.Tensor
            STF features of shape ``(..., irreps_out.dim)``.
        """
        if self.features_layout is not None:
            features = self.features_layout(features)
        validate_module_precision(self, (features,))
        if features.shape[-1] != self.irreps_in.dim:
            raise ValueError("The feature dimension does not match irreps_in.")
        if self.backend == "cuda" and features.is_cuda:
            from ..ops.cuda.co2.gate import evaluate

            result = evaluate(self, features)
        else:
            result = torch_kernel.evaluate(self, features)
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def extra_repr(self):
        return f"{self.irreps_in} -> {self.irreps_out}"

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "mul.weight"
        if key in state_dict and state_dict[key].numel() == 0:
            state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
