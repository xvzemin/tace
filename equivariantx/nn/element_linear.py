"""Indexed channel maps shared by the representation modules."""

import torch

from ..ops.precision import validate_module_precision
from ..ops.torch.nn import element_linear as torch_kernel
from ..utils.layout import check_layout
from .linear import LinearRepr, bias_indices, flat_weights


class ElementLinear(LinearRepr, torch.nn.Module):
    """Evaluate declared Linear paths with indexed external coefficients."""

    def __init__(self, linear, backend, element_mode, layout, biases=None):
        super().__init__()
        self.expand_weights = False
        if backend not in ("cuda", "torch"):
            raise ValueError("backend must be 'cuda' or 'torch'.")
        if element_mode not in ("single", "pair"):
            raise ValueError("element_mode must be 'single' or 'pair'.")
        self.backend = backend
        self.projection = None
        self.element_mode = element_mode
        self.layout = check_layout(layout)
        self.num_experts = 1
        self.irreps_in = linear.irreps_in
        self.irreps_out = linear.irreps_out
        self.input_dim = self.irreps_in.dim
        self.output_dim = self.irreps_out.dim
        self.weight_numel = linear.weight_numel
        self.weight_shapes = tuple(
            ins.path_shape for ins in linear.instructions if ins.i_in >= 0
        )
        selected = tuple(ins.i_out for ins in linear.instructions if ins.i_in < 0)
        if biases is not None:
            explicit = bias_indices(self.irreps_out, biases)
            if selected and selected != explicit:
                raise ValueError("biases conflicts with the supplied Linear.")
            selected = explicit
        self.bias_indices = selected
        slices_in, slices_out = self.irreps_in.slices(), self.irreps_out.slices()
        self.bias_blocks = tuple(
            (slices_out[i].start, self.irreps_out[i].mul)
            for i in selected
            if self.irreps_out[i].mul
        )
        self.bias_numel = sum(width for _, width in self.bias_blocks)
        self.paths = []
        offset = 0
        for ins in linear.instructions:
            if ins.i_in < 0:
                continue
            ci = self.irreps_in[ins.i_in].mul
            co = self.irreps_out[ins.i_out].mul
            dim = self.irreps_in[ins.i_in].ir.dim
            if tuple(ins.path_shape) != (ci, co):
                raise ValueError("ElementLinear requires channel-mixing Linear paths.")
            if ci and co:
                self.paths.append(
                    (
                        slices_in[ins.i_in].start,
                        offset,
                        slices_out[ins.i_out].start,
                        ci,
                        co,
                        dim,
                        float(ins.path_weight),
                    )
                )
            offset += ci * co
        self.set_metadata()

    def _set_experts(self, num_experts):
        if not isinstance(num_experts, int) or num_experts < 1:
            raise ValueError("num_experts must be a positive integer.")
        self.num_experts = num_experts
        self.input_dim *= num_experts
        self.output_dim *= num_experts
        self.irreps_in = type(self.irreps_in)(
            [(mul * num_experts, ir) for mul, ir in self.irreps_in]
        )
        self.irreps_out = type(self.irreps_out)(
            [(mul * num_experts, ir) for mul, ir in self.irreps_out]
        )
        self.paths = [
            (sx * num_experts, sw, sy * num_experts, ci, co, dim, scale)
            for sx, sw, sy, ci, co, dim, scale in self.paths
        ]
        self.bias_blocks = tuple(
            (start * num_experts, width) for start, width in self.bias_blocks
        )
        self.set_metadata()

    def set_metadata(self):
        """Describe channel layout and independently weighted paths."""
        self.bias_metadata = repr(self.bias_blocks)
        self.metadata = repr(
            (
                self.input_dim,
                self.output_dim,
                self.weight_numel,
                self.num_experts,
                tuple(self.paths),
                self.layout,
            )
        )

    def forward(self, features, weight, node_type, target_type=None, *, bias=None):
        """Apply single- or two-endpoint element weights.

        Parameters
        ----------
        features : torch.Tensor
            Features of shape ``(samples, irreps_in.dim)``.
        weight : torch.Tensor or sequence of torch.Tensor
            Shape ``(elements, weight_numel)`` in single mode or
            ``(source_elements, target_elements, weight_numel)`` in pair
            mode. Expert maps insert a ``num_experts`` axis before the last
            axis. Alternatively supply one tensor per path, replacing the last
            axis with ``(mul_in, mul_out)``. Each ordered element pair has
            independent weights.
        node_type : torch.Tensor
            Int64 element indices of shape ``(samples,)``. In pair mode,
            these are source indices.
        target_type : torch.Tensor, optional
            Int64 target element indices of shape ``(samples,)``. Required
            in pair mode and omitted in single mode.
        bias : torch.Tensor, optional
            Required for biased maps. Same leading element and expert axes
            as ``weight``, ending in ``bias_numel`` scalar channels per expert,
            packed in output entry order.

        Returns
        -------
        torch.Tensor
            Features of shape ``(samples, irreps_out.dim)``.
        """
        empty_paths = not self.weight_shapes and not isinstance(weight, torch.Tensor)
        weight = flat_weights(weight, self.weight_shapes, features)
        validate_module_precision(
            self, (features, weight, bias, node_type, target_type)
        )
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError("Features must have shape (samples, irreps_in.dim).")
        pair = self.element_mode == "pair"
        if pair != (target_type is not None):
            raise ValueError("target_type must be supplied only in pair mode.")
        indices = (node_type, target_type) if pair else (node_type,)
        for value in indices:
            if value.shape != features.shape[:1] or value.dtype != torch.int64:
                raise ValueError(
                    "Element indices must be int64 vectors of length samples."
                )
            if value.device != features.device:
                raise ValueError(
                    "Element indices and features must share their device."
                )
        if self.bias_numel and bias is None:
            raise ValueError("Pass bias for the selected scalar output blocks.")
        if not self.bias_numel and bias is not None:
            raise ValueError("Bias requires at least one selected scalar output block.")
        if empty_paths and self.bias_numel:
            weight = features.new_empty((*bias.shape[:-1], 0))
        elif empty_paths:
            result = (
                features.new_zeros((features.shape[0], self.output_dim))
                + features[:, :0].sum()
            )
            return result if self.projection is None else self.projection(result)
        axes = 2 if pair else 1
        shape = (self.num_experts, self.weight_numel)
        if weight.ndim == axes + 1 and self.num_experts == 1:
            shape = (self.weight_numel,)
        if tuple(weight.shape[axes:]) != shape:
            raise ValueError("Weights must have element, expert and path dimensions.")
        if weight.device != features.device:
            raise ValueError("Features and weights must share their device.")
        fused = features.is_cuda and self.backend == "cuda"
        if weight.dtype != features.dtype:
            raise ValueError("Features and weights must share their dtype.")
        if bias is not None:
            if bias.shape != (*weight.shape[:-1], self.bias_numel):
                raise ValueError(
                    "Bias must match the weight table and end in bias_numel."
                )
            if bias.dtype != features.dtype or bias.device != features.device:
                raise ValueError("Features and bias must share their dtype and device.")
        if fused:
            from ..ops.cuda.nn import element_linear as cuda_kernel

            kernel = cuda_kernel
        else:
            kernel = torch_kernel
        result = kernel.evaluate(self, features, weight, node_type, target_type, bias)
        return result if self.projection is None else self.projection(result)
