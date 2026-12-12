"""Clebsch--Gordan tensor products with e3nn instructions and normalization."""

import torch
from e3nn import o3

from equivariantx.nn.linear import TensorProductWeights
from equivariantx.utils.layout import check_layout, feature_layout

from ...ops import resolve_backend
from ...ops.common.torch.spherical_product import SphericalProduct
from ...ops.precision import validate_module_precision
from ...ops.torch.o3.cgtp import tensor_product as torch_kernel

__all__ = [
    "TensorProduct",
    "FullyConnectedTensorProduct",
    "FullTensorProduct",
    "ElementwiseTensorProduct",
]


class TensorProduct(TensorProductWeights, o3.TensorProduct):
    """Parametrized CG paths with e3nn weights and normalization.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in1, irreps_in2, irreps_out : e3nn.o3.Irreps or str
        Ordered feature representations for the two inputs and the output.
    instructions : sequence of tuple
        ``(input1, input2, output, mode, train[, path_weight])`` paths.
        Supports all e3nn connection modes, including triangular pairs.
    backend : {None, "torch", "cuda"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
    *args, **kwargs
        Additional variance, normalization, weight and code-generation options
        for the underlying tensor product.

    Examples
    --------
    >>> import torch
    >>> from equivariantx.o3 import TensorProduct
    >>> tp = TensorProduct("2x1o", "2x1o", "2x0e", [(0, 0, 0, "uuu", True)])
    >>> tp(torch.ones(3, 6), torch.ones(3, 6)).shape
    torch.Size([3, 2])
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions,
        *args,
        backend=None,
        layout="mul_ir",
        **kwargs,
    ):
        backend = resolve_backend(backend)
        super().__init__(
            irreps_in1, irreps_in2, irreps_out, instructions, *args, **kwargs
        )
        self.backend = backend
        self.contraction = SphericalProduct(
            (self.irreps_in1, self.irreps_in2, self.irreps_out),
            self.instructions,
            backend,
            layout=layout,
        ).to(self.weight)
        self.direct_path_weights = (
            bool(self.weight_numel)
            and all(self.contraction.weight_sizes)
            and len(self.contraction.weight_sizes)
            == sum(ins.has_weight for ins in self.instructions)
        )
        self.maximum_channels = max(
            (
                mul
                for irreps in (self.irreps_in1, self.irreps_in2, self.irreps_out)
                for mul, _ in irreps
            ),
            default=0,
        )
        self.layout = check_layout(layout)
        self.x_layout = feature_layout(
            self.irreps_in1, self.layout, "mul_ir", self.backend
        )
        self.y_layout = feature_layout(
            self.irreps_in2, self.layout, "mul_ir", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )
        self.init_instruction_weights()

    def _codegen_register(self, funcs):
        """Keep e3nn's generated reference graphs traceable by torch.compile."""
        for name, graph in funcs.items():
            if any(node.op == "output" for node in graph.graph.nodes):
                self.add_module(name, graph)
            else:
                # Disabled operations in older e3nn are throwing, non-pickleable
                # FX stubs; leave their registration to e3nn.
                super()._codegen_register({name: graph})

    def right(self, y, weight=None):
        """Partially evaluate the product as a map from input one to the output."""
        if self.y_layout is not None:
            y = self.y_layout(y)
        matrix = super().right(y, self.get_weights(weight))
        if self.x_layout is not None:
            matrix = self.x_layout.inverse(matrix.transpose(-1, -2)).transpose(-1, -2)
        return (
            self.output_layout.inverse(matrix)
            if self.output_layout is not None
            else matrix
        )

    def forward(self, x, y, weight=None):
        """Couple two spherical feature tensors.

        Parameters
        ----------
        x, y : torch.Tensor
            Inputs of shape ``(..., irreps_in1.dim)`` and ``(..., irreps_in2.dim)``
            in the selected layout, with broadcastable batch dimensions.
        weight : torch.Tensor, optional
            Path weights of shape ``(weight_numel,)`` when shared or
            ``(..., weight_numel)`` otherwise, or one matrix or vector per weighted
            instruction. Omit when using internal weights.

        Returns
        -------
        torch.Tensor
            Coupled features of shape ``(..., irreps_out.dim)``.
        """
        if x.shape[-1] != self._in1_dim or y.shape[-1] != self._in2_dim:
            raise ValueError("Input feature dimensions do not match the irreps.")
        if (
            weight is None
            and self.internal_weights
            and self.direct_path_weights
            and self.backend == "cuda"
            and x.is_cuda
        ):
            weights = tuple(value.reshape(-1) for value in self.internal_path_weights())
            if y.device != x.device or weights[0].device != x.device:
                raise ValueError("CUDA inputs and weights must share a device.")
            validate_module_precision(self, (x, y, weights))
            return self.contraction(x, y, weights)
        weight = self.get_weights(weight)
        if (self.shared_weights and weight.ndim != 1) or (
            self.weight_numel and not self.shared_weights and weight.ndim < 2
        ):
            raise ValueError("Weight batch axes must agree with shared_weights.")
        validate_module_precision(self, (x, y, weight))
        if self.backend == "cuda" and x.is_cuda:
            from ...ops.cuda.o3.cgtp import tensor_product as cuda_kernel

            return cuda_kernel.evaluate(self, x, y, weight)
        return torch_kernel.evaluate(self, x, y, weight)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for module in self.modules():
            for name, value in tuple(module._buffers.items()):
                if name.startswith("_w3j_"):
                    degrees = tuple(map(int, name[5:].split("_")))
                    setattr(
                        module,
                        name,
                        o3.wigner_3j(*degrees, dtype=torch.float64, device="cpu").to(
                            value
                        ),
                    )
        return self


class FullyConnectedTensorProduct(o3.FullyConnectedTensorProduct, TensorProduct):
    """Mix all admissible input and output channel triples with independent weights.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : Irreps or str
        Two input representations and the requested output in the selected layout.
    irrep_normalization : {"component", "norm", "none"}, optional
        Normalization of representation components.
    path_normalization : {"element", "path", "none"}, optional
        Normalization of contributions to each output block.
    **kwargs
        Options for :class:`TensorProduct`, including ``backend`` and weight sharing.

    Examples
    --------
    >>> from equivariantx import o3
    >>> o3.FullyConnectedTensorProduct("2x0e", "3x0e", "4x0e").weight_numel
    24
    """


class FullTensorProduct(o3.FullTensorProduct, TensorProduct):
    """Return every admissible coupling of every input channel pair, without weights.

    Parameters
    ----------
    irreps_in1, irreps_in2 : Irreps or str
        Input representations.
    filter_ir_out : iterable of Irrep, optional
        Retain only these output representation types.
    irrep_normalization : {"component", "norm", "none"}, optional
        Normalization of representation components.
    **kwargs
        Options for :class:`TensorProduct`, including ``backend``.

    Examples
    --------
    >>> from equivariantx import o3
    >>> o3.FullTensorProduct("2x0e", "3x0e").irreps_out.dim
    6
    """


class ElementwiseTensorProduct(o3.ElementwiseTensorProduct, TensorProduct):
    """Couple corresponding input channels without mixing different pairs.

    Parameters
    ----------
    irreps_in1, irreps_in2 : Irreps or str
        Input representations with the same total multiplicity.
    filter_ir_out : iterable of Irrep, optional
        Retain only these output representation types.
    irrep_normalization : {"component", "norm", "none"}, optional
        Normalization of representation components.
    **kwargs
        Options for :class:`TensorProduct`, including ``backend``.

    Examples
    --------
    >>> from equivariantx import o3
    >>> o3.ElementwiseTensorProduct("2x0e", "2x0e").irreps_out.dim
    2
    """
