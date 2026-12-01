"""Clebsch--Gordan tensor products with e3nn instructions and normalization."""

import torch
from e3nn import o3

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


class TensorProduct(o3.TensorProduct):
    """Parametrized CG paths with e3nn weights and normalization.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : e3nn.o3.Irreps or str
        Two inputs and the output in flattened ``mul_ir`` layout.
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
        ).to(self.weight)
        self.maximum_channels = max(
            (
                mul
                for irreps in (self.irreps_in1, self.irreps_in2, self.irreps_out)
                for mul, _ in irreps
            ),
            default=0,
        )

    def _codegen_register(self, funcs):
        """Keep e3nn's generated reference graphs traceable by torch.compile."""
        for name, graph in funcs.items():
            if any(node.op == "output" for node in graph.graph.nodes):
                self.add_module(name, graph)
            else:
                # Disabled operations in older e3nn are throwing, non-pickleable
                # FX stubs; leave their registration to e3nn.
                super()._codegen_register({name: graph})

    def forward(self, x, y, weight=None):
        """Couple two spherical feature tensors.

        Parameters
        ----------
        x, y : torch.Tensor
            Inputs of shape ``(..., irreps_in1.dim)`` and ``(..., irreps_in2.dim)``
            in flattened ``mul_ir`` layout, with broadcastable batch dimensions.
        weight : torch.Tensor, optional
            Path weights of shape ``(weight_numel,)`` when shared or
            ``(..., weight_numel)`` otherwise. Omit when using internal weights.

        Returns
        -------
        torch.Tensor
            Coupled features of shape ``(..., irreps_out.dim)``.
        """
        validate_module_precision(self, (x, y, weight))
        if x.shape[-1] != self._in1_dim or y.shape[-1] != self._in2_dim:
            raise ValueError("Input feature dimensions do not match the irreps.")
        supplied_weight = weight is not None
        weight = self._get_weights(weight)
        validate_module_precision(self, (weight,))
        if self.backend == "cuda" and x.is_cuda:
            from ...ops.cuda.o3.cgtp import tensor_product as cuda_kernel

            return cuda_kernel.evaluate(self, x, y, weight, supplied_weight)
        return torch_kernel.evaluate(self, x, y, weight, supplied_weight)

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
        Two input representations and the requested output in ``mul_ir`` layout.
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
        Input representations in flattened ``mul_ir`` layout.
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
        Input representations with the same total multiplicity in ``mul_ir`` layout.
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
