"""Normalized scalar activations and gated Cartesian tensors."""

import torch
from e3nn.nn import Activation as ScalarActivation

from equivariantx.utils.layout import check_layout, feature_layout

from ..ops import resolve_backend
from ..ops.precision import validate_module_precision
from ..ops.torch.co3 import gate as torch_kernel
from ..ops.torch.nn.activation import scalar_blocks, scalars
from .ictd import ElementwiseTensorProduct
from .irreps import Irreps


class Activation(torch.nn.Module):
    """Apply normalized scalar activations.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_in : Irreps or str
        Scalar input representations.
    acts : sequence of callable or None
        One activation per entry. Activations on odd scalars must have
        definite parity. None leaves an entry unchanged.
    backend : {None, "torch", "cuda"}, optional
        Execution provider for stateless scalar activations.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co3
    >>> layer = co3.Activation("2x0e + 1x0o", [torch.sigmoid, torch.tanh])
    >>> layer(torch.randn(4, 3)).shape
    torch.Size([4, 3])
    """

    def __init__(self, irreps_in, acts, *, backend=None, layout="mul_ir"):
        super().__init__()
        self.backend = resolve_backend(backend)
        self.irreps_in = Irreps(irreps_in)
        if any(ir.l for _, ir in self.irreps_in):
            raise ValueError("Activation accepts only scalar representations.")
        self.activation = ScalarActivation(self.irreps_in.spherical(), acts)
        self.irreps_out = Irreps(self.activation.irreps_out)
        self.scalar_blocks = scalar_blocks(
            (mul for mul, _ in self.irreps_in), self.activation.acts
        )
        self.layout = check_layout(layout)
        self.features_layout = feature_layout(
            self.irreps_in, self.layout, "mul_ir", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )

    def forward(self, features):
        """Activate scalar features of shape (..., irreps_in.dim)."""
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
    """Activate scalars and multiply Cartesian tensors by scalar gates.

    Parameters
    ----------
    layout : {"mul_ir", "ir_mul"}, optional
        Order of multiplicities and components within each flat feature block.
    irreps_scalars : Irreps or str
        Scalar outputs before activation.
    act_scalars : sequence of callable or None
        One normalized activation per scalar entry.
    irreps_gates : Irreps or str
        Scalar gates, with one channel per gated irrep.
    act_gates : sequence of callable or None
        One normalized activation per gate entry.
    irreps_gated : Irreps or str
        Symmetric traceless tensors multiplied by the activated gates.
    backend : {None, "cuda", "torch"}, optional
        ``None`` selects CUDA when available, otherwise optimized PyTorch.
        Unsupported activations and CPU inputs use PyTorch.

    Examples
    --------
    >>> import torch
    >>> from equivariantx import co3
    >>> layer = co3.Gate("2x0e", [torch.tanh], "2x0e", [torch.sigmoid], "2x1o")
    >>> layer(torch.randn(4, layer.irreps_in.dim)).shape
    torch.Size([4, 8])
    """

    def __init__(
        self,
        irreps_scalars,
        act_scalars,
        irreps_gates,
        act_gates,
        irreps_gated,
        backend=None,
        *,
        layout="mul_ir",
    ):
        backend = resolve_backend(backend)
        super().__init__()
        self.backend = backend
        self.act_scalars = Activation(irreps_scalars, act_scalars, backend="torch")
        self.act_gates = Activation(irreps_gates, act_gates, backend="torch")
        self.irreps_scalars = Irreps(irreps_scalars).simplify()
        self.irreps_gates = Irreps(irreps_gates).simplify()
        self.irreps_gated = Irreps(irreps_gated).simplify()
        self.mul = ElementwiseTensorProduct(
            self.irreps_gated, self.act_gates.irreps_out, project=False, backend="torch"
        )
        unsorted = self.irreps_scalars + self.irreps_gates + self.irreps_gated
        sorted_irreps, permutation, _ = unsorted.sort()
        self.irreps_in = sorted_irreps.simplify()
        self.irreps_out = self.act_scalars.irreps_out + self.mul.irreps_out
        sections = sorted_irreps.slices()
        offset = 0
        self.input_indices = []
        for name, irreps in (
            ("scalars", self.irreps_scalars),
            ("gates", self.irreps_gates),
            ("gated", self.irreps_gated),
        ):
            indices = [
                j
                for i in range(offset, offset + len(irreps))
                for j in range(
                    sections[permutation[i]].start, sections[permutation[i]].stop
                )
            ]
            self.register_buffer(
                f"indices_{name}",
                torch.tensor(indices, dtype=torch.long),
                persistent=False,
            )
            self.input_indices.append(tuple(indices))
            offset += len(irreps)
        self.metadata = self.build_program()
        self.layout = check_layout(layout)
        self.features_layout = feature_layout(
            self.irreps_in, self.layout, "mul_ir", self.backend
        )
        self.output_layout = feature_layout(
            self.irreps_out, self.layout, "mul_ir", self.backend
        )

    def build_program(self):
        """Describe scalar activations and channel-wise gate products."""
        from ..utils.program import Program, activate

        if not self.irreps_out.dim:
            return None
        program = Program()
        features = program.input(0, "edge", self.irreps_in.dim)
        scalars, gates, tensors = [
            program.gather(features, indices) for indices in self.input_indices
        ]
        activated = []
        try:
            for values, module in (
                (scalars, self.act_scalars),
                (gates, self.act_gates),
            ):
                activation = getattr(module, "activation", module)
                activated.append(
                    program.concatenate(
                        [
                            activate(
                                program, program.slice(values, section.start, mul), act
                            )
                            for (mul, _), section, act in zip(
                                activation.irreps_in,
                                activation.irreps_in.slices(),
                                activation.acts,
                            )
                        ]
                    )
                )
        except NotImplementedError:
            return None
        outputs = [activated[0]]
        for path, scale in zip(self.mul.instructions, self.mul.path_factors):
            mul, ir = self.mul.irreps_in1[path.i_in1]
            section = self.mul.irreps_in1.slices()[path.i_in1]
            start = self.mul.irreps_in2.slices()[path.i_in2].start
            values = program.slice(tensors, section.start, mul * ir.dim)
            weight = program.gather(
                activated[1], [start + u for u in range(mul) for _ in range(ir.dim)]
            )
            outputs.append(program.scale(program.binary("mul", values, weight), scale))
        result = program.concatenate(outputs)
        return repr((tuple(program.nodes), ((result, 0, "edge"),)))

    def forward(self, features):
        """Evaluate features of shape (..., irreps_in.dim)."""
        if self.features_layout is not None:
            features = self.features_layout(features)
        validate_module_precision(self, (features,))
        if features.shape[-1] != self.irreps_in.dim:
            raise ValueError("The feature dimension does not match irreps_in.")
        if (
            self.backend == "cuda"
            and self.metadata is not None
            and features.is_cuda
            and (features.dtype in (torch.float32, torch.float64))
        ):
            from ..ops.common.gate import gate

            result = gate(features, self.metadata, self.irreps_out.dim)
        else:
            result = torch_kernel.evaluate(self, features)
        return (
            self.output_layout.inverse(result)
            if self.output_layout is not None
            else result
        )

    def extra_repr(self):
        return f"{self.irreps_in} -> {self.irreps_out}"
